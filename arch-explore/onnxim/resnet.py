"""ResNet-50（224x224、INT8、batch 1）在 ONNXim 的共用函式：模型、要跑的設定、執行、逐層的期望值與檢查、P4a 的預測。

模型只需要形狀，由本檔產生；形狀和 bandwidth/workloads.csv（P4a）、公開的 ONNX 檔（check_resnet50_model.py）各核對一次。
兩個工作負載的 DRAM 讀寫完全相同，只有卷積的運算方式不同（README.md 的「ResNet-50：卷積的兩種算法」）：
  resnet50       ONNXim 原本的做法：kernel 的每個位置各載入一次 weight
  resnet50-flat  把 kernel 高 x 寬 x 輸入 channel 攤平後填滿陣列，和 P4a 的公式相同
"""
from functools import lru_cache
from check_conv_bytes import conv_mapping, expected as conv_expected, lines, whole
from llm import *                # pt()、name_of()、cached()、check_bounds()、put() 與 lib 的函式

NATIVE, FLAT = "resnet50", "resnet50-flat"
RESNETS = (NATIVE, FLAT)
MACS, PARAMS = 4_089_184_256, 25_557_032      # torchvision 公布的數字，見 bandwidth/README.md；PARAMS 含 BatchNorm 的 weight 與 bias
ROW_PATCH = "experiments/conv-row-commands.patch"
SKIPPED = ("pool", "avg", "flat")             # ONNXim 當成 0 cycle、不讀寫的節點：max pooling、global average pooling、flatten


def layers():
    """每一層：name、輸入邊長 H、kernel k、stride s、輸入 channel C、輸出 channel M、輸入 a、殘差相加的另一個輸入 skip（沒有時為 None）。
    stride 放在 3x3（v1.5）。輸出的名稱就是層名；殘差相加併在 conv3，所以 conv3 的輸出就是 block 的輸出。"""
    out = [dict(name="conv1", H=224, k=7, s=2, C=3, M=64, a="in", skip=None)]
    x, C, H = "pool", 64, 56
    for stage, (w, n, stride) in enumerate(((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)), 1):
        for b in range(n):
            s, p, skip = stride if b == 0 else 1, f"layer{stage}.{b}.", x
            if b == 0:
                skip = p + "downsample"
                out.append(dict(name=skip, H=H, k=1, s=s, C=C, M=4 * w, a=x, skip=None))
            out += [dict(name=p + "conv1", H=H, k=1, s=1, C=C, M=w, a=x, skip=None),
                    dict(name=p + "conv2", H=H, k=3, s=s, C=w, M=w, a=p + "conv1", skip=None),
                    dict(name=p + "conv3", H=H // s, k=1, s=1, C=w, M=4 * w, a=p + "conv2", skip=skip)]
            x, C, H = p + "conv3", 4 * w, H // s
    return out


LAYERS = layers()
FC_IN, FC_OUT = 2048, 1000
N_LAYERS = len(LAYERS) + 1                    # 53 個卷積加 fc
key_of = lambda l: (l["H"], l["k"], l["s"], l["k"] // 2, l["C"], l["M"])      # check_conv_bytes.py 的 (H, k, stride, pad, C, M)
out_of = lambda l: (l["H"] + 2 * (l["k"] // 2) - l["k"]) // l["s"] + 1
macs_of = lambda l: out_of(l) ** 2 * l["k"] ** 2 * l["C"] * l["M"]
weight_of = lambda l: l["k"] ** 2 * l["C"] * l["M"]


def totals():
    """整個模型的手算值。params 多算每個 BatchNorm 的 weight 與 bias（每個輸出 channel 各一個），以及 fc 的 bias。"""
    w = sum(map(weight_of, LAYERS)) + FC_IN * FC_OUT
    return dict(macs=sum(map(macs_of, LAYERS)) + FC_IN * FC_OUT, weight=w, params=w + 2 * sum(l["M"] for l in LAYERS) + FC_OUT)


def points():
    """正式掃描的設定，和 LLM 相同：基準是 1 個 stack、DMA 256、scratchpad 8 MiB、accumulator 1 MiB，一次改一個因素。"""
    out = [pt(d, dma=b) for d in (16, 32, 64, 128) for b in (256, 128, 64, 16)]          # 陣列 x DMA
    out += [pt(128, s) for s in (2, 4)] + [pt(128, s, 256 * s) for s in (2, 4)]          # stack；DMA 不變、DMA 跟著加寬
    out += [pt(128, spad=s) for s in (256, 1024, 4096, 32768)] + [pt(128, acc=a) for a in (256, 4096)]       # 512 KiB 的 scratchpad 用內建切塊跑不完，見 README.md
    out += [pt(128, acc=512)] + [pt(128, 2, 512, acc=a) for a in (256, 512)]             # accumulator 太小時，加 stack 有沒有用
    out += [pt(128, spad=1024, acc=512)]                                                 # README.md 建議的起點：兩者一起縮小
    return [(w, p) for w in RESNETS for p in out]


RESNET_POINTS = points()


# ---------- 模型 ----------
def build_model(workload, name=None, edit=None):
    """寫 ONNX 檔，回傳模型名稱。edit 給 negative test 用：吃 (nodes, initializers)，直接修改。

    BatchNorm 併入 weight 與 bias、ReLU 在寫出時完成，所以沒有這兩種節點（公開的 ONNX 檔也已經把 BatchNorm 併進卷積）。
    殘差相加寫成 FusedConv 的第 4 個輸入，由 patches/onnxim-0006 讀進 accumulator；獨立的 Add 節點 ONNXim 不認得。
    """
    from onnx import TensorProto, helper
    name = name or workload.replace("-", "_") + "_224"
    nodes, init = [], []
    for l in LAYERS:
        n, k, p = l["name"], l["k"], l["k"] // 2
        init += [TensorProto(name=n + ".w", data_type=TensorProto.INT8, dims=[l["M"], l["C"], k, k]), TensorProto(name=n + ".b", data_type=TensorProto.INT32, dims=[l["M"]])]
        nodes.append(helper.make_node("FusedConv" if l["skip"] else "Conv", [l["a"], n + ".w", n + ".b"] + ([l["skip"]] if l["skip"] else []), [n], name=n, kernel_shape=[k, k], pads=[p] * 4,
                                      strides=[l["s"]] * 2, dilations=[1, 1], group=1, **({"open_npu_flatten_kernel": 1} if workload == FLAT else {})))
        if n == "conv1":
            nodes.append(helper.make_node("MaxPool", [n], ["pool"], name="pool", kernel_shape=[3, 3], pads=[1] * 4, strides=[2, 2]))
    init.append(TensorProto(name="fc.w", data_type=TensorProto.INT8, dims=[FC_IN, FC_OUT]))
    nodes += [helper.make_node("GlobalAveragePool", [LAYERS[-1]["name"]], ["avg"], name="avg"), helper.make_node("Flatten", ["avg"], ["flat"], name="flat", axis=1),
              helper.make_node("MatMul", ["flat", "fc.w"], ["fc"], name="fc")]
    if edit:
        edit(nodes, init)
    g = helper.make_graph(nodes, name, [helper.make_tensor_value_info("in", TensorProto.INT8, [1, 3, 224, 224])], [helper.make_tensor_value_info("fc", TensorProto.INT8, [1, FC_OUT])], initializer=init)
    d = HOME / "models" / name; d.mkdir(parents=True, exist_ok=True)
    f, b = d / f"{name}.onnx", helper.make_model(g).SerializeToString()
    if not f.exists() or f.read_bytes() != b:          # 不重寫相同的檔案：別的模擬可能正在讀
        tmp = f.with_suffix(f".tmp{threading.get_ident()}"); tmp.write_bytes(b); os.replace(tmp, f)
    return name


def run_model(cfg, model, log, simulator=None, level="info"):
    f = HOME / f"models/{model}/{model}.onnx"
    return cached(log, cfg, [model, hashlib.sha256(f.read_bytes()).hexdigest(), level], simulator, lambda: run_sim(cfg, model, log, level, simulator=simulator))


# ---------- 期望值：由層的形狀與切塊規則手算，不看 log ----------
cut = lambda total, n, size: [(i * size, min((i + 1) * size, total)) for i in range(n) if i * size < total]


@lru_cache(None)
def expected_layer(key, skip, tiles, tile, dim, flat):
    """一層卷積應有的 DRAM 讀寫、MAC、運算指令數、陣列最少需要的 cycles。tiles、tile 是塊數與每塊大小。"""
    H, k, s, p, C, M = key
    tiles, tile = dict(tiles), dict(tile)
    out = (H + 2 * p - k) // s + 1
    by = {x: b for x, (b, _) in conv_expected(key, tiles, tile, dim).items()}
    t = {x: cut(n, tiles[x], tile[x]) for x, n in dict(C=C, M=M, P=out, Q=out, S=k, R=k).items()}
    size = lambda r: r[1] - r[0]
    chunks = lambda n: [min(dim, n - i) for i in range(0, n, dim)]
    n_skip = gemm = cycles = 0
    for q in t["Q"]:
        for w in t["P"]:
            # 同一次載入的 weight 連續算完這一塊的所有像素，每個指令最多 dim x dim 個；載入下一塊之前，最後一個指令至少佔 dim cycles
            c = [a * b for a in chunks(size(q)) for b in chunks(size(w))]
            block = sum(max(x, 4) for x in c[:-1]) + max(c[-1], 4, dim)
            for m in t["M"]:
                n = up(size(m), dim) * sum(up(size(sv) * size(r) * size(ch), dim) if flat else size(sv) * size(r) * up(size(ch), dim) for sv in t["S"] for r in t["R"] for ch in t["C"])
                gemm += n * len(c); cycles += n * block
                if skip:      # 殘差相加：每一塊輸出讀一次，分段方式和寫出相同；落在同一個 32-byte scratchpad 位址的兩段合併
                    seg = {}
                    for h in range(size(q)):
                        for x in range(size(w)):
                            for a in range(0, size(m), dim):
                                sp = ((h // dim * dim * tile["P"] + x // dim * dim) * tile["M"] + a) // CH_BYTES
                                at = ((q[0] + h) * out + w[0] + x) * M + m[0]
                                seg.setdefault(sp, set()).update(lines([(at + a, at + min(a + dim, size(m)))]))
                    n_skip += sum(map(len, seg.values()))
    return dict(reads={100: by["act"], 101: by["weight"], **({103: n_skip * CH_BYTES} if skip else {})}, write=by["out"], macs=out * out * k * k * C * M, gemm=gemm, array_cycles=cycles)


def tiles_of_resnet(p, workload, search=False):
    """每一層的每塊大小：卷積是 {C, M, P, Q, S, R}，fc 是 (M, K, N)。search：卷積改用 tiling.py 搜尋的切塊，fc 不變。"""
    d, m = p["dim"], (p["spad"], p["acc"])
    f = (lambda k: tiling.search_conv(k, d, *m, tiling.bandwidth(p["stacks"], p["dma"]), workload == FLAT)) if search else (lambda k: tiling.conv(k, d, *m))
    return {**{l["name"]: f(key_of(l)) for l in LAYERS}, "fc": tiling.gemm(1, FC_IN, FC_OUT, d, *m)}


def given_tiles(workload, tiles):
    """寫出卷積切塊由切塊檔指定的模型，回傳模型名稱。要用 patches/experiments/given-tiling.patch 的 Simulator。"""
    total = lambda l: dict(C=l["C"], M=l["M"], P=out_of(l), Q=out_of(l), S=l["k"], R=l["k"], X=l["s"])
    text = "".join(dict.fromkeys(tiling.mapping_line(total(l), tiles[l["name"]]) for l in LAYERS))
    name = build_model(workload, f"{workload.replace('-', '_')}_t{hashlib.sha256(text.encode()).hexdigest()[:12]}")
    put(HOME / f"models/{name}/{name}.mapping", text)
    return name


def logged_tiles_ok(text, tiles, search):
    """核對 log 印出的切塊。每種形狀與 stride 印一次，log 沒有印 stride，所以比較整組。用切塊檔時 ONNXim 不印卷積的切塊，由讀寫量與運算指令數確認。"""
    got = []
    for g in re.findall(r"Used gemmini convolution mapping: \[T\] (.*?) - \[O\] (.*?) - \[I\] (.*)", text):
        T, O, I = ({x[0]: int(x[1:]) for x in s.split()} for s in g)
        got.append((T["C"], T["M"], T["P"], T["S"], *(I[x] for x in "CMPQSR")))
    want = {(l["C"], l["M"], out_of(l), l["k"], l["s"]): tuple(tiles[l["name"]][x] for x in "CMPQSR") for l in LAYERS}
    fc = mapping_in(text)
    return sorted(got) == ([] if search else sorted((*k[:4], *v) for k, v in want.items())) and fc and fc[0] == tiles["fc"]


def expected_ops(dim, workload, tiles):
    """每一層的期望值，全部由層的形狀與切塊算，不看 log。"""
    n = lambda l: dict(C=l["C"], M=l["M"], P=out_of(l), Q=out_of(l), S=l["k"], R=l["k"])
    out = {l["name"]: expected_layer(key_of(l), bool(l["skip"]), tuple((x, up(v, tiles[l["name"]][x])) for x, v in n(l).items()), tuple(tiles[l["name"]].items()), dim, workload == FLAT) for l in LAYERS}
    rd, wr = expected_bytes(1, FC_IN, FC_OUT, tiles["fc"], dim)
    g, act = up(FC_IN, dim) * up(FC_OUT, dim), FC_IN * up(FC_OUT, tiles["fc"][2])
    out["fc"] = dict(reads={100: act, 101: rd - act}, write=wr, macs=FC_IN * FC_OUT, gemm=g, array_cycles=g * dim)
    out.update({n: dict(reads={}, write=0, macs=0, gemm=0, array_cycles=0) for n in SKIPPED})
    return out


def check_model(text, errors, *, cfg, p, workload, check_gemm=True, search=False):
    """一次模擬的檢查。期望值由 p、workload 決定，不從 cfg 或 log 讀。回傳 (錯誤清單, parse 的結果, 每層的期望值)。
    check_gemm=False 時不檢查運算指令數，給改過指令大小的實驗用。search：用搜尋的切塊跑的。"""
    e, r = list(errors), parse(text)
    if e:
        return e, r, None
    dim = p["dim"]
    e += check_setup(text, cfg, dim, p["stacks"], p["dma"], p["spad"], p["acc"])
    tiles = tiles_of_resnet(p, workload, search)
    if not logged_tiles_ok(text, tiles, search):
        e.append("log 裡的卷積切塊和 ResNet-50 的各層對不起來")
    want = expected_ops(dim, workload, tiles)
    if set(r["ops"]) != set(want):
        return e + [f"層的清單不符：多 {sorted(set(r['ops']) - set(want))[:3]}，少 {sorted(set(want) - set(r['ops']))[:3]}"], r, want
    for o, w in want.items():
        g = r["ops"][o]
        got = {k: g[f"bytes{k}"] for k in (100, 101, 102, 103) if f"bytes{k}" in g}
        if got != w["reads"] or g.get("bytes200", 0) != w["write"]:
            e.append(f"{o} 讀寫 {got}／{g.get('bytes200', 0)} bytes，應為 {w['reads']}／{w['write']}")
        if g.get("macs", 0) != w["macs"]:
            e.append(f"{o} MAC 數 {g.get('macs', 0)}，應為 {w['macs']}")
        if check_gemm and g.get("gemm", 0) != w["gemm"]:
            e.append(f"{o} 運算指令數 {g.get('gemm', 0)}，應為 {w['gemm']}")
        if g["finish"] - g["start"] < w["array_cycles"]:
            e.append(f"{o} 時間 {g['finish'] - g['start']} 小於陣列最少需要的 {w['array_cycles']} cycles")
    bytes_ = r["dram"]["read_bytes"] + r["dram"]["write_bytes"]
    if bytes_ != (s := sum(sum(w["reads"].values()) + w["write"] for w in want.values())):
        e.append(f"DRAM 讀寫合計 {bytes_} bytes，應為 {s}")
    if sum(g.get("macs", 0) for g in r["ops"].values()) != MACS:
        e.append(f"總 MAC 數不是 {MACS}")
    if any(want[l["name"]]["reads"][101] < weight_of(l) for l in LAYERS):
        e.append("weight 讀取量小於手算值")
    if any(l["skip"] and want[l["name"]]["reads"][103] < out_of(l) ** 2 * l["M"] for l in LAYERS):
        e.append("殘差相加的讀取量小於手算值")
    return e + check_bounds(r["sim_cycles"], MACS, bytes_, p), r, want


def coverage_errors(text):
    """讀寫過的不重複位址要剛好涵蓋每個 tensor（debug 層級的 log 才有）。每個 tensor 從新的位址開始，所以各自以 32 bytes 進位。"""
    al = lambda n: up(n, CH_BYTES) * CH_BYTES
    size = {"in": 224 ** 2 * 3, "pool": 56 ** 2 * 64, **{l["name"]: out_of(l) ** 2 * l["M"] for l in LAYERS}}
    want = dict(act=sum(al(size[t]) for t in {l["a"] for l in LAYERS}) + al(FC_IN), weight=sum(al(weight_of(l)) for l in LAYERS) + al(FC_IN * FC_OUT),
                out=sum(al(size[l["name"]]) for l in LAYERS) + al(FC_OUT), **{"103": sum(al(size[t]) for t in {l["skip"] for l in LAYERS if l["skip"]})})
    got = {k: v["unique_bytes"] for k, v in parse(text)["operand"].items()}
    return [f"{k} 涵蓋 {got.get(k, 0)} bytes，應為 {v}" for k, v in want.items() if got.get(k, 0) != v] + [f"多出的搬移：{k}" for k in got if k not in want]


# ---------- P4a 的預測 ----------
def predict_resnet(p):
    """用 bandwidth/ 的公式，在相同條件（含 accumulator 容量）重算。"""
    ops = p4a.run_ops(*p4a_wl.resnet50(), p["dim"], p["spad"], p["acc"])
    c, by = sum(o["compute"] for o in ops), sum(o["read"] + o["write"] for o in ops)
    lo, hi, lim = p4a.bounds(c, by, 256 * p["stacks"], p["dma"])
    return dict(compute=c, bytes=by, lower=lo, upper=hi, limited_by=lim, ops={o["name"]: o for o in ops})


def gemmini_estimate(dim):
    """推估 Gemmini 的 LoopConv 需要的運算 cycles，沒有模擬，也不算切塊。依據 Gemmini 原始碼 LoopConv.scala 的 LoopConvExecute 與 gemmini.h 的 max_pixels_per_row：
    每個運算指令算一列輸出中的最多 dim 個像素，至少 4 cycles，載入下一塊 weight 前的最後一個至少 dim cycles；
    輸入 channel 不到 dim 的一半時，kernel 同一列的幾個像素可以一起填進陣列（has_first_layer_optimizations 預設開啟）。"""
    t = up(FC_IN, dim) * up(FC_OUT, dim) * dim
    for l in LAYERS:
        o, k, C = out_of(l), l["k"], l["C"]
        pixels = min(k, max(1, dim // C))
        c = [min(dim, o - i) for i in range(0, o, dim)] * o
        t += up(l["M"], dim) * k * up(k, pixels) * up(C, dim) * (sum(max(x, 4) for x in c[:-1]) + max(c[-1], dim))
    return t
