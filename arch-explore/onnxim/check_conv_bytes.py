#!/usr/bin/env python3
"""檢查 ONNXim 單層 Conv 的 weight 讀取量、activation 讀寫量與 MAC 數（patches/onnxim-0003-conv-addresses.patch 修正後）。

用法：.work/onnxim/venv/bin/python check_conv_bytes.py           約 1～2 分鐘，會重編 Simulator 數次。先執行過 setup.sh
      .work/onnxim/venv/bin/python check_conv_bytes.py --sweep   用同一個 checker 掃 1152 個卷積組合，並列出 MatMul 尺寸不是 32 的倍數時的情況；只印結果
輸出：conv_bytes.csv（每個案例的期望值與實際值，另列上游原版的讀取量）、conv_model.csv（整個 ResNet-50）、
      conv_negative.csv（negative test）
結束碼 0 = 全部案例 PASS、植入的錯誤都抓得到、MatMul 的 log 在修正前後逐 byte 相同（時間戳記、實際執行秒數、路徑除外）。

每個案例檢查三種獨立的期望值：
  1. 由卷積的定義手算：weight 是 k*k*C*M bytes，MAC 是 k*k*C*M*輸出高*輸出寬。HAND 是真的用手算寫死的數字，不經過本檔的公式；
     ResNet-50 各層另外和 ../bandwidth/workloads.csv（P4a）核對。
  2. 涵蓋範圍（unique_bytes）：讀過的不重複位址，必須剛好是整個 weight、全部用得到的 activation；寫出必須剛好是整個輸出。漏讀或讀錯位置都會不符。
  3. 總 bytes：依 log 印出的切塊，算每一塊要搬多少。每次搬移以 32 bytes 為單位；切塊造成的重讀也算在內。
"""
import csv, sys
from concurrent.futures import ThreadPoolExecutor
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *

D = LOGS / "conv_bytes"
DIMS = (16, 32, 64, 128)
KEY = ("H", "k", "stride", "pad", "C", "M")
BIG, SMALL = (8192, 1024), (256, 64)          # (scratchpad, accumulator) KiB：放得下整層、需要切塊

# 手算的 weight bytes：kernel 高 x 寬 x 輸入 channel x 輸出 channel（INT8，1 byte）
HAND = {  # (H, k, stride, pad, C, M): (weight bytes, 輸出邊長)
    (8, 1, 1, 0, 256, 256): (65536, 8),       # 256 x 256
    (16, 3, 1, 1, 64, 64): (36864, 16),       # 9 x 4096
    (16, 3, 2, 1, 64, 128): (73728, 8),       # 9 x 8192
    (16, 1, 2, 0, 128, 256): (32768, 8),      # 128 x 256
    (32, 7, 2, 3, 3, 64): (9408, 16),         # 49 x 192
    (14, 5, 1, 2, 48, 96): (115200, 14),      # 25 x 4608
    (12, 3, 1, 1, 40, 72): (25920, 12),       # 9 x 2880；channel 不是任何 D 的倍數
    (12, 1, 1, 0, 100, 50): (5000, 12),       # 100 x 50；同上
    (13, 3, 2, 1, 20, 130): (23400, 7),       # 9 x 2600；channel 比 128 多 2，輸入邊長是奇數
    (15, 3, 2, 0, 33, 17): (5049, 7),         # 9 x 561；沒有 padding
    (14, 3, 1, 1, 256, 256): (589824, 14),    # 9 x 65536；256 KiB 時切塊大小不是 D 的倍數
    (14, 3, 2, 1, 256, 512): (1179648, 7),    # 9 x 131072；同上
}


def resnet50_ops():
    """P4a 的 workloads.csv 中 ResNet-50 的每一層卷積。回傳 [(名稱, (H,k,stride,pad,C,M), weight bytes, 輸出邊長, MAC 數)]。"""
    r = []
    for w in csv.DictReader((HERE.parent / "bandwidth/workloads.csv").open()):
        if w["workload"] != "resnet50" or w["op"] == "fc":
            continue
        op, out, M = w["op"], int(int(w["M"]) ** 0.5), int(w["N"])
        k = 7 if op == "conv1" else 3 if op.endswith("conv2") else 1
        s = 2 if op == "conv1" or (op[:8] in ("layer2.0", "layer3.0", "layer4.0") and op.endswith(("conv2", "downsample"))) else 1
        r.append((op, (out * s, k, s, k // 2, int(w["K"]) // (k * k), M), int(w["weight_bytes"]), out, int(w["mac_ops"])))
    return r


def conv_model(c, group=1, bias=False):
    from onnx import TensorProto, helper
    H, k, s, p, C, M = c
    out = (H + 2 * p - k) // s + 1
    name = "conv_" + "_".join(map(str, c)) + (f"_g{group}" if group > 1 else "") + ("_bias" if bias else "")
    d = HOME / "models" / name; d.mkdir(parents=True, exist_ok=True)
    w = [TensorProto(name="W", data_type=TensorProto.INT8, dims=[M, C // group, k, k])] + ([TensorProto(name="B", data_type=TensorProto.INT32, dims=[M])] if bias else [])
    g = helper.make_graph([helper.make_node("Conv", ["A", *(x.name for x in w)], ["O"], name="conv", kernel_shape=[k, k], pads=[p] * 4, strides=[s, s], dilations=[1, 1], group=group)],
                          name, [helper.make_tensor_value_info("A", TensorProto.INT8, [1, C, H, H])], [helper.make_tensor_value_info("O", TensorProto.INT8, [1, M, out, out])], initializer=w)
    f, b = d / f"{name}.onnx", helper.make_model(g).SerializeToString()
    if not f.exists() or f.read_bytes() != b:            # 不重寫相同的檔案：平行執行時，別的模擬可能正在讀
        f.write_bytes(b)
    return name


def resnet50_model():
    """整個 ResNet-50 的卷積與 fc，依 P4a 的 workloads.csv 組成一個模型；沒有相加（Add）、BatchNorm、ReLU、bias。
    回傳 (名稱, 各層 weight bytes, 總 MAC 數)。相加省略後，downsample 分支的輸出沒有人用，但仍會執行。"""
    from onnx import TensorProto, helper
    ops = resnet50_ops()
    nodes, init, x = [], [], "in"
    for op, (H, k, s, p, C, M), *_ in ops:
        down = op.endswith("downsample")                 # workloads.csv 把 downsample 排在同一個 block 的 conv1 之前，輸入相同
        init.append(TensorProto(name=op + ".w", data_type=TensorProto.INT8, dims=[M, C, k, k]))
        nodes.append(helper.make_node("Conv", [x, op + ".w"], [op], name=op, kernel_shape=[k, k], pads=[p] * 4, strides=[s, s], dilations=[1, 1], group=1))
        if not down: x = op
        if op == "conv1":
            nodes.append(helper.make_node("MaxPool", [x], ["pool"], name="pool", kernel_shape=[3, 3], pads=[1] * 4, strides=[2, 2])); x = "pool"
    init.append(TensorProto(name="fc.w", data_type=TensorProto.INT8, dims=[2048, 1000]))
    nodes += [helper.make_node("GlobalAveragePool", [x], ["avg"], name="avg"), helper.make_node("Flatten", ["avg"], ["flat"], name="flat", axis=1),
              helper.make_node("MatMul", ["flat", "fc.w"], ["O"], name="fc")]
    g = helper.make_graph(nodes, "resnet50_conv", [helper.make_tensor_value_info("in", TensorProto.INT8, [1, 3, 224, 224])],
                          [helper.make_tensor_value_info("O", TensorProto.INT8, [1, 1000])], initializer=init)
    d = HOME / "models/resnet50_conv"; d.mkdir(parents=True, exist_ok=True)
    (d / "resnet50_conv.onnx").write_bytes(helper.make_model(g).SerializeToString())
    return "resnet50_conv", [o[2] for o in ops] + [2048 * 1000], sum(o[4] for o in ops) + 2048 * 1000


def conv_mapping(text):
    """log 印出的切塊：(塊數, 每塊大小)，各是 {C, M, P, Q, S, R}。P 是輸出寬，Q 是輸出高，S、R 是 kernel 高、寬。"""
    m = re.search(r"Used gemmini convolution mapping: .*\[O\] (.*?) - \[I\] (.*)", text)
    if not m:
        return None
    return [{x[0]: int(x[1:]) for x in g.split()} for g in m.groups()]


def lines(runs):
    """runs 是 [(開始 byte, 結束 byte)]；回傳碰到的 32-byte 單位。"""
    s = set()
    for a, b in runs:
        s.update(range(a // CH_BYTES, (b - 1) // CH_BYTES + 1))
    return s


def expected(c, tiles, tile, dim):
    """依切塊算 activation、weight、輸出該搬的 bytes 與涵蓋範圍。資料排列（INT8）：
    activation 是 [高][寬][channel]；weight 是陣列一次載入的輸出 channel（最多 dim 個）為一組，組內是 [高][寬][輸入 channel][輸出 channel]，緊密排列。"""
    H, k, s, p, C, M = c
    out = (H + 2 * p - k) // s + 1
    cut = lambda total, n, size: [(i * size, min((i + 1) * size, total)) for i in range(n) if i * size < total]
    step = lambda a, b: [(i, min(i + dim, b)) for i in range(a, b, dim)]
    t = {x: cut(n, tiles[x], tile[x]) for x, n in dict(C=C, M=M, P=out, Q=out, S=k, R=k).items()}
    used = lambda o, w: sorted({i * s - p + j for i in range(*o) for j in range(*w)} & set(range(H)))   # 這些輸出用到的輸入列（行）
    total, seen, weight, n_weight = {}, {}, {}, 0
    def move(what, runs):
        x = lines(runs)
        total[what] = total.get(what, 0) + len(x)
        seen.setdefault(what, set()).update(x)
    # activation：每一塊讀一次；和 M 方向的塊無關，但每個 M 塊都會重讀
    for q in t["Q"]:
        for w in t["P"]:
            for sv in t["S"]:
                for r in t["R"]:
                    for ch in t["C"]:
                        rows, cols = used(q, sv), used(w, r)
                        for _ in t["M"]:
                            move("act", [((h * H + x) * C + ch[0], (h * H + x) * C + ch[1]) for h in rows for x in cols])
    # weight：每個 dim x dim 的小塊一次搬移，在 DRAM 中連續；輸出切成幾塊就重讀幾次
    def weight_run(m, h, x, ch):
        width = m[1] - m[0]
        base = m[0] * k * k * C + (h * k + x) * C * width
        return [(base + ch[0] * width, base + ch[1] * width)]
    for m in t["M"]:
        for mm in step(*m):
            for ch in t["C"]:
                for cc in step(*ch):
                    for h in range(k):
                        for x in range(k):
                            u = lines(weight_run(mm, h, x, cc))
                            n_weight += len(u); weight.update(dict.fromkeys(u))
    total["weight"], seen["weight"] = n_weight * len(t["Q"]) * len(t["P"]), weight
    for q in t["Q"]:
        for w in t["P"]:
            for m in t["M"]:
                for qq in step(*q):
                    for ww in step(*w):
                        for mm in step(*m):
                            move("out", [((h * out + x) * M + mm[0], (h * out + x) * M + mm[1]) for h in range(*qq) for x in range(*ww)])
    return {x: (total[x] * CH_BYTES, len(seen[x]) * CH_BYTES) for x in total}


def whole(c):
    """不看切塊，由卷積定義算涵蓋範圍：整個 weight、整個輸出、用得到的 activation。"""
    H, k, s, p, C, M = c
    out = (H + 2 * p - k) // s + 1
    pos = sorted({i * s - p + j for i in range(out) for j in range(k)} & set(range(H)))
    return dict(weight=up(k * k * C * M, CH_BYTES) * CH_BYTES, out=up(out * out * M, CH_BYTES) * CH_BYTES,
                act=len(lines(((h * H + x) * C, (h * H + x + 1) * C) for h in pos for x in pos)) * CH_BYTES)


def check(c, dim, spad, acc, text, err, hand):
    """回傳 (錯誤清單, 結果)。c 是「應該」模擬的案例，不從 log 讀。hand 是 (weight bytes, 輸出邊長[, MAC 數])。"""
    if err:
        return list(err), {}
    e, (H, k, s, p, C, M) = [], c
    out = (H + 2 * p - k) // s + 1
    ideal, macs = k * k * C * M, k * k * C * M * out * out
    if (ideal, out, macs)[:len(hand)] != tuple(hand):
        e.append(f"公式算的 {(ideal, out, macs)} 和手算／P4a 的 {hand} 不同")
    m = re.search(r"Systolic Array Throughput: (\S+) GFLOPS, Spad size: (\d+) KB, Accumulator size: (\d+) KB", text)
    if (float(m[1]), int(m[2]), int(m[3])) != (2 * dim * dim, spad, acc):
        e.append(f"陣列或容量不對：{m[0]}")
    r = parse(text)
    got = sum(x["macs"] for x in r["cores"])
    if got != macs:
        e.append(f"MAC 數 {got}，應為 {macs}")
    if r["sim_cycles"] < macs / dim ** 2 or r["sim_cycles"] < (r["dram"]["read_bytes"] + r["dram"]["write_bytes"]) / 256:
        e.append("總時間小於物理下限")
    if not conv_mapping(text):
        return e + ["log 沒有卷積的切塊資料"], {}
    tiles, tile = conv_mapping(text)
    want, cover = expected(c, tiles, tile, dim), whole(c)
    o = r["operand"]
    name = dict(weight="weight 讀取", act="activation 讀取", out="輸出寫出")
    for x in name:
        g = o.get(x, dict(bytes=0, unique_bytes=0))
        if g["unique_bytes"] != cover[x]:
            e.append(f"{name[x]}涵蓋 {g['unique_bytes']} bytes，應為 {cover[x]}")
        if g["bytes"] != want[x][0]:
            e.append(f"{name[x]} {g['bytes']} bytes，應為 {want[x][0]}")
    if set(o) - set(name):
        e.append(f"多出的搬移：{set(o) - set(name)}")
    if (r["dram"]["read_bytes"], r["dram"]["write_bytes"]) != (sum(v["bytes"] for x, v in o.items() if x != "out"), o.get("out", dict(bytes=0))["bytes"]):
        e.append("DRAM 端的總量和 core 端不一致")
    n = 1
    for v in tiles.values(): n *= v
    return e, dict(tiles=n, macs=got, sim_cycles=r["sim_cycles"], weight_bytes=ideal, weight_expected=want["weight"][0], weight_read=o["weight"]["bytes"],
                   act_expected=want["act"][0], act_read=o["act"]["bytes"], out_expected=want["out"][0], out_written=o["out"]["bytes"])


def run(c, dim, mem, tag="", simulator=None, **model_kw):
    spad, acc = mem
    log = D / f"ws{dim}_sp{spad}_{'_'.join(map(str, c))}{tag}.log"
    return *run_sim(make_config(dim, spad_kib=spad, acc_kib=acc), conv_model(c, **model_kw), log, "debug", simulator=simulator), log


def normalized(text):
    """去掉時間戳記、實際執行秒數、本機路徑，其餘逐 byte 保留。"""
    return re.sub(r"(Model initialization time|Simulation time|tiles? per seconds?\(TPS\)): .*", "", re.sub(r"^\[\d{4}-[^\]]*\] ", "", text, flags=re.M)).replace(str(WORK), "")


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, max(rows, key=len), lineterminator="\n", restval=""); w.writeheader(); w.writerows(rows)


def sweep():
    jobs = [((H, k, s, k // 2, C, M), d, mem) for H in (14, 28) for k in (1, 3) for s in (1, 2) for C in (64, 200, 256, 512) for M in (128, 256, 300, 512)
            for d in (32, 64, 128) for mem in ((256, 64), (512, 128), (1024, 256))]
    for c in {j[0] for j in jobs}: conv_model(c)
    def one(j):
        text, err, _ = run(*j, "_sweep")
        return check(*j[:2], *j[2], text, err, ())[0]
    with ThreadPoolExecutor(4) as ex:
        res = list(zip(jobs, ex.map(one, jobs)))
    for j, e in res:
        if e: print(j, e)
    print(f"卷積組合 {sum(not e for _, e in res)}/{len(res)} PASS")
    for c in ((1, 2048, 1000), (64, 64, 1000), (100, 100, 100)):
        for d in DIMS:
            cfg = make_config(d, spad_kib=BIG[0], acc_kib=BIG[1])
            text, err = run_sim(cfg, write_model(*c), D / f"sweep_mm_{d}.log", "debug")
            e = check_run(text, err, cfg=cfg, dim=d, M=c[0], K=c[1], N=c[2], tile=mapping_in(text)[0], stacks=1, spad_kib=BIG[0], acc_kib=BIG[1], dma_bytes=256)
            print("MatMul", "x".join(map(str, c)), f"{d}x{d}", "FAIL：" + "；".join(e) if e else "PASS")
    return any(e for _, e in res)


if __name__ == "__main__":
    stage(); D.mkdir(exist_ok=True)
    if "--sweep" in sys.argv:
        sys.exit(sweep())
    r50 = {c: h for _, c, *h in resnet50_ops()}     # 不重複的層
    jobs = [("basic", c, h, d, m) for c, h in HAND.items() for d in DIMS for m in (BIG, SMALL)]
    jobs += [("resnet50", c, h, d, BIG) for c, h in r50.items() for d in DIMS]
    for c in [*HAND, *r50]: conv_model(c)
    upstream = build_variant("conv_upstream", "onnxim-0003-conv-addresses.patch", reverse=True)

    def one(j):
        group, c, hand, dim, mem = j
        text, err, log = run(c, dim, mem)
        e, r = check(c, dim, *mem, text, err, hand)
        t0, e0, _ = run(c, dim, mem, "_upstream", upstream)
        o = {} if e0 else parse(t0)["operand"]
        b = lambda x: o[x]["bytes"] if o else ""
        return dict(group=group, array=f"{dim}x{dim}", **dict(zip(KEY, c)), spad_kib=mem[0], acc_kib=mem[1], checker="FAIL: " + "；".join(e) if e else "PASS", **r,
                    upstream_weight_read=b("weight"), upstream_act_read=b("act"), upstream_out_written=b("out"), log=rel(log))
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(one, jobs))
    write("conv_bytes.csv", rows)
    bad = [r for r in rows if r["checker"] != "PASS"]
    for r in bad: print(*(r[x] for x in ("group", "array", *KEY, "spad_kib", "checker")))
    print(f"Conv 案例 {len(rows) - len(bad)}/{len(rows)} PASS")

    # 整個 ResNet-50：同一個模型有很多層時，weight 也要剛好全部讀到
    m, wb, macs = resnet50_model()
    layers = [(k, C, M, out) for _, (_, k, _, _, C, M), _, out, _ in resnet50_ops()] + [(1, 2048, 1000, 1)]
    # 只算運算的 cycles（不含第一次載入與等資料）。ONNXim：kernel 的每個位置各載入一次 weight；P4a：k*k*C 攤平後一起填滿陣列，直接讀 sweep.csv
    per_position = lambda d: sum(k * k * up(C, d) * up(M, d) * max(o * o, d) for k, C, M, o in layers)
    p4a = {int(r["array_dim"]): int(r["compute_cycles"]) for r in csv.DictReader((HERE.parent / "bandwidth/sweep.csv").open()) if r["workload"] == "resnet50" and r["spad_kib"] == str(BIG[0])}
    def whole_model(dim):
        t, err = run_sim(make_config(dim, spad_kib=BIG[0], acc_kib=BIG[1]), m, D / f"ws{dim}_resnet50.log", "debug")
        if err: return dim, err, {}
        r = parse(t); w, n = r["operand"]["weight"], sum(x["macs"] for x in r["cores"])
        e = [] if n == macs else [f"MAC 數 {n}，應為 {macs}"]
        if w["unique_bytes"] != (x := sum(up(b, CH_BYTES) * CH_BYTES for b in wb)): e.append(f"weight 涵蓋 {w['unique_bytes']} bytes，應為 {x}")
        if w["bytes"] < sum(wb): e.append("weight 讀取量小於模型的 weight")
        return dim, e, dict(array=f"{dim}x{dim}", spad_kib=BIG[0], acc_kib=BIG[1], macs=n, sim_cycles=r["sim_cycles"], compute_cycles_per_kernel_position=per_position(dim), p4a_compute_cycles=p4a[dim], weight_bytes=sum(wb), weight_unique=w["unique_bytes"], weight_read=w["bytes"],
                            act_read=r["operand"]["act"]["bytes"], out_written=r["operand"]["out"]["bytes"], checker="PASS" if not e else "FAIL: " + "；".join(e), log=rel(D / f"ws{dim}_resnet50.log"))
    with ThreadPoolExecutor(4) as ex:
        model = list(ex.map(whole_model, DIMS))
    for dim, e, r in model: print("整個 ResNet-50", dim, e or "PASS", {x: r[x] for x in ("sim_cycles", "weight_bytes", "weight_read") if x in r})
    write("conv_model.csv", [r for _, _, r in model if r])
    bad += [e for _, e, _ in model if e]

    # negative test：期望值不變，換掉模擬器或模型
    neg = []
    def record(what, e, inject=True):
        neg.append(dict(injected=what, expected="FAIL" if inject else "PASS", checker="FAIL" if e else "PASS", as_expected="yes" if bool(e) == inject else "NO", reason="；".join(e)))
        print(*neg[-1].values())
    def probe(c, dim, mem, tag, simulator=None, run_c=None, run_dim=None, **kw):
        text, err, _ = run(run_c or c, run_dim or dim, mem, "_neg_" + tag, simulator, **kw)
        return check(c, dim, *mem, text, err, ())[0]
    s1, s2 = (16, 3, 1, 1, 64, 64), (16, 3, 2, 1, 64, 128)
    tiled = (56, 3, 2, 1, 128, 128)           # 256 KiB 時輸出高度會切塊
    uneven = (14, 3, 1, 1, 256, 256)          # 128x128、256 KiB 時每塊 94 個輸出 channel，不是陣列邊長的倍數
    record("（對照組）3x3、stride 1", probe(s1, 32, BIG, "control1"), False)
    record("（對照組）3x3、stride 2，切塊", probe(tiled, 32, SMALL, "control2"), False)
    record("上游原版的 ConvWS.cc，3x3、stride 1", probe(s1, 32, BIG, "upstream", upstream))
    record("只把 weight 位址改回上游", probe(s1, 32, BIG, "weight", build_variant("neg_weight", "negative/conv-weight.patch")))
    record("只把 activation 改回每隔 stride 取一列", probe(s2, 32, BIG, "stride", build_variant("neg_stride", "negative/conv-act-stride.patch")))
    record("只把塊的位移改回沒有乘 stride", probe(tiled, 32, SMALL, "offset", build_variant("neg_offset", "negative/conv-act-offset.patch")))
    record("（對照組）每塊的輸出 channel 不是陣列邊長的倍數", probe(uneven, 128, SMALL, "control3"), False)
    record("只拿掉寫出時輸出 channel 的上限", probe(uneven, 128, SMALL, "movout", build_variant("neg_movout", "negative/conv-movout.patch")))
    record("模型：應為 stride 2，跑成 stride 1", probe(s2, 32, BIG, "model_stride", run_c=(16, 3, 1, 1, 64, 128)))
    record("模型：應為 3x3，跑成 1x1", probe(s1, 32, BIG, "model_k", run_c=(16, 1, 1, 0, 64, 64)))
    record("模型：輸出 channel 應為 64，跑成 63", probe(s1, 32, BIG, "model_m", run_c=(16, 3, 1, 1, 64, 63)))
    record("陣列：要 32x32，設成 64x64", probe(s1, 32, BIG, "dim", run_dim=64))
    record("depthwise 卷積（ONNXim 沒有實作）", probe(s1, 32, BIG, "depthwise", group=64))
    write("conv_negative.csv", neg)
    nbad = [r for r in neg if r["as_expected"] != "yes"]
    print(f"negative test {len(neg) - len(nbad)}/{len(neg)} 符合預期")

    # bias：ONNXim 不讀 Conv 的 bias，不影響其他數字
    a, b = (parse(run(s1, 32, BIG, t, bias=x)[0])["operand"] for t, x in (("", False), ("_bias", True)))
    print("Conv 有沒有 bias，搬運量都相同（ONNXim 不讀 bias）：", a == b)

    # MatMul 不可受影響
    diff = 0
    cases = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (128, 128, 128), (256, 64, 64), (64, 256, 64), (64, 64, 256), (1, 256, 256), (128, 1024, 64), (96, 192, 160)]
    def mm(j):
        m, d = j
        mem = SMALL if d <= 32 else BIG       # 64 KiB 的 accumulator 放不下 128x128 的一塊
        return [normalized(run_sim(make_config(d, spad_kib=mem[0], acc_kib=mem[1]), m, D / f"{m}_ws{d}_{t}.log", "debug", simulator=x)[0]) for t, x in (("upstream", upstream), ("fixed", None))]
    mj = [(write_model(*c), d) for c in cases for d in DIMS]
    with ThreadPoolExecutor(4) as ex:
        for j, (x, y) in zip(mj, ex.map(mm, mj)):
            if x != y or "Simulation Finished" not in x:
                diff += 1; print("MatMul 的 log 不同：", *j)
    print(f"MatMul 的 log 在 Conv 修正前後相同：{len(mj) - diff}/{len(mj)}")
    sys.exit(bool(bad or nbad or diff or a != b))
