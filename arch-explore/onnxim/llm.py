"""Llama 3 8B 在 ONNXim 語言模型模式的共用函式：工作負載、要跑的設定、執行、逐 op 的期望值與檢查、P4a 的預測。

只跑 1 層（或指定層數）；輸出層 ONNXim 沒有模擬，另外當成一個 MatMul 跑。換算方法與限制見 README.md 的「LLM」。
"""
import hashlib, sys, threading
from collections import defaultdict
from lib import *
import tiling

sys.path.insert(0, str(HERE.parent / "bandwidth"))
import model as p4a              # noqa: E402  P4a 的公式，只讀
import workloads as p4a_wl       # noqa: E402

L = p4a_wl.LLAMA                 # hidden 4096、inter 14336、layers 32、heads 32、kv_heads 8、vocab 128256
H, F, HEADS, KVH = L["hidden"], L["inter"], L["heads"], L["kv_heads"]
DK, SHARE = H // HEADS, HEADS // KVH
QKV = H + 2 * KVH * DK           # ONNXim 把 q、k、v 三個 projection 合成一個 4096 → 6144
# ONNXim 的四個全連接：名稱 → (輸入寬 K, 輸出寬 N, ONNXim 有沒有讀 bias)。Llama 沒有 bias，ONNXim 有三個會多讀
FC = {"attn.QKVgen": (H, QKV, True), "attn.proj": (H, H, True), "ffn.fc1": (H, 2 * F, False), "ffn.fc2": (F, H, True)}

# 名稱 → 每個序列這一步算幾個 token、KV cache 裡已有幾個 token、batch。前四個和 P4a 的 workloads.py 相同
WORKLOADS = {"llama3-8b-prefill-b1": (2048, 0, 1), "llama3-8b-decode-b1": (1, 2048, 1), "llama3-8b-decode-b8": (1, 2048, 8),
             "llama3-8b-decode-b32": (1, 2048, 32), "llama3-8b-prefill-p512-b1": (512, 0, 1)}
P2048, P512 = "llama3-8b-prefill-b1", "llama3-8b-prefill-p512-b1"
DECODE = ["llama3-8b-decode-b1", "llama3-8b-decode-b8", "llama3-8b-decode-b32"]


def pt(dim=128, stacks=1, dma=256, spad=8192, acc=1024):
    return dict(dim=dim, stacks=stacks, dma=dma, spad=spad, acc=acc)


def points():
    """正式掃描的 (工作負載, 設定)。基準是 1 個 stack、DMA 256、scratchpad 8 MiB、accumulator 1 MiB。"""
    out = []
    dims = (16, 32, 64, 128)
    out += [(w, pt(d, dma=b)) for w in DECODE for d in dims for b in (256, 128, 64, 16)]        # 陣列 x DMA
    out += [(P512, pt(d, dma=b)) for d in dims for b in (256, 16)] + [(P512, pt(d, dma=b)) for d in (64, 128) for b in (128, 64)]
    out += [(P2048, pt(d)) for d in (32, 64, 128)]                                              # 16x16 記憶體不夠，見 README.md
    for w in DECODE + [P512]:
        out += [(w, pt(128, s)) for s in (2, 4)] + [(w, pt(128, s, 256 * s)) for s in (2, 4)]   # stack；DMA 不變、DMA 跟著加寬
    for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32", P512):
        out += [(w, pt(128, spad=s)) for s in (256, 512, 1024, 4096, 32768)]                    # scratchpad
        out += [(w, pt(128, acc=a)) for a in (256, 512, 4096)]                                  # accumulator
    out += [(P512, pt(128, 2, 512, acc=256)), (P512, pt(128, 4, 1024, acc=256))]                # accumulator 太小時，加 stack 有沒有用
    out += [(P512, pt(128, 2, 512, acc=512)), (P512, pt(64, acc=256))]
    out += [(P2048, pt(128, 2, 512)), (P2048, pt(128, spad=1024)), (P2048, pt(128, acc=512))]   # prompt 2048 時 stack、scratchpad、accumulator 的影響
    out += [(w, pt(128, spad=1024, acc=512)) for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32", P512)]     # README.md 建議的起點：兩者一起縮小
    return out


POINTS = points()
TILING_PATCH, PACKED_PATCH, KV_PATCH = (f"experiments/{x}.patch" for x in ("given-tiling", "packed-weights", "kv-addresses"))


def name_of(p):
    return config_name(p["dim"], p["stacks"] or 1, p["dma"], p["spad"], p["acc"])


# ---------- 執行 ----------
def put(path, text):
    """內容相同就不動；要寫時先寫暫存檔再換名，因為同時執行的其他模擬可能正在讀同一個檔案。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        tmp = path.with_suffix(f".tmp{threading.get_ident()}")
        tmp.write_text(text); os.replace(tmp, path)


def write_llm(workload, layers=1, single=True, edit=None):
    """寫 ONNXim 的語言模型描述與 request 清單，由上游的 llama3-8b.json 改出。回傳 (模型名稱, trace 檔名, scheduler 設定)。

    single：run_single_layer。edit：給 negative test 改模型描述或 (T, 已有的 context, batch)。
    """
    T, C, b = WORKLOADS[workload]
    m = json.loads((SRC / "models/language_models/llama3-8b.json").read_text())
    m.update(run_single_layer=single, num_hidden_layers=L["layers"] if single else layers)
    tag = f"{workload}_{'single' if single else f'n{layers}'}"
    if edit:
        tag += f"_{edit['tag']}"
        m.update(edit.get("model", {}))
        T, C, b = edit.get("request", (T, C, b))
    put(HOME / f"models/language_models/{tag}.json", json.dumps(m, indent=1))
    put(HOME / f"traces/{tag}.csv", "time,prompt_length,target_length,cached_len\n" + f"0,{T},1,{C}\n" * b)
    # check_mem_size 關掉：batch 32 的 weight 加 KV cache 超過一個 8 GB 的 stack，ONNXim 會直接停止。容量另外討論
    return dict(name=tag, scheduler="simple", scheduler_config=dict(max_batch_size=b, check_mem_size=False)), f"{tag}.csv"


LOCKS = defaultdict(threading.Lock)


def cached(log, cfg, what, simulator, run):
    """同一個 Simulator、設定、模型已經跑完過，就直接讀 log。同一個 log 同時只跑一次（不同工作負載會共用輸出層的模擬）。"""
    log = Path(log)
    key = hashlib.sha256(Path(simulator or BIN / "Simulator").read_bytes() + json.dumps([cfg, what], sort_keys=True).encode()
                         + (HOME / "configs" / cfg["dram_config_path"]).read_bytes()).hexdigest()
    k = log.with_suffix(".key")
    with LOCKS[str(log)]:
        if k.exists() and log.exists() and k.read_text() == key:
            text = log.read_text()
            return text, log_errors(text)
        k.unlink(missing_ok=True)
        text, err = run()
        if not err:
            k.write_text(key)
        return text, err


def run_layers(cfg, workload, log, layers=1, single=True, simulator=None, edit=None, level="info"):
    entry, trace = write_llm(workload, layers, single, edit)
    what = [(HOME / f"models/language_models/{entry['name']}.json").read_text(), (HOME / "traces" / trace).read_text(), entry, level]
    return cached(log, cfg, what, simulator, lambda: run_sim(cfg, None, log, level, timeout=7200, simulator=simulator, entry=entry,
                                                             args=["--mode", "language", "--trace_file", trace]))


def run_lm_head(cfg, batch, log, simulator=None, vocab=None, tile=None):
    """輸出層：batch x 4096 x 128256 的 MatMul。需要 venv 的 onnx 套件。tile：指定每塊大小，不給時用內建規則。"""
    m = f"matmul_{batch}x{H}x{vocab or L['vocab']}"
    if tile:
        m = write_model(batch, H, vocab or L["vocab"], tile, "_t" + "x".join(map(str, tile)))
    elif not (HOME / f"models/{m}/{m}.onnx").exists():
        write_model(batch, H, vocab or L["vocab"])
    return cached(log, cfg, m, simulator, lambda: run_sim(cfg, m, log, simulator=simulator))


# ---------- 期望值：由模型形狀與切塊規則手算，不看 log ----------
def hand(workload):
    """不看切塊的手算值（一層）：MAC、weight、KV cache 讀寫。"""
    T, C, b = WORKLOADS[workload]
    S = C + T
    return dict(macs=b * T * sum(k * n for k, n, _ in FC.values()) + 2 * b * HEADS * T * S * DK, weight=sum(k * n for k, n, _ in FC.values()),
                kv_read=2 * b * KVH * DK * S, kv_write=2 * b * KVH * DK * T)


def model_total(workload):
    """整個模型的手算 MAC 與 weight bytes（32 層加輸出層）。embedding 只查表，沒有模擬。"""
    h, b = hand(workload), WORKLOADS[workload][2]
    return dict(macs=L["layers"] * h["macs"] + b * H * L["vocab"], weight=L["layers"] * h["weight"] + H * L["vocab"])


def tiles_of(workload, p, search=False, packed=False):
    """每個 op 的切塊：fc 是 {名稱: (M, K, N)}，attn 是 (query 數, context 長度)，act、ln 是每塊幾個 token。search：改用 tiling.py 搜尋的切塊；packed：搜尋時假設 weight 依切塊存放。"""
    T1, C, b = WORKLOADS[workload]
    T, d, m = T1 * b, p["dim"], (p["spad"], p["acc"])
    if search:
        bw = tiling.bandwidth(p["stacks"], p["dma"])
        fc, attn = {n: tiling.search_gemm(T, K, N, d, *m, bw, packed) for n, (K, N, _) in FC.items()}, tiling.search_attention(T1, C + T1, DK, SHARE, d, *m, bw)
    else:
        fc, attn = {n: tiling.gemm(T, K, N, d, *m) for n, (K, N, _) in FC.items()}, tiling.attention(T1, C + T1, DK, SHARE, *m)
    return dict(fc=fc, attn=attn, act=tiling.tokens(T, 2 * F, p["spad"], 1), ln=tiling.tokens(T, 2 * H, p["spad"]), search=search)


def lm_head_tile(batch, p, search=False, packed=False):
    a = (batch, H, L["vocab"], p["dim"], p["spad"], p["acc"])
    return tiling.search_gemm(*a, tiling.bandwidth(p["stacks"], p["dma"]), packed) if search else tiling.gemm(*a)


def write_tiles(workload, tiles):
    """把 tiles_of() 的結果寫成 ONNXim 的切塊檔，回傳 write_llm() 的 edit。要用 patches/experiments/given-tiling.patch 的 Simulator。"""
    T1, C, b = WORKLOADS[workload]
    q, s = tiles["attn"]
    text = "".join(tiling.mapping_line(dict(N=T1 * b, C=FC[n][0], M=FC[n][1]), dict(zip("NCM", t))) for n, t in tiles["fc"].items())
    text += tiling.mapping_line(dict(N=T1, C=DK, M=C + T1), dict(N=q, C=DK, M=s))
    f = HOME / f"mappings/{hashlib.sha256(text.encode()).hexdigest()[:12]}.mapping"
    put(f, text)
    return dict(tag=f"tiles_{f.stem}", model=dict(mapping_file=str(f)))


def logged_tiles(text, workload, tiles):
    """核對 log 印出的切塊、矩陣形狀與序列數。用切塊檔時 ONNXim 不印全連接層的切塊，由讀寫量與運算塊數確認。"""
    T1, C, b = WORKLOADS[workload]
    S, (q, s) = C + T1, tiles["attn"]
    fc = {tuple(map(int, g)) for g in re.findall(r"Used gemmini gemm mapping: Total N:(\d+) C:(\d+) M:(\d+), Outer N:\d+ C:\d+ M:\d+, Inner N:(\d+) C:(\d+) M:(\d+)", text)}
    at = [tuple(map(int, g)) for g in re.findall(r"Mapping info Total Loop: N\d+ C\d+ M(\d+) .*?Tile Out Loop: N(\d+) C1 M(\d+) .*?Tile In Loop: N(\d+) C(\d+) M(\d+)", text)]
    layers = len(at) // b
    return (fc == (set() if tiles["search"] else {(T1 * b, FC[n][0], FC[n][1], *t) for n, t in tiles["fc"].items()}) and layers > 0
            and at == [(S, KVH * up(T1, q), up(S, s), q * SHARE, DK, s)] * (b * layers)
            and set(re.findall(r"\[(BiasAct|SkipLayerNorm)\] tokens_per_tile: (\d+)", text)) == {("BiasAct", str(tiles["act"])), ("SkipLayerNorm", str(tiles["ln"]))})


def expected_ops(dim, workload, tiles, vec=1):
    """一層中每個 op 應有的 {reads: {operand: bytes}, write, macs, array_cycles, vector_busy}。全部由矩陣形狀與切塊算，不看 log。

    array_cycles 是陣列收下所有指令最少要幾個 cycle（一塊 weight 一個 D；attention 見下），不含等資料。
    vector_busy 是向量單元工作的 cycles，應該和 log 完全相同；向量單元每個 cycle 處理 dim x vec 個 4-byte 元素。
    """
    T1, C, b = WORKLOADS[workload]
    T, S, cut = T1 * b, C + T1, lambda n, t: [(i, min(i + t, n)) for i in range(0, n, t)]
    line = lambda a, z: (up(z, CH_BYTES) - a // CH_BYTES) * CH_BYTES          # 一列中第 a～z 個 byte 佔用的 32-byte 要求
    unit, out = 4 * dim * vec, {}
    for name, (K, N, bias) in FC.items():
        t = tiles["fc"][name]
        rd = lambda full, width, n: n * full * sum(line(*c) for c in cut(width, t[1]))
        nT, nN = up(T, t[0]), up(N, t[2])
        chunk = sum(line(*c) for n in cut(N, t[2]) for c in ((n[0] + a, n[0] + z) for a, z in cut(n[1] - n[0], dim)))   # 輸出以 D 個元素為一段
        blocks = sum(up(z - a, dim) for a, z in cut(T, t[0])) * sum(up(z - a, dim) for a, z in cut(K, t[1])) * sum(up(z - a, dim) for a, z in cut(N, t[2]))
        out[name] = dict(reads={100: rd(T, K, nN), 101: rd(N, K, nT), **({102: nT * chunk} if bias else {})}, write=T * chunk, macs=T * K * N,
                         array_cycles=blocks * dim, vector_busy=0)
    q, s = tiles["attn"]
    nq, ns, rows = KVH * up(T1, q), up(S, s), max(q, 4)                       # nq：KV head 數 x query 切塊數；ns：context 切塊數
    # 一塊 weight 給 4 個 query head 用。前 3 個各佔 rows，最後一個和載入下一塊重疊，佔 max(rows, D)
    cyc = 2 * nq * ns * up(s, dim) * up(DK, dim) * ((SHARE - 1) * rows + max(rows, dim))
    # 輸出：context 沒有切塊時每塊都寫滿 q 列（最後一塊不足 q 列也一樣）；有切塊時 q = 1，而且只有 query 數大於 ns - 1 才寫。實驗用的 patch 改成剛好寫 T1 列
    wr = HEADS * DK * (T1 if tiles["search"] else up(T1, q) * q if ns == 1 else T1 if ns - 1 < T1 else 0)
    soft = nq * SHARE * (ns * tiling.softmax_cycles(q, s, unit) + tiling.scale_cycles(q, DK, unit))      # 最後一批不足 q 個 query 時，ONNXim 仍照 q 個算
    for i in range(b):
        out[f"attn.Attention.{i}"] = dict(reads={100: H * T1 * ns, 101: nq * DK * S, 102: nq * DK * S}, write=wr,
                                          macs=2 * nq * SHARE * q * DK * s * ns, array_cycles=cyc, vector_busy=soft)
    for n in ("attn.ln", "ffn.ln"):                   # normalization 沒有設定運算量，每塊只有固定的 5 + 1 cycles
        out[n] = dict(reads={100: T * H, 101: T * H}, write=T * H, macs=0, array_cycles=0, vector_busy=6 * up(T, tiles["ln"]))
    act = [z - a for a, z in cut(T, tiles["act"])]
    out["ffn.act"] = dict(reads={100: 2 * F * T, 101: len(act) * 2 * F}, write=2 * F * T, macs=0, array_cycles=0,          # 只需寫 F*T，ONNXim 寫兩倍
                          vector_busy=sum(up(2 * F * n, unit) + 2 * up(F * n, unit) for n in act))                       # 加 bias、SiLU、和 gate 相乘
    for n in ("attn.KVccat", "attn.Atccat"):          # ONNXim 不模擬：0 cycle、不讀寫
        out[n] = dict(reads={}, write=0, macs=0, array_cycles=0, vector_busy=0)
    return out


def check_layers(text, errors, *, cfg, p, workload, layers=1, search=False, packed=False, vec=1):
    """一層（或 layers 層）模擬的檢查。期望值由 p、workload 決定，不從 cfg 或 log 讀。回傳 (錯誤清單, parse 的結果, 每個 op 的期望值)。
    search：用搜尋的切塊跑的；packed：weight 依切塊存放，只影響搜尋，讀寫量不變；vec：向量單元是基準的幾倍寬。"""
    e, r = list(errors), parse(text)
    if e:
        return e, r, None
    dim = p["dim"]
    e += check_setup(text, cfg, dim, p["stacks"], p["dma"], p["spad"], p["acc"])
    if (n := int(re.search(r"num sim layer (\d+)|$", text)[1] or 0)) != layers:
        e.append(f"模擬了 {n} 層，應為 {layers}")
    tiles = tiles_of(workload, p, search, packed)
    if not logged_tiles(text, workload, tiles):
        e.append("log 裡的矩陣形狀、序列數或切塊和工作負載不符")
    want = expected_ops(dim, workload, tiles, vec)
    names = {f"layer{i}.{o}" for i in range(layers) for o in want}
    if set(r["ops"]) != names:
        e.append(f"op 清單不符：多 {sorted(set(r['ops']) - names)[:3]}，少 {sorted(names - set(r['ops']))[:3]}")
        return e, r, want
    for i in range(layers):
        for o, w in want.items():
            g = r["ops"][f"layer{i}.{o}"]
            got = {k: g[f"bytes{k}"] for k in (100, 101, 102) if f"bytes{k}" in g}
            if got != w["reads"] or g.get("bytes200", 0) != w["write"]:
                e.append(f"{o} 讀寫 {got}／{g.get('bytes200', 0)} bytes，應為 {w['reads']}／{w['write']}")
            if g.get("macs", 0) != w["macs"]:
                e.append(f"{o} MAC 數 {g.get('macs', 0)}，應為 {w['macs']}")
            if g.get("vector_busy", 0) != w["vector_busy"]:
                e.append(f"{o} 向量單元工作 {g.get('vector_busy', 0)} cycles，應為 {w['vector_busy']}")
            if g["finish"] - g["start"] < max(w["array_cycles"], w["vector_busy"]):
                e.append(f"{o} 時間 {g['finish'] - g['start']} 小於陣列最少需要的 {w['array_cycles']} 或向量單元的 {w['vector_busy']} cycles")
    h, bytes_ = hand(workload), r["dram"]["read_bytes"] + r["dram"]["write_bytes"]
    if (s := layers * sum(sum(w["reads"].values()) + w["write"] for w in want.values())) != bytes_:
        e.append(f"DRAM 讀寫合計 {bytes_} bytes，應為 {s}")
    fc = lambda k: sum(want[o]["reads"][k] for o in FC)
    if fc(101) < h["weight"] or any(want[o]["reads"][101] % (FC[o][0] * FC[o][1]) for o in FC):
        e.append("weight 讀取量不是手算值的整數倍")
    if sum(v["reads"][101] + v["reads"][102] for o, v in want.items() if "Attention" in o) < h["kv_read"]:
        e.append("KV cache 讀取量小於手算值")
    if sum(w["macs"] for w in want.values()) < h["macs"]:
        e.append("MAC 數小於手算值")
    e += check_bounds(r["sim_cycles"], layers * h["macs"], bytes_, p)
    return e, r, want


def check_bounds(cycles, macs, bytes_, p):
    """物理下限（project-plan.md §3.1），再加上 DMA 寬度。stacks 為 None 是刻意不限制記憶體的對照，只看 MAC。"""
    e = []
    if cycles < macs / p["dim"] ** 2:
        e.append("總時間小於 MAC 數 ÷ 每 cycle MAC 數")
    if not p["stacks"]:
        return e
    if cycles < bytes_ / (256 * p["stacks"]):
        e.append("總時間小於搬運量 ÷ 尖峰頻寬")
    if cycles < bytes_ / p["dma"]:
        e.append("總時間小於搬運量 ÷ DMA 寬度")
    return e


def check_lm_head(text, errors, *, cfg, p, batch, search=False, packed=False):
    if errors:
        return list(errors)
    tile, t = lm_head_tile(batch, p, search, packed), mapping_in(text)
    e = check_run(text, errors, cfg=cfg, dim=p["dim"], M=batch, K=H, N=L["vocab"], tile=tile, spad_kib=p["spad"], acc_kib=p["acc"], dma_bytes=p["dma"], stacks=p["stacks"])
    if (t and t[0]) != (None if search else tile):          # 用切塊檔時 log 沒有這一行
        e.append(f"log 印出的切塊 {t and t[0]}，應為 {tile}")
    r = parse(text)
    return e + [x for x in check_bounds(r["sim_cycles"], batch * H * L["vocab"], r["dram"]["read_bytes"] + r["dram"]["write_bytes"], p) if "DMA" in x]


# ---------- P4a 的預測 ----------
def predict(workload, p):
    """用 bandwidth/ 的公式，在相同條件（含 accumulator 容量、prompt 長度）重算。回傳各 op 與合計。"""
    T, C, b = WORKLOADS[workload]
    ops = p4a.run_ops(*p4a_wl.llama(b, T, C), p["dim"], p["spad"], p["acc"])
    c, by = sum(o["compute"] for o in ops), sum(o["read"] + o["write"] for o in ops)
    lo, hi, lim = p4a.bounds(c, by, 256 * p["stacks"], p["dma"])
    return dict(compute=c, bytes=by, lower=lo, upper=hi, limited_by=lim, ops={o["name"]: o for o in ops})


P4A_OPS = {"attn.QKVgen": ["q_proj", "k_proj", "v_proj"], "attn.Attention": ["attention"], "attn.proj": ["o_proj"],
           "ffn.fc1": ["gate_proj", "up_proj"], "ffn.fc2": ["down_proj"], "lm_head": ["lm_head"]}


def p4a_op(pr, op):
    """llm_ops.csv 的一個 op 對應的 P4a 預測：一層（lm_head 是整個輸出層）的運算 cycles 與搬運 bytes。P4a 沒有算的 op 留空。"""
    q, n = [pr["ops"][x] for x in P4A_OPS.get(op, [])], 1 if op == "lm_head" else L["layers"]
    return dict(p4a_compute_cycles=sum(v["compute"] for v in q) // n if q else "", p4a_bytes=sum(v["read"] + v["write"] for v in q) // n if q else "")
