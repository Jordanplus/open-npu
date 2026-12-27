#!/usr/bin/env python3
"""讓 ONNXim 和 RTL 用相同的記憶體通道對應與位址排列，並核對兩邊真的相同。條件見 project-plan.md §3.6「記憶體模型分兩層」。

用法（用 .work/p4d/onnxim/venv/bin/python）：
  onnxim_rtl.py build                       準備 .work/p5b/onnxim（由 .work/p4d/onnxim 複製，不改原本的），編八種 Simulator。約 12 分鐘
  onnxim_rtl.py unchanged                   沒有設環境變數時，rtl-addresses.patch 不改變結果：重跑 README (10) 已公開的 4 點，與 (4) 的 2 點 attention
  onnxim_rtl.py replay <紀錄>...            把記憶體模型 M2 錄下的請求重播給 ONNXim 的 DRAM，逐筆比對通道與完成的 cycle；每份至少 10 萬筆
  onnxim_rtl.py addresses <組> <案例>...    比對讀寫的位址集合（64 bytes 為單位）和 layout.json 相同、每一塊的讀取先後和 RTL 的 mvin 相同，並做 negative test。B、C 比每個陣列，D2、D1 比每個使用者的每個運算元
  onnxim_rtl.py stride [stride|wstride]     舊的位址用新的 Simulator 跑，要和固定的預測相同：B1、B4、C1、C4 的 cycle 數相同，log 除了時間以外逐行相同。stride 是 A 沒有多留 64 bytes（predictions.csv）用 _stride 跑；
                                            wstride 是第二版的位址（predictions2.csv）用 _wstride 跑。不給時兩種都跑
  onnxim_rtl.py cycles <組> <案例>...       印模型 cycle 數，兩種通道對應各一。B、C 是 1 個與 4 個陣列，D2、D1 是 4 個陣列
Simulator：rtl 用 rtl-addresses.patch 加 rtl-channel-map.patch（判斷用）；hash 只有前者，通道是 ONNXim 原本的雜湊（只列出）。
名稱後面有 _apart 的，不同使用者的 attention 不重疊，給 D1 用；其餘重疊，給 B、C、D2 用。
有 _stride 的多套 rtl-act-stride.patch，layout.json 有 100_stride（A 每列多留 64 bytes，§3.7）的 B、C 用；呼叫端只給 rtl 或 hash，由 simulate() 決定。
有 _wstride 的再多套 rtl-weight-stride.patch，layout.json 有 101_stride（weight 每列隔 1,024 bytes，§3.9）的 B 用。
這個檔案和 arch-params/p4d.py 不可以在同一個程序裡 import：兩者讓 lib.py 指到不同的 ONNXim。
"""
import csv, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".work/p5b/onnxim"
P4D = ROOT / ".work/p4d/onnxim"
os.environ["AE_ONNXIM_WORK"] = str(WORK)                 # lib.py 在 import 時讀
sys.path.insert(0, str(HERE.parent / "onnxim"))
import lib, tiling  # noqa: E402
BIN = WORK / "bin"
YAML = HERE.parent / "onnxim/configs" / lib.HBM2_YAML
EXP = HERE.parent / "onnxim/patches/experiments"
# 前三個是 P4d 的 packed（步驟 0 用的模型）；kv-addresses 只影響 attention
BASE = [HERE.parent / "arch-params/patches/tag-queue-loopconv.patch", EXP / "given-tiling.patch", EXP / "packed-weights.patch", EXP / "kv-addresses.patch", HERE / "patches/rtl-addresses.patch"]
CHANNELS = {"hash": [], "rtl": [HERE / "patches/rtl-channel-map.patch"]}
APART = HERE.parent / "arch-params/patches/negative/attention-one-sequence.patch"      # 前一個使用者的 attention 全部算完，才開始下一個
STRIDE, WSTRIDE = HERE / "patches/rtl-act-stride.patch", HERE / "patches/rtl-weight-stride.patch"
VARIANTS = {**{k: BASE + p for k, p in CHANNELS.items()}, **{f"{k}_{s}": BASE + p + x for s, x in (("apart", [APART]), ("stride", [STRIDE]), ("wstride", [STRIDE, WSTRIDE])) for k, p in CHANNELS.items()}}
MIN_REQUESTS = 100_000
REUSE = False                        # True：不模擬，直接讀已有的 log（predict.py check 用）。設定、模型、位址與 Simulator 要和 log 旁邊存的完全相同，否則停止


# ---------- 編譯 ----------
def key(name):
    files = [*VARIANTS[name], *sorted((HERE / "tools").iterdir()), *sorted((HERE.parent / "onnxim/patches").glob("*.patch"))]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def fresh(name): return (BIN / name / "key").exists() and (BIN / name / "key").read_text() == key(name)


def program(name, prog):
    if not fresh(name): sys.exit(f"{name} 和目前的 patch 不符，先執行 onnxim_rtl.py build")
    return BIN / name / prog


def build():
    sh = lambda *c, **k: subprocess.run([str(x) for x in c], check=True, **k)
    if not (WORK / "ONNXim").exists():
        WORK.mkdir(parents=True, exist_ok=True)
        for d in ("deps", "venv", "ONNXim"): sh("cp", "-R", P4D / d, WORK)
        shutil.rmtree(WORK / "ONNXim/build", ignore_errors=True)            # CMake 的快取記著原本的路徑
    if all(map(fresh, VARIANTS)): return print("八種 Simulator 都是最新的")
    jobs = os.environ.get("JOBS", "2")
    sh(HERE.parent / "onnxim/setup.sh", env={**os.environ, "JOBS": jobs})    # 還原成上游，再套 P4b 的 patch
    for name, patches in VARIANTS.items():
        if fresh(name): continue
        done = []
        try:
            for p in patches: sh("git", "-C", lib.SRC, "apply", p); done.append(p)
            sh("cmake", "-S", lib.SRC, "-B", lib.SRC / "build", f"-DOPEN_NPU_TOOLS_DIR={HERE / 'tools'}", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            sh("cmake", "--build", lib.SRC / "build", "-j", jobs, "--target", "Simulator", "mem_replay", stdout=subprocess.DEVNULL)
            (BIN / name).mkdir(parents=True, exist_ok=True)
            for f in ("Simulator", "mem_replay"): shutil.copy2(lib.BIN / f if f == "Simulator" else next((lib.SRC / "build").rglob("mem_replay")), BIN / name / f)
            (BIN / name / "key").write_text(key(name))
        finally:
            for p in reversed(done): sh("git", "-C", lib.SRC, "apply", "-R", p)
        print(f"完成：{lib.rel(BIN / name)}")


# ---------- 重播 ----------
def dram_config():
    f = WORK / "replay.json"; f.write_text(json.dumps(lib.make_config(16, 2, 64, 32, 16, cores=4))); return f


def replay(trace, variant="rtl"):
    """回傳 (錯誤清單, REPLAY 行的數字)。"""
    r = subprocess.run([str(program(variant, "mem_replay")), str(dram_config()), str(YAML), str(trace)], capture_output=True, text=True)
    m = re.search(r"^REPLAY requests=.*", r.stdout, re.M)
    if not m: return [f"沒有跑完：{(r.stderr or r.stdout)[-200:]}"], {}
    d = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", m[0])}
    e = [f"{d[k]} 筆的{n}不同" for k, n in (("channel_mismatch", "通道"), ("cycle_mismatch", "完成 cycle ")) if d[k]]
    if bool(e) != bool(r.returncode): e.append(f"結束碼 {r.returncode}")
    return e, d


# ---------- 矩陣乘法 ----------
def layout_of(group, case): return json.loads((ROOT / f".work/p5b/cases/{group}/{case}.layout.json").read_text())


def write_model(op, M, K, N, tile, tag):
    """同 lib.write_model()，但運算名稱由呼叫端給：layout 用它找位址，也用它區分各陣列的 weight。"""
    from onnx import TensorProto, helper
    name = lib.write_model(M, K, N, tile, f"_{tag}_{op}"); f = lib.HOME / "models" / name / f"{name}.onnx"
    info = lambda n, s: helper.make_tensor_value_info(n, TensorProto.INT8, s)
    g = helper.make_graph([helper.make_node("MatMul", ["A", "B"], ["C"], name=op)], name, [info("A", [M, K])], [info("C", [M, N])], initializer=[TensorProto(name="B", data_type=TensorProto.INT8, dims=[K, N])])
    f.write_bytes(helper.make_model(g).SerializeToString()); return name


def run_simulator(program_path, log, files, args=(), env=()):
    """files：{名稱: 內容}，寫在 log 旁邊；config 與 models 是必要的。Simulator 的 SHA-256 也存一份。回傳 (log 的文字, 錯誤清單)。"""
    program_path = Path(program_path); files = {**files, "simulator": dict(name=program_path.parent.name, sha256=hashlib.sha256(program_path.read_bytes()).hexdigest())}
    paths = {k: log.with_suffix(f".{k}.json") for k in files}
    if REUSE:
        if not log.exists(): return "", [f"沒有 {log.name}"]
        if bad := [p.name for k, p in paths.items() if not p.exists() or json.loads(p.read_text()) != json.loads(json.dumps(files[k]))]: return "", [f"{'、'.join(bad)} 和現在的程式產生的不同"]
        text = log.read_text(); return text, lib.log_errors(text)
    for k, v in files.items(): paths[k].write_text(json.dumps(v, indent=1))
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("P5B_")}, "ONNXIM_HOME": str(lib.HOME), **({"P5B_LAYOUT": str(paths["layout"])} if "layout" in files else {}), **dict(env)}
    r = subprocess.run([str(program_path), "--config", str(paths["config"]), "--models_list", str(paths["models"]), "--log_level", "info", *args], capture_output=True, text=True, env=env, cwd=WORK)
    text = r.stdout + r.stderr; log.write_text(text); return text, lib.log_errors(text, r.returncode)


def simulate(layout, active, variant="rtl", trace=None, tag="", exact=False):
    """layout 的案例在模型裡的 cycle 數。B、C：每個陣列各跑一個獨立的矩陣乘法。D：見 attention()。位址照 layout。exact：variant 就是 Simulator 的完整名稱，不依 layout 選（只有 stride 用）。回傳 (cycles, lib.parse() 的結果, 錯誤清單)。"""
    if layout["case"][0] == "D": return attention(layout, variant, trace, tag)
    if exact: pass
    elif "101_stride" in layout["onnxim"]["h0"]: variant += "_wstride"
    elif "100_stride" in layout["onnxim"]["h0"]: variant += "_stride"
    dim, (M, K, N), tile = layout["dim"], layout["shape"], layout["tiles"][0]
    log = lib.LOGS / f"{layout['case']}{active}_{dim}_{variant}{tag}.log"; lib.stage()
    cfg = lib.make_config(dim, 2, 64, dim * dim // 8, dim * dim // 16, cores=active, scheduler="partition_cpu")      # 64x64：512／256 KiB
    for c in cfg["core_config"].values(): c.update(tag_queue_entries=6, vector_process_bit=1024)                      # 同 README (10) 的試跑
    cfg["partition"] = {f"core_{h}": h for h in range(active)}
    models = [dict(name=write_model(f"h{h}", M, K, N, tile, f"{layout['case']}_{dim}"), batch_size=1, partition_id=h) for h in range(active)]
    text, e = run_simulator(program(variant, "Simulator"), log, dict(config=cfg, models=dict(models=models), layout=layout), env={"P5B_ADDR_TRACE": str(trace)} if trace else {})
    if e: return None, {}, e
    p = lib.parse(text); macs = [c["macs"] for c in p["cores"]]
    if macs != [M * K * N] * active: e.append(f"各陣列的 MAC 數 {macs}，應為 {M * K * N}")
    if sorted(p["ops"]) != [f"h{h}" for h in range(active)]: e.append(f"運算 {sorted(p['ops'])}")
    return p["sim_cycles"], p, e


# ---------- attention ----------
OTHERS = ("attn.QKVgen", "attn.KVccat", "attn.Atccat", "attn.proj", "attn.ln", "ffn.fc1", "ffn.act", "ffn.fc2", "ffn.ln")      # 語言模型一層裡 attention 以外的運算
op_name = lambda u: f"layer0.attn.Attention.{u}"
FAST_VECTOR = 1024 * 32              # vector_process_bit：RTL 沒有 softmax，所以把向量單元放寬到幾乎不花時間（§3.6 的 D 列）
TRIAL_FC = (((4, 4096, 6144), (4, 640, 384)), ((4, 4096, 4096), (4, 960, 256)), ((4, 4096, 28672), (4, 576, 448)), ((4, 14336, 4096), (4, 960, 256)))      # README (4) 試跑時全連接層的切塊，(M, K, N)


def attention(layout, variant="rtl", trace=None, tag="", placed=True, simulator=None, fc_tiles=()):
    """用 ONNXim 的語言模型模式跑一層，只取 attention 那一段的時間：第一個使用者開始，到最後一個使用者算完。

    query 4 列對應「1 個 token、每個 KV head 給 4 個 query head 共用」，和 RTL 一樣是同一塊 weight 算 4 列；merge_rows 讓這 4 列是一個運算指令，因為 LoopMatmul 就是一個。
    S 在模型裡留在晶片內，沒有搬運。D1 要用 _apart 的 Simulator，由案例名稱決定，呼叫端只給通道對應。placed=False：不給位址，用 ONNXim 自己排的；fc_tiles：指定全連接層的切塊，不給時用內建規則（都只有 unchanged 用）。
    """
    dim, (rows, dk, ctx), part, kv, users, apart = layout["dim"], layout["shape"], layout["tiles"][0][2], layout["heads"], layout["harts"], layout["case"] == "D1"
    if layout["case"] not in ("D2", "D1"): return None, {}, [f"模型沒有 {layout['case']} 的對應"]
    heads, name = kv * rows, f"attention_{layout['case']}_{dim}_{variant}{tag}"; lib.stage(); log = lib.LOGS / f"{layout['case']}_{dim}_{variant}{tag}.log"
    # 模型把一塊的 K 與 V 一起放在半個 scratchpad；RTL 是兩個 LoopMatmul，各放一次。16x16 縮小版的 head 寬沒有照比例縮小，K 加 V 會放不下，所以模型的容量加倍。切塊是指定的，容量不影響時間
    cfg = lib.make_config(dim, 2, 64, dim * dim // 8 * (2 if dim == 16 else 1), dim * dim // 16, cores=users)
    for c in cfg["core_config"].values(): c.update(tag_queue_entries=6, merge_rows=1, vector_process_bit=FAST_VECTOR)
    cut = lib.HOME / f"mappings/{name}.mapping"; cut.parent.mkdir(exist_ok=True)
    cut.write_text(tiling.mapping_line(dict(N=1, C=dk, M=ctx), dict(N=1, C=dk, M=part)) + "".join(tiling.mapping_line(*(dict(zip("NCM", x)) for x in s)) for s in fc_tiles))
    model = json.loads((lib.SRC / "models/language_models/llama3-8b.json").read_text())
    model.update(num_attention_heads=heads, num_kv_heads=kv, hidden_size=heads * dk, intermediate_size=heads * dk * 7 // 2, mapping_file=str(cut))      # 64x64 時就是 Llama 3 8B
    for d, f, text in (("models/language_models", f"{name}.json", json.dumps(model, indent=1)), ("traces", f"{name}.csv", "time,prompt_length,target_length,cached_len\n" + f"0,1,1,{ctx - 1}\n" * users)):
        (lib.HOME / d).mkdir(parents=True, exist_ok=True); (lib.HOME / d / f).write_text(text)
    files = dict(config=cfg, models=dict(models=[dict(name=name, scheduler="simple", scheduler_config=dict(max_batch_size=users, check_mem_size=False))]))
    if placed: files["layout"] = dict(onnxim={**{f"layer0.{o}": None for o in OTHERS}, **{op_name(u): layout["onnxim"][f"u{u}"] for u in range(users)}})
    text, e = run_simulator(simulator or program(variant + "_apart" * apart, "Simulator"), log, files, ["--mode", "language", "--trace_file", f"{name}.csv"], {"P5B_ADDR_TRACE": str(trace)} if trace else {})
    if e: return None, {}, e
    p = lib.parse(text); p["ids"] = {n: int(i) for i, n in re.findall(r"\[OPENNPU\] LAYER id (\d+) name (\S+)", text)}
    if set(p["ops"]) != {f"layer0.{o}" for o in OTHERS} | {op_name(u) for u in range(users)}: return None, p, [f"運算 {sorted(p['ops'])}"]
    ops = [p["ops"][op_name(u)] for u in range(users)]; n = kv * ctx * dk
    want = dict(macs=2 * heads * dk * ctx, gemm=2 * kv * lib.up(dk, dim) * lib.up(ctx, dim), bytes100=heads * dk * lib.up(ctx, part), bytes101=n, bytes102=n, bytes200=heads * dk)
    for u, o in enumerate(ops): e += [f"使用者 {u} 的 {k} 是 {o.get(k)}，應為 {v}" for k, v in want.items() if o.get(k) != v]
    # 用錯 Simulator 時 cycle 數看不出來，所以由開始與完成的時間確認有沒有重疊
    if any((b["start"] < a["finish"]) == apart for a, b in zip(ops, ops[1:])): e.append(f"相鄰使用者的 attention {'重疊了' if apart else '沒有重疊'}")
    return max(o["finish"] for o in ops) - min(o["start"] for o in ops), p, e


def heads_of(got, layout):
    """由讀取 K 的位址，看每個使用者的每個 head 是哪個陣列做的。"""
    size = layout["shape"][1] * layout["shape"][2] // 64; out = []
    for u in range(layout["harts"]):
        base = next(t["off"] for t in layout["tensors"] if t["name"] == f"K{u}") // 64
        out.append([{h for (h, v, k), s in got.items() if (v, k) == (u, 101) and any(base + i * size <= x < base + (i + 1) * size for x in s)} for i in range(layout["heads"])])
    return out


def mvin_order(base, rows, cols, stride, dim, down_first):
    """一塊 rows 列、每列 cols bytes、相鄰兩列隔 stride 的 64 bytes 讀取，依 gemmini LoopMatmul.scala 的先後。一個 mvin 是 dim 列、每列 64 bytes。
    down_first：LdA（A、Q）先往下換列，再往右 64 bytes；否則是 LdB（weight、K、V），先往右，再往下。"""
    tops, lefts = range(0, rows, dim), range(0, cols, 64)
    mvins = [(t, l) for l in lefts for t in tops] if down_first else [(t, l) for t in tops for l in lefts]
    return [(base + r * stride + l) // 64 for t, l in mvins for r in range(t, min(rows, t + dim))]


def read_blocks(layout):
    """{（張量名稱, 運算元編號）: [(mvin_order() 的參數), 每塊一組]}。D 的 key 是使用者，B、C 是陣列。"""
    off, stride = ({t["name"]: t[k] for t in layout["tensors"]} for k in ("off", "stride")); dim, out = layout["dim"], {}
    if layout["case"][0] == "D":
        (rows, dk, ctx), part, n = layout["shape"], layout["tiles"][0][2], layout["tiles"][0][2] * layout["shape"][1]
        for u in range(layout["harts"]):
            every = range(layout["heads"] * ctx // part)
            out[u, 100] = [(off[f"Q{u}"] + i * rows * dk, rows, dk, dk, dim, True) for i in range(layout["heads"])]
            out[u, 101] = [(off[f"K{u}"] + i * n, dk, part, part, dim, False) for i in every]; out[u, 102] = [(off[f"V{u}"] + i * n, part, dk, dk, dim, False) for i in every]
        return out
    (M, K, N), (m, k, n) = layout["shape"], layout["tiles"][0]
    for h in range(layout["harts"]):
        out[h, 100] = [(off[f"A{h}"] + y * stride[f"A{h}"] + x, m, k, stride[f"A{h}"], dim, True) for y in range(0, M, m) for x in range(0, K, k)]; out[h, 101] = [(off[f"W{h}"] + i * k * stride[f"W{h}"], k, n, stride[f"W{h}"], dim, False) for i in range(K * N // (k * n))]
    return out


def order_errors(layout, seq, flip=False):
    """seq：{(使用者或陣列, 運算元編號): 依先後的 64 bytes 位址}。每一塊、每一次讀取的先後都要和 RTL 的 mvin 相同。flip：故意用相反的方向，一定要不同。"""
    e = []
    for key, blocks in read_blocks(layout).items():
        want = [mvin_order(*b[:-1], b[-1] != flip) for b in blocks]; where = {a: i for i, w in enumerate(want) for a in w}; got = [[] for _ in want]
        for a in seq.get(key, []): got[where[a]].append(a) if a in where else e.append(f"{key} 讀了範圍外的位址")
        bad = sum(g != w * (len(g) // len(w)) or not g for g, w in zip(got, want))
        if bad: e.append(f"{'使用者' if layout['case'][0] == 'D' else '陣列'} {key[0]} 的運算元 {key[1]}：{bad}/{len(want)} 塊的讀取先後和 RTL 不同")
    return e


def attention_addresses(layout, given=None, tag="", flip=False):
    """每個使用者的 Q、K、V、輸出各比一次。不能只比 4 個陣列合起來的：兩個使用者的 K 對調時，合起來是一樣的。
    模型的分工和 RTL 不同（D2：RTL 一個陣列一個使用者，模型是 4 個陣列合做），所以不比「哪個陣列」，只確認每個使用者的 8 個 head 平分給 4 個陣列。"""
    trace, users = WORK / f"addr{tag}_{layout['case']}_{layout['dim']}.txt", layout["harts"]
    cycles, p, e = attention(given or layout, "rtl", trace, "_addr" + tag)
    if e: return e, ""
    user, got, count, seq = {p["ids"][op_name(u)]: u for u in range(users)}, {}, {}, {}
    with trace.open() as f:
        for l in f:
            h, rw, a, i, operand = l.split()
            if int(i) not in user: continue
            k = int(h), user[int(i)], int(operand)
            if (rw == "W") != (k[2] == 200): return [f"運算元 {operand} 的方向是 {rw}"], ""
            if rw == "R" and int(a, 16) % 64 == 0: seq.setdefault(k[1:], []).append(int(a, 16) // 64)
            got.setdefault(k, set()).add(int(a, 16) // 64); count[k[1:]] = count.get(k[1:], 0) + 32
    trace.unlink(); tensor = {t["name"]: t for t in layout["tensors"]}; rd = wr = 0
    for u in range(users):
        for operand, name, times in ((100, "Q", lib.up(layout["shape"][2], layout["tiles"][0][2])), (101, "K", 1), (102, "V", 1), (200, "O", 1)):
            want, have = lines([tensor[f"{name}{u}"]]), set().union(*(s for (_, v, k), s in got.items() if (v, k) == (u, operand)))
            if have != want: e.append(f"使用者 {u} 的 {name}：多 {len(have - want)} 條、少 {len(want - have)} 條")
            n, by_hand = count.get((u, operand), 0), tensor[f"{name}{u}"]["bytes"] * times
            if n != by_hand: e.append(f"使用者 {u} 的 {name} 搬運 {n} bytes，應為 {by_hand}")
            rd, wr = rd + n * (operand != 200), wr + n * (operand == 200)
    if not e: e += order_errors(layout, seq, flip)
    # RTL 的合計要剛好是模型的加上 S：寫一次、讀一次
    s = sum(t["bytes"] for t in layout["tensors"] if t["role"] == "s"); hand = [sum(a[k] for a in layout["arrays"]) for k in ("read_bytes", "write_bytes")]
    if hand != [rd + s, wr + s]: e.append(f"RTL 手算讀 {hand[0]}、寫 {hand[1]} bytes，模型加上 S 是 {rd + s}、{wr + s}")
    who = heads_of(got, layout)
    if any(len(x) != 1 for u in who for x in u) or any(sorted(min(x) for x in u) != sorted(list(range(users)) * (layout["heads"] // users)) for u in who): e.append(f"head 沒有平分給各陣列：{who}")
    plan = "；".join(f"使用者 {u} " + "".join(str(min(x)) for x in w if x) for u, w in enumerate(who))
    return e, f"讀 {rd}、寫 {wr} bytes 都和 layout 相同，Q、K、V 的讀取先後和 RTL 相同；S 另外列出，RTL 寫 {s} 再讀 {s}，模型沒有；各 head 由哪個陣列做：{plan}"


def lines(ranges):
    """64 bytes 為單位的位址集合。有 rows 的，bytes 由各列平分，相鄰兩列隔 stride。"""
    each = [(r["off"] + i * r.get("stride", 0), r["bytes"] // r.get("rows", 1)) for r in ranges for i in range(r.get("rows", 1))]
    return {x for o, n in each for x in range(o // 64, (o + n - 1) // 64 + 1)}


def addresses(layout, given=None, tag="", flip=False):
    """given：送進 ONNXim 的 layout；flip：見 order_errors()。都是 negative test 用；期望值一律由 layout 算。"""
    if layout["case"][0] == "D": return attention_addresses(layout, given, tag, flip)
    trace = WORK / f"addr{tag}_{layout['case']}_{layout['dim']}.txt"
    cycles, p, e = simulate(given or layout, layout["harts"], trace=trace, tag="_addr" + tag)
    if e: return e, ""
    got = {(h, k): set() for h in range(layout["harts"]) for k in "RW"}; n, seq = 0, {}
    with trace.open() as f:
        for l in f:
            h, k, a, _, operand = l.split(); got[int(h), k].add(int(a, 16) // 64); n += 1
            if k == "R" and int(a, 16) % 64 == 0: seq.setdefault((int(h), int(operand)), []).append(int(a, 16) // 64)
    trace.unlink()
    for h, a in enumerate(layout["arrays"]):
        for k, name in (("R", "reads"), ("W", "writes")):
            want = lines(a[name])
            if got[h, k] != want: e.append(f"陣列 {h} {name}：多 {len(got[h, k] - want)} 條、少 {len(want - got[h, k])} 條")
    if not e: e += order_errors(layout, seq, flip)
    want = [layout["harts"] * layout["arrays"][0][k] for k in ("read_bytes", "write_bytes")]
    return e, f"{n} 筆請求，讀 {sum(len(v) for (_, k), v in got.items() if k == 'R')} 條、寫 {sum(len(v) for (_, k), v in got.items() if k == 'W')} 條；模型搬運 讀 {p['dram']['read_bytes']}、寫 {p['dram']['write_bytes']} bytes（手算 {want[0]}、{want[1]}）；A 與 weight 的讀取先後和 RTL 相同"


def address_tests(layout):
    """正確的要 PASS；位址被改過的 layout 送進 ONNXim、用相反的先後去比，都要 FAIL。"""
    copy = lambda: json.loads(json.dumps(layout)); x, who, weight = ("u", "使用者", "K") if layout["case"][0] == "D" else ("h", "陣列", "weight"); last = layout["harts"] - 1
    shift = copy(); shift["onnxim"][f"{x}{last}"]["200"] += 64
    tests = [("layout 相同", None, False), (f"{who} {last} 的輸出差 64 bytes", shift, True), ("期望的讀取先後換成相反的方向", None, True)]
    if last:
        swap = copy(); o = swap["onnxim"]; o[f"{x}0"]["101"], o[f"{x}1"]["101"] = o[f"{x}1"]["101"], o[f"{x}0"]["101"]; tests.insert(1, (f"{who} 0、1 的 {weight} 對調", swap, True))
    for key, what, tight_stride in (("100_stride", "A ", 1), ("101_stride", "weight ", 2)):
        if key not in layout["onnxim"][f"{x}0"]: continue
        tight = copy(); n = layout["shape"][tight_stride]; tests.append((f"RTL 的 {what}列距是 {layout['onnxim']['h0'][key]}，模型用 {n}", tight, True))
        for o in tight["onnxim"].values(): o[key] = n
    ok = True
    for i, (name, given, fail) in enumerate(tests):
        e, info = addresses(layout, given, f"_t{i}", flip=name.startswith("期望的讀取先後")); good = bool(e) == fail; ok &= good
        print(f"{'符合預期' if good else '不符預期'}  {'FAIL' if e else 'PASS'}  {layout['case']} {layout['dim']}x{layout['dim']}  {name}  {e[0] if e else info}", flush=True)
    return ok


def clean(text):
    """去掉每行開頭的時間與執行花的時間，剩下的由輸入決定，兩次模擬要逐行相同。"""
    return [l for l in re.sub(r"^\[[^]]*\] ", "", text, flags=re.M).splitlines() if not re.search(r"initialization time|Simulation time|simulated tile", l)]


def unchanged():
    """新的 hash（沒有設 P5B_LAYOUT）和 P4d 的 packed 除了時間以外，log 要逐行相同，cycle 數也要等於已公開的值。"""
    lib.stage(); ok = True
    for name, M, K, N, tile, want in (("B", 32, 4096, 448, (32, 256, 448), (31153, 33567)), ("C", 128, 2560, 512, (128, 512, 256), (42305, 42394))):
        for active, cycles in zip((1, 4), want):
            cfg = lib.make_config(64, 2, 64, 512, 256, cores=active)
            for c in cfg["core_config"].values(): c.update(tag_queue_entries=6, vector_process_bit=1024)
            m = lib.write_model(M, K, active * N, tile, "_public"); text = {}
            for who, sim in (("p4d", P4D / "variants/packed"), ("p5b", program("hash", "Simulator"))):
                text[who], e = lib.run_sim(cfg, m, lib.LOGS / f"unchanged_{name}{active}_{who}.log", simulator=sim)
                if e: print(who, e); ok = False
            got = lib.parse(text["p5b"])["sim_cycles"]; same = clean(text["p4d"]) == clean(text["p5b"]); ok &= same and got == cycles
            print(f"{'PASS' if same and got == cycles else 'FAIL'}  {name}{active}  {got} cycles（已公開 {cycles}），log {'相同' if same else '不同'}", flush=True)
    for case, old, want in (("D2", "packed", 37298), ("D1", "attention-one-sequence-packed", 41198)):
        text, got = {}, {}
        for who, sim in (("p4d", P4D / "variants" / old), ("p5b", None)):
            got[who], _, e = attention(layout_of("q64", case), "hash", tag=f"_unchanged_{who}", placed=False, simulator=sim, fc_tiles=TRIAL_FC)
            if e: print(who, e); ok = False
            # 只比每個運算的開始與完成：P4d 沒有 kv-addresses.patch（context 的每一塊都讀同一段 K、V），所以 row 命中的統計與陣列閒置的 cycles 本來就會差一點
            text[who] = [l for l in clean((lib.LOGS / f"{case}_64_hash_unchanged_{who}.log").read_text()) if "LAYER" in l]
        same = len(text["p5b"]) == len(OTHERS) + 4 and text["p4d"] == text["p5b"]; good = same and got == dict(p4d=want, p5b=want); ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {case}  {got['p5b']} cycles（已公開 {want}），每個運算的開始與完成{'相同' if same else '不同'}", flush=True)
    return ok


def stride_unchanged(which=("stride", "wstride")):
    """layout 沒有 100_stride 時 _stride、沒有 101_stride 時 _wstride 的 Simulator，和固定時的那一份結果相同。"""
    ok = True
    for new_sim in which:
        first = new_sim == "stride"; formal = ROOT / f".work/p5b/predict/{'formal' if first else 'formal2'}"; table = "predictions.csv" if first else "predictions2.csv"; was = "" if first else "_stride"
        rows = {(r["config"], r["case"]): r for r in csv.DictReader((HERE / table).open())}
        for group, config, active in (("o64", "one64_dp", 1), ("q64", "quad64_dp", 4)):
            for c in "BC":
                for v, column in (("rtl", "model_cycles"), ("hash", "model_cycles_hash")):
                    L = layout_of(group + ("" if first else "_pad"), c); want = int(rows[config + ("" if first else "_n256"), f"{c}{active}"][column]); tag = "_nopad" if first else "_v2"
                    got, _, e = simulate(L, active, f"{v}_{new_sim}", tag=tag, exact=True)
                    old, new = (clean((d / f"{c}{active}_64_{v}{x}.log").read_text()) for d, x in ((formal, f"{was}_predict"), (lib.LOGS, f"_{new_sim}{tag}")))
                    good = not e and got == want and old == new; ok &= good
                    print(f"{'PASS' if good else 'FAIL'}  {c}{active} {v}_{new_sim}  {got} cycles（{table} {want}），log {'相同' if old == new else '不同'}  {'；'.join(e)}", flush=True)
    return ok


def main(cmd="help", *a):
    if cmd == "build": build(); return True
    if cmd == "unchanged": return unchanged()
    if cmd == "stride" and set(a) <= {"stride", "wstride"}: return stride_unchanged(a or ("stride", "wstride"))
    if cmd == "replay" and a:
        ok = True
        for t in a:
            e, d = replay(t)
            if d and d["requests"] < MIN_REQUESTS: e.append(f"只有 {d['requests']} 筆，不到 {MIN_REQUESTS}")
            ok &= not e; print(f"{'FAIL' if e else 'PASS'}  {t}  {d}  {'；'.join(e)}", flush=True)
        return ok
    if cmd == "addresses" and len(a) > 1: return all([address_tests(layout_of(a[0], c)) for c in a[1:]])
    if cmd == "cycles" and len(a) > 1:
        for c in a[1:]:
            L = layout_of(a[0], c)
            for n in [L["harts"]] if c[0] == "D" else sorted({1, L["harts"]}):
                r = {v: simulate(L, n, v) for v in CHANNELS}
                print(f"{a[0]} {c}{'' if c[0] == 'D' else n}  和 RTL 相同的通道 {r['rtl'][0]}  原本的雜湊 {r['hash'][0]}  {r['rtl'][2] + r['hash'][2] or 'PASS'}", flush=True)
        return True
    sys.exit(__doc__)


if __name__ == "__main__": sys.exit(not main(*sys.argv[1:]))
