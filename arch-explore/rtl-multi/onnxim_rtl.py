#!/usr/bin/env python3
"""讓 ONNXim 和 RTL 用相同的記憶體通道對應與位址排列，並核對兩邊真的相同。條件見 project-plan.md §3.6「記憶體模型分兩層」。

用法（用 .work/p4d/onnxim/venv/bin/python）：
  onnxim_rtl.py build                       準備 .work/p5b/onnxim（由 .work/p4d/onnxim 複製，不改原本的），編兩種 Simulator。約 10 分鐘
  onnxim_rtl.py unchanged                   沒有設環境變數時，rtl-addresses.patch 不改變結果：重跑 README (10) 已公開的 4 點
  onnxim_rtl.py replay <紀錄>...            把記憶體模型 M2 錄下的請求重播給 ONNXim 的 DRAM，逐筆比對通道與完成的 cycle；每份至少 10 萬筆
  onnxim_rtl.py addresses <組> <B 或 C>...  比對每個陣列讀寫的位址集合（64 bytes 為單位）和 layout.json 相同
  onnxim_rtl.py cycles <組> <B 或 C>...     印 1 個與 4 個陣列時的模型 cycle 數，兩種通道對應各一
兩種 Simulator：rtl 用 rtl-addresses.patch 加 rtl-channel-map.patch（判斷用）；hash 只有前者，通道是 ONNXim 原本的雜湊（只列出）。
這個檔案和 arch-params/p4d.py 不可以在同一個程序裡 import：兩者讓 lib.py 指到不同的 ONNXim。
"""
import hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".work/p5b/onnxim"
P4D = ROOT / ".work/p4d/onnxim"
os.environ["AE_ONNXIM_WORK"] = str(WORK)                 # lib.py 在 import 時讀
sys.path.insert(0, str(HERE.parent / "onnxim"))
import lib  # noqa: E402
BIN = WORK / "bin"
YAML = HERE.parent / "onnxim/configs" / lib.HBM2_YAML
EXP = HERE.parent / "onnxim/patches/experiments"
# 前三個是 P4d 的 packed（步驟 0 用的模型）；kv-addresses 只影響 attention
BASE = [HERE.parent / "arch-params/patches/tag-queue-loopconv.patch", EXP / "given-tiling.patch", EXP / "packed-weights.patch", EXP / "kv-addresses.patch", HERE / "patches/rtl-addresses.patch"]
VARIANTS = {"hash": BASE, "rtl": BASE + [HERE / "patches/rtl-channel-map.patch"]}
MIN_REQUESTS = 100_000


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
    if all(map(fresh, VARIANTS)): return print("兩種 Simulator 都是最新的")
    jobs = os.environ.get("JOBS", "2")
    sh(HERE.parent / "onnxim/setup.sh", env={**os.environ, "JOBS": jobs})    # 還原成上游，再套 P4b 的 patch
    for name, patches in VARIANTS.items():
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


def simulate(layout, active, variant="rtl", trace=None, tag=""):
    """每個陣列各跑一個獨立的矩陣乘法，位址照 layout。回傳 (cycles, lib.parse() 的結果, 錯誤清單)。"""
    dim, (M, K, N), tile = layout["dim"], layout["shape"], layout["tiles"][0]
    log = lib.LOGS / f"{layout['case']}{active}_{dim}_{variant}{tag}.log"; lib.stage()
    cfg = lib.make_config(dim, 2, 64, dim * dim // 8, dim * dim // 16, cores=active, scheduler="partition_cpu")      # 64x64：512／256 KiB
    for c in cfg["core_config"].values(): c.update(tag_queue_entries=6, vector_process_bit=1024)                      # 同 README (10) 的試跑
    cfg["partition"] = {f"core_{h}": h for h in range(active)}
    models = [dict(name=write_model(f"h{h}", M, K, N, tile, f"{layout['case']}_{dim}"), batch_size=1, partition_id=h) for h in range(active)]
    files = {k: log.with_suffix(f".{k}.json") for k in ("config", "models", "layout")}
    for k, v in (("config", cfg), ("models", dict(models=models)), ("layout", layout)): files[k].write_text(json.dumps(v, indent=1))
    env = {**os.environ, "ONNXIM_HOME": str(lib.HOME), "P5B_LAYOUT": str(files["layout"]), **({"P5B_ADDR_TRACE": str(trace)} if trace else {})}
    r = subprocess.run([str(program(variant, "Simulator")), "--config", str(files["config"]), "--models_list", str(files["models"]), "--log_level", "info"], capture_output=True, text=True, env=env, cwd=WORK)
    text = r.stdout + r.stderr; log.write_text(text); e = lib.log_errors(text, r.returncode)
    if e: return None, {}, e
    p = lib.parse(text); macs = [c["macs"] for c in p["cores"]]
    if macs != [M * K * N] * active: e.append(f"各陣列的 MAC 數 {macs}，應為 {M * K * N}")
    if sorted(p["ops"]) != [f"h{h}" for h in range(active)]: e.append(f"運算 {sorted(p['ops'])}")
    return p["sim_cycles"], p, e


def lines(ranges): return {x for r in ranges for x in range(r["off"] // 64, (r["off"] + r["bytes"] - 1) // 64 + 1)}


def addresses(layout, given=None, tag=""):
    """given：送進 ONNXim 的 layout，negative test 用；期望值一律由 layout 算。"""
    trace = WORK / f"addr{tag}_{layout['case']}_{layout['dim']}.txt"
    cycles, p, e = simulate(given or layout, layout["harts"], trace=trace, tag="_addr" + tag)
    if e: return e, ""
    got = {(h, k): set() for h in range(layout["harts"]) for k in "RW"}; n = 0
    with trace.open() as f:
        for l in f: h, k, a = l.split(); got[int(h), k].add(int(a, 16) // 64); n += 1
    trace.unlink()
    for h, a in enumerate(layout["arrays"]):
        for k, name in (("R", "reads"), ("W", "writes")):
            want = lines(a[name])
            if got[h, k] != want: e.append(f"陣列 {h} {name}：多 {len(got[h, k] - want)} 條、少 {len(want - got[h, k])} 條")
    want = [layout["harts"] * layout["arrays"][0][k] for k in ("read_bytes", "write_bytes")]
    return e, f"{n} 筆請求，讀 {sum(len(v) for (_, k), v in got.items() if k == 'R')} 條、寫 {sum(len(v) for (_, k), v in got.items() if k == 'W')} 條；模型搬運 讀 {p['dram']['read_bytes']}、寫 {p['dram']['write_bytes']} bytes（手算 {want[0]}、{want[1]}）"


def address_tests(layout):
    """正確的要 PASS；位址被改過的 layout 送進 ONNXim，都要 FAIL。"""
    copy = lambda: json.loads(json.dumps(layout))
    swap = copy(); o = swap["onnxim"]; o["h0"]["101"], o["h1"]["101"] = o["h1"]["101"], o["h0"]["101"]
    shift = copy(); shift["onnxim"]["h3"]["200"] += 64
    ok = True
    for i, (name, given, fail) in enumerate((("layout 相同", None, False), ("陣列 0、1 的 weight 對調", swap, True), ("陣列 3 的輸出差 64 bytes", shift, True))):
        e, info = addresses(layout, given, f"_t{i}"); good = bool(e) == fail; ok &= good
        print(f"{'符合預期' if good else '不符預期'}  {'FAIL' if e else 'PASS'}  {layout['case']} {layout['dim']}x{layout['dim']}  {name}  {e[0] if e else info}", flush=True)
    return ok


def unchanged():
    """新的 hash（沒有設 P5B_LAYOUT）和 P4d 的 packed 除了時間以外，log 要逐行相同，cycle 數也要等於已公開的值。"""
    lib.stage(); ok = True
    clean = lambda t: [l for l in re.sub(r"^\[[^]]*\] ", "", t, flags=re.M).splitlines() if not re.search(r"initialization time|Simulation time|simulated tile", l)]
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
    return ok


def main(cmd="help", *a):
    if cmd == "build": build(); return True
    if cmd == "unchanged": return unchanged()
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
            for n in sorted({1, layout_of(a[0], c)["harts"]}):
                r = {v: simulate(layout_of(a[0], c), n, v) for v in VARIANTS}
                print(f"{a[0]} {c}{n}  和 RTL 相同的通道 {r['rtl'][0]}  原本的雜湊 {r['hash'][0]}  {r['rtl'][2] + r['hash'][2] or 'PASS'}", flush=True)
        return True
    sys.exit(__doc__)


if __name__ == "__main__": sys.exit(not main(*sys.argv[1:]))
