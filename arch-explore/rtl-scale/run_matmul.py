#!/usr/bin/env python3
"""編譯並執行 MatMul T1 的 RTL 量測（WS，只算運算）。

用法：run_matmul.py selftest [--jobs 2]            在 P3 的 16x16、32x32 RTL 上跑 9 個案例，T1 必須和 ../gemmini/measurements.csv 完全相同；
                                                   monitor 的「第一個 preload 到最後一次寫 accumulator」必須和 ../onnxim/rtl_monitor.csv 完全相同
      run_matmul.py checktest                      用假的 log 測試讀 log 的檢查抓不抓得到錯誤，不需要模擬器
      run_matmul.py functional [--dims 16,64]      只確認功能：不屬於 9 個案例的小矩陣，加上 negative test。cycle 數在寫進 log 之前就遮掉
      run_matmul.py measure    [--dims ...]        正式量測：9 個案例各跑兩遍，加上 negative test 與 monitor
      run_matmul.py collect                        由正式量測的 log 產生 matmul_measurements.csv、matmul_first_load.csv、matmul_negative.csv
      run_matmul.py build-monitor [--dims ...]     只建加了 monitor 的模擬器（每種陣列要重新編譯一次，時間和 build_sim.sh 相近）
measure 會先核對 matmul_predictions.csv 的 SHA-256 和 README.md 寫的相同，不同就不量。
前置條件：AE_SET=scale ../gemmini/build_sim.sh <dim>。log、ELF、輸入資料都在 .work/p5a/。同時跑幾個模擬由 --jobs 決定，預設 2。

結果比對：程式逐元素比對整個結果（matmul_t1.c）。任何一次沒過，該案例就沒有 cycle 數。
"""
import argparse, csv, hashlib, os, re, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from operator import mul
from pathlib import Path
from statistics import median_low
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEM = HERE.parent / "gemmini"
GW = Path(os.environ.get("AE_GEMMINI_WORK", ROOT / ".work/gemmini"))
WORK = ROOT / ".work/p5a"
CASES = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (128, 128, 128), (256, 64, 64), (64, 256, 64), (64, 64, 256), (1, 256, 256), (128, 1024, 64)]
MON_CASES = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (1, 256, 256)]     # 和 ../onnxim/rtl_monitor/run_monitor.py 相同
DIMS = (16, 32, 64, 128)
REPS = 4                                                                  # rep 0 是暖機，不列入統計
SETS = {"p3": ("chipyard", "ArchExploreGemmini", (16, 32)), "scale": ("chipyard-big", "ArchExploreScale", DIMS)}
# functional 模式：這些欄位以外的數字一律遮掉
SHOW = {"M", "K", "N", "DIM", "inject", "poison_bad", "rep", "mismatches", "win", "pre", "cmp", "acc_writes", "reqs"}


def name(c): return "x".join(map(str, c))


def data(c):
    """用 P3 的 gen_data.py 產生輸入（種子只由 M、K、N 決定，所以和 P3 是同一份），並確認陣列內 20-bit 的累加不會溢位。"""
    d = WORK / "data" / name(c)
    if not (d / "ok").exists():
        subprocess.run([sys.executable, str(GEM / "measure/gen_data.py"), *map(str, c), str(d)], check=True)
        M, K, N = c
        s = lambda f, n: [v - 256 if v > 127 else v for v in (d / f).read_bytes()[:n]]
        A, B = s("A.bin", M * K), s("B.bin", K * N)
        rows, cols = [A[i * K:(i + 1) * K] for i in range(M)], [B[j::N] for j in range(N)]
        for D in DIMS:                      # WS 一次在陣列內加總 D 個乘積，之後才進 32-bit accumulator
            peak = max(abs(sum(map(mul, r[k:k + D], q[k:k + D]))) for r in rows for q in cols for k in range(0, K, D))
            if peak >= 2 ** 19:
                sys.exit(f"{name(c)}：{D}x{D} 在陣列內的部分和 {peak} 超過 20 bit")
        (d / "ok").write_text("部分和都在 20 bit 內\n")
    return d


def elf(kind, dim, c, inj, src="matmul_t1", job=""):
    """job：每個工作有自己的 ELF（<標籤>/<log 檔名>），平行執行時才不會覆寫別人正在讀的檔案。"""
    out = WORK / "elf" / (job or f"{kind}{dim}_{name(c)}_inj{inj}{'' if src == 'matmul_t1' else '_lib'}")
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(GEM / "build_test.sh"), str(dim), str(HERE / f"{src}.c"), str(out), "--", *(f"-DCASE_{k}={v}" for k, v in zip("MKN", c)),
                        f"-DINJECT={inj}", f'-DDATA_DIR="{data(c)}"'], capture_output=True, text=True, env={**os.environ, "AE_SET": kind})
    if r.returncode:
        sys.exit(f"編譯失敗 {out.name}：{r.stderr[-2000:]}")
    return out


def source_id(kind, dim, c, inj, src="matmul_t1"):
    """這個工作的程式與資料的識別碼，寫進 log。彙整時必須和現在的相同，避免把舊版程式的結果當成現在的。"""
    h = GW / SETS[kind][0] / f"generators/gemmini/software/gemmini-rocc-tests/include/gemmini_params_{'dim' if kind == 'p3' else 'scale_dim'}{dim}.h"
    fs = [HERE / f"{src}.c", GEM / "build_test.sh", GEM / "include/ae_check_params.h", h, *(data(c) / f"{x}.bin" for x in ("A", "B", "gold"))]
    return hashlib.sha256(f"{kind} {dim} {c} {inj}".encode() + b"".join(hashlib.sha256(f.read_bytes()).digest() for f in fs)).hexdigest()[:12]


def simulator(kind, dim, mon):
    cy, prefix, _ = SETS[kind]
    return WORK / f"monitor/simulator_{kind}{dim}" if mon else GW / f"{cy}/sims/verilator/simulator-chipyard.harness-{prefix}{dim}Config"


def build_monitor(kind, dim):
    """用和原模擬器相同的 Verilator 參數重建，只多加兩個 monitor。monitor 或 RTL 沒變就不重建。做法同 ../onnxim/rtl_monitor/run_monitor.py。"""
    exe = simulator(kind, dim, True); cy, prefix, _ = SETS[kind]
    svs = [HERE.parent / "onnxim/rtl_monitor/ae_monitor.sv", HERE / "matmul_monitor.sv"]
    stamp = exe.with_suffix(".sha")
    n = f"chipyard.harness.TestHarness.{prefix}{dim}Config"
    ver = GW / f"{cy}/sims/verilator/generated-src/{n}/{n}/VTestDriver__verFiles.dat"
    now = hashlib.sha256(b"".join(p.read_bytes() for p in svs) + str(ver.stat().st_mtime_ns).encode()).hexdigest()
    if exe.exists() and stamp.exists() and stamp.read_text() == now:
        return
    s = next(x for x in ver.read_text().splitlines() if x.startswith("C "))
    s = s[s.index('"') + 1:s.rindex('"')]
    # Verilator 記錄命令列時，把這兩個多字參數的引號去掉了
    s = re.sub(r"-CFLAGS\s+(.*?-DVERILATOR)", lambda m: "-CFLAGS " + shlex.quote(m[1]), s, count=1)
    s = re.sub(r"-LDFLAGS\s+(.*?-ldramsim)", lambda m: "-LDFLAGS " + shlex.quote(m[1]), s, count=1)
    obj = WORK / f"monitor/obj_{kind}{dim}"; obj.mkdir(parents=True, exist_ok=True)
    s = re.sub(r"-Mdir \S+", f"-Mdir {obj}", re.sub(r"-o \S+", f"-o {exe}", s))
    t = time.time()
    with (WORK / f"monitor/build_{kind}{dim}.log").open("w") as f:
        subprocess.run(["verilator", *shlex.split(s), *map(str, svs)], check=True, stdout=f, stderr=f)
        subprocess.run(["make", "-j3", "-C", str(obj), "-f", "VTestDriver.mk"], check=True, stdout=f, stderr=f)
    stamp.write_text(now)
    print(f"monitor 模擬器 {kind} {dim}x{dim}：{time.time() - t:.0f} 秒", flush=True)


def mask(line):
    return re.sub(r"(\w+)=(\d+)", lambda m: m[0] if m[1] in SHOW else f"{m[1]}=hidden", line)


def run(job):
    """job = (kind, dim, case, inject, 標籤, 用 monitor 版嗎, 遮掉 cycle 嗎[, 原始碼])。回傳 log 路徑。"""
    kind, dim, c, inj, tag, mon, hide, *src = job
    log = WORK / f"logs/{tag}/{kind}{dim}_{name(c)}{f'_inj{inj}' if inj else ''}{'_mon' if mon else ''}{'_lib' if src else ''}.log"
    log.parent.mkdir(parents=True, exist_ok=True); log.unlink(missing_ok=True)
    e, cy, t = elf(kind, dim, c, inj, *src, job=f"{tag}/{log.stem}"), GW / SETS[kind][0], time.time()
    p = subprocess.Popen(["timeout", os.environ.get("TIMEOUT_S", "14400"), str(simulator(kind, dim, mon)), "+permissive", "+dramsim",
                          f"+dramsim_ini_dir={cy}/generators/testchipip/src/main/resources/dramsim2_ini", "+max-cycles=400000000",
                          f"+loadmem={e}", "+permissive-off", str(e)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    lines = [mask(x) if hide else x for x in p.stdout]
    rc = p.wait()
    log.write_text("".join(lines) + f"\n[run_matmul] rc={rc} wall={time.time() - t:.0f}s src={source_id(kind, dim, c, inj, *src)}\n")
    print(f"{log.stem}（{tag}）：rc={rc}，{time.time() - t:.0f} 秒", flush=True)
    return log


def parse(log, dim, c, inj=0, kind="scale"):
    """讀一份 log。verdict：PASS、FAIL（結果比對抓到不符）、INCOMPLETE（沒跑完、輸出不完整，或是舊版程式跑的）。"""
    t = log.read_text(errors="replace") if log.exists() else ""
    M, K, N = c
    rec = [(int(r), v, dict((k, x) for k, x in re.findall(r"(\w+)=(\w+)", rest))) for r, v, rest in re.findall(r"^AE rec T1 rep=(\d) (PASS|FAIL) (.*)$", t, re.M)]
    head = f"AE case M={M} K={K} N={N} DIM={dim} df=WS inject={inj} poison_bad=0" in t
    rc = re.search(r"^\[run_matmul\] rc=(\d+)", t, re.M)
    done = head and rc and [r[0] for r in rec] == list(range(REPS)) and t.rstrip().endswith(f" src={source_id(kind, dim, c, inj)}")
    if done and all(r[1] == "PASS" for r in rec) and "\nAE result PASS" in t and rc[1] == "0": v = "PASS"
    elif done and any(r[1] == "FAIL" for r in rec) and "\nAE result FAIL" in t and rc[1] != "0": v = "FAIL"
    else: v = "INCOMPLETE"
    num = lambda s: {k: int(x) for k, x in re.findall(r"(\w+)=(\d+)", s)}
    win = {}
    for tag in ("MON", "MSH"):
        for l in re.findall(rf"^{tag} (.*)$", t, re.M):
            w = num(l); win.setdefault(w["win"], {}).update(w)
    return dict(verdict=v, rec=rec, win=win, text=t)


def neg_ok(p, inj):
    """negative test 要由結果比對抓到：四次重複全部 FAIL。改錯 1 個期望值時，不符的元素剛好 1 個。"""
    n = [int(r[2]["mismatches"]) for r in p["rec"] if r[1] == "FAIL"]
    return p["verdict"] == "FAIL" and len(n) == REPS and (n == [1] * REPS if inj == 1 else min(n) > 1), n


def pool(jobs, n):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(run, jobs))


def check(rows):
    for what, ok, note in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {what}{'：' + note if note else ''}")
    return all(ok for _, ok, _ in rows)


def selftest(jobs):
    ref = {(int(r["array"].split("x")[0]), r["case"]): r for r in csv.DictReader((GEM / "measurements.csv").open()) if r["dataflow"] == "WS"}
    mref = {(int(r["array"].split("x")[0]), r["case"]): r for r in csv.DictReader((HERE.parent / "onnxim/rtl_monitor.csv").open())}
    for d in (16, 32): build_monitor("p3", d)
    keys = [(d, c, False) for d in (16, 32) for c in CASES] + [(d, c, True) for d in (16, 32) for c in MON_CASES]
    logs = pool([("p3", d, c, 0, "selftest", m, False) for d, c, m in keys], jobs)
    out = []
    for (d, c, m), l in zip(keys, logs):
        p = parse(l, d, c, 0, "p3"); r = ref[d, name(c)]
        got = {(x[2].get("cycles"), x[2].get("ex_busy")) for x in p["rec"][1:]}
        ok, note = p["verdict"] == "PASS" and got == {(r["T1"], r["T1_ex_busy"])}, f"T1/ex_busy {got}，P3 {r['T1']}/{r['T1_ex_busy']}"
        if m:
            f = first_load(p, d, c); ok &= memory_idle(p); want = int(mref[d, name(c)]["rtl_pre_to_lastacc_cycles"])
            ok &= f is not None and f["pre_to_lastacc"] == want
            note += f"；monitor {f}，P4 {want}"
        out.append((l.stem, ok, note))
    return check(out)


def memory_idle(p):
    """monitor 看到的四個區間（含暖機）都沒有 mvin、mvout、LoopWs、Gemmini 對外的讀寫要求，load、store controller 也都沒有忙碌。"""
    keys = ("mvin", "mvout", "loopws", "get", "dbeats", "putbeats", "ld_ex", "ld_st_ex", "ld_busy", "st_busy")
    return sorted(p["win"]) == list(range(1, REPS + 1)) and all(w.get(k) == 0 for w in p["win"].values() for k in keys)


def first_load(p, dim, c):
    """第一次載入 weight 的時間。三次重複不同或缺少時回傳 None。

    定義和 P4 定出 D + 15 時相同：「第一個 preload 到最後一次寫 accumulator」減去其餘的部分
      後續每塊間隔 D：(B-1)*D；資料走過陣列：2D - 2 + 最後一塊 A 的實際列數
    a_in 是 monitor 直接看到的「第一塊 weight 送完、開始送 A」，只供找原因，不用來判定。
    """
    w = [p["win"].get(i) for i in range(2, REPS + 1)]            # 第 1 個區間是暖機
    keep = ("pre", "cmp", "pre_to_lastacc", "ex_only", "weight_in", "a_in")
    if any(x is None or any(k not in x for k in keep) for x in w) or len({tuple(x[k] for k in keep) for x in w}) != 1:
        return None
    M, K, N = c; up = lambda a: -(-a // dim); blocks = up(M) * up(K) * up(N)
    if w[0]["pre"] != blocks or w[0]["cmp"] != blocks: return None
    rest = (blocks - 1) * dim + 2 * dim - 2 + (M - 1) % dim + 1
    return dict(pre_to_lastacc=w[0]["pre_to_lastacc"], first_load=w[0]["pre_to_lastacc"] - rest, weight_in=w[0]["weight_in"], a_in=w[0]["a_in"], ex_only=w[0]["ex_only"])


def checktest():
    """用假的 log 測試讀 log 的檢查：對照組要 PASS，每種錯誤都要被抓到。不需要模擬器。"""
    import tempfile
    d, c, reps = 128, (64, 64, 64), range(REPS)
    def text(inj=0, bad=0):
        head = f"AE case M={c[0]} K={c[1]} N={c[2]} DIM={d} df=WS inject={inj} poison_bad=0\n"
        rec = "".join(f"AE rec T1 rep={r} " + (f"FAIL mismatches={bad}/4096\n" if bad else "PASS cycles=500 issue=9 ex_busy=480\n") for r in reps)
        mon = "".join(f"MSH win={r + 1} reqs=2 weight_in=10 a_in=138\nMON win={r + 1} pre=1 cmp=1 mvin=0 mvout=0 loopws=0 get=0 get_bytes=0 dbeats=0 putbeats=0 "
                      f"acc_writes=64 pre_to_lastacc=461 ex_only=480 ld_ex=0 ld_st_ex=0 ld_busy=0 st_busy=0\n" for r in reps)
        return head + rec + f"AE result {'FAIL' if bad else 'PASS'}\n{mon}\n[run_matmul] rc={int(bad > 0)} wall=1s src={source_id('scale', d, c, inj)}\n"
    def look(t, inj=0):
        with tempfile.TemporaryDirectory() as top:
            f = Path(top) / "x.log"; f.write_text(t); p = parse(f, d, c, inj)
        if inj: return neg_ok(p, inj)[0]
        return p["verdict"] == "PASS" and memory_idle(p) and (first_load(p, d, c) or {}).get("first_load") == d + 15
    good = text()
    tests = [("對照組", look(good), True), ("對照組：期望值改錯，四次都抓到 1 個", look(text(1, 1), 1), True), ("對照組：漏發運算，四次都不符", look(text(2, 4096), 2), True),
             ("negative test 有一次沒抓到", look(text(1, 1).replace("rep=2 FAIL mismatches=1/4096", "rep=2 PASS cycles=1 issue=1 ex_busy=1"), 1), False),
             ("改錯 1 個期望值卻有 2 個不符", look(text(1, 2), 1), False)]
    for what, a, b in (("一次重複的結果不符", "rep=3 PASS cycles=500 issue=9 ex_busy=480", "rep=3 FAIL mismatches=1/4096"), ("少一次重複", "AE rec T1 rep=3 PASS", "AE xxx"),
                       ("程式沒有正常結束", "rc=0", "rc=124"), ("陣列大小不符", "DIM=128", "DIM=64"), ("量測前沒有填好錯誤值", "poison_bad=0", "poison_bad=1"),
                       ("舊版程式的 log", " src=", " src=0"), ("沒有記錄程式版本", " src=", " xxx="), ("載入和運算重疊", "ld_ex=0", "ld_ex=3"), ("有寫回", "st_busy=0", "st_busy=3"),
                       ("有 mvin", "mvin=0", "mvin=1"), ("有讀取要求", "get=0", "get=1"), ("compute 指令數不對", "cmp=1", "cmp=0"), ("三次重複的 monitor 數字不同", "pre_to_lastacc=461", "pre_to_lastacc=462"),
                       ("少一個 monitor 區間", "MON win=4", "XXX win=4")):
        assert a in good
        i = good.rindex(a); tests.append((what, look(good[:i] + b + good[i + len(a):]), False))
    return check([(w, got == want, "通過檢查" if got else "被抓到") for w, got, want in tests])


def functional(dims, jobs, monitor):
    out = []
    for d in dims:
        # full：K 要累加兩塊，用到陣列的每一列；part：M、K 都不滿一塊且 N 有兩塊，用到每一行。
        # 128x128 的模擬很慢，full 的 N 只取 16，CPU 上要比對的元素才不會太多；兩個案例合起來仍用到全部的列與行。
        full, part = (d, 2 * d, d if d < 128 else 16), (8, d // 2, 2 * d)
        plan = [(full, 0, False), (part, 0, False), (full, 1, False), (full, 2, False)] + ([(full, 0, True)] if monitor else [])
        if monitor: build_monitor("scale", d)
        for (c, inj, m), l in zip(plan, pool([("scale", d, c, inj, "functional", m, True) for c, inj, m in plan], jobs)):
            p = parse(l, d, c, inj)
            if inj:
                ok, n = neg_ok(p, inj); out.append((f"{d}x{d} {name(c)} {WHAT[inj]}", ok, f"checker 判 FAIL {len(n)} 次，每次不符 {sorted(set(n))} 個元素"))
            else:
                lines = [re.findall(rf"^{t} win=(\d+)", p["text"], re.M) for t in ("MON", "MSH")]
                ok = p["verdict"] == "PASS" and (not m or lines == [["1", "2", "3", "4"]] * 2)
                out.append((f"{d}x{d} {name(c)} 結果比對{'（monitor 版，兩個 monitor 各有 4 個區間）' if m else ''}", ok, p["verdict"]))
        for (inj, want), l in zip(((0, "PASS"), (1, "FAIL")), pool([("scale", d, full, i, "functional", False, True, "matmul_lib_check") for i in (0, 1)], jobs)):
            m = re.search(rf"^AE lib M={full[0]} K={full[1]} N={full[2]} DIM={d} inject={inj} mismatches=(\d+)/.*\nAE result {want}$", l.read_text(), re.M)
            out.append((f"{d}x{d} {name(full)} 上游 tiled_matmul_auto() {WHAT[inj] if inj else '結果比對'}", bool(m) and int(m[1]) == inj, f"不符 {m[1]} 個元素" if m else "沒有預期的輸出"))
    return check(out)


WHAT = {1: "期望值改錯 1 bit", 2: "漏發最後一個 block"}


def frozen():
    sha = hashlib.sha256((HERE / "matmul_predictions.csv").read_bytes()).hexdigest()
    if sha not in (HERE / "README.md").read_text():
        sys.exit(f"matmul_predictions.csv 的 SHA-256 是 {sha}，和 README.md 記的不同，不能開始量測")


def plan(dims):
    """大的陣列先跑。negative test 用 32x32x32，和 P3 相同。"""
    big = sorted(dims, reverse=True)
    return ([("scale", d, c, 0, f"run{r}", False, False) for d in big for c in CASES for r in (1, 2)]
            + [("scale", d, (32, 32, 32), i, "neg", False, False) for d in big for i in (1, 2)]
            + [("scale", d, c, 0, "monitor", True, False) for d in big for c in MON_CASES])


def write(f, rows):
    with (HERE / f).open("w", newline="") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"{f}：{len(rows)} 列，{sum(r['checker'] == 'PASS' for r in rows)} 列 PASS")
    return all(r["checker"] == "PASS" for r in rows)


def collect():
    rel = lambda p: str(p.relative_to(ROOT))
    log = lambda tag, d, c, inj=0, mon=False: WORK / f"logs/{tag}/scale{d}_{name(c)}{f'_inj{inj}' if inj else ''}{'_mon' if mon else ''}.log"
    rows, t1 = [], {}
    for d in DIMS:                      # 沒有跑的也列出來，checker 是 INCOMPLETE
        for c in CASES:
            ps = [parse(log(f"run{r}", d, c), d, c) for r in (1, 2)]
            v = next((p["verdict"] for p in ps if p["verdict"] != "PASS"), "PASS")
            row = dict(array=f"{d}x{d}", dataflow="WS", M=c[0], K=c[1], N=c[2], t1_cycles="", t1_min="", t1_max="", ex_busy_cycles="", issue_cycles="",
                       compared_elements=c[0] * c[2], runs=2, runs_identical="", checker=v, log=rel(log("run1", d, c)))
            if v == "PASS":
                a = [[tuple(int(r[2][k]) for k in ("cycles", "ex_busy", "issue")) for r in p["rec"]] for p in ps]
                cyc = [x[0] for x in a[0][1:]]
                t1[d, c] = cyc
                row.update(t1_cycles=median_low(cyc), t1_min=min(cyc), t1_max=max(cyc), ex_busy_cycles=median_low(x[1] for x in a[0][1:]),
                           issue_cycles=median_low(x[2] for x in a[0][1:]), runs_identical="yes" if a[0] == a[1] else "NO")
            rows.append(row)
    ok = write("matmul_measurements.csv", rows)
    rows = []
    for d in DIMS:
        for c in MON_CASES:
            l = log("monitor", d, c, mon=True); p = parse(l, d, c); f = first_load(p, d, c); bad = []
            if p["verdict"] != "PASS": bad.append(f"結果比對 {p['verdict']}")
            if f is None: bad.append("三次重複的 monitor 數字不同或缺少")
            if not memory_idle(p): bad.append("量測期間有記憶體搬移，或缺少 monitor 的輸出")
            if [int(x[2].get("cycles", -1)) for x in p["rec"][1:]] != t1.get((d, c)): bad.append("T1 和沒有 monitor 的模擬器不同")
            f = f if f and not bad else {}
            rows.append(dict(array=f"{d}x{d}", dataflow="WS", M=c[0], K=c[1], N=c[2], pre_to_lastacc_cycles=f.get("pre_to_lastacc", ""), first_load_cycles=f.get("first_load", ""),
                             weight_in_cycles=f.get("weight_in", ""), a_in_cycles=f.get("a_in", ""), checker="FAIL: " + "；".join(bad) if bad else "PASS", log=rel(l)))
    ok &= write("matmul_first_load.csv", rows)
    rows = []
    for d in DIMS:
        for i in (1, 2):
            l = log("neg", d, (32, 32, 32), i); good, n = neg_ok(parse(l, d, (32, 32, 32), i), i)
            rows.append(dict(array=f"{d}x{d}", M=32, K=32, N=32, injected=WHAT[i], failed_reps=len(n), mismatches=max(n, default=0), checker="PASS" if good else "FAIL", log=rel(l)))
    return write("matmul_negative.csv", rows) and ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selftest", "checktest", "functional", "measure", "collect", "build-monitor"])
    ap.add_argument("--dims", default="16,32,64,128")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--no-monitor", action="store_true", help="functional 時不跑 monitor 版")
    o = ap.parse_args(); dims = [int(x) for x in o.dims.split(",")]
    # verilator、make 與 RISC-V 工具都由 env.sh 設定
    env = subprocess.run(["bash", "-c", f'source "{GEM}/env.sh" && env -0'], capture_output=True, check=True, env={**os.environ, "AE_SET": "scale"}).stdout
    os.environ.update(dict(x.split("=", 1) for x in env.decode().split("\0") if "=" in x))
    if o.mode == "selftest": good = selftest(o.jobs)
    elif o.mode == "checktest": good = checktest()
    elif o.mode == "functional": good = functional(dims, o.jobs, not o.no_monitor)
    elif o.mode == "build-monitor":
        for d in dims: build_monitor("scale", d)
        good = True
    elif o.mode == "measure":
        frozen()
        for d in dims: build_monitor("scale", d)
        pool(plan(dims), o.jobs)
        good = collect()
    else: good = collect()
    sys.exit(not good)
