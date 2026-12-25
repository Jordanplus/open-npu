#!/usr/bin/env python3
"""新案例：沒量過的卷積 x 64x64、128x128，先固定 ONNXim 的預測，再量 Gemmini RTL。條件見 project-plan.md §3.4。

用法（依序；都用 .work/p4d/onnxim/venv/bin/python，-j 是同時跑幾個 RTL 模擬，預設 2）。最後加 2 是第二次檢驗（12 個案例），不加是第一次（6 個）：
  holdout.py functional 2 [-j N]   功能測試：逐元素比對，並在每個案例植入錯誤，必須抓到。cycle 數寫進 log 之前就遮掉，也不印
  holdout.py predict 2             校正與功能測試都 PASS、而且還沒有量測的 log 才會跑。寫 holdout2_predictions.csv 與 .sha256；已有檔案時不覆蓋，只確認重算相同
  holdout.py measure 2 [-j N]      預測檔的 SHA-256 相符、已經 commit 而且之後沒有改過才開始。每點量兩遍，寫 holdout2_measurements.csv，並印出是否符合條件
  holdout.py report [2]            用已固定的預測與量測重做判斷，不看目前的模型
  holdout.py selftest              用既有的小案例測試上面三個步驟，不碰新案例，也不寫正式檔案。約 1 分鐘
第一次檢驗（檔名沒有 2）在 2026-12-26 FAIL（9/12），之後修改了模型，所以那 12 點算看過；它的 predict、measure 會因為 patch 和預測時不同而停止，只剩 report 有用。
RTL 模擬器（加了 monitor 的）與量測程式都是 P5a 的，不重建、不修改；log、ELF、輸入資料放 .work/p4d/rtl/。
"""
import csv, hashlib, io, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
from p4d import *  # noqa: E402, F403  必須最先 import
import conv_run as cv  # noqa: E402
from conv_cases import BY_NAME, Case  # noqa: E402

PREDICTIONS, MEASUREMENTS = HERE / "holdout_predictions.csv", HERE / "holdout_measurements.csv"
P5A = cv.WORK
DIMS = (64, 128)
CASES = [Case("p4d_3x3_w20", 128, 256, 3, 1, 1, 16, 20, "沒量過的寬度"),
         Case("p4d_3x3s2_w10", 256, 128, 3, 2, 1, 20, 20, "很窄，stride 2"),
         Case("p4d_5x5_w40", 48, 128, 5, 1, 2, 12, 40, "kernel 合併除不盡；64 不受限、128 受限"),
         Case("p4d_3x3_w65", 64, 128, 3, 1, 1, 14, 65, "64 的第二個指令只有 1 個像素；128 剛好在受限邊緣"),
         Case("p4d_1x1_4x1", 1024, 512, 1, 1, 0, 4, 1, "每塊 weight 4 個極短指令，和 decode 的 attention 相同"),
         Case("p4d_1x1_w40", 512, 256, 1, 1, 0, 10, 40, "1x1 交給 LoopConv")]
# 第二次檢驗，照 project-plan.md §3.4 的表。前 6 個針對第一次的錯誤挑選，後 6 個隨機抽
CASES2 = [Case("p4d2_1x1_5x28", 1024, 256, 1, 1, 0, 5, 28),
          Case("p4d2_3x3_5x14", 256, 256, 3, 1, 1, 5, 14),
          Case("p4d2_3x3s2_10x24", 128, 256, 3, 2, 1, 20, 48),
          Case("p4d2_5x5_15x9", 64, 128, 5, 1, 2, 15, 9),
          Case("p4d2_1x1_4x6", 1024, 512, 1, 1, 0, 4, 6),
          Case("p4d2_3x3_13x18", 128, 256, 3, 1, 1, 13, 18),
          Case("p4d2_rand1", 128, 96, 5, 1, 2, 6, 40),
          Case("p4d2_rand2", 96, 128, 5, 2, 2, 30, 28),
          Case("p4d2_rand3", 256, 48, 3, 1, 1, 28, 12),
          Case("p4d2_rand4", 64, 128, 5, 1, 2, 14, 11),
          Case("p4d2_rand5", 128, 48, 3, 2, 1, 38, 20),
          Case("p4d2_rand6", 384, 64, 3, 1, 1, 16, 33)]
BY_NAME.update({c.name: c for c in CASES + CASES2})
# 每個案例植入的錯誤，編號見 conv_run.py 的 INJECT。6 是 4 的對照組，必須 PASS
NEGATIVE = [("p4d_3x3_w20", 3), ("p4d_3x3s2_w10", 2), ("p4d_5x5_w40", 4), ("p4d_5x5_w40", 6), ("p4d_3x3_w65", 5), ("p4d_1x1_4x1", 5), ("p4d_1x1_w40", 1)]
NEGATIVE2 = [("p4d2_1x1_5x28", 1), ("p4d2_3x3_5x14", 3), ("p4d2_3x3s2_10x24", 2), ("p4d2_5x5_15x9", 4), ("p4d2_5x5_15x9", 6), ("p4d2_1x1_4x6", 5), ("p4d2_3x3_13x18", 7),
             ("p4d2_rand1", 3), ("p4d2_rand2", 2), ("p4d2_rand3", 7), ("p4d2_rand4", 1), ("p4d2_rand5", 4), ("p4d2_rand5", 6), ("p4d2_rand6", 5)]
ROUNDS = {1: (CASES, NEGATIVE, PREDICTIONS, MEASUREMENTS), 2: (CASES2, NEGATIVE2, HERE / "holdout2_predictions.csv", HERE / "holdout2_measurements.csv")}
FIELDS = ["case", "array_dim", "C", "M", "kernel", "stride", "pad", "in_rows", "in_cols", "out_rows", "out_cols", "macs", "pixels_per_weight_load", "tag_queue_entries", "cycles", "max_in_flight", "speedup_from_64", "patch_sha256"]
MEASURED = ["case", "array_dim", "t1_cycles", "loop_to_lastacc_cycles", "tagq_full_cycles", "runs_identical", "checker", "log"]
patch_sha = lambda: hashlib.sha256(Path(NEW).read_bytes()).hexdigest()
read = lambda p: list(csv.DictReader(p.open()))


def use_rtl(dims=DIMS):
    """conv_run.py 的產物改放 .work/p4d/rtl，模擬器用 P5a 建好的。版本不符就停止：這裡不重建 P5a 的模擬器。"""
    cv.WORK = WORK / "rtl"; cv.WORK.mkdir(parents=True, exist_ok=True)
    if not (link := cv.WORK / "monitor").exists(): link.symlink_to(os.path.relpath(P5A / "monitor", cv.WORK))
    for d in dims:
        n = f"chipyard.harness.TestHarness.{cv.SETS['scale'][1]}{d}Config"
        built = cv.GW / cv.SETS["scale"][0] / f"sims/verilator/generated-src/{n}/{n}/VTestDriver__verFiles.dat"
        want = hashlib.sha256((cv.HERE / "conv_monitor.sv").read_bytes() + str(built.stat().st_mtime_ns).encode()).hexdigest()
        if cv.simulator("scale", d, True).with_suffix(".sha").read_text() != want: sys.exit(f"P5a 的 {d}x{d} monitor 模擬器和現在的 RTL 不符")


def generate(cases):
    from conv_data import generate as g
    for c in cases:
        for d in DIMS: assert not c.problems(d), (c.name, d, c.problems(d))
        g(c, cv.WORK / "data")


# ---------- 1. 功能測試 ----------
def functional_result(c, d, inject=0):
    log = cv.WORK / f"logs/functional/scale{d}_{c.name}_host{f'_inj{inject}' if inject else ''}.log"
    if not log.exists(): return "FAIL: 還沒有跑"
    text = log.read_text(errors="replace")
    if cv.re.search(cv.CYCLES, text): return "FAIL: log 裡有 cycle 數"
    return cv.verdict(text, c, d, inject) if cv.current(text, c.name, d, inject=inject) else "FAIL: log 是舊版程式跑的"


def functional(cases, dims=DIMS, jobs=2, inject=0):
    use_rtl(dims); generate(cases)

    def one(a):
        c, d = a
        if functional_result(c, d, inject).startswith("FAIL"): cv.run(c.name, d, "functional", inject=inject, hide=True)
        v = functional_result(c, d, inject); print(v, c.name, f"{d}x{d}", cv.INJECT.get(inject, ""), flush=True)
        return v
    with ThreadPoolExecutor(jobs) as ex: return list(ex.map(one, [(c, d) for c in cases for d in dims]))


def functional_problems(cases, negative):
    """功能測試還沒通過的項目：正常的要 PASS，植入的錯誤要抓到。"""
    return [f"{n} {d}x{d} {cv.INJECT.get(i, '')} 功能測試 {v}" for n, i in [(c.name, 0) for c in cases] + negative for d in DIMS
            if (v := functional_result(BY_NAME[n], d, i)) != ("PASS" if i in cv.OK_INJECT else "caught")]


# ---------- 2. 預測 ----------
def calibrated():
    """校正的兩個 CSV 都要完整，而且全部 PASS。"""
    e = []
    for f, key, count in ((HERE / "unchanged.csv", "source_file", {"rtl-scale/conv_predictions.csv": 176, "rtl-scale/matmul_predictions.csv": 36, "onnxim/results.csv": 6}),
                          (HERE / "calibration.csv", "source", {"conv": 44, "wide": 4, "matmul": 36, "p4b": 1, "arrays": 11, "seen": 12})):
        rows = read(f) if f.exists() else []
        got = {k: sum(r[key] == k and r["checker"] == "PASS" for r in rows) for k in count}
        if got != count or len(rows) != sum(count.values()): e.append(f"{f.name}：PASS 的列數 {got}，應為 {count}")
    return e


def predict(cases, out):
    lib.stage()
    keys = [(c, d) for c in cases for d in DIMS]
    with ThreadPoolExecutor(4) as ex: got = dict(zip(keys, ex.map(lambda k: conv_cycles(*k), keys)))
    if bad := [(c.name, d, r["errors"]) for (c, d), r in got.items() if r["errors"]]: sys.exit(f"FAIL：模擬沒有通過檢查，沒有寫預測：{bad}")
    rows = [dict(case=c.name, array_dim=d, C=c.C, M=c.M, kernel=c.k, stride=c.s, pad=c.p, in_rows=c.Hr, in_cols=c.Hc, out_rows=c.R, out_cols=c.W, macs=c.macs, pixels_per_weight_load=c.pixels(d),
                 tag_queue_entries=Q_GEMMINI, cycles=r["cycles"], max_in_flight=r["max_in_flight"], speedup_from_64=f"{got[c, 64]['cycles'] / r['cycles']:.4f}" if d == 128 else "", patch_sha256=patch_sha()) for (c, d), r in got.items()]
    f = io.StringIO(); w = csv.DictWriter(f, FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    if out.exists():
        same = out.read_text() == f.getvalue() and bool(predictions(out))
        print("PASS  和已固定的預測相同" if same else "FAIL  和已固定的預測不同，沒有覆蓋"); return same
    out.write_text(f.getvalue()); h = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(f"{h}  {out.name}\n"); print("預測已固定，SHA-256", h)
    return True


def measured(cases):
    """這些案例已有的量測 log。"""
    return [f for c in cases for t in cv.RUNS for f in (cv.WORK / "logs" / t).glob(f"scale*_{c.name}_host.log")]


def predictions(path=PREDICTIONS, current=True):
    """讀預測。內容和記下的 SHA-256 不同就停止；current：預測之後 patch 改過也停止。"""
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]: sys.exit(f"FAIL：{path.name} 和量測前記下的 SHA-256 不同")
    rows = read(path)
    if current and {r["patch_sha256"] for r in rows} != {patch_sha()}: sys.exit("FAIL：預測之後 patch 改過")
    return rows


def committed(path):
    """預測檔要已經 commit，而且現在的內容和 HEAD 相同，否則停止。印出 commit，證明預測早於量測。"""
    git = lambda *a: subprocess.run(["git", "-C", path.parent, *a], capture_output=True)
    head = git("show", f"HEAD:./{path.name}")
    if head.returncode or head.stdout != path.read_bytes(): sys.exit(f"FAIL：{path.name} 還沒有 commit，或 commit 之後改過")
    print("預測的 commit：", git("log", "-1", "--format=%H %cI", "--", path.name).stdout.decode().strip(), flush=True)


# ---------- 3. 量測 ----------
def measure(cases, pred, out, jobs=2):
    """pred：已核對過的預測。跑過而且 PASS 的 log 會沿用。"""
    assert [(r["case"], int(r["array_dim"])) for r in pred] == [(c.name, d) for c in cases for d in DIMS]

    def one(a):
        c, d, t = a
        log = cv.WORK / "logs" / t / f"scale{d}_{c.name}_host.log"
        if not (log.exists() and cv.verdict(old := log.read_text(errors="replace"), c, d) == "PASS" and cv.current(old, c.name, d)): cv.run(c.name, d, t)
        print(cv.verdict(log.read_text(errors="replace"), c, d), c.name, f"{d}x{d}", t, flush=True)
    with ThreadPoolExecutor(jobs) as ex: list(ex.map(one, [(c, d, t) for d in DIMS for c in cases for t in cv.RUNS]))
    rows = [{**(r := cv.read_point(c, d)), "t1_cycles": r["T1_cycles"]} for c in cases for d in DIMS]
    write_csv(out, [{k: r[k] for k in MEASURED} for r in rows], MEASURED)
    return read(out)


def compare(pred, meas):
    """預測對照量測，格式同 calibration.csv。"""
    at = {(r["case"], r["array_dim"]): r for r in meas}
    out = []
    for p in pred:
        m = at.get((p["case"], p["array_dim"]), dict(checker="FAIL: 沒有量測", t1_cycles="", loop_to_lastacc_cycles="", runs_identical="", log=""))
        e = [] if m["checker"] == "PASS" and m["runs_identical"] == "yes" else [f"RTL：{m['checker']}"]
        out.append(dict(source="holdout", case=p["case"], array_dim=int(p["array_dim"]), tag_queue_entries=int(p["tag_queue_entries"]), merge_rows=0, cycles=int(p["cycles"]), t1_cycles=int(m["t1_cycles"] or 0) or None, limit_pct=LIMIT,
                        speedup_limit=True, max_in_flight=int(p["max_in_flight"]), offset_cycles=int(m["loop_to_lastacc_cycles"]) - int(p["cycles"]) if m["loop_to_lastacc_cycles"] else "", errors=e, log=m["log"]))
    return judge(out)


def report(rows):
    for r in rows: print(f"{r['case']:16}{r['array_dim']:4}  預測 {r['cycles']}  RTL T1 {r['t1_cycles']}  誤差 {r.get('error_pct', '-')}%  加速比誤差 {r.get('speedup_error_pct', '-')}%  RTL 減公式 {r['offset_cycles']}  {r['checker']}")
    if x := [r["offset_cycles"] for r in rows if (r["case"], r["array_dim"]) == ("p4d_3x3_w20", 64) and r["offset_cycles"] != ""]:
        print("每個指令多佔的 1 cycle：" + ("新案例也支持這 1 cycle" if 0 <= x[0] <= 200 else "只由 44 點得到") + f"（p4d_3x3_w20 在 64x64，RTL 減公式 {x[0]} cycles）")
    ok = all(r["checker"] == "PASS" for r in rows); print("PASS" if ok else "FAIL：不可以掃描，見 project-plan.md §3.4"); return ok


# ---------- 自我測試 ----------
def selftest(jobs):
    ok = True

    def expect(what, good):
        nonlocal ok; ok &= bool(good); print("PASS " if good else "FAIL ", what, flush=True)

    def stops(f):
        try: f()
        except SystemExit as e: return "FAIL" in str(e)
        return False
    print("功能測試：既有的小案例，64x64")
    small = [BY_NAME[n] for n in ("fn_tiny", "fn_1x1", "fn_3x3s2")]
    expect("3 個小案例逐元素比對相符，log 沒有 cycle 數", functional(small, (64,), jobs) == ["PASS"] * 3)
    expect("期望值改錯 1 bit 時抓得到", functional([BY_NAME["fn_1x1"]], (64,), 1, inject=1) == ["caught"])
    print("預測：P5a 量過的案例，加上一個寬度 1 的小案例")
    old = [BY_NAME["r50_l4_3x3"], BY_NAME["r50_l3_1x1"]]
    known = {(r["case"], r["array_dim"]): r for r in read(HERE / "calibration.csv") if r["source"] == "conv"}
    with tempfile.TemporaryDirectory(dir=WORK) as top:
        f, g, m = (Path(top) / x for x in ("p.csv", "narrow.csv", "m.csv"))
        predict(old, f); before = f.read_bytes(); pred = predictions(f)
        expect("4 個預測和 calibration.csv 相同", len(pred) == 4 and all(r["cycles"] == known[r["case"], r["array_dim"]]["cycles"] for r in pred))
        expect("寬度 1 的 1x1 卷積也能預測", predict([Case("selftest_1x1_3x1", 256, 64, 1, 1, 0, 3, 1)], g))
        expect("48 個輸出 channel（不是 32 的倍數）也能預測", predict([Case("selftest_3x3_m48", 64, 48, 3, 1, 1, 9, 11)], Path(top) / "m48.csv"))
        expect("重跑相同，不覆蓋", predict(old, f) and f.read_bytes() == before)
        expect("案例不同時判 FAIL，不覆蓋", not predict(old[:1], f) and f.read_bytes() == before)
        f.write_bytes(before.replace(pred[0]["cycles"].encode(), str(int(pred[0]["cycles"]) + 1).encode(), 1))
        expect("預測被改過時，SHA-256 不符，停止", stops(lambda: predictions(f)))
        f.write_bytes(before)
        git = lambda *a: subprocess.run(["git", "-C", top, "-c", "user.name=t", "-c", "user.email=t", *a], check=True, capture_output=True)
        git("init"); git("commit", "--allow-empty", "-m", "t"); expect("預測還沒有 commit 時停止", stops(lambda: committed(f)))
        git("add", f.name); git("commit", "-m", "t"); expect("對照組：commit 之後可以量測", not stops(lambda: committed(f)))
        f.write_bytes(before + b"\n"); expect("commit 之後改過時停止", stops(lambda: committed(f)))
        f.write_bytes(before)
        expect("找得到第一次檢驗的 24 個量測 log；功能測試的 log 不算", len(measured(CASES)) == 24 and not measured(small))
        print("量測：讀 P5a 已有的 log，不跑 RTL")
        run, here = cv.run, cv.WORK
        def forbidden(*a, **k): raise AssertionError("自我測試不可以量 RTL")
        cv.run, cv.WORK = forbidden, P5A
        meas = measure(old, pred, m)
        cv.run, cv.WORK = run, here
        p5a = {(r["case"], r["array_dim"]): r for r in read(cv.HERE / "conv_measurements.csv")}
        expect("和 conv_measurements.csv 相同", all((r["t1_cycles"], r["loop_to_lastacc_cycles"], r["tagq_full_cycles"], r["checker"], r["log"]) == tuple(p5a[r["case"], r["array_dim"]][k] for k in ("T1_cycles", "loop_to_lastacc_cycles", "tagq_full_cycles", "checker", "log")) for r in meas))
        verdicts = lambda rows: [r["checker"][:4] for r in compare(pred, rows)]
        edit = lambda i, **k: [{**r, **k} if j == i else r for j, r in enumerate(meas)]
        expect("對照組：預測與量測都 PASS", report(compare(pred, meas)))
        expect("一點的 T1 多 6%：這一點與加速比都 FAIL", verdicts(edit(0, t1_cycles=str(round(int(meas[0]["t1_cycles"]) * 1.06)))) == ["FAIL", "FAIL", "PASS", "PASS"])
        expect("兩遍不同、比對沒過、缺一點，都 FAIL", all(verdicts(x)[i] == "FAIL" for x, i in ((edit(1, runs_identical="no"), 1), (edit(2, checker="FAIL: 3 個元素不符", t1_cycles=""), 2), (meas[:3], 3))))
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    jobs = int(a.pop(a.index("-j") + 1)) if "-j" in a else 2
    a = [x for x in a if x != "-j"]
    cases, negative, pred_file, meas_file = ROUNDS[2 if a[1:] == ["2"] else 1]
    if a[1:] == ["2"] and a[0] != "selftest": a.pop()
    if a == ["functional"]:
        functional(cases, jobs=jobs)
        for n, i in negative: functional([BY_NAME[n]], jobs=jobs, inject=i)
        ok = not (e := functional_problems(cases, negative)); print("PASS" if ok else "FAIL：" + "；".join(e))
    elif a == ["predict"]:
        use_rtl()
        if e := calibrated() + functional_problems(cases, negative): sys.exit("FAIL：還不能預測：" + "；".join(e))
        if not pred_file.exists() and measured(cases): sys.exit("FAIL：已經有量測的 log，不能再寫預測")
        ok = predict(cases, pred_file)
    elif a == ["measure"]:
        pred = predictions(pred_file); committed(pred_file); use_rtl(); generate(cases)
        ok = report(compare(pred, measure(cases, pred, meas_file, jobs)))
    elif a == ["report"]: ok = report(compare(predictions(pred_file, current=False), read(meas_file)))
    elif a == ["selftest"]: ok = selftest(jobs)
    else: sys.exit(__doc__)
    sys.exit(not ok)
