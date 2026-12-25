#!/usr/bin/env python3
"""編譯並執行卷積量測。需要 numpy：用 .work/onnxim/venv/bin/python。log、資料、ELF、加了 monitor 的模擬器都在 .work/p5a/conv/。

用法：conv_run.py functional [-j 平行數] [組:陣列:比對方式…]   功能測試與 negative test，寫 conv_functional.csv。cycle 數不印，寫進 log 之前就遮掉
                                                          例如 p3:16:cpu scale:64:host；預設是 P3 的 16、32，兩種比對方式都跑
      conv_run.py measure [-j 平行數] [陣列…]    正式量測，寫 conv_measurements.csv 並和 conv_predictions.csv 比較（條件見 project-plan.md §3.2）。跑過而且 PASS 的 log 會沿用
      conv_run.py collect                        只由現有的 log 重寫 conv_measurements.csv
      conv_run.py build-monitor 組:陣列…         只建加了 conv_monitor.sv 的模擬器。前兩個模式需要時會自動建
      conv_run.py selftest                       用假的 log 與 accumulator 內容測試比對與彙整：每種錯誤都要判 FAIL。不需要模擬器
前置條件：../gemmini/build_sim.sh 建好的模擬器（P5a 的四種陣列要加 AE_SET=scale）。
比對方式：cpu 由 Rocket 逐元素比對；host 由 monitor 交出 accumulator 的內容，在這裡逐元素比對。正式量測用 host，原因見 conv_bench.c。
結束碼 0：functional 是正常的測試都 PASS、植入的錯誤都被抓到；measure、collect 是全部案例都符合條件。
"""
import csv, hashlib, os, re, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys; sys.dont_write_bytecode = True  # noqa: E702
from conv_cases import BY_NAME, CASES, DIMS, SMALL, commands, up

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = ROOT / ".work/p5a/conv"
GEMMINI = HERE.parent / "gemmini"
GW = Path(os.environ.get("AE_GEMMINI_WORK", ROOT / ".work/gemmini"))
SETS = {"p3": ("chipyard", "ArchExploreGemmini", 64), "scale": ("chipyard-big", "ArchExploreScale", 512)}       # (chipyard 目錄, config 名稱, accumulator KiB)
LIMIT = 10                                          # %，project-plan.md §3.2：卷積只算運算，每個案例
RUNS = ("run1", "run2")
INJECT = {1: "期望值改錯 1 bit", 2: "stride 給錯", 3: "padding 給錯，影像偏一行", 4: "漏算 kernel 的最後一個位置", 5: "量測時漏發運算", 6: "對照組：同樣分兩次算，但沒有漏",
          7: "量測時夾帶一筆和運算重疊的寫回"}
OK_INJECT = (0, 6)                                  # 必須 PASS 的；其他是 negative test
CYCLES = r"\b(T1|ex|loop_to_lastacc|req_to_lastacc|tagq_full)=\d+"          # functional 模式要遮掉的欄位


# ---------- 模擬器 ----------
def bank_rows(rtl, dim): return SETS[rtl][2] * 1024 // (4 * dim) // 2


def simulator(rtl, dim, monitor):
    if monitor: return WORK / f"monitor/simulator_{rtl}{dim}"
    return GW / SETS[rtl][0] / f"sims/verilator/simulator-chipyard.harness-{SETS[rtl][1]}{dim}Config"


def build_monitor(rtl, dim):
    """用和原模擬器相同的 Verilator 參數重建，只多加 conv_monitor.sv。monitor 或 RTL 沒變就不重建。做法同 ../onnxim/rtl_monitor/run_monitor.py。"""
    exe = simulator(rtl, dim, True); exe.parent.mkdir(parents=True, exist_ok=True)
    n, sv, stamp = f"chipyard.harness.TestHarness.{SETS[rtl][1]}{dim}Config", HERE / "conv_monitor.sv", exe.with_suffix(".sha")
    ver = GW / SETS[rtl][0] / f"sims/verilator/generated-src/{n}/{n}/VTestDriver__verFiles.dat"
    now = hashlib.sha256(sv.read_bytes() + str(ver.stat().st_mtime_ns).encode()).hexdigest()
    if exe.exists() and stamp.exists() and stamp.read_text() == now: return
    s = next(x for x in ver.read_text().splitlines() if x.startswith("C "))
    s = s[s.index('"') + 1:s.rindex('"')]
    s = re.sub(r"-CFLAGS\s+(.*?-DVERILATOR)", lambda m: "-CFLAGS " + shlex.quote(m[1]), s, count=1)       # Verilator 記錄命令列時去掉了這兩個參數的引號
    s = re.sub(r"-LDFLAGS\s+(.*?-ldramsim)", lambda m: "-LDFLAGS " + shlex.quote(m[1]), s, count=1)
    obj = WORK / f"monitor/obj_{rtl}{dim}"; obj.mkdir(exist_ok=True)
    s = re.sub(r"-Mdir \S+", f"-Mdir {obj}", re.sub(r"-o \S+", f"-o {exe}", s))
    t = time.time()
    with (WORK / f"monitor/build_{rtl}{dim}.log").open("w") as f:
        subprocess.run(["verilator", *shlex.split(s), f"+define+AE_DIM={dim}", f"+define+AE_ACC_BANK_ROWS={bank_rows(rtl, dim)}", str(sv)], check=True, stdout=f, stderr=f)
        subprocess.run(["make", "-j2", "-C", str(obj), "-f", "VTestDriver.mk"], check=True, stdout=f, stderr=f)
    stamp.write_text(now)
    print(f"monitor 模擬器 {rtl} {dim}x{dim}：{time.time() - t:.0f} 秒", flush=True)


# ---------- 執行 ----------
def source_id(name, dim, rtl="scale", inject=0):
    """這個工作的程式、資料與 monitor 的識別碼，寫進 log。彙整與沿用 log 時必須和現在的相同，避免把舊版程式的結果當成現在的。"""
    from conv_data import generate
    c, tag = BY_NAME[name], {"p3": "dim", "scale": "scale_dim"}[rtl]
    fs = [HERE / "conv_bench.c", HERE / "conv_monitor.sv", GEMMINI / "build_test.sh", GEMMINI / "include/ae_check_params.h",
          GW / SETS[rtl][0] / f"generators/gemmini/software/gemmini-rocc-tests/include/gemmini_params_{tag}{dim}.h",
          *(generate(c, WORK / "data") / f"{x}.bin" for x in ("in", "w", "bias", "gold"))]
    return hashlib.sha256(f"{c} {dim} {rtl} {inject}".encode() + b"".join(hashlib.sha256(f.read_bytes()).digest() for f in fs)).hexdigest()[:12]


def current(text, name, dim, rtl="scale", inject=0):
    return text.rstrip().endswith(f" src={source_id(name, dim, rtl, inject)}")


def result_in(dump, c, dim):
    """monitor 輸出的 accumulator（每行一列，最左邊是最後一個元素）→ [像素][輸出 channel] 的 int32。"""
    import numpy as np
    raw = dump.read_text().split()
    acc = np.frombuffer(bytes.fromhex("".join(raw)), ">i4").reshape(len(raw), dim)[:, ::-1]
    n = c.R * c.W
    return np.concatenate([acc[b * n:(b + 1) * n] for b in range(up(c.M, dim))], axis=1)[:, :c.M]


def mismatches(dump, data, c, dim, inject=0):
    import numpy as np
    gold = np.fromfile(data / "gold.bin", "<i4").reshape(c.R * c.W, c.M)
    if inject == 1: gold[len(gold) // 2, c.M // 2] ^= 1
    return int((result_in(dump, c, dim) != gold).sum())


def build_elf(name, dim, tag, rtl="scale", inject=0, check="host", hide=False):
    """編譯量測程式。回傳（ELF、log 路徑、編譯失敗時的訊息）。"""
    from conv_data import generate
    c, host = BY_NAME[name], check == "host"
    data = generate(c, WORK / "data")
    base = f"{rtl}{dim}_{name}_{check}" + (f"_inj{inject}" if inject else "")
    elf, log = WORK / "elf" / tag / base, WORK / "logs" / tag / f"{base}.log"
    for p in (elf, log): p.parent.mkdir(parents=True, exist_ok=True)
    defs = dict(CC=c.C, CM=c.M, CK=c.k, CS=c.s, CP=c.p, HR=c.Hr, HC=c.Hc, OR=c.R, OC=c.W, DS=c.ds, INJECT=inject, HOST_CHECK=int(host), HIDE_CYCLES=int(hide), DATA_DIR=f'"{data}"')
    b = subprocess.run([GEMMINI / "build_test.sh", str(dim), HERE / "conv_bench.c", elf, "--", *(f"-D{k}={v}" for k, v in defs.items())], env={**os.environ, "AE_SET": rtl}, capture_output=True, text=True)
    return elf, log, "編譯失敗\n" + b.stdout + b.stderr if b.returncode else ""


def run(name, dim, tag, rtl="scale", inject=0, check="host", hide=False, timeout=7200):
    """跑一次，回傳 log 路徑。"""
    host = check == "host"
    elf, log, err = build_elf(name, dim, tag, rtl, inject, check, hide)
    dump, t = log.with_suffix(".acc"), time.time()
    for p in (log, dump): p.unlink(missing_ok=True)            # 前一次的 log 與 accumulator 內容不能留下來
    if err: log.write_text(err); return log
    r = subprocess.run(["timeout", str(timeout), simulator(rtl, dim, host), "+permissive", "+dramsim", f"+dramsim_ini_dir={GW / SETS[rtl][0]}/generators/testchipip/src/main/resources/dramsim2_ini",
                        "+max-cycles=400000000", f"+loadmem={elf}", *([f"+accdump={dump}"] if host else []), "+permissive-off", str(elf)],
                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return finish(log, r.stdout.decode(errors="replace"), r.returncode, time.time() - t, name, dim, rtl, inject, check, hide)


def finish(log, text, rc, wall, name, dim, rtl="scale", inject=0, check="host", hide=False, src=None):
    """比對 accumulator 的內容，寫出 log。最後一行是 [conv_run]：結束碼、案例，host 比對時還有不符的元素數。
    src 是編譯當時的 source_id()，不給就用現在的。"""
    from conv_data import generate
    c, dump = BY_NAME[name], log.with_suffix(".acc")
    data = generate(c, WORK / "data")
    if hide: text = re.sub(CYCLES, r"\1=hidden", text)
    bad = f" mismatches={mismatches(dump, data, c, dim, inject)}/{c.R * c.W * c.M}" if dump.exists() else ""
    if bad.startswith(" mismatches=0/") or inject: dump.unlink(missing_ok=True)
    log.write_text(text + f"\n[conv_run] rc={rc} case={name} dim={dim} rtl={rtl} inject={inject} check={check}{bad} wall={wall:.0f}s src={src or source_id(name, dim, rtl, inject)}\n")
    return log


def verdict(text, c, dim, inject=0, check="host"):
    """由 log 判斷。正常的測試回傳 PASS 或原因；negative test 只有「因為元素比對不符而 FAIL」才回傳 caught。"""
    n = c.R * c.W * c.M
    m = re.search(rf"^\[conv_run\] rc=(\d+) case={c.name} dim={dim} rtl=\w+ inject={inject} check={check}(?: mismatches=(\d+)/(\d+))?", text, re.M)
    if not m: return "FAIL: 沒有跑完或案例不符"
    if check == "host":
        got, idle = re.search(rf"^AE DIM={dim} inject={inject} idle=(\d)", text, re.M), None
        if not got or m[1] != "0": return f"FAIL: 程式沒有正常結束（結束碼 {m[1]}）"
        if m[2] is None or int(m[3]) != n: return "FAIL: 沒有比對結果，或比對的元素數不對"
        bad, idle = [int(m[2])], got[1] == "1"
        ops = up(c.M, dim) * c.k * up(c.k, c.pixels(dim)) * up(c.C, dim) * len(commands(dim, c.W, c.R))
        done = re.search(r"^CONV .*computes=(\d+)", text, re.M)
        if inject in (*OK_INJECT, 7) and (not done or int(done[1]) != ops): return f"FAIL: 運算指令數 {done and done[1]}，應為 {ops}"
    else:
        head = f"AE conv C={c.C} M={c.M} k={c.k} s={c.s} p={c.p} in={c.Hr}x{c.Hc} out={c.R}x{c.W} DIM={dim} inject={inject}"
        got = [(k, int(a), int(b)) for k, a, b in re.findall(r"^AE (load\+run|run rep=\d) \w+ mismatches=(\d+)/(\d+)", text, re.M)]
        if head not in text or len(got) != (1 if inject in (4, 6) else 3) or any(b != n for *_, b in got): return "FAIL: 沒有跑完，或比對的元素數不對"
        bad = [a for k, a, _ in got if not (inject == 5 and k == "load+run")]                  # 5 只在量測時漏發，載入那次應該是對的
        idle = "AE memory_idle PASS" in text
        if (m[1] == "0") != ("\nAE result PASS" in text) or (m[1] == "0") != (not any(bad)): return "FAIL: 結束碼和比對結果不一致"
    if inject == 7: return "caught" if not any(bad) and not idle else "FAIL: 沒有抓到植入的錯誤"      # 結果正確，只能由記憶體搬移的檢查抓到
    if inject not in OK_INJECT: return "caught" if all(bad) and (inject != 1 or set(bad) == {1}) else "FAIL: 沒有抓到植入的錯誤"
    if any(bad): return f"FAIL: {max(bad)}/{n} 個元素不符"
    return "PASS" if idle or inject == 6 else "FAIL: 量測期間有記憶體搬移"


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)


def functional_points(rtls):
    # 每種錯誤各挑幾個案例。1x1 沒有 padding，也只有一個 kernel 位置，所以 3、4 不適用
    neg = {1: ("fn_3x3", "fn_1x1"), 2: ("fn_3x3s2", "fn_3x3", "fn_1x1s2"), 3: ("fn_7x7s2", "fn_3x3"), 4: ("fn_7x7s2", "fn_3x3", "fn_3x3s2"), 5: ("fn_3x3", "fn_1x1"), 6: ("fn_7x7s2", "fn_3x3", "fn_3x3s2")}
    pts = [(*x, c.name, 0) for x in rtls for c in SMALL] + [(*x, n, i) for x in rtls for i, ns in neg.items() for n in ns]
    return pts + [(*x, n, 7) for x in rtls if x[2] == "host" for n in ("fn_3x3", "fn_1x1")]                # 正式量測用 host 比對，只測這一種


def functional(jobs, rtls, execute=run):
    """execute：取得一個點的 log 的函式。預設是執行模擬；run_all.py collect 換成讀已有的 log。"""
    from conv_data import generate
    if execute is run:
        for r, d, k in rtls:
            if k == "host": build_monitor(r, d)
    for c in SMALL: generate(c, WORK / "data")

    def one(p):
        r, d, k, n, i = p
        log = execute(n, d, "functional", r, i, k, hide=True)
        text = log.read_text(errors="replace") if log.exists() else ""
        assert not re.search(CYCLES, text)
        v = verdict(text, BY_NAME[n], d, i, k)
        if not v.startswith("FAIL") and not current(text, n, d, r, i): v = "FAIL: log 是舊版程式跑的"
        row = dict(case=n, array_dim=d, rtl=r, compared_by=k, injected_error=INJECT.get(i, ""), result=v, checker="PASS" if v == ("PASS" if i in OK_INJECT else "caught") else "FAIL", log=str(log.relative_to(ROOT)))
        print(f"{row['checker']}  {r} {d}x{d} {k} {n} {row['injected_error']} -> {v}", flush=True)
        return row
    with ThreadPoolExecutor(jobs) as ex: rows = list(ex.map(one, functional_points(rtls)))
    f, done = HERE / "conv_functional.csv", {(r, str(d), k) for r, d, k in rtls}
    old = [r for r in csv.DictReader(f.open()) if (r["rtl"], r["array_dim"], r["compared_by"]) not in done] if f.exists() else []
    write(f, sorted(old + rows, key=lambda r: (r["rtl"], int(r["array_dim"]), r["compared_by"])))
    return all(r["checker"] == "PASS" for r in rows)


# ---------- 正式量測 ----------
def measure(jobs, dims):
    from conv_data import generate
    predictions()                                    # 預測沒有固定，或被改過，就不量
    for d in dims: build_monitor("scale", d)
    for c in CASES: generate(c, WORK / "data")

    def one(a):
        c, d, t = a
        log = WORK / "logs" / t / f"scale{d}_{c.name}_host.log"
        if not (log.exists() and verdict(old := log.read_text(errors="replace"), c, d) == "PASS" and current(old, c.name, d)): log = run(c.name, d, t)
        text = log.read_text(errors="replace")
        print(verdict(text, c, d), c.name, d, t, text.rsplit("wall=", 1)[-1].strip(), flush=True)
    with ThreadPoolExecutor(jobs) as ex: list(ex.map(one, [(c, d, t) for d in dims for c in CASES for t in RUNS]))
    return collect()


def read_point(c, d, logs=None):
    """一個（案例、陣列）的兩份 log → 一列結果。任何一份沒通過，就沒有 cycle 數。"""
    logs, got, bad, first = logs or WORK / "logs", [], [], ""
    for t in RUNS:
        f = logs / t / f"scale{d}_{c.name}_host.log"
        if not f.exists(): bad.append(f"沒有 log：{t}/{f.name}"); continue
        text = f.read_text(errors="replace"); first = first or str(f.resolve().relative_to(ROOT))
        v = verdict(text, c, d)
        if v == "PASS" and not current(text, c.name, d): v = "FAIL: log 是舊版程式跑的"
        num = {k: int(x) for k, x in re.findall(r"\b(\w+)=(\d+)\b", " ".join(re.findall(r"^(?:AE|CONV) .*", text, re.M)))}
        if v != "PASS" or not {"T1", "ex", "loop_to_lastacc", "reqs", "tagq_full"} <= set(num): bad.append(v if v != "PASS" else "沒有 cycle 數"); continue
        got.append((num["T1"], num["ex"], num["loop_to_lastacc"], num["reqs"] - num["computes"] - 1, num["tagq_full"]))
    keys = ("T1_cycles", "T1_ex_busy_cycles", "loop_to_lastacc_cycles", "split_requests", "tagq_full_cycles")
    row = dict(case=c.name, array_dim=d, **dict.fromkeys(keys, ""), runs_identical="", checker="PASS", log=first)
    if bad: return {**row, "checker": "FAIL: " + bad[0].removeprefix("FAIL: ")}
    if got[0] != got[1]: return {**row, "runs_identical": "no", "checker": "FAIL: 重跑的 cycle 數不同"}
    return {**row, **dict(zip(keys, got[0])), "runs_identical": "yes"}


def predictions():
    f = HERE / "conv_predictions.csv"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == (HERE / "conv_predictions.sha256").read_text().split()[0], "conv_predictions.csv 和量測前記下的 SHA-256 不同"
    return {(r["case"], int(r["array_dim"])): r for r in csv.DictReader(f.open())}


def compare(r, estimate):
    """在一列量測結果加上推估值、誤差與是否符合 §3.2 的條件。"""
    t = r["T1_cycles"]
    return {**r, "gemmini_estimate_cycles": estimate, "estimate_error_pct": f"{100 * (estimate / t - 1):.2f}" if t else "",
            "estimate_check": "" if not t else "PASS" if 100 * abs(estimate - t) <= LIMIT * t else "FAIL"}


def collect():
    pred = predictions()
    rows = [compare(read_point(c, d), int(pred[c.name, d]["gemmini_estimate_cycles"])) for c in CASES for d in DIMS]
    write(HERE / "conv_measurements.csv", rows)
    ok = sum(r["checker"] == "PASS" and r["estimate_check"] == "PASS" for r in rows)
    print(f"比對與重跑都通過 {sum(r['checker'] == 'PASS' for r in rows)}/{len(rows)}；推估誤差 {LIMIT}% 以內 {ok}/{len(rows)}：{'PASS' if ok == len(rows) else 'FAIL'}")
    return ok == len(rows)


def selftest():
    import tempfile
    import numpy as np
    from conv_data import generate
    c, d, ok = CASES[0], 128, True
    n, ops = c.R * c.W * c.M, up(c.M, d) * c.k * up(c.k, c.pixels(d)) * up(c.C, d) * len(commands(d, c.W, c.R))
    good = (f"AE DIM={d} inject=0 idle=1 T1=1000 ex=990\nCONV loop_to_lastacc=995 req_to_lastacc=980 computes={ops} reqs={ops + 1} tagq_full=0\n[conv_run] rc=0 case={c.name} dim={d} rtl=scale inject=0 check=host mismatches=0/{n} wall=1s src={source_id(c.name, d)}\n")
    # (名稱, 只改 run2 的文字, 推估值, checker 應為, estimate_check 應為)
    tests = [("全部正確", None, 1000, "PASS", "PASS"), ("推估多 10%", None, 1100, "PASS", "PASS"), ("推估多 11%", None, 1110, "PASS", "FAIL"), ("推估少 11%", None, 890, "PASS", "FAIL"),
             ("有元素不符", ("mismatches=0", "mismatches=3"), 1000, "FAIL", ""), ("沒有比對結果", (f" mismatches=0/{n}", ""), 1000, "FAIL", ""), ("比對的元素數不對", (f"/{n}", "/1"), 1000, "FAIL", ""),
             ("量測期間有記憶體搬移", ("idle=1", "idle=0"), 1000, "FAIL", ""), ("運算指令數不對", (f"computes={ops}", f"computes={ops - 1}"), 1000, "FAIL", ""), ("沒有 monitor 的輸出", ("CONV", "XXXX"), 1000, "FAIL", ""),
             ("重跑的 cycle 數不同", ("T1=1000", "T1=1001"), 1000, "FAIL", ""), ("程式沒有正常結束", ("rc=0", "rc=1"), 1000, "FAIL", ""), ("陣列大小不符", (f"DIM={d}", "DIM=64"), 1000, "FAIL", ""), ("少一份 log", "missing", 1000, "FAIL", ""),
             ("log 是舊版程式跑的", ("src=", "src=0"), 1000, "FAIL", ""), ("log 沒有記錄程式版本", (" src=", " xxx="), 1000, "FAIL", "")]
    WORK.mkdir(parents=True, exist_ok=True)
    for name, edit, est, want, want_est in tests:
        with tempfile.TemporaryDirectory(dir=WORK) as top:
            for t in RUNS:
                if edit == "missing" and t == "run2": continue
                f = Path(top) / t / f"scale{d}_{c.name}_host.log"; f.parent.mkdir()
                f.write_text(good.replace(*edit) if edit and t == "run2" else good)
            got = compare(read_point(c, d, Path(top)), est)
        fine = got["checker"].split(":")[0] == want and got["estimate_check"] == want_est and (want == "PASS" or got["T1_cycles"] == "")
        ok &= fine; print("PASS " if fine else "FAIL ", name, "->", got["checker"], "/", got["estimate_check"] or "-")
    # host 端比對：由期望值反推 accumulator 的內容，每個位置改錯一次都要剛好抓到 1 個
    c, d = BY_NAME["fn_3x3s2"], 16
    data = generate(c, WORK / "data"); gold = np.fromfile(data / "gold.bin", "<i4").reshape(-1, c.M)
    acc = np.full((2 * bank_rows("p3", d), d), 0x5a5a5a5a, dtype=np.int64)
    for b in range(up(c.M, d)): acc[b * len(gold):(b + 1) * len(gold), :min(d, c.M - b * d)] = gold[:, b * d:(b + 1) * d]
    with tempfile.TemporaryDirectory(dir=WORK) as top:
        f = Path(top) / "x.acc"
        def bad(a): f.write_text("\n".join("".join(f"{v & 0xffffffff:08x}" for v in row[::-1]) for row in a.tolist())); return mismatches(f, data, c, d)
        first = bad(acc); hits = []
        for px, m in ((0, 0), (0, c.M - 1), (len(gold) - 1, 0), (len(gold) - 1, c.M - 1), (7, 15), (7, 16)):
            a = acc.copy(); a[m // d * len(gold) + px, m % d] ^= 1 << (px % 32); hits.append(bad(a))
        a = acc.copy(); a[2 * bank_rows("p3", d) - 1] ^= 1; unused = bad(a)
    fine = first == 0 and hits == [1] * 6 and unused == 0
    ok &= fine; print("PASS " if fine else "FAIL ", f"host 端比對：正確的內容 {first} 個不符；改錯 6 個位置各抓到 {hits}；沒用到的列不影響")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    jobs = int(a.pop(a.index("-j") + 1)) if "-j" in a else 2
    a = [x for x in a if x != "-j"]
    pt = lambda x: (x.split(":")[0], int(x.split(":")[1]), *x.split(":")[2:])
    if a[:1] == ["functional"]: ok = functional(jobs, [pt(x) for x in a[1:]] or [("p3", d, k) for d in (16, 32) for k in ("cpu", "host")])
    elif a[:1] == ["measure"]: ok = measure(jobs, [int(x) for x in a[1:]] or DIMS)
    elif a[:1] == ["build-monitor"]: [build_monitor(*pt(x)) for x in a[1:]]; ok = True
    elif a == ["collect"]: ok = collect()
    elif a == ["selftest"]: ok = selftest()
    else: sys.exit(__doc__)
    sys.exit(not ok)
