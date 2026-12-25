#!/usr/bin/env python3
"""校正：加了 tag queue 上限與 LoopConv 指令順序的 ONNXim，對照 P5a 的 Gemmini RTL。條件見 project-plan.md §3.4「先校正」。

用法：.work/p4d/onnxim/venv/bin/python calibrate.py           寫 unchanged.csv、calibration.csv。結束碼 0 = 全部 PASS。約 3 分鐘；跑過的模擬會沿用
      .work/p4d/onnxim/venv/bin/python calibrate.py --check   不寫檔，只確認由 log 重算的結果和兩個 CSV 完全相同
先執行 setup.sh。

unchanged.csv    新欄位都不寫時，cycle 數必須和 P4b、P5a 的結果完全相同（卷積 44 x 4 種算法、MatMul 36 點、P4b 的 6 點）
calibration.csv  卷積與 MatMul 用 Q = 6 對照 RTL 的 T1；L4（prefill 512）對照 P4b；4 個 64x64 各算一個卷積，每個陣列都要和 1 個 64x64 一樣久
                 holdout.py 的 12 點量過之後就算看過，也列在這裡（source = seen），用目前的模型重算。它們不能證明模型對沒看過的案例也準
"""
import csv, io, sys
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
from p4d import *  # noqa: E402, F403  必須最先 import：它決定 ONNXim 副本的位置
import conv_predict, run_llm, run_resnet50  # noqa: E401, E402
from conv_cases import CASES, DIMS  # noqa: E402
from conv_wide_rows import PAIRS  # noqa: E402
from run_calibration import CASES as MATMUL, FAST, IN_SCOPE, LIMIT_T1, window  # noqa: E402

RTL = HERE.parent / "rtl-scale"
P4B = [(resnet.NATIVE, 64), (resnet.NATIVE, 128), (resnet.FLAT, 64), (resnet.FLAT, 128), ("llama3-8b-decode-b1", 128), (llm.P512, 128)]
LIMIT_L4 = 0.5                                                 # %，§3.4
UNCHANGED = ["source_file", "key", "old_cycles", "new_cycles", "checker"]
FIELDS = ["source", "case", "array_dim", "tag_queue_entries", "merge_rows", "cycles", "t1_cycles", "error_pct", "limit_pct", "speedup_error_pct", "max_in_flight", "offset_cycles", "checker", "log"]
read = lambda p: list(csv.DictReader(p.open()))


def matmul(dim, case, q):
    """只算運算的 cycles。量法、設定與檢查同 rtl-scale/predict_matmul.py。"""
    M, K, N = case
    p = point(dim, spad=1024, acc=512, stacks=None, q=q)
    cfg, tile = config(p, **FAST), gemm(M, K, N, dim, 1024, 512)
    log = lib.LOGS / f"p4d/matmul/{M}x{K}x{N}_{dim}_q{q}.log"
    name = f"matmul_{M}x{K}x{N}"
    text, err = llm.cached(log, cfg, [name, "debug"], simulator("base"), lambda: lib.run_sim(cfg, name, log, "debug", simulator=simulator("base")))
    e = check_matmul(text, err, cfg, p, M, K, N, tile)
    if err: return dict(cycles=None, max_in_flight=None, errors=e, log=log)
    r = parse(text)
    cyc, gap = window(r["gemm"], dim)
    if gap: e.append(f"運算途中等了 {gap} cycles")
    if lib.mapping_in(text)[0] != tile: e.append("切塊和手算不同")
    if (n := in_flight(r["gemm"], dim, 1)) != r["limits"][0]["max_in_flight"]: e.append(f"由每個指令重算，同時進行 {n} 個，和 Simulator 印的不同")
    return dict(cycles=cyc, max_in_flight=n, errors=e, log=log)


def old_point(a):
    """P4b 的一點：用 P4b 自己的設定、模型與檢查，只換 Simulator。"""
    w, d = a
    run = run_resnet50.simulate if w in resnet.RESNETS else run_llm.simulate
    e, r, *_ = run(w, llm.pt(d), simulator=simulator("base"))
    return None if e else r["sim_cycles"]


def unchanged(pool):
    conv_predict.SIMS = {False: simulator("base"), True: simulator("rows")}
    for c in CASES:
        for flat in (0, 1): conv_predict.model(c, flat)
    old = {(r["case"], int(r["array_dim"])): r for r in read(RTL / "conv_predictions.csv")}
    keys = [(c, d, w) for c in CASES for d in DIMS for w in conv_predict.WAYS]
    rows = [("rtl-scale/conv_predictions.csv", f"{c.name},{d},onnxim_{w}_cycles", int(old[c.name, d][f"onnxim_{w}_cycles"]), n) for (c, d, w), n in zip(keys, pool.map(conv_predict.simulate, keys))]
    ref = {(int(r["array"].split("x")[0]), *map(int, (r["M"], r["K"], r["N"]))): int(r["onnxim_cycles"]) for r in read(RTL / "matmul_predictions.csv")}
    keys = [(d, c) for d in DIMS for c in MATMUL]
    for (d, c), r in zip(keys, pool.map(lambda k: matmul(*k, 0), keys)):
        rows.append(("rtl-scale/matmul_predictions.csv", f"{d}x{d},{'x'.join(map(str, c))}", ref[(d, *c)], None if r["errors"] else r["cycles"]))
    ref = {(r["workload"], r["config"]): int(r["sim_cycles"]) for r in read(lib.HERE / "results.csv") if r["sim_cycles"]}
    for (w, d), n in zip(P4B, pool.map(old_point, P4B)): rows.append(("onnxim/results.csv", f"{w},{llm.name_of(llm.pt(d))}", ref[w, llm.name_of(llm.pt(d))], n))
    return [dict(zip(UNCHANGED, (*r, "PASS" if r[2] == r[3] else "FAIL"))) for r in rows]


def row(source, case, dim, r, t1, limit=LIMIT, speedup=True, **extra):
    return dict(source=source, case=case, array_dim=dim, tag_queue_entries=Q_GEMMINI, merge_rows=0, cycles=r["cycles"], t1_cycles=t1, limit_pct=limit, speedup_limit=speedup,
                max_in_flight=r["max_in_flight"], errors=r["errors"], log=lib.rel(r["log"]), **extra)


def conv_rows(source, cases, dims, rtl, pool):
    """rtl：(案例, 陣列) → RTL 的一列結果。"""
    keys = [(c, d) for c in cases for d in dims]
    out = []
    for (c, d), r in zip(keys, pool.map(lambda k: conv_cycles(*k), keys)):
        m = rtl[c.name, d]
        if m["checker"] != "PASS": r["errors"].append("RTL 沒有通過比對")
        lastacc = m.get("loop_to_lastacc_cycles")
        out.append(row(source, c.name, d, r, int(m["T1_cycles"]) if m["checker"] == "PASS" else None, speedup=d == 128, offset_cycles=int(lastacc) - conv_formula(c, d)[0] if lastacc else ""))
    return judge(out)


def matmul_rows(pool):
    rtl = {(int(r["array"].split("x")[0]), *map(int, (r["M"], r["K"], r["N"]))): r for r in read(RTL / "matmul_measurements.csv")}
    keys, out = [(d, c) for d in DIMS for c in MATMUL], []
    for (d, c), r, free in zip(keys, pool.map(lambda k: matmul(*k, Q_GEMMINI), keys), pool.map(lambda k: matmul(*k, 0), keys)):
        m = rtl[(d, *c)]
        if m["checker"] != "PASS": r["errors"].append("RTL 沒有通過比對")
        if r["cycles"] != free["cycles"]: r["errors"].append(f"和沒有上限時的 {free['cycles']} cycles 不同")
        out.append(row("matmul", "x".join(map(str, c)), d, r, int(m["t1_cycles"] or 0), LIMIT_T1 if c[0] * c[1] * c[2] >= IN_SCOPE else ""))
    return judge(out)


def l4(sim=None, tag=""):
    """prefill 512，1 個 128x128，大容量，內建切塊，Q = 6、合併 head：對照 P4b 沒有上限的結果。"""
    p = point(128, q=Q_GEMMINI, merge=1)
    e, r, _, log = run_layer(p, llm.P512, "builtin", tag, sim=sim)
    old = next(int(x["sim_cycles"]) for x in read(lib.HERE / "results.csv") if (x["workload"], x["config"]) == (llm.P512, llm.name_of(llm.pt(128))))
    x = pct(r["sim_cycles"], old) if not e else None
    if not e and abs(x) > LIMIT_L4: e = [f"和 P4b 的 {old} cycles 相差 {x:+.2f}%，超過 {LIMIT_L4}%"]
    return dict(source="p4b", case=f"L4 {llm.P512}", array_dim=128, tag_queue_entries=p["q"], merge_rows=1, cycles=r["sim_cycles"], error_pct="" if x is None else f"{x:.3f}", limit_pct=LIMIT_L4,
                max_in_flight=max(c["max_in_flight"] for c in r["limits"]) if r["limits"] else "", checker="PASS" if not e else "FAIL: " + "；".join(e[:4]), log=lib.rel(log))


def array_rows(pool):
    """4 個 64x64，每個陣列各算一個 44 點用的卷積，不必等記憶體。每個陣列的 cycles 都要等於 1 個 64x64 的公式（conv_cycles() 裡比對），算得太快或太慢都抓得到。"""
    out = []
    for c, r in zip(CASES, pool.map(lambda c: conv_cycles(c, 64, arrays=4), CASES)):
        out.append(dict(source="arrays", case=f"4x {c.name}", array_dim=64, tag_queue_entries=Q_GEMMINI, merge_rows=0, cycles=r["cycles"], max_in_flight=r["max_in_flight"],
                        checker="PASS" if not r["errors"] else "FAIL: " + "；".join(r["errors"][:4]), log=lib.rel(r["log"])))
    return out


def seen_rows(pool):
    """第一次新案例檢驗的 12 點，用目前的模型重算。當時的預測與判斷由 holdout.py report 重現。"""
    import holdout
    rtl = {(r["case"], int(r["array_dim"])): {**r, "T1_cycles": r["t1_cycles"]} for r in read(holdout.MEASUREMENTS)}
    return conv_rows("seen", holdout.CASES, holdout.DIMS, rtl, pool)


def summary(rows):
    """逐項條件的 PASS／FAIL。"""
    of = lambda *s: [r for r in rows if r["source"] in s]
    out = []
    for what, rs in (("卷積 44 點，每點與 64 換 128 的加速比 5% 以內", of("conv")), ("改成一長列的 1x1 卷積 4 點，同上", of("wide")), ("MatMul 36 點，和沒有上限時相同，誤差 10%、加速比 5% 以內", of("matmul")),
                     ("L4，和 P4b 相差 0.5% 以內", of("p4b")), ("4 個 64x64 各算一個卷積，每個陣列都和 1 個 64x64 的公式相同", of("arrays")),
                     ("第一次檢驗的 12 點（已看過，只能當校正），同卷積的條件", of("seen"))):
        bad, err = [r for r in rs if r["checker"] != "PASS"], [float(r["error_pct"]) for r in rs if r.get("error_pct")]
        speed = [float(r["speedup_error_pct"]) for r in rs if r.get("speedup_error_pct") and (r["source"] == "matmul" or r["array_dim"] == 128)]
        print(f"{'FAIL' if bad else 'PASS'}  {what}：{len(rs) - len(bad)}/{len(rs)}" + (f"，誤差 {min(err):+.2f}%～{max(err):+.2f}%" if err else "") + (f"，加速比誤差 {min(speed):+.2f}%～{max(speed):+.2f}%" if speed else ""))
        for r in bad: print("      ", r["case"], r["array_dim"], r["checker"])
        out += bad
    return out


def collect():
    """執行（或沿用）全部模擬，回傳兩個 CSV 的列。"""
    lib.stage()
    for c in MATMUL: lib.write_model(*c)
    measured = {(r["case"], int(r["array_dim"])): r for r in read(RTL / "conv_measurements.csv")}
    wide = {(r["case"], int(r["array_dim"])): r for r in read(RTL / "conv_wide_rows.csv")}
    with ThreadPoolExecutor(4) as pool:
        return unchanged(pool), conv_rows("conv", CASES, DIMS, measured, pool) + conv_rows("wide", [w for _, w in PAIRS], (64, 128), wide, pool) + matmul_rows(pool) + [l4()] + array_rows(pool) + seen_rows(pool)


def same(path, rows, fields):
    """CSV 的內容和由 log 重算的列完全相同。"""
    f = io.StringIO(); w = csv.DictWriter(f, fields, lineterminator="\n", restval=""); w.writeheader(); w.writerows(rows)
    return path.exists() and path.read_text() == f.getvalue()


def main(check):
    old, rows = collect()
    bad = [r for r in old if r["checker"] != "PASS"]
    for f in dict.fromkeys(r["source_file"] for r in old):
        n, ok = sum(r["source_file"] == f for r in old), sum(r["source_file"] == f and r["checker"] == "PASS" for r in old)
        print(f"{'PASS' if ok == n else 'FAIL'}  新欄位不寫時和 {f} 相同：{ok}/{n}")
    conv = [r for r in rows if r["source"] in ("conv", "seen")]
    print(f"      卷積 {len(conv)} 點：RTL 減公式 {min(r['offset_cycles'] for r in conv)}～{max(r['offset_cycles'] for r in conv)} cycles，同時進行的指令最多 {max(r['max_in_flight'] for r in conv)} 個")
    bad += summary(rows)
    for path, data, fields in ((HERE / "unchanged.csv", old, UNCHANGED), (HERE / "calibration.csv", rows, FIELDS)):
        if not check: write_csv(path, data, fields)
        elif not same(path, data, fields): print(f"FAIL  {path.name} 和由 log 重算的結果不同"); bad.append(path)
    print("PASS" if not bad else f"FAIL：{len(bad)} 項")
    return not bad


if __name__ == "__main__":
    assert set(sys.argv[1:]) <= {"--check"}, __doc__
    sys.exit(not main("--check" in sys.argv))
