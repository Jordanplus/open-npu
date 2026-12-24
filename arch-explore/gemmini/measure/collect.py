#!/usr/bin/env python3
"""從模擬 log 彙整 measurements.csv，並檢查 negative test 與可重現性。

規則：一個量測點的所有比對（T1、T2 的每一次重複）都 PASS、程式正常結束，才會有 cycle 數；否則留空。
rep 0 是暖機，只比對、不列入統計。中位數取 median_low，所以每個數字都是實際量到的值。
"""
import argparse, csv, os, re, sys
from pathlib import Path
from statistics import median_low

ap = argparse.ArgumentParser()
ap.add_argument("--logs", type=Path, required=True)
ap.add_argument("--runs", type=int, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("points", nargs="+")
a = ap.parse_args()

EXPECT = {"T1": 4, "T1N4": 3, "T1N16": 3, "LDC": 3, "LDW": 3, "T2C": 9, "T2W": 3, "T2H": 5, "T2A": 3, "T2S": 3}
SETS = {
    0: "ex_busy ex_active ex_flush haz_pre haz_ovl ctrlq_block rs_active ld_only".split(),
    1: "ld st ex ld_st ld_ex st_ex ld_st_ex ex_active".split(),
    2: "rdma_bytes_raw wdma_bytes rdma_tl_wait wdma_tl_wait rdma_active wdma_active tlb_miss rdma_lat".split(),
    3: "rs_active loop_active wdma_lat wdma_active st_active st_dma_wait st_sp_wait rs_not_accepting".split(),
}
REC = re.compile(r"^AE rec (\w+) rep=(\d+) (PASS|NOCHECK|FAIL)(?: cycles=(\d+) issue=(\d+) set=(\d) cnt=([\d,]+)| mismatches=(\d+)/\d+)$")


def parse(log, dim, m, k, n, df, inj=0):
    """回傳 (checker 結果, 紀錄, 其他欄位)。"""
    if not log.exists():
        return "NO_LOG", [], {}
    lines = [l.strip() for l in log.read_text(errors="replace").splitlines()]
    if f"AE case M={m} K={k} N={n} DIM={dim} df={df} inject={inj}" not in lines:
        return "NO_RESULT", [], {}
    recs, info = [], {}
    for l in lines:
        if g := REC.match(l):
            kind, rep, verdict, cyc, iss, st, cnt, _ = g.groups()
            r = dict(kind=kind, rep=int(rep), verdict=verdict, line=l)
            if verdict != "FAIL":
                r.update(cycles=int(cyc), issue=int(iss), set=int(st), **dict(zip(SETS[int(st)], map(int, cnt.split(",")))))
            recs.append(r)
        elif l.startswith("AE empty"):
            info["empty"] = list(map(int, l.split()[2:]))
        elif l.startswith("AE tile"):
            info["tile"] = "x".join(re.findall(r"=(\d+)", l))
        elif l.startswith("AE gold_recheck"):
            info["recheck"] = int(l.split()[2])
    complete = {k_: sum(r["kind"] == k_ for r in recs) for k_ in EXPECT} == EXPECT
    clean = "AE result PASS" in lines and lines[-1].startswith("[run_test] PASS")
    if any(r["verdict"] == "FAIL" for r in recs) or "AE result FAIL" in lines:
        return "FAIL", recs, info
    return ("PASS" if complete and clean else "INCOMPLETE"), recs, info


FIELDS = """case array dataflow T1 T2 checker log
T1_ex_busy T1_ideal T1_utilization T1_minus_ideal T1_issue T1_nop4 T1_nop16 T1_min T1_max
T2_min T2_max T2_AB_in_L2 T2_ABC_in_L2 T2_auto T2_setup_only T2_gemmini_idle T2_utilization T2_tile_IxJxK
T2_ld T2_st T2_ex T2_ld_st T2_ld_ex T2_st_ex T2_ld_st_ex T2_ex_active
load_bytes load_from_DRAM load_from_L2
overhead_empty compared_elements gold_recheck runs runs_identical""".split()

rows, problems = [], []
for p in a.points:
    dim, m, k, n, df = p.split()
    dim, m, k, n = map(int, (dim, m, k, n))
    name = f"dim{dim}_{m}x{k}x{n}_{df}"
    logs = [a.logs / f"run{r}" / f"{name}.log" for r in range(1, a.runs + 1)]
    res = [parse(l, dim, m, k, n, df) for l in logs]
    verdict = next((v for v, _, _ in res if v != "PASS"), "PASS")
    row = {"case": f"{m}x{k}x{n}", "array": f"{dim}x{dim}", "dataflow": df, "checker": verdict, "log": os.path.relpath(logs[0], a.out.resolve().parents[2])}
    rows.append(row)
    if verdict != "PASS":
        problems.append(f"{name}：checker={verdict}")
        continue
    _, recs, info = res[0]
    pick = lambda kind, first=1, **kw: [r for r in recs if r["kind"] == kind and r["rep"] >= first and all(r[x] == y for x, y in kw.items())]
    med = lambda rs, key="cycles": median_low(r[key] for r in rs)
    blk = lambda x: -(-x // dim)
    blocks = blk(m) * blk(k) * blk(n)
    t1, t2 = pick("T1"), pick("T2C")
    T1, T2 = med(t1), med(t2)
    main = min(pick("T2C", set=1), key=lambda r: abs(r["cycles"] - T2))
    span, mem = pick("T2C", set=3), pick("T2C", set=2)[0]
    # 健全性檢查：寫回主記憶體的 bytes 必須等於結果矩陣大小；自動 tile 與事先算好的 tile 讀取量必須相同
    if mem["wdma_bytes"] != m * n * 4:
        problems.append(f"{name}：WDMA bytes {mem['wdma_bytes']} 不等於 {m * n * 4}")
    if any(r["rdma_bytes_raw"] != mem["rdma_bytes_raw"] for r in pick("T2A")):
        problems.append(f"{name}：tiled_matmul_auto 的讀取量與 T2 不同，tile 大小可能不一致")
    same = all([r["line"] for r in x[1]] == [r["line"] for r in recs] for x in res)
    if not same:
        problems.append(f"{name}：重跑的數字不同")
    row.update(
        T1=T1, T2=T2, T1_ex_busy=med(t1, "ex_busy"), T1_ideal=blocks * dim,
        T1_utilization=f"{m * k * n / (dim * dim * T1):.4f}", T1_minus_ideal=T1 - blocks * dim,
        T1_issue=med(t1, "issue"), T1_nop4=med(pick("T1N4")), T1_nop16=med(pick("T1N16")),
        T1_min=min(r["cycles"] for r in t1), T1_max=max(r["cycles"] for r in t1),
        T2_min=min(r["cycles"] for r in t2), T2_max=max(r["cycles"] for r in t2),
        T2_AB_in_L2=med(pick("T2W")), T2_ABC_in_L2=med(pick("T2H")), T2_auto=med(pick("T2A")),
        T2_setup_only=med(pick("T2S")), T2_gemmini_idle=median_low(r["cycles"] - r["rs_active"] for r in span),
        T2_utilization=f"{m * k * n / (dim * dim * T2):.4f}", T2_tile_IxJxK=info["tile"],
        **{f"T2_{c}": main[c] for c in "ld st ex ld_st ld_ex st_ex ld_st_ex ex_active".split()},
        load_bytes=m * k + k * n, load_from_DRAM=med(pick("LDC")), load_from_L2=med(pick("LDW")),
        overhead_empty=median_low(info["empty"]), compared_elements=m * n,
        gold_recheck="PASS" if info["recheck"] == 0 else "not_run", runs=a.runs, runs_identical="yes" if same else "NO")

with a.out.open("w", newline="") as f:
    w = csv.DictWriter(f, FIELDS, restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

print(f"\n{'case':>12} {'array':>6} {'df':>3} {'T1':>8} {'T1 util':>8} {'T2':>8} {'T2 util':>8}  checker")
for r in rows:
    print(f"{r['case']:>12} {r['array']:>6} {r['dataflow']:>3} {r.get('T1', '-'):>8} {r.get('T1_utilization', '-'):>8} "
          f"{r.get('T2', '-'):>8} {r.get('T2_utilization', '-'):>8}  {r['checker']}")

# negative test：指定的那一部分每一次重複都必須 FAIL，其他部分仍要 PASS
print("\nnegative test（植入錯誤，checker 必須抓到）")
WHAT = {1: ("期望值改錯 1 bit", lambda kd: kd != "T2S"), 2: ("T1 漏發最後一個 block", lambda kd: kd[:2] in ("T1", "LD")),
        3: ("T2 的 A 改錯 1 bit", lambda kd: kd in ("T2C", "T2W", "T2H", "T2A"))}
for dim in (16, 32):
    for df in ("WS", "OS"):
        for inj, (what, hit) in WHAT.items():
            v, recs, _ = parse(a.logs / "neg" / f"dim{dim}_32x32x32_{df}_inj{inj}.log", dim, 32, 32, 32, df, inj)
            ok = len(recs) == sum(EXPECT.values()) and all((r["verdict"] == "FAIL") == hit(r["kind"]) for r in recs)
            print(f"  {'PASS' if ok else 'FAIL'}  {dim}x{dim} {df} {what}：{sum(r['verdict'] == 'FAIL' for r in recs)} 次比對判 FAIL")
            if not ok:
                problems.append(f"negative test dim{dim} {df} inj{inj} 沒有以預期方式 FAIL（{v}）")

print()
for x in problems:
    print("問題：" + x)
print(f"{a.out}：{sum(r['checker'] == 'PASS' for r in rows)}/{len(rows)} 個量測點 PASS，{len(problems)} 個問題")
sys.exit(1 if problems else 0)
