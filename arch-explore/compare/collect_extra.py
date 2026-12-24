#!/usr/bin/env python3
"""從加測 log 彙整 extra_measurements.csv。任何一次比對 FAIL、程式沒有正常結束或紀錄不完整，該列就沒有 cycle 數。
rep 0 是暖機，不列入；中位數取 median_low（實際量到的值）。"""
import argparse, csv, re, sys
from pathlib import Path
from statistics import median_low

ap = argparse.ArgumentParser()
ap.add_argument("--logs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("points", nargs="+")
a = ap.parse_args()
EXPECT = {"T1": 3, "T1S": 3, "LDC": 4, "STC": 4, "T2C": 8, "T2H": 4}
MAIN = "ld st ex ld_st ld_ex st_ex ld_st_ex ex_active".split()
REC = re.compile(r"^AE rec (\w+) rep=(\d+) (?:PASS cycles=(\d+) issue=\d+ set=(\d) cnt=([\d,]+)|(FAIL) mismatches=\d+/\d+)$")


def parse(log, dim, m, k, n, df, inj=0):
    if not log.exists():
        return "NO_LOG", []
    L = [x.strip() for x in log.read_text(errors="replace").splitlines()]
    if f"AE case M={m} K={k} N={n} DIM={dim} df={df} inject={inj}" not in L:
        return "NO_RESULT", []
    recs = [dict(kind=g[1], rep=int(g[2]), fail=bool(g[6]), cycles=int(g[3] or 0), set=int(g[4] or -1),
                 cnt=list(map(int, (g[5] or "0").split(",")))) for g in map(REC.match, L) if g]
    want = dict(EXPECT, **({"T8C": 6} if df == "WS" else {}))
    if {x: sum(r["kind"] == x for r in recs) for x in want} != want:
        return "INCOMPLETE", recs
    if any(r["fail"] for r in recs) or "AE result PASS" not in L or " rc=0 " not in L[-1]:
        return "FAIL", recs
    return "PASS", recs


rows, problems = [], []
for p in a.points:
    conf, m, k, n, df = p.split(); dim = int(conf[:2]); m, k, n = map(int, (m, k, n))
    v, recs = parse(a.logs / conf / f"{m}x{k}x{n}_{df}.log", dim, m, k, n, df)
    row = dict(case=f"{m}x{k}x{n}", array=f"{dim}x{dim}", dataflow=df, config=conf[2:], checker=v)
    rows.append(row)
    if v != "PASS":
        problems.append(f"{conf} {row['case']} {df}：{v}"); continue
    sel = lambda kind, st=None: [r for r in recs if r["kind"] == kind and r["rep"] >= 1 and (st is None or r["set"] == st)]
    med = lambda kind: median_low(r["cycles"] for r in sel(kind))
    row.update(T1=med("T1"), T1_serial=med("T1S"), T1_ex_active=median_low(r["cnt"][1] for r in sel("T1")),
               T1_serial_ex_busy=median_low(r["cnt"][0] for r in sel("T1S")), load_from_DRAM=med("LDC"), store_int32=med("STC"),
               T2=med("T2C"), T2_min=min(r["cycles"] for r in sel("T2C")), T2_max=max(r["cycles"] for r in sel("T2C")),
               T2_ABC_in_L2=med("T2H"), T2_int8=med("T8C") if df == "WS" else "")
    x = min(sel("T2C", 1), key=lambda r: abs(r["cycles"] - row["T2"]))
    row.update({f"T2_{c}": x["cnt"][i] for i, c in enumerate(MAIN)})
    row["T2_gemmini_idle"] = median_low(r["cycles"] - r["cnt"][0] for r in sel("T2C", 3))
F = ("case array dataflow config checker T1 T1_ex_active T1_serial T1_serial_ex_busy load_from_DRAM store_int32 T2 T2_min T2_max T2_ABC_in_L2 T2_int8 T2_gemmini_idle "
     + " ".join(f"T2_{c}" for c in MAIN)).split()
with a.out.open("w", newline="") as f:
    w = csv.DictWriter(f, F, restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)
for dim in (16, 32):
    for df in ("WS", "OS"):
        for inj, hit in ((1, lambda x: True), (2, lambda x: x in ("T1", "T1S", "LDC", "STC"))):
            _, recs = parse(a.logs / f"{dim}base" / f"32x32x32_{df}_inj{inj}.log", dim, 32, 32, 32, df, inj)
            ok = len(recs) == sum(EXPECT.values()) + (6 if df == "WS" else 0) and all(r["fail"] == hit(r["kind"]) for r in recs)
            print(f"negative test {dim}x{dim} {df} INJECT={inj}：{'PASS（checker 抓到）' if ok else 'FAIL'}")
            if not ok: problems.append(f"negative test {dim} {df} {inj}")
for x in problems: print("問題：" + x)
print(f"{a.out}：{sum(r['checker'] == 'PASS' for r in rows)}/{len(rows)} 點 PASS，{len(problems)} 個問題")
sys.exit(bool(problems))
