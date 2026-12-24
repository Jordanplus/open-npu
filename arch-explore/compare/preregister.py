#!/usr/bin/env python3
"""加測之前先寫下的預測（extra_predictions.csv）。加測跑完後不得重新產生；compare.py 只讀它來對答案。

T1 修正模型：own_overlap（../scalesim/predict.py，讀 Gemmini 原始碼得到）+ 常數 c。
c 只用 measurements.csv 的 26 個點決定（取「多於一塊」各點的殘差中位數），不看加測的點。
"""
import csv, sys
from pathlib import Path
from statistics import median_low
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "scalesim"))
from predict import own_estimate, scalesim_formula  # noqa: E402

out = here / "extra_predictions.csv"
if out.exists():
    sys.exit(f"{out} 已存在：預測只寫一次，不覆蓋")
res = []
for r in csv.DictReader((here.parent / "gemmini/measurements.csv").open()):
    m, k, n = map(int, r["case"].split("x")); d = int(r["array"][:2])
    if m * k * n > d ** 3:
        res.append(int(r["T1"]) - own_estimate(d, r["dataflow"].lower(), m, k, n)[1])
c = median_low(res)
print(f"常數 c = {c}（{len(res)} 個點，殘差範圍 {min(res)}～{max(res)}）")
HOLDOUT = [("WS", 8, 256, 256), ("WS", 16, 256, 256), ("WS", 32, 256, 256), ("WS", 64, 256, 256),
           ("WS", 96, 192, 160), ("OS", 96, 128, 64)]
with out.open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("case array dataflow scalesim_T1 predicted_T1_corrected constant_c".split())
    for df, m, k, n in HOLDOUT:
        for d in (16, 32):
            w.writerow([f"{m}x{k}x{n}", f"{d}x{d}", df, scalesim_formula(d, d, df.lower(), m, k, n), own_estimate(d, df.lower(), m, k, n)[1] + c, c])
