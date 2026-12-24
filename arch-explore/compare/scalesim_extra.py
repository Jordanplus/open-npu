#!/usr/bin/env python3
"""加測 case 的 SCALE-Sim 數字（extra_scalesim.csv）；設定與 ../scalesim/predict.py 完全相同。
用法：../../.work/scalesim/venv/bin/python scalesim_extra.py      前置條件：../scalesim/run_predictions.sh 跑過一次"""
import csv, sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "scalesim"))
from predict import run, scalesim_formula, BIG_OFMAP_KB  # noqa: E402
work = str(here.parents[1] / ".work/scalesim")
rows = []
for r in csv.DictReader((here / "extra_predictions.csv").open()):
    c = tuple(map(int, r["case"].split("x"))); d = int(r["array"][:2]); df = r["dataflow"].lower()
    v = {bw: run(work, d, d, df, c, bw) for bw in (4, 8, 16)}
    assert all(x["compute"] == scalesim_formula(d, d, df, *c) == int(r["scalesim_T1"]) for x in v.values())
    rows.append(dict(case=r["case"], array=r["array"], dataflow=r["dataflow"], scalesim_compute_cycles=v[8]["compute"],
                     **{f"scalesim_total_cycles_bw{b}": v[b]["incl"] for b in v},
                     scalesim_diag_bw8_no_ofmap_stall=run(work, d, d, df, c, 8, BIG_OFMAP_KB)["from_first_read"]))
with (here / "extra_scalesim.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
print(f"extra_scalesim.csv：{len(rows)} 列，compute cycles 全部等於原始碼公式")
