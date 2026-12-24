#!/usr/bin/env python3
"""SCALE-Sim 的 T2 對「A、B 各分到多少 SRAM」有多敏感，結果寫到 scalesim_sensitivity.csv。
只改 IFMAP（A）與 FILTER（B）的 SRAM 大小，其餘設定與 ../scalesim/predict.py 相同，每個介面 8 bytes/cycle。
128/128 是主實驗的設定，必須得到與 predictions.csv 相同的數字。256/128 合計 384 KiB，已超過實際的 256 KiB，只用來看原因。
用法：../../.work/scalesim/venv/bin/python scalesim_sensitivity.py      前置條件：../scalesim/run_predictions.sh 跑過一次"""
import csv, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
here = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(here.parent / "scalesim"))
import predict as P  # noqa: E402
base = here.parents[1] / ".work/scalesim"
main = {(r["array"], r["dataflow"], int(r["M"]), int(r["K"]), int(r["N"])): r for r in csv.DictReader((here.parent / "scalesim/predictions.csv").open())}
rows = []
for a_kb, b_kb in ((128, 128), (192, 64), (64, 192), (256, 128)):
    work = base / "sensitivity" / f"{a_kb}_{b_kb}"; work.mkdir(parents=True, exist_ok=True)
    if not (work / "SCALE-Sim").exists(): (work / "SCALE-Sim").symlink_to(base / "SCALE-Sim")
    P.IFMAP_KB, P.FILTER_KB = a_kb, b_kb          # predict.run() 用這兩個值寫設定檔；每種大小用自己的目錄
    with ThreadPoolExecutor(6) as ex:
        res = {k: ex.submit(P.run, str(work), int(k[0][:2]), int(k[0][:2]), k[1].lower(), k[2:], 8) for k in main}
    for k, f in res.items():
        r = f.result(); m, kk, n = k[2:]
        assert r["compute"] == int(main[k]["scalesim_compute_cycles"]), k
        if (a_kb, b_kb) == (128, 128): assert r["incl"] == int(main[k]["scalesim_total_cycles_bw8"]), k
        rows.append(dict(case=f"{m}x{kk}x{n}", array=k[0], dataflow=k[1], a_sram_kb=a_kb, b_sram_kb=b_kb, total_cycles_bw8=r["incl"],
                         dram_reads_A_per_element=f"{r['rd_a'] / (m * kk):.2f}", dram_reads_B_per_element=f"{r['rd_b'] / (kk * n):.2f}"))
with (here / "scalesim_sensitivity.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
print(f"scalesim_sensitivity.csv：{len(rows)} 列；128/128 的 {len(main)} 個數字與 predictions.csv 完全相同")
