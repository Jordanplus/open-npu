#!/usr/bin/env python3
"""修改前後的比較，與找原因用的實驗：暫時換掉 ONNXim 的 patch、重編、重跑，再還原。結果**不用於校正的 PASS/FAIL**。

用法：.work/onnxim/venv/bin/python run_experiments.py；約 1 分鐘。先執行過 setup.sh。
  exp_weight_load.csv   第一次載入 weight 的時間：修改前是上游的 2D-1（original_*），正式版是 D+15 cycles（modified_*，patches/onnxim-0002）。
                        修改前的 Simulator 留在 .work/onnxim/variants/load_2d-1，之後做敏感度比較時用 lib.before_load_fix() 取得
  exp_command_bus.csv   row 與 column 命令可以在同一個 cycle 發出（patches/experiments/ramulator2-row-column-bus.patch）
結束碼 0 表示：修改前後的 cycle 數都和各自的公式相同，差別剛好是 D-16；原始碼已還原，還原後的結果和 calibration.csv、bandwidth.csv 相同。
"""
import csv, sys
from concurrent.futures import ThreadPoolExecutor
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *
from run_bandwidth import SPEC_PEAK, bw_test, command_count
from run_calibration import CASES, FAST, RTL, window

D = LOGS / "experiments"
# P3 的加測案例，沒有參與決定 15 這個常數。它們都比較大，修改前就已經準，所以不能證明小案例的修正是對的
EXTRA = {(int(r["array"].split("x")[0]), *map(int, r["case"].split("x"))): int(r["T1"])
         for r in csv.DictReader((HERE.parent / "compare/extra_measurements.csv").open()) if r["dataflow"] == "WS" and r["config"] == "base" and r["checker"] == "PASS"}
HELD_OUT = sorted({k[1:] for k in EXTRA} - set(CASES))


def t1(tag, simulator=None):
    """每個案例、每種陣列的「只算運算」cycles。"""
    def one(a):
        dim, c = a
        text, err = run_sim(make_config(dim, **FAST), "matmul_" + "x".join(map(str, c)), D / f"t1_{tag}_{dim}_{'x'.join(map(str, c))}.log", "debug", simulator=simulator)
        assert not err, err
        cyc, gap = window(parse(text)["gemm"], dim)
        assert gap == 0
        return cyc
    keys = [(d, c) for c in CASES + HELD_OUT for d in (16, 32)]
    with ThreadPoolExecutor(4) as ex:
        return dict(zip(keys, ex.map(one, keys)))


def bus(tag):
    r = bw_test(make_config(16), D / f"bus_{tag}.log")
    n, cyc = command_count()
    return dict(variant=tag, measured_gbs=f"{r['gbs']:.1f}", fraction_of_peak=f"{r['gbs'] / SPEC_PEAK(1):.3f}", cycles_16mib_one_channel=cyc, RD=n["RD"], ACT=n["ACT"], PRE=n["PRE"])


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    for r in rows: print(*r.values())


if __name__ == "__main__":
    stage(); D.mkdir(exist_ok=True)
    for c in HELD_OUT: write_model(*c)
    base, mod, base_bus = t1("load_2d-1", before_load_fix()), t1("official"), bus("base")
    # 上游：塊數 x D + 最後一塊 A 的列數（至少 4）+ 3D - 3；修改後少 D - 16
    formula = lambda d, c: up(c[0], d) * up(c[1], d) * up(c[2], d) * d + max((c[0] - 1) % d + 1, 4) + 3 * d - 3
    exact = all(base[d, c] == formula(d, c) and base[d, c] - mod[d, c] == d - 16 for d, c in base)
    print("修改前後的 cycle 數與公式相同：", "PASS" if exact else "FAIL")
    with patched("experiments/ramulator2-row-column-bus.patch", repo=SRC / "extern/ramulator2"): mod_bus = bus("row_column_bus")
    ref, rows = {**EXTRA, **RTL}, []
    for c in CASES + HELD_OUT:
        s = lambda t: t[16, c] / t[32, c]
        rtl = {(d, c): ref[(d, *c)] for d in (16, 32)}
        for d in (16, 32):
            rows.append(dict(array=f"{d}x{d}", M=c[0], K=c[1], N=c[2], held_out="yes" if c in HELD_OUT else "no", rtl_t1_cycles=rtl[d, c], original_cycles=base[d, c], modified_cycles=mod[d, c],
                             original_error_pct=f"{100 * (base[d, c] / rtl[d, c] - 1):.2f}", modified_error_pct=f"{100 * (mod[d, c] / rtl[d, c] - 1):.2f}",
                             original_speedup_error_pct=f"{100 * (s(base) / s(rtl) - 1):.2f}", modified_speedup_error_pct=f"{100 * (s(mod) / s(rtl) - 1):.2f}"))
    write("exp_weight_load.csv", rows); write("exp_command_bus.csv", [base_bus, mod_bus])
    # 還原後要和正式結果相同
    cal = {(int(r["array"].split("x")[0]), (int(r["M"]), int(r["K"]), int(r["N"]))): int(r["onnxim_cycles"]) for r in csv.DictReader((HERE / "calibration.csv").open())}
    again = t1("restored")
    bw = next(r for r in csv.DictReader((HERE / "bandwidth.csv").open()) if (r["method"], r["variant"], r["stacks"], r["pattern"]) == ("dram_only", "base", "1", "seq"))
    ok = exact and again == mod and all(mod[k] == v for k, v in cal.items()) and bus("restored")["measured_gbs"] == bw["measured_gbs"] == base_bus["measured_gbs"]
    print("還原後與正式結果相同：", "PASS" if ok else "FAIL")
    sys.exit(not ok)
