#!/usr/bin/env python3
"""運算校正：ONNXim 的「只算運算」cycle 數，對照 P3 的 Gemmini RTL T1（../gemmini/measurements.csv）。

用法：.work/onnxim/venv/bin/python run_calibration.py
輸出：calibration.csv（主要結果）、calibration_detail.csv（不同記憶體速度與切塊方式的對照）
結束碼 0 = project-plan.md §3.1 的兩個運算條件都通過。
加速比條件適用 9 個案例全部（project-plan.md §3.1、D10）；另外列出只看 64x64x64 以上案例的結果。

量法：在 ONNXim 的 log 中，從第一個運算指令送進陣列（issue）到最後一筆結果進 accumulator（finish）。
不含第一塊資料的載入與最後的寫出。

RTL 的 T1 定義不完全相同：它還含 CPU 發第一個指令與 fence 的時間，約多 4～15 cycles（../gemmini/README.md 的「定義」）。
通過條件仍用 T1（§3.1 寫的就是 T1）。另外用同一個定義比一次，只供判斷原因，不影響 PASS/FAIL：
  rtl_same_def_cycles = P3 的 T1_ex_busy + 9 - (4 - 最後一塊 A 的列數，至少為 0)
這是「第一個 preload 到最後一次寫 accumulator」。這條換算在 rtl_monitor.csv 的 8 個點與 RTL monitor 的直接量測完全相同，每次執行都會核對。
記憶體用 fast（尖峰 8192 GB/s），再用 gap_cycles 確認運算中途沒有等資料。
"""
import csv, sys
from concurrent.futures import ThreadPoolExecutor
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *

FAST = dict(dram_freq=8000, dram_channels=32, icnt_freq=8000, icnt_injection_ports_per_core=32)
LIMIT_T1, LIMIT_SPEEDUP = 10.0, 5.0      # %，project-plan.md §3.1
IN_SCOPE = 64 ** 3                       # §3.1：運算量達到這個大小才套用 10% 的條件

RTL = {(int(r["array"].split("x")[0]), *map(int, r["case"].split("x"))): int(r["T1"])
       for r in csv.DictReader((HERE.parent / "gemmini/measurements.csv").open()) if r["dataflow"] == "WS" and r["checker"] == "PASS"}
EX_BUSY = {(int(r["array"].split("x")[0]), *map(int, r["case"].split("x"))): int(r["T1_ex_busy"])
           for r in csv.DictReader((HERE.parent / "gemmini/measurements.csv").open()) if r["dataflow"] == "WS" and r["checker"] == "PASS"}
CASES = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (128, 128, 128), (256, 64, 64), (64, 256, 64), (64, 64, 256), (1, 256, 256), (128, 1024, 64)]
assert set(RTL) == {(d, *c) for d in (16, 32) for c in CASES}


def same_def(dim, M, K, N):
    return EX_BUSY[dim, M, K, N] + 9 - max(4 - ((M - 1) % dim + 1), 0)


def check_same_def():
    """same_def() 的換算與 RTL monitor 的直接量測核對。"""
    e = []
    for r in csv.DictReader((HERE / "rtl_monitor.csv").open()):
        k = (int(r["array"].split("x")[0]), *map(int, r["case"].split("x")))
        if r["checker"] != "PASS" or int(r["rtl_pre_to_lastacc_cycles"]) != same_def(*k):
            e.append(f"{r['array']} {r['case']}：monitor {r['rtl_pre_to_lastacc_cycles']}，換算 {same_def(*k)}")
    return e


def window(gemm, dim):
    """回傳 (只算運算的 cycles, 運算中途多等的 cycles)。相鄰兩塊的正常間隔是 max(A 的列數, 4, dim)。"""
    gap = sum(b["start"] - a["start"] - max(a["size"], 4, dim) for a, b in zip(gemm, gemm[1:]))
    return max(g["finish"] for g in gemm) - gemm[0]["issue"], gap


def speedup(case, cyc16, cyc32):
    """16x16 -> 32x32 的加速比：(RTL, ONNXim, 誤差 %)。"""
    rtl, sim = RTL[(16, *case)] / RTL[(32, *case)], cyc16 / cyc32
    return rtl, sim, 100 * (sim / rtl - 1)


def job(a):
    dim, case, memory, tiling = a
    M, K, N = case
    # 單塊：和 RTL T1 相同，全部資料一次放進 scratchpad。ONNXim 一塊只能用 scratchpad 的一半，所以容量給 512 KiB
    tag, spad = ("_single", 512) if tiling == "single" else ("", 256)
    cfg = make_config(dim, spad_kib=spad, **(FAST if memory == "fast" else {}))
    log = LOGS / f"calibration/ws{dim}_{M}x{K}x{N}_{memory}_{tiling}.log"
    text, err = run_sim(cfg, f"matmul_{M}x{K}x{N}{tag}", log, "debug")
    tile = mapping_in(text)[0] if tiling == "default" else tuple(up(x, dim) * dim for x in case)
    err = check_run(text, err, cfg=cfg, dim=dim, M=M, K=K, N=N, tile=tile, stacks=1 if memory == "hbm2x1" else None, spad_kib=spad, acc_kib=64, dma_bytes=256)
    if err:
        return dict(array=f"{dim}x{dim}", M=M, K=K, N=N, memory=memory, tiling=tiling, rtl_t1_cycles=RTL[dim, M, K, N], checker="FAIL: " + "；".join(err), log=rel(log))
    p = parse(text)
    cyc, gap = window(p["gemm"], dim)
    r = (M - 1) % dim + 1
    return dict(array=f"{dim}x{dim}", M=M, K=K, N=N, memory=memory, tiling=tiling, tiles=up(M, tile[0]) * up(K, tile[1]) * up(N, tile[2]),
                rtl_t1_cycles=RTL[dim, M, K, N], onnxim_cycles=cyc, error_pct=f"{100 * (cyc / RTL[dim, M, K, N] - 1):.2f}", gap_cycles=gap,
                formula_cycles=p["cores"][0]["gemm_count"] * dim + max(r, 4) + 2 * dim + 13,
                sim_cycles=p["sim_cycles"], read_bytes=p["dram"]["read_bytes"], write_bytes=p["dram"]["write_bytes"], checker="PASS", log=rel(log))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, max(rows, key=len), lineterminator="\n", restval="")
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    stage()
    for c in CASES:
        write_model(*c)
        for d in (16, 32):
            write_model(*c, mapping=tuple(up(x, 32) * 32 for x in c), tag="_single")
    jobs = [(d, c, m, t) for d in (16, 32) for c in CASES for m, t in (("fast", "default"), ("fast", "single"), ("hbm2x1", "default"), ("hbm2x1", "single"))]
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(job, jobs))
    write(HERE / "calibration_detail.csv", rows)
    main, ok = [], True
    for r in rows:
        if (r["memory"], r["tiling"]) != ("fast", "default"):
            continue
        e = r.get("error_pct", "")
        good = r["checker"] == "PASS" and r["gap_cycles"] == 0 and abs(float(e)) <= LIMIT_T1
        scoped = r["M"] * r["K"] * r["N"] >= IN_SCOPE
        ok &= good or not scoped
        main.append(dict(array=r["array"], dataflow="WS", M=r["M"], K=r["K"], N=r["N"], rtl_t1_cycles=r["rtl_t1_cycles"],
                         onnxim_cycles=r.get("onnxim_cycles", ""), error_pct=e, checker="PASS" if good else "FAIL",
                         rtl_same_def_cycles=(s := same_def(int(r["array"].split("x")[0]), r["M"], r["K"], r["N"])),
                         error_same_def_pct=e and f"{100 * (r['onnxim_cycles'] / s - 1):.2f}"))
        print(f"{r['array']} {r['M']}x{r['K']}x{r['N']}: RTL {r['rtl_t1_cycles']} ONNXim {r.get('onnxim_cycles')} {e}% {main[-1]['checker']}{'' if scoped else '（小於 64x64x64，不列入 10% 的條件）'}")
    write(HERE / "calibration.csv", main)
    t1_ok, sp_ok, sp_big = ok, True, True
    t = {(r["array"], r["M"], r["K"], r["N"]): r for r in main}
    for c in CASES:
        a, b = t["16x16", *c], t["32x32", *c]
        if not (a["onnxim_cycles"] and b["onnxim_cycles"]):
            sp_ok = sp_big = False; continue
        s_rtl, s_sim, e = speedup(c, a["onnxim_cycles"], b["onnxim_cycles"])
        sp_ok &= (good := abs(e) <= LIMIT_SPEEDUP)
        sp_big &= good or c[0] * c[1] * c[2] < IN_SCOPE
        print(f"16->32 加速比 {'x'.join(map(str, c))}: RTL {s_rtl:.3f} ONNXim {s_sim:.3f} {e:+.2f}% {'PASS' if good else 'FAIL'}")
    bad = [r for r in rows if r["checker"] != "PASS"]
    for r in bad:
        print("明細沒通過：", r["array"], r["M"], r["K"], r["N"], r["memory"], r["tiling"], r["checker"])
    sd = check_same_def()
    for x in sd:
        print("同定義的換算和 RTL monitor 不同：", x)
    print(f"T1 誤差 {LIMIT_T1:g}% 以內：{'PASS' if t1_ok else 'FAIL'}；"
          f"加速比誤差 {LIMIT_SPEEDUP:g}% 以內：全部 9 個案例 {'PASS' if sp_ok else 'FAIL'}，只看 64x64x64 以上 {'PASS' if sp_big else 'FAIL'}；明細 {len(rows) - len(bad)}/{len(rows)} PASS")
    sys.exit(0 if t1_ok and sp_ok and not bad and not sd else 1)
