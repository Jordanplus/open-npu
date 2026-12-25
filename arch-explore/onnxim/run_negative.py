#!/usr/bin/env python3
"""negative test：故意設錯，確認 run_calibration.py 與 run_bandwidth.py 用的檢查抓得到。

用法：.work/onnxim/venv/bin/python run_negative.py；輸出 negative_tests.csv。
每一項都呼叫正式流程的同一組檢查函式，期望值維持正確設定的值。
植入錯誤的項目必須被判 FAIL；沒有植入錯誤的對照組必須 PASS。結束碼 0 = 全部符合預期。
"""
import csv, sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *
from run_bandwidth import bw_test, check_dram  # noqa: F401
from run_calibration import FAST, LIMIT_SPEEDUP, LIMIT_T1, RTL, speedup, window

D = LOGS / "negative"
CASE = (128, 128, 128)
rows = []


def record(what, errors, inject=True):
    ok = bool(errors) == inject
    rows.append(dict(injected=what if inject else f"（對照組）{what}", expected="FAIL" if inject else "PASS",
                     checker="FAIL" if errors else "PASS", as_expected="yes" if ok else "NO", reason="；".join(errors)))
    print(("OK  " if ok else "漏抓 " if inject else "誤判 ") + rows[-1]["injected"] + " -> " + (rows[-1]["reason"] or "PASS"))


def sim(name, want_dim=16, stacks=1, model=None, edit=None, t1=True, **cfg_kw):
    """用 cfg_kw 的設定跑，但以「16x16、1 個 stack、INT8、scratchpad 256 KiB、accumulator 64 KiB、DMA 256 bytes/cycle」的期望值檢查。edit 用來改 log 文字。"""
    cfg = make_config(**{"dim": 16, **cfg_kw})
    text, err = run_sim(cfg, model or "matmul_128x128x128", D / f"{name}.log", "debug")
    if edit:
        text = edit(text)
    tile = mapping_in(text)
    e = check_run(text, err, cfg=cfg, dim=want_dim, M=CASE[0], K=CASE[1], N=CASE[2], tile=tile[0] if tile else CASE, stacks=stacks, spad_kib=256, acc_kib=64, dma_bytes=256)
    if t1 and not err and (g := parse(text)["gemm"]):
        x = 100 * (window(g, want_dim)[0] / RTL[(want_dim, *CASE)] - 1)
        if abs(x) > LIMIT_T1:
            e.append(f"T1 誤差 {x:.0f}%")
    return e


def dram(name, stacks=1, **ov):
    cfg = make_config(16, stacks, 256 * stacks, **ov)
    r = bw_test(cfg, D / f"{name}.log", mib=16)
    return check_dram(cfg, stacks, r["gbs"]) if r else ["DRAM 模型沒有跑完"]


def load_time(tag, case, simulator=None):
    """用加速比條件檢查第一次載入 weight 的時間。"""
    cyc = []
    for d in (16, 32):
        text, err = run_sim(make_config(d), write_model(*case), D / f"load_{tag}_{d}.log", "debug", simulator=simulator)
        if err: return err
        cyc.append(window(parse(text)["gemm"], d)[0])
    e = speedup(case, *cyc)[2]
    return [f"加速比誤差 {e:+.1f}%"] if abs(e) > LIMIT_SPEEDUP else []


if __name__ == "__main__":
    stage()
    write_model(*CASE)
    # 對照組
    record("16x16、1 個 stack、INT8", sim("control"), inject=False)
    record("DRAM 1 個 stack", dram("dram_control"), inject=False)
    # 第一次載入 weight 的時間
    old = before_load_fix()
    for c in ((16, 16, 16), (32, 32, 32)):
        n = "x".join(map(str, c))
        record(f"加速比條件，{n}", load_time(n, c), inject=False)
        record(f"第一次載入 weight 改回 2D - 1 cycles，{n}", load_time(n + "_old", c, old))
    # 頻寬
    record("頻寬：1 個 stack 設成 16 個 channel（整體模擬）", sim("bw_channels", dram_channels=16))
    record("頻寬：1 個 stack 設成 16 個 channel（只測 DRAM）", dram("dram_channels", dram_channels=16))
    record("頻寬：dram_freq 設成 2000 MHz", dram("dram_freq2000", dram_freq=2000))
    record("頻寬：dram_freq 1200 MHz 配 2 Gb/s 的 timing preset", dram("dram_freq1200", dram_freq=1200))
    record("頻寬：channel 只設 4 個", dram("dram_ch4", dram_channels=4))
    y = HOME / "configs/ramulator2_configs/variant_badpreset.yaml"
    y.write_text((HERE / "configs" / HBM2_YAML).read_text().replace("preset: HBM2_2Gbps", "preset: HBM2_3Gbps"))
    record("頻寬：YAML 指定不存在的 timing preset", dram("dram_badpreset", dram_config_path="ramulator2_configs/variant_badpreset.yaml"))
    y = HOME / "configs/ramulator2_configs/variant_wrongpreset.yaml"
    y.write_text((HERE / "configs" / HBM2_YAML).read_text().replace("preset: HBM2_2Gbps", "preset: HBM2_2.5Gbps"))
    record("頻寬：YAML 用 2.4 Gb/s 的 preset，dram_freq 仍是 1000（整體模擬）", sim("wrong_preset", dram_config_path="ramulator2_configs/variant_wrongpreset.yaml"))
    record("頻寬：dram_freq 設成 500 MHz（整體模擬）", sim("bw_freq500", dram_freq=500))
    # DMA 寬度與容量
    record("DMA：應為 256 bytes/cycle，設成 32", sim("dma32", dma_bytes=32))
    record("容量：scratchpad 應為 256 KiB，設成 64", sim("spad64", spad_kib=64))
    record("容量：accumulator 應為 64 KiB，設成 16", sim("acc16", acc_kib=16))
    # 陣列大小
    record("陣列：要 16x16，設成 32x32", sim("dim32", dim=32))
    record("陣列：要 32x32，設成 16x16", sim("dim16", want_dim=32))
    c = make_config(16)["core_config"]["core_0"]
    record("陣列：寬 32、高 16", sim("width32", core_config={"core_0": {**c, "core_width": 32}}))
    # precision
    record("precision：INT8 設成 2 bytes", sim("precision2", precision=2))
    # 模型與 log
    write_model(64, 64, 64)
    record("模型：跑成 64x64x64", sim("wrong_model", model="matmul_64x64x64"))
    f = HOME / "models/bad_op/bad_op.onnx"
    f.parent.mkdir(exist_ok=True)
    from onnx import load
    m = load(HOME / "models/matmul_128x128x128/matmul_128x128x128.onnx"); m.graph.node[0].op_type = "MatMulInteger"
    f.write_bytes(m.SerializeToString())
    record("模型：ONNXim 不認得的運算（它只印警告）", sim("bad_op", model="bad_op"))
    # 物理下限：改 log 裡的總 cycle 數，其他不變
    fin = lambda n: (lambda t: re.sub(r"Simulation Finished at \d+ cycle", f"Simulation Finished at {n} cycle", t))
    record("log：總時間改成比 MAC 下限少 1 cycle", sim("bound_mac", edit=fin(CASE[0] * CASE[1] * CASE[2] // 256 - 1)))
    record("log：32x32 的總時間改成比搬運下限少 1 cycle（同時低於 MAC 下限）", sim("bound_bw", want_dim=32, dim=32, edit=fin((65536 + 16384) // 256 - 1)))
    with (HERE / "negative_tests.csv").open("w", newline="") as fo:
        w = csv.DictWriter(fo, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if r["as_expected"] != "yes"]
    print(f"{len(rows) - len(bad)}/{len(rows)} 符合預期")
    sys.exit(bool(bad))
