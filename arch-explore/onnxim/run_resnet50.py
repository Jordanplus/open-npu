#!/usr/bin/env python3
"""用 ONNXim + HBM2 跑 ResNet-50（224x224、INT8、batch 1），當 LLM 的對照。

用法：.work/onnxim/venv/bin/python run_resnet50.py [sweep] [sensitivity]，不給參數時兩項都做
  sweep        results.csv（workload 以 resnet50 開頭的列）、resnet50_ops.csv
  sensitivity  resnet50_sensitivity.csv：第一次載入 weight 的時間、每個運算指令只算一列輸出、記憶體不受限、換成搜尋的切塊時的比較；resnet50_tiling.csv 列出兩種切塊
跑完的模擬會留在 .work/onnxim/logs/resnet50，設定、模型、Simulator 都沒變時直接沿用；加 --force 全部重跑。
結束碼 0 = 每一點的檢查都 PASS。全部重跑約 3 分鐘。
"""
import sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
from resnet import *
import results
from run_calibration import FAST
from run_llm import run_all

D = LOGS / "resnet50"


def simulate(workload, p, tag="", simulator=None, check=True, search=False, **override):
    """回傳 (錯誤清單, parse 結果, 期望值, log)。check=False 給改過運算指令的 Simulator 用：指令數不同，只檢查讀寫量、MAC 與物理下限。"""
    cfg = make_config(p["dim"], p["stacks"] or 1, p["dma"], p["spad"], p["acc"], **override)
    log = D / f"{workload}/{name_of(p)}{tag}.log"
    text, err = run_model(cfg, given_tiles(workload, tiles_of_resnet(p, workload, True)) if search else build_model(workload), log, simulator)
    e, r, want = check_model(text, err, cfg=cfg, p=p, workload=workload, check_gemm=check, search=search)
    return e, r, want, log


def point(a):
    """正式掃描的一點。回傳 (results.csv 的一列, resnet50_ops.csv 的 54 列)。"""
    workload, p = a
    e, r, want, log = simulate(workload, p)
    pr = predict_resnet(p)
    row = dict(config=name_of(p), workload=workload, array_dim=p["dim"], stacks=p["stacks"], dma_bytes_per_cycle=p["dma"], spad_kib=p["spad"], acc_kib=p["acc"], batch=1,
               mac_ops=MACS, p4a_compute_cycles=pr["compute"], p4a_transfer_bytes=pr["bytes"], p4a_lower_cycles=pr["lower"], p4a_upper_cycles=pr["upper"],
               p4a_limited_by=pr["limited_by"], checker="PASS" if not e else "FAIL: " + "；".join(e[:5]), log=rel(log))
    if e:
        return row, []
    cyc, rd, wr = r["sim_cycles"], r["dram"]["read_bytes"], r["dram"]["write_bytes"]
    row.update(sim_cycles=cyc, simulated_layers=N_LAYERS, model_layers=N_LAYERS, output_layer_cycles=0, model_cycles=cyc, dram_bytes=rd + wr, read_bytes=rd, write_bytes=wr,
               dram_utilization=f"{(rd + wr) / (cyc * 256 * p['stacks']):.4f}", array_utilization=f"{MACS / (cyc * p['dim'] ** 2):.4f}",
               no_compute_fraction=f"{sum(o.get('no_compute', 0) for o in r['ops'].values()) / cyc:.4f}", vector_only_fraction=f"{sum(o.get('vector_only', 0) for o in r['ops'].values()) / cyc:.4f}",
               position="below_lower" if cyc < pr["lower"] else "above_upper" if cyc > pr["upper"] else "inside")
    ops = []
    for o, w in want.items():
        if o in SKIPPED:
            continue
        g, q = r["ops"][o], pr["ops"][o]
        ops.append(dict(config=row["config"], workload=workload, op=o, cycles=g["finish"] - g["start"], array_min_cycles=w["array_cycles"], array_busy=g["array_busy"], no_compute=g["no_compute"],
                        act_read_bytes=w["reads"][100], weight_read_bytes=w["reads"][101], skip_read_bytes=w["reads"].get(103, 0), write_bytes=w["write"], macs=w["macs"],
                        p4a_compute_cycles=q["compute"], p4a_bytes=q["read"] + q["write"]))
    return row, ops


BASES = [(w, pt(d)) for w in RESNETS for d in (16, 32, 64, 128)]
# 128x128 常停下來等資料的設定，只比第一次載入 weight 的時間
RESTART = [(w, pt(128, **k)) for w in RESNETS for k in (dict(dma=64), dict(spad=256), dict(acc=256))]
SENS = [(w, p, v) for v in ("load_2d-1", "row_commands", "no_mem_limit") for w, p in BASES + (RESTART if v == "load_2d-1" else [])
        if not (v == "no_mem_limit" and p["dim"] < 64)]        # 小陣列幾乎不等資料，而且這種設定的模擬很慢
NO_BASE = pt(128, spad=512)          # 內建切塊會停在 ONNXim 的 assert，沒有正式結果可以比
TILING_POINTS = [(w, p) for w in RESNETS for p in (pt(64), pt(128), NO_BASE, pt(128, spad=256), pt(128, acc=256))]
SENS += [(w, p, "searched_tiling") for w, p in TILING_POINTS]


def tiling_rows():
    """resnet50_tiling.csv：每一層的內建切塊與搜尋的切塊，寫成輸入 channel x 輸出 channel x 輸出邊 x 輸出邊 x kernel x kernel。"""
    x = lambda t: "x".join(str(t[i]) for i in "CMPQSR")
    return [dict(config=name_of(p), workload=w, op=l["name"], builtin=x(A[l["name"]]), searched=x(B[l["name"]]))
            for w, p in TILING_POINTS for A, B in [(tiles_of_resnet(p, w), tiles_of_resnet(p, w, True))] for l in LAYERS]


def sensitivity(a):
    """variant：load_2d-1 是第一次載入 weight 改回上游的 2D - 1；row_commands 是每個運算指令只算一列輸出（Gemmini 的 LoopConv 的做法）；
    no_mem_limit 是記憶體與 DMA 極快；searched_tiling 是容量不變，改用 tiling.py 搜尋的切塊。沒有正式結果可比時，base 與 difference 欄留空。"""
    w, p, variant = a
    kw, q = {}, p
    if variant == "no_mem_limit":
        kw, q = FAST, {**p, "stacks": None}          # stacks 為 None：不檢查 DRAM 與 DMA
    elif variant == "searched_tiling":
        kw = dict(simulator=VARIANTS / "given_tiling", search=True)
    else:
        kw = dict(simulator=VARIANTS / variant, check=variant != "row_commands")
    e, r, _, log = simulate(w, q, f"_{variant}", **kw)
    e2, base, _, _ = simulate(w, p) if p != NO_BASE else ([], None, None, None)
    e = e + e2
    row = dict(config=name_of(p), workload=w, variant=variant)
    if not e:
        x, y = r["sim_cycles"], base["sim_cycles"] if base else ""
        row.update(model_cycles=x, base_model_cycles=y, difference_pct=f"{100 * (x / y - 1):.2f}" if y else "")
    return dict(row, checker="PASS" if not e else "FAIL: " + "；".join(e[:3]), log=rel(log))


if __name__ == "__main__":
    todo = [a for a in sys.argv[1:] if a != "--force"] or ["sweep", "sensitivity"]
    assert set(todo) <= {"sweep", "sensitivity"}, todo
    if "--force" in sys.argv:
        for k in D.rglob("*.key"):
            k.unlink()
    stage(); fails = []
    if "sensitivity" in todo:
        fresh_variant("load_2d-1", before_load_fix)
        fresh_variant("row_commands", lambda: build_variant("row_commands", ROW_PATCH), ROW_PATCH)
        fresh_variant("given_tiling", lambda: build_variant("given_tiling", TILING_PATCH), TILING_PATCH)
        results.write(HERE / "resnet50_tiling.csv", tiling_rows())
    if "sweep" in todo:
        out = run_all(point, RESNET_POINTS, lambda x: f"{x[0]['workload']} {x[0]['config']}: {x[0].get('model_cycles', '')} {x[0].get('position', '')} {x[0]['checker']}")
        results.save([r for r, _ in out], NATIVE)
        results.write(HERE / "resnet50_ops.csv", [o for _, ops in out for o in ops])
        fails += [r for r, _ in out if r["checker"] != "PASS"]
    if "sensitivity" in todo:
        rows = run_all(sensitivity, SENS, lambda x: " ".join(map(str, x.values())))
        results.write(HERE / "resnet50_sensitivity.csv", rows, max(rows, key=len))
        fails += [r for r in rows if r["checker"] != "PASS"]
    print("PASS" if not fails else f"FAIL：{len(fails)} 點")
    sys.exit(bool(fails))
