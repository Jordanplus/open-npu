#!/usr/bin/env python3
"""用 ONNXim + HBM2 跑 Llama 3 8B INT8，prefill 與 decode 分開。

用法：.work/onnxim/venv/bin/python run_llm.py [sweep] [scaling] [sensitivity]，不給參數時三項都做
  sweep        results.csv（workload 以 llama3- 開頭的列）、llm_ops.csv
  scaling      llm_scaling.csv：直接模擬多層，核對「1 層 x 32」的換算
  sensitivity  llm_sensitivity.csv：第一次載入 weight 的時間、向量單元寬度、記憶體不受限、換成搜尋的切塊時的比較；llm_tiling.csv 列出兩種切塊
跑完的模擬會留在 .work/onnxim/logs/llm，設定、模型、Simulator 都沒變時直接沿用；加 --force 全部重跑。
結束碼 0 = 每一點的檢查都 PASS。全部重跑約 1.5～2 小時。
"""
import csv, sys, threading
from concurrent.futures import ThreadPoolExecutor
import sys; sys.dont_write_bytecode = True  # noqa: E702
from llm import *
import results
from run_calibration import FAST

D = LOGS / "llm"
HEAVY = threading.Semaphore(1)       # 小陣列的 prefill 指令很多，一次模擬要 4～7 GB 記憶體，不同時跑


def simulate(workload, p, tag="", layers=1, single=True, simulator=None, search=False, packed=False, vec=1, **override):
    """跑層的部分。回傳 (錯誤清單, parse 結果, 期望值, log)。search：用搜尋的切塊，Simulator 要有 given-tiling.patch。"""
    cfg = make_config(p["dim"], p["stacks"] or 1, p["dma"], p["spad"], p["acc"], **override)
    log = D / f"{workload}/{name_of(p)}{tag}.log"
    heavy = "prefill" in workload and p["dim"] <= 32 or layers > 8
    with HEAVY if heavy else threading.Lock():
        text, err = run_layers(cfg, workload, log, layers, single, simulator, edit=write_tiles(workload, tiles_of(workload, p, True, packed)) if search else None)
    return *check_layers(text, err, cfg=cfg, p=p, workload=workload, layers=layers, search=search, packed=packed, vec=vec), log


def lm_head(p, batch, tag="", simulator=None, search=False, packed=False, vec=1, **override):
    cfg = make_config(p["dim"], p["stacks"] or 1, p["dma"], p["spad"], p["acc"], **override)
    log = D / f"lm_head_b{batch}/{name_of(p)}{tag}.log"
    text, err = run_lm_head(cfg, batch, log, simulator, tile=lm_head_tile(batch, p, True, packed) if search else None)
    return check_lm_head(text, err, cfg=cfg, p=p, batch=batch, search=search, packed=packed), parse(text), log


def point(a):
    """正式掃描的一點。回傳 (results.csv 的一列, llm_ops.csv 的幾列)。"""
    workload, p = a
    T, C, b = WORKLOADS[workload]
    e, r, want, log = simulate(workload, p)
    e2, r2, log2 = lm_head(p, b)
    e = e + [f"輸出層：{x}" for x in e2]
    pr, tot = predict(workload, p), model_total(workload)
    row = dict(config=name_of(p), workload=workload, array_dim=p["dim"], stacks=p["stacks"], dma_bytes_per_cycle=p["dma"], spad_kib=p["spad"], acc_kib=p["acc"],
               batch=b, new_tokens=T, context_tokens=C, mac_ops=tot["macs"], p4a_compute_cycles=pr["compute"], p4a_transfer_bytes=pr["bytes"],
               p4a_lower_cycles=pr["lower"], p4a_upper_cycles=pr["upper"], p4a_limited_by=pr["limited_by"], log=rel(log), output_layer_log=rel(log2))
    if not e:
        n = L["layers"]
        rd, wr = (n * r["dram"][k] + r2["dram"][k] for k in ("read_bytes", "write_bytes"))
        cyc = n * r["sim_cycles"] + r2["sim_cycles"]
        e = check_bounds(cyc, tot["macs"], rd + wr, p)
        part = lambda k: (n * sum(o.get(k, 0) for o in r["ops"].values()) + sum(o.get(k, 0) for o in r2["ops"].values())) / cyc
        row.update(sim_cycles=r["sim_cycles"], simulated_layers=1, model_layers=n, output_layer_cycles=r2["sim_cycles"], model_cycles=cyc, dram_bytes=rd + wr,
                   dram_utilization=f"{(rd + wr) / (cyc * 256 * p['stacks']):.4f}", array_utilization=f"{tot['macs'] / (cyc * p['dim'] ** 2):.4f}",
                   tokens_per_s=f"{b * 1e9 / cyc:.3f}" if "decode" in workload else "", read_bytes=rd, write_bytes=wr,
                   no_compute_fraction=f"{part('no_compute'):.4f}", vector_only_fraction=f"{part('vector_only'):.4f}",
                   position="below_lower" if cyc < pr["lower"] else "above_upper" if cyc > pr["upper"] else "inside")
    row["checker"] = "PASS" if not e else "FAIL: " + "；".join(e[:5])
    return row, op_rows(row, r, r2, want, pr) if not e else []


def op_rows(row, r, r2, want, pr):
    group = lambda o: "attn.Attention" if "Attention" in o else o
    out = {}
    for o, w in want.items():
        g = r["ops"][f"layer0.{o}"]
        x = out.setdefault(group(o), dict(cycles=0, array_min_cycles=0, array_busy=0, vector_busy=0, vector_only=0, no_compute=0, read_bytes=0, write_bytes=0, macs=0))
        for k, v in dict(cycles=g["finish"] - g["start"], array_min_cycles=w["array_cycles"], read_bytes=sum(w["reads"].values()), write_bytes=w["write"], macs=w["macs"],
                         **{k: g.get(k, 0) for k in ("array_busy", "vector_busy", "vector_only", "no_compute")}).items():
            x[k] += v
    g = r2["ops"]["matmul"]
    out["lm_head"] = dict(cycles=r2["sim_cycles"], array_min_cycles=g["gemm"] * row["array_dim"], **{k: g[k] for k in ("array_busy", "vector_busy", "vector_only", "no_compute", "macs")},
                          read_bytes=r2["dram"]["read_bytes"], write_bytes=r2["dram"]["write_bytes"])
    for o, x in out.items():
        x.update(p4a_op(pr, o))
    return [dict(config=row["config"], workload=row["workload"], op=o, **x) for o, x in out.items() if not o.endswith("cat")]      # 不列 ONNXim 沒有模擬的 concat


SCALING = [("llama3-8b-decode-b1", pt(128), n) for n in (1, 2, 4, 32)] + [("llama3-8b-decode-b1", pt(16), 2), ("llama3-8b-decode-b1", pt(128, dma=64), 2),
           ("llama3-8b-decode-b32", pt(128), 2), (P512, pt(128), 2), (P512, pt(128), 4), (P512, pt(128, acc=256), 2), (P512, pt(128, dma=16), 2)]


def scaling(a):
    w, p, n = a
    e, r, _, log = simulate(w, p, f"_n{n}", layers=n, single=False)
    e1, r1, _, _ = simulate(w, p)
    e = e + e1
    row = dict(config=name_of(p), workload=w, layers=n)
    if not e:
        row.update(sim_cycles=r["sim_cycles"], one_layer_cycles=r1["sim_cycles"], predicted_cycles=n * r1["sim_cycles"],
                   error_pct=f"{100 * (n * r1['sim_cycles'] / r['sim_cycles'] - 1):.3f}")
    return dict(row, checker="PASS" if not e else "FAIL: " + "；".join(e[:3]), log=rel(log))


SENS_POINTS = [(w, pt(d)) for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32", P512) for d in (64, 128)] + [(P2048, pt(128))]
# 陣列比較常停下來等資料的設定，只比第一次載入 weight 的時間
RESTART_POINTS = [("llama3-8b-decode-b1", pt(128, spad=256)), ("llama3-8b-decode-b32", pt(128, dma=128)), (P512, pt(128, dma=64)), (P512, pt(128, acc=256))]
# 換切塊：每個工作負載的基準，以及用內建規則時明顯變慢的設定
TILING_POINTS = [(w, pt(128)) for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32", P512, P2048)]
TILING_POINTS += [(w, pt(128, spad=s)) for s in (512, 256) for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32", P512)]
TILING_POINTS += [(P2048, pt(128, spad=1024)), (P512, pt(128, acc=256)), (P512, pt(128, 2, 512, acc=256)), (P512, pt(128, dma=64))]
NO_BASE = (P2048, pt(128, spad=1024, acc=512))          # README.md 建議的起點；內建切塊沒有跑，沒有正式結果可以比
TILING_POINTS += [NO_BASE]
# 第一版搜尋只求搬運量最少，沒有考慮 DRAM 讀不連續的位址會變慢；保留它是為了說明「換切塊反而變慢」的原因
BYTES_POINTS = [(w, pt(128, spad=s)) for s in (512, 256) for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32")]
PACKED_POINTS = [(w, pt(128, spad=s)) for s in (8192, 512, 256) for w in ("llama3-8b-decode-b1", "llama3-8b-decode-b32", P512)]
# context 有切塊的設定：ONNXim 每一塊都讀同一段 KV 位址（讀取量正確），看改成讀各自的位址差多少
KV_POINTS = [(w, p) for w, p in POINTS if tiles_of(w, p)["attn"][1] < sum(WORKLOADS[w][:2])]
VECTOR = {"vector_x4": 4, "vector_x16": 16}
SENSITIVITY = ([(w, p, "load_2d-1") for w, p in SENS_POINTS + RESTART_POINTS] + [(w, p, v) for v in VECTOR for w, p in SENS_POINTS]
               + [(w, p, "no_mem_limit") for w, p in SENS_POINTS if w != P2048] + [(w, p, "searched_tiling") for w, p in TILING_POINTS]
               + [(w, p, "searched_bytes") for w, p in BYTES_POINTS] + [(w, p, "kv_addresses") for w, p in KV_POINTS]
               + [(w, p, v) for v in ("packed_weights", "searched_packed") for w, p in PACKED_POINTS])


def tiling_rows():
    """llm_tiling.csv：每個 op 的內建切塊、搜尋的切塊、weight 依切塊存放時搜尋的切塊，寫成 M x K x N；attention 是 query 數 x context 長度。"""
    kinds, rows = dict(builtin=(False, False), searched=(True, False), searched_packed=(True, True)), []
    for w, p in TILING_POINTS:
        t = {k: tiles_of(w, p, *a) for k, a in kinds.items()}
        for o in (*FC, "attn.Attention", "lm_head"):
            pick = lambda k: t[k]["fc"][o] if o in FC else t[k]["attn"] if o != "lm_head" else lm_head_tile(WORKLOADS[w][2], p, *kinds[k])
            rows.append(dict(config=name_of(p), workload=w, op=o, **{k: "x".join(map(str, pick(k))) if k != "searched_packed" or (w, p) in PACKED_POINTS else "" for k in kinds}))
    return rows


def sensitivity(a):
    """variant：load_2d-1 是第一次載入 weight 改回上游的 2D - 1；vector_x4、vector_x16 是向量單元加寬 4、16 倍（上游的 128x128 設定兩種都有）；
    no_mem_limit 是記憶體與 DMA 極快；searched_tiling 是容量不變，改用 tiling.py 搜尋的切塊；searched_bytes 也是搜尋的切塊，但搜尋時當作 weight 連續存放（實際上沒有）；packed_weights 是切塊不變，
    矩陣乘法的 weight 在 DRAM 中依切塊連續存放（原本是一列一列存放）；searched_packed 是兩者一起。
    kv_addresses 是 attention 的 context 切塊時，每一塊讀各自的 KV 位址（ONNXim 每塊都讀第一塊的位址）。沒有正式結果可比時（NO_BASE），base 與 difference 欄留空。"""
    w, p, variant = a
    b, kw, q = WORKLOADS[w][2], {}, p
    if variant == "load_2d-1":
        kw = dict(simulator=VARIANTS / variant)
    elif variant in VECTOR:
        core, n = make_config(p["dim"], spad_kib=p["spad"], acc_kib=p["acc"])["core_config"]["core_0"], VECTOR[variant]
        kw = dict(core_config={"core_0": {**core, "vector_process_bit": 32 * n * p["dim"]}}, vec=n)
    elif variant == "searched_tiling":
        kw = dict(simulator=VARIANTS / "given_tiling", search=True)
    elif variant == "searched_bytes":
        kw = dict(simulator=VARIANTS / "given_tiling", search=True, packed=True)
    elif variant in ("packed_weights", "kv_addresses"):
        kw = dict(simulator=VARIANTS / variant)
    elif variant == "searched_packed":
        kw = dict(simulator=VARIANTS / variant, search=True, packed=True)
    elif variant == "no_mem_limit":
        kw, q = FAST, {**p, "stacks": None}          # stacks 為 None：不檢查 DRAM 與 DMA
    e, r, _, log = simulate(w, q, f"_{variant}", **kw)
    e2, r2, _ = lm_head(q, b, f"_{variant}", **kw)
    e3, base, _, _ = simulate(w, p) if a[:2] != NO_BASE else ([], None, None, None)
    e4, base2, _ = lm_head(p, b) if base else ([], None, None)
    e = e + e2 + e3 + e4
    row = dict(config=name_of(p), workload=w, variant=variant)
    if not e:
        n = L["layers"]
        x, y = n * r["sim_cycles"] + r2["sim_cycles"], n * base["sim_cycles"] + base2["sim_cycles"] if base else ""
        row.update(model_cycles=x, base_model_cycles=y, difference_pct=f"{100 * (x / y - 1):.2f}" if y else "")
    return dict(row, checker="PASS" if not e else "FAIL: " + "；".join(e[:3]), log=rel(log))


def run_all(f, jobs, show):
    """同時最多 4 個；輸出順序照 jobs。"""
    def one(j):
        r = f(j)
        print(show(r), flush=True)
        return r
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, jobs))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--force"]
    todo = args or ["sweep", "scaling", "sensitivity"]
    assert set(todo) <= {"sweep", "scaling", "sensitivity"}, todo
    if "--force" in sys.argv:
        for k in D.rglob("*.key"):
            k.unlink()
    stage(); fails = []
    for b in (1, 8, 32):
        write_model(b, H, L["vocab"])
    if "sensitivity" in todo:
        fresh_variant("load_2d-1", before_load_fix)
        fresh_variant("given_tiling", lambda: build_variant("given_tiling", TILING_PATCH), TILING_PATCH)
        fresh_variant("packed_weights", lambda: build_variant("packed_weights", PACKED_PATCH), PACKED_PATCH)
        fresh_variant("kv_addresses", lambda: build_variant("kv_addresses", KV_PATCH), KV_PATCH)
        fresh_variant("searched_packed", lambda: build_variant("searched_packed", [TILING_PATCH, PACKED_PATCH]), [TILING_PATCH, PACKED_PATCH])
        results.write(HERE / "llm_tiling.csv", tiling_rows())
    if "sweep" in todo:
        out = run_all(point, POINTS, lambda x: f"{x[0]['workload']} {x[0]['config']}: {x[0].get('model_cycles', '')} {x[0].get('position', '')} {x[0]['checker']}")
        results.save([r for r, _ in out], "llama3-")
        results.write(HERE / "llm_ops.csv", [o for _, ops in out for o in ops])
        fails += [r for r, _ in out if r["checker"] != "PASS"]
    for name, f, jobs in (("scaling", scaling, SCALING), ("sensitivity", sensitivity, SENSITIVITY)):
        if name in todo:
            rows = run_all(f, jobs, lambda x: " ".join(map(str, x.values())))
            results.write(HERE / f"llm_{name}.csv", rows, max(rows, key=len))
            fails += [r for r in rows if r["checker"] != "PASS"]
    print(f"{'PASS' if not fails else f'FAIL：{len(fails)} 點'}")
    sys.exit(bool(fails))
