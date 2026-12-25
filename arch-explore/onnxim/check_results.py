#!/usr/bin/env python3
"""檢查 results.csv、llm_ops.csv 與 resnet50_ops.csv。只用標準函式庫，不需要執行 ONNXim，也不看 log。結束碼 0 是 PASS。

每個 op 的讀寫 bytes、MAC、陣列最少需要的 cycles、向量單元的 cycles，都由矩陣形狀與切塊規則（tiling.py）重新算一次，必須和 CSV 完全相同；
再重算整個模型的換算、物理下限、利用率、閒置比例、每秒 token 數與 P4a 的預測。模擬時的檢查在 llm.py 的 check_layers() 與 resnet.py 的 check_model()。
cycles 本身只能檢查上下限與各 op 的合計，無法重算；要確認就重跑模擬。
"""
import sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
import csv
from functools import lru_cache
import results
from llm import *
import resnet

P4A_SWEEP = {(r["workload"], int(r["array_dim"])): r for r in csv.DictReader((HERE.parent / "bandwidth/sweep.csv").open())
             if (r["mem_bytes_per_cycle"], r["dma_bytes_per_cycle"], r["spad_kib"]) == ("256", "256", "8192")}
POINT = ("array_dim", "stacks", "dma_bytes_per_cycle", "spad_kib", "acc_kib")


@lru_cache(None)
def llm_want(workload, point):
    """llm_ops.csv 每一列由形狀與切塊決定的欄位。"""
    p, b, out = pt(*point), WORKLOADS[workload][2], {}
    for o, w in expected_ops(p["dim"], workload, tiles_of(workload, p)).items():
        if o.endswith("cat"):
            continue
        x = out.setdefault("attn.Attention" if "Attention" in o else o, dict.fromkeys(("read_bytes", "write_bytes", "macs", "array_min_cycles", "vector_busy"), 0))
        for k, v in dict(read_bytes=sum(w["reads"].values()), write_bytes=w["write"], macs=w["macs"], array_min_cycles=w["array_cycles"], vector_busy=w["vector_busy"]).items():
            x[k] += v
    rd, wr = expected_bytes(b, H, L["vocab"], lm_head_tile(b, p), p["dim"])
    out["lm_head"] = dict(read_bytes=rd, write_bytes=wr, macs=b * H * L["vocab"], vector_busy=0,
                          array_min_cycles=up(b, p["dim"]) * up(H, p["dim"]) * up(L["vocab"], p["dim"]) * p["dim"])
    pr = predict(workload, p)
    return {o: {**x, **p4a_op(pr, o)} for o, x in out.items()}, pr


@lru_cache(None)
def resnet_want(workload, point):
    """resnet50_ops.csv 每一列由形狀與切塊決定的欄位。"""
    p = pt(*point)
    pr = resnet.predict_resnet(p)
    return {o: dict(act_read_bytes=w["reads"][100], weight_read_bytes=w["reads"][101], skip_read_bytes=w["reads"].get(103, 0), write_bytes=w["write"], macs=w["macs"],
                    array_min_cycles=w["array_cycles"], p4a_compute_cycles=pr["ops"][o]["compute"], p4a_bytes=pr["ops"][o]["read"] + pr["ops"][o]["write"])
            for o, w in resnet.expected_ops(p["dim"], workload, resnet.tiles_of_resnet(p, workload)).items() if o not in resnet.SKIPPED}, pr


def check_table(rows, ops, points, want_of, repeat, last_write, macs, batch_of, special):
    """LLM 與 ResNet-50 共用的檢查。repeat(op) 是這個 op 在整個模型出現幾次；last_write 是最後一個 op 寫出的 bytes，時間不算在 op 內；special 是各自的檢查。"""
    e, by = [], {}
    have, need = {(r["workload"], r["config"]) for r in rows}, {(w, name_of(p)) for w, p in points}
    if have != need or len(rows) != len(need):
        e.append(f"列不完整：少 {sorted(need - have)[:3]}，多 {sorted(have - need)[:3]}，共 {len(rows)} 列")
    for o in ops:
        by.setdefault((o["workload"], o["config"]), []).append(o)
    e += [f"各 op 的 CSV 有多餘的列：{k}" for k in set(by) - have]
    for r in rows:
        w, bad = r["workload"], lambda s: e.append(f"{r['workload']} {r['config']}：{s}")
        if r["checker"] != "PASS":
            if any(r[k] for k in results.RESULT):
                bad("checker 不是 PASS，卻留有結果")
            continue
        if w not in {x for x, _ in points}:
            continue
        i = lambda k: int(r[k])
        p = pt(*map(i, POINT))
        f = HERE / f"configs/{r['config']}.json"
        if r["config"] != name_of(p) or not f.exists() or json.loads(f.read_text()) != make_config(*p.values()):
            bad("設定檔名、欄位與 configs/ 的內容不一致")
        want, pr = want_of(w, tuple(p.values()))
        cyc, total = i("model_cycles"), i("dram_bytes")
        if (i("mac_ops"), i("batch")) != (macs(w), batch_of(w)):
            bad("MAC 數或 batch 和手算不符")
        if i("read_bytes") + i("write_bytes") != total:
            bad("讀加寫不等於搬運量")
        for x in check_bounds(cyc, macs(w), total, p):
            bad(x)
        near = lambda k, v: abs(float(r[k]) - v) <= 0.00006
        if not near("dram_utilization", total / (cyc * 256 * p["stacks"])) or not near("array_utilization", macs(w) / (cyc * p["dim"] ** 2)):
            bad("利用率不符")
        if tuple(i(f"p4a_{k}") for k in ("compute_cycles", "transfer_bytes", "lower_cycles", "upper_cycles")) != (pr["compute"], pr["bytes"], pr["lower"], pr["upper"]) or r["p4a_limited_by"] != pr["limited_by"]:
            bad("P4a 的預測和公式不符")
        s = P4A_SWEEP.get((w.replace("-flat", ""), p["dim"]))
        if s and int(s["compute_cycles"]) != pr["compute"]:
            bad("P4a 的運算 cycles 和 sweep.csv 不符")
        if r["position"] != ("below_lower" if cyc < pr["lower"] else "above_upper" if cyc > pr["upper"] else "inside"):
            bad("position 不符")
        if r["log"] != f".work/onnxim/logs/{'resnet50' if w.startswith('resnet50') else 'llm'}/{w}/{r['config']}.log":
            bad("log 的檔名和工作負載、設定不符")
        q = {o["op"]: o for o in by.get((w, r["config"]), [])}
        if set(q) != set(want) or len(q) != len(by.get((w, r["config"]), [])):
            bad("各 op 的 CSV 列不完整"); continue
        for o, x in q.items():
            if diff := [k for k, v in want[o].items() if x.get(k) != str(v)]:
                bad(f"{o} 的 {'、'.join(diff)} 和手算不符")
            if int(x["cycles"]) < max(int(x["array_min_cycles"]), int(x.get("vector_busy", 0)), int(x["macs"]) / p["dim"] ** 2):
                bad(f"{o} 的時間小於陣列或向量單元最少需要的 cycles")
        tot = lambda *ks: sum(repeat(o) * int(x.get(k, 0)) for o, x in q.items() for k in ks)
        if tot("read_bytes", "act_read_bytes", "weight_read_bytes", "skip_read_bytes") != i("read_bytes") or tot("write_bytes") != i("write_bytes"):
            bad("各 op 的搬運量合計不等於總量")
        layers = max(map(repeat, q))
        # op 在最後一個寫出指令送出時就算結束，所以總時間比各 op 合計多出「最後一個 op 的寫出量 ÷ 頻寬」與少量延遲
        gap = (cyc - tot("cycles")) / layers
        if not 0 <= gap <= last_write(w) / min(p["dma"], 256 * p["stacks"]) + 100:
            bad(f"各 op 的時間合計和總時間（LLM 是每層）差 {gap:.0f} cycles，超過最後寫出需要的時間")
        # 每個 cycle 只屬於三種狀態之一：陣列在工作、只有向量單元在工作、兩者都閒置
        if abs(tot("array_busy", "vector_only", "no_compute") - cyc) > 4 * layers * len(q):
            bad("陣列工作、只有向量單元工作、全部閒置的 cycles 合計不等於總時間")
        if not near("no_compute_fraction", tot("no_compute") / cyc) or not near("vector_only_fraction", tot("vector_only") / cyc):
            bad("閒置或只有向量單元工作的比例和各 op 的合計不符")
        special(r, i, cyc, bad)
    return e


def check(rows, ops):
    def special(r, i, cyc, bad):
        T, C, b = WORKLOADS[r["workload"]]
        if (i("new_tokens"), i("context_tokens")) != (T, C):
            bad("token 數不符")
        if (i("simulated_layers"), i("model_layers")) != (1, L["layers"]) or cyc != i("model_layers") * i("sim_cycles") + i("output_layer_cycles"):
            bad("model_cycles 不等於 32 層加輸出層")
        if ("decode" in r["workload"]) != bool(r["tokens_per_s"]) or r["tokens_per_s"] and abs(float(r["tokens_per_s"]) - b * 1e9 / cyc) > 0.0006:
            bad("tokens_per_s 不符")
        if r["output_layer_log"] != f".work/onnxim/logs/llm/lm_head_b{b}/{r['config']}.log":
            bad("輸出層 log 的檔名和設定不符")
    batch = lambda w: WORKLOADS[w][2]
    return check_table([r for r in rows if r["workload"].startswith("llama3-")], ops, POINTS, llm_want, lambda o: 1 if o == "lm_head" else L["layers"],
                       lambda w: WORKLOADS[w][0] * batch(w) * H, lambda w: model_total(w)["macs"], batch, special)


def check_resnet(rows, ops):
    def special(r, i, cyc, bad):
        if (i("simulated_layers"), i("model_layers"), i("output_layer_cycles")) != (resnet.N_LAYERS, resnet.N_LAYERS, 0) or cyc != i("sim_cycles"):
            bad("model_cycles 不等於 sim_cycles，或層數不符")
        if r["tokens_per_s"] or r["new_tokens"] or r["context_tokens"] or r["output_layer_log"]:
            bad("ResNet-50 不該有 token 數、每秒 token 數或輸出層 log")
    return check_table([r for r in rows if r["workload"].startswith("resnet50")], ops, resnet.RESNET_POINTS, resnet_want, lambda o: 1,
                       lambda w: resnet.FC_OUT, lambda w: resnet.MACS, lambda w: 1, special)


if __name__ == "__main__":
    e = check(results.load(), results.load(HERE / "llm_ops.csv"))
    e2 = check_resnet(results.load(), results.load(HERE / "resnet50_ops.csv"))
    print("\n".join((e + e2)[:20]) or f"PASS：LLM {len(POINTS)} 列，ResNet-50 {len(resnet.RESNET_POINTS)} 列")
    sys.exit(bool(e + e2))
