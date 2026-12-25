#!/usr/bin/env python3
"""LLM 的 negative test：故意設錯，確認 llm.py 與 check_results.py 的檢查抓得到。輸出 llm_negative.csv。

用法：.work/onnxim/venv/bin/python run_llm_negative.py（先跑過 run_llm.py sweep），會重編 Simulator，不要和其他模擬同時執行。結束碼 0 = 植入的錯誤都判 FAIL、對照組都 PASS。
期望值一律維持正確設定的值，只改設定、模型、request、Simulator 或 log。
"""
import copy, sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
from concurrent.futures import ThreadPoolExecutor
import results
from check_results import check
from llm import *

D = LOGS / "llm_negative"
W, BASE = "llama3-8b-decode-b1", pt(128)
core = lambda **k: {"core_0": {**make_config(128, spad_kib=8192, acc_kib=1024)["core_config"]["core_0"], **k}}


def layer(tag, edit=None, text_edit=None, workload=W, p=BASE, layers=1, single=True, simulator=None, search=False, **override):
    cfg = {**make_config(*p.values()), **override}
    text, err = run_layers(cfg, workload, D / f"{tag}.log", layers, single, simulator, edit and {"tag": tag, **edit})
    return check_layers(text_edit(text) if text_edit else text, err, cfg=cfg, p=p, workload=workload, search=search)[0]


def head(tag, vocab=None, batch=1):
    cfg = make_config(*BASE.values())
    text, err = run_lm_head(cfg, batch, D / f"{tag}.log", vocab=vocab)
    return check_lm_head(text, err, cfg=cfg, p=BASE, batch=1)


def coverage(context=None, tag="", p=BASE, **kw):
    """decode batch 1 讀過的不重複位址，要涵蓋所有 weight 與整個 KV cache（debug 層級的 log 才有）。
    operand 101 是 weight、K、兩個殘差輸入；SiLU 前多讀的 bias 位址落在 weight 的範圍內，不增加涵蓋範圍。102 是 V 與三個 bias。"""
    T, C, b = WORKLOADS[W]
    text, err = run_layers(make_config(*p.values()), W, D / f"coverage{context or ''}{tag}.log", level="debug", edit=context and dict(tag=f"coverage{context}", request=(T, context, b)), **kw)
    o, h = parse(text)["operand"], hand(W)
    want = dict(weight=h["weight"] + h["kv_read"] // 2 + 2 * H, bias=h["kv_read"] // 2 + sum(n for _, n, bias in FC.values() if bias))
    return err + [f"{k} 涵蓋 {o[k]['unique_bytes']} bytes，至少應為 {v}" for k, v in want.items() if o[k]["unique_bytes"] < v]


def finish(f):
    """把 log 的總時間改成 f(搬運 bytes) 個 cycle。"""
    def edit(t):
        d = parse(t)["dram"]
        return re.sub(r"Simulation Finished at \d+ cycle", f"Simulation Finished at {f(d['read_bytes'] + d['write_bytes'])} cycle", t)
    return edit


def table(edit=None, drop=None, op_edit=None):
    """改 results.csv 或 llm_ops.csv 的內容後檢查。只改基準設定的 decode batch 1。op_edit(每個 op 的列)。"""
    rows, ops = copy.deepcopy(results.load()), results.load(HERE / "llm_ops.csv")
    r = next(r for r in rows if (r["workload"], r["config"]) == (W, name_of(BASE)))
    if edit:
        r.update({k: str(v) for k, v in edit(r).items()})
    if drop:
        rows.remove(r)
    if op_edit:
        op_edit({o["op"]: o for o in ops if (o["workload"], o["config"]) == (W, name_of(BASE))})
    return check(rows, ops)


def double(r, keys):
    return {k: 2 * int(r[k]) for k in keys}


def double_ops(ops):
    for o in ops.values():
        o.update({k: str(v) for k, v in double(o, ("read_bytes", "write_bytes")).items()})


GIVEN, PACKED, OLD = VARIANTS / "given_tiling", VARIANTS / "packed_kv", VARIANTS / "no_attention_fix"
tiles = lambda: write_tiles(P512, tiles_of(P512, BASE, True))
CASES = [
    # (說明, 植入錯誤, 執行)
    ("decode batch 1，128x128，基準設定", False, lambda: layer("control")),
    ("decode batch 1，DMA 64", False, lambda: layer("control_dma64", p=pt(128, dma=64))),
    ("prefill 512 tokens，128x128", False, lambda: layer("control_p512", workload=P512)),
    ("輸出層", False, lambda: head("control_head")),
    ("prefill 512 tokens，用搜尋的切塊", False, lambda: layer("control_tiles", tiles(), workload=P512, simulator=GIVEN, search=True)),
    ("weight 與 KV cache 的每個位址都有讀到", False, lambda: coverage()),
    ("同上，scratchpad 256 KiB，weight 依切塊存放、KV 位址修正（兩個實驗用的 patch）", False, lambda: coverage(tag="_packed", p=pt(128, spad=256), simulator=PACKED)),
    ("位址涵蓋：scratchpad 256 KiB，正式的 Simulator（已知問題：context 切塊時每塊都讀同一段 KV）", True, lambda: coverage(tag="_sp256", p=pt(128, spad=256))),
    ("位址涵蓋：context 少 32 個 token", True, lambda: coverage(2016)),
    ("Simulator：attention 最後的乘除用整個 prompt 的長度（上游原版），prefill 512 tokens", True, lambda: layer("sim_attention", workload=P512, simulator=OLD)),
    ("切塊：應為內建規則，用搜尋的切塊跑，prefill 512 tokens", True, lambda: layer("wrong_tiles", tiles(), workload=P512, simulator=GIVEN)),
    ("向量單元：加寬成 4 倍，prefill 512 tokens", True, lambda: layer("vector4", workload=P512, core_config=core(vector_process_bit=128 * 128))),
    ("precision：INT8 設成 2 bytes", True, lambda: layer("precision2", precision=2)),
    ("陣列：應為 128x128，設成 64x64", True, lambda: layer("dim64", core_config=core(core_width=64, core_height=64))),
    ("頻寬：1 個 stack 設成 16 個 channel", True, lambda: layer("channels16", dram_channels=16)),
    ("DMA：應為 256 bytes/cycle，設成 64", True, lambda: layer("dma64", icnt_injection_ports_per_core=2)),
    ("DMA：應為 256 bytes/cycle，interconnect 時脈設成 500 MHz", True, lambda: layer("icnt500", icnt_freq=500)),
    ("容量：scratchpad 應為 8 MiB，設成 4 MiB", True, lambda: layer("spad4096", core_config=core(spad_size=4096))),
    ("容量：accumulator 應為 1 MiB，設成 256 KiB", True, lambda: layer("acc256", core_config=core(accum_spad_size=256))),
    ("request：已有的 context 應為 2048，設成 1024", True, lambda: layer("context1024", dict(request=(1, 1024, 1)))),
    ("request：batch 應為 1，設成 2", True, lambda: layer("batch2", dict(request=(1, 2048, 2)))),
    ("request：decode 應算 1 個 token，設成 2 個", True, lambda: layer("tokens2", dict(request=(2, 2048, 1)))),
    ("模型：KV heads 應為 8，設成 32", True, lambda: layer("kvheads32", dict(model=dict(num_kv_heads=32)))),
    ("模型：intermediate 應為 14336，設成 11008", True, lambda: layer("inter11008", dict(model=dict(intermediate_size=11008)))),
    ("模型：應模擬 1 層，跑成 2 層", True, lambda: layer("two_layers", layers=2, single=False)),
    ("輸出層：vocab 應為 128256，設成 32000", True, lambda: head("vocab32000", vocab=32000)),
    ("輸出層：batch 應為 1，設成 8", True, lambda: head("head_b8", batch=8)),
    ("log：少一個 op（ffn.fc2）", True, lambda: layer("control", text_edit=lambda t: drop_op(t, "layer0.ffn.fc2"))),
    ("log：fc1 的時間改成比陣列最少需要的少 1 cycle", True, lambda: layer("control", text_edit=lambda t: re.sub(r"(name layer0\.ffn\.fc1 tiles \d+ start )(\d+)( finish )\d+", lambda m: f"{m[1]}{m[2]}{m[3]}{int(m[2]) + 7168 * 128 - 1}", t))),
    ("log：總時間改成比搬運量 ÷ 尖峰頻寬少 1 cycle", True, lambda: layer("control", text_edit=finish(lambda b: b // 256 - 1))),
    ("log：DMA 64，總時間改成比搬運量 ÷ DMA 寬度少 1 cycle", True, lambda: layer("control_dma64", p=pt(128, dma=64), text_edit=finish(lambda b: b // 64 - 1))),
    ("log：prefill，總時間改成比 MAC 下限少 1 cycle", True, lambda: layer("control_p512", workload=P512, text_edit=finish(lambda b: hand(P512)["macs"] // 128 ** 2 - 1))),
    ("results.csv 沒有修改", False, lambda: table()),
    ("results.csv：少一列", True, lambda: table(drop=True)),
    ("results.csv：換算時沒有加輸出層", True, lambda: table(lambda r: dict(model_cycles=32 * int(r["sim_cycles"])))),
    ("results.csv：把 1 層當成整個模型", True, lambda: table(lambda r: dict(model_cycles=r["sim_cycles"]))),
    ("results.csv：陣列欄位和設定檔名不同", True, lambda: table(lambda r: dict(array_dim=64))),
    ("results.csv：tokens_per_s 用錯的 batch 算", True, lambda: table(lambda r: dict(tokens_per_s=8 * float(r["tokens_per_s"])))),
    ("results.csv：P4a 的下限被改過", True, lambda: table(lambda r: dict(p4a_lower_cycles=int(int(r["p4a_lower_cycles"]) * 1.01)))),
    ("results.csv：checker 是 FAIL 卻留著結果", True, lambda: table(lambda r: dict(checker="FAIL"))),
    ("results.csv 與 llm_ops.csv：所有搬運量一起變成 2 倍", True, lambda: table(lambda r: double(r, ("read_bytes", "write_bytes", "dram_bytes")) | dict(dram_utilization=2 * float(r["dram_utilization"])), op_edit=double_ops)),
    ("results.csv：閒置比例被改過", True, lambda: table(lambda r: dict(no_compute_fraction=0.5))),
    ("results.csv：P4a 的限制因素被改過", True, lambda: table(lambda r: dict(p4a_limited_by="bandwidth"))),
    ("results.csv：log 指到別的設定", True, lambda: table(lambda r: dict(log=r["log"].replace("dma256", "dma64")))),
    ("llm_ops.csv：attention 的向量單元 cycles 被改過", True, lambda: table(op_edit=lambda o: o["attn.Attention"].update(vector_busy="1"))),
    ("llm_ops.csv：P4a 的運算 cycles 被改過", True, lambda: table(op_edit=lambda o: o["ffn.fc1"].update(p4a_compute_cycles="1"))),
]


def drop_op(t, name):
    i = re.search(rf"LAYER id (\d+) name {re.escape(name)} ", t)[1]
    return "\n".join(x for x in t.split("\n") if f"LAYER id {i} " not in x and f"OP core 0 id {i} " not in x)


def main():
    stage()
    fresh_variant("given_tiling", lambda: build_variant("given_tiling", TILING_PATCH), TILING_PATCH)
    fresh_variant("packed_kv", lambda: build_variant("packed_kv", [PACKED_PATCH, KV_PATCH]), [PACKED_PATCH, KV_PATCH])
    fresh_variant("no_attention_fix", lambda: build_variant("no_attention_fix", "onnxim-0008-attention-tail.patch", reverse=True))
    def one(c):
        try:
            return c[2]()
        except AssertionError as x:          # 設定錯到無法解讀時也算抓到
            return [f"assert：{x}"]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, CASES))
    rows = []
    for (what, inject, _), e in zip(CASES, got):
        ok = bool(e) == inject
        rows.append(dict(injected=what if inject else f"（對照組）{what}", expected="FAIL" if inject else "PASS", checker="FAIL" if e else "PASS",
                         as_expected="yes" if ok else "NO", reason="；".join(e[:3])))
        print(("OK  " if ok else "漏抓 " if inject else "誤判 ") + rows[-1]["injected"] + " -> " + (rows[-1]["reason"] or "PASS"))
    results.write(HERE / "llm_negative.csv", rows)
    bad = [r for r in rows if r["as_expected"] != "yes"]
    print(f"{len(rows) - len(bad)}/{len(rows)} 符合預期")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
