#!/usr/bin/env python3
"""ResNet-50 的 negative test：故意設錯，確認 resnet.py、check_resnet50_model.py 與 check_results.py 的檢查抓得到。輸出 resnet50_negative.csv。

用法：.work/onnxim/venv/bin/python run_resnet50_negative.py（先跑過 check_resnet50_model.py 與 run_resnet50.py sweep），會重編 Simulator，不要和其他模擬同時執行。
結束碼 0 = 植入的錯誤都判 FAIL、對照組都 PASS。期望值一律維持正確設定的值，只改設定、模型、Simulator 或 log。
"""
import copy, sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
from concurrent.futures import ThreadPoolExecutor
import results
from check_resnet50_model import model_errors
from check_results import check_resnet
from resnet import *

D = LOGS / "resnet50_negative"
BASE = pt(128)
core = lambda **k: {"core_0": {**make_config(128, spad_kib=8192, acc_kib=1024)["core_config"]["core_0"], **k}}


def sim(tag, workload=NATIVE, edit=None, run_as=None, text_edit=None, simulator=None, p=BASE, level="info", check=None, **override):
    """run_as：實際送進去的工作負載和應該跑的不同。edit：改模型的節點。check：換成別的檢查。"""
    cfg = {**make_config(*p.values()), **override}
    m = build_model(run_as or workload, f"neg_{tag}", edit) if edit else build_model(run_as or workload)
    text, err = run_model(cfg, m, D / f"{tag}.log", simulator, level)
    if check:
        return list(err) or check(text)
    return check_model(text_edit(text) if text_edit else text, err, cfg=cfg, p=p, workload=workload)[0]


def searched(tag, search):
    """用搜尋的切塊跑 scratchpad 256 KiB；search=False 時照內建切塊檢查。"""
    p = pt(128, spad=256); cfg = make_config(*p.values())
    text, err = run_model(cfg, given_tiles(NATIVE, tiles_of_resnet(p, NATIVE, True)), D / f"{tag}.log", VARIANTS / "given_tiling")
    return check_model(text, err, cfg=cfg, p=p, workload=NATIVE, search=search)[0]


def node(nodes, name):
    return next(n for n in nodes if n.name == name)


def separate_add(nodes, init):
    """殘差相加寫成獨立的 Add 節點（ONNXim 不認得，會當成空運算）。"""
    from onnx import helper
    i, n = next((i, n) for i, n in enumerate(nodes) if n.name == "layer1.0.conv3")
    skip = n.input.pop(); n.op_type = "Conv"; n.output[0] = "conv3_out"
    nodes.insert(i + 1, helper.make_node("Add", ["conv3_out", skip], ["layer1.0.conv3"], name="add"))


def batchnorm(nodes, init):
    """卷積後面留著 BatchNormalization 節點，沒有併入 weight。"""
    from onnx import TensorProto, helper
    i, n = next((i, n) for i, n in enumerate(nodes) if n.name == "layer1.0.conv1")
    n.output[0] = "bn_in"
    init += [TensorProto(name=f"bn.{k}", data_type=TensorProto.FLOAT, dims=[64]) for k in range(4)]
    nodes.insert(i + 1, helper.make_node("BatchNormalization", ["bn_in", *(f"bn.{k}" for k in range(4))], ["layer1.0.conv1"], name="bn"))


def no_residual(nodes, init):
    n = node(nodes, "layer3.2.conv3"); n.input.pop(); n.op_type = "Conv"


def stride_in_1x1(nodes, init):
    """v1：stride 放在 1x1，不是 3x3。"""
    for s in (2, 3, 4):
        for c, v in (("conv1", 2), ("conv2", 1)):
            next(a for a in node(nodes, f"layer{s}.0.{c}").attribute if a.name == "strides").ints[:] = [v, v]


def drop_block(nodes, init):
    """少一個 block：layer3.5 拿掉。"""
    for c in ("conv1", "conv2", "conv3"):
        nodes.remove(node(nodes, f"layer3.5.{c}"))
    for n in nodes:
        for i, x in enumerate(n.input):
            if x == "layer3.5.conv3": n.input[i] = "layer3.4.conv3"


def public(tag, edit=None):
    return model_errors(build_model(NATIVE, f"neg_{tag}", edit) if edit else build_model(NATIVE))


def finish(f):
    def edit(t):
        d = parse(t)["dram"]
        return re.sub(r"Simulation Finished at \d+ cycle", f"Simulation Finished at {f(d['read_bytes'] + d['write_bytes'])} cycle", t)
    return edit


def layer_time(name, shorter_by):
    """把一層的結束時間改成比陣列最少需要的少 shorter_by cycles。"""
    def edit(t):
        n = expected_ops(128, NATIVE, tiles_of_resnet(BASE, NATIVE))[name]["array_cycles"]
        return re.sub(rf"(name {re.escape(name)} tiles \d+ start )(\d+)( finish )\d+", lambda m: f"{m[1]}{m[2]}{m[3]}{int(m[2]) + n - shorter_by}", t)
    return edit


def drop_op(t, name):
    i = re.search(rf"LAYER id (\d+) name {re.escape(name)} ", t)[1]
    return "\n".join(x for x in t.split("\n") if f"LAYER id {i} " not in x and f"OP core 0 id {i} " not in x)


def table(edit=None, drop=False, op_edit=None, both=None):
    """改 results.csv 或 resnet50_ops.csv 的內容後檢查。只改 resnet50 基準設定的那一列；both(各層的列) 把兩種算法一起改，總量也跟著改。"""
    rows, ops = copy.deepcopy(results.load()), results.load(HERE / "resnet50_ops.csv")
    k = (NATIVE, name_of(BASE))
    r = next(r for r in rows if (r["workload"], r["config"]) == k)
    if edit: r.update({a: str(v) for a, v in edit(r).items()})
    if drop: rows.remove(r)
    if both:
        for w in RESNETS:
            r, q = next(r for r in rows if (r["workload"], r["config"]) == (w, k[1])), [o for o in ops if (o["workload"], o["config"]) == (w, k[1])]
            for o in q: o.update({a: str(int(v)) for a, v in both(o).items()})
            rd, wr = (sum(int(o[c]) for o in q for c in cols) for cols in (("act_read_bytes", "weight_read_bytes", "skip_read_bytes"), ("write_bytes",)))
            r.update(read_bytes=str(rd), write_bytes=str(wr), dram_bytes=str(rd + wr), dram_utilization=f"{(rd + wr) / (int(r['model_cycles']) * 256):.4f}")
    if op_edit: op_edit(next(o for o in ops if (o["workload"], o["config"], o["op"]) == (*k, "conv1")))
    return check_resnet(rows, ops)


def cases(v):
    small = pt(128, spad=1024)      # conv1 的 kernel 會被切成兩段
    return [
        # (說明, 植入錯誤, 執行)
        ("128x128，基準設定", False, lambda: sim("control")),
        ("128x128，攤平 kernel", False, lambda: sim("control_flat", FLAT)),
        ("scratchpad 1 MiB（kernel 有切塊）", False, lambda: sim("control_sp1024", p=small)),
        ("16x16", False, lambda: sim("control_ws16", p=pt(16))),
        ("每個 tensor 的每個位址都有讀寫到", False, lambda: sim("coverage", level="debug", check=coverage_errors)),
        ("同上，攤平 kernel", False, lambda: sim("coverage_flat", FLAT, level="debug", check=coverage_errors)),
        ("模型形狀和公開的 ONNX 檔相同", False, lambda: public("control")),
        ("scratchpad 256 KiB，用搜尋的切塊", False, lambda: searched("control_tiles", True)),
        ("切塊：應為內建規則，用搜尋的切塊跑", True, lambda: searched("wrong_tiles", False)),
        ("scratchpad 512 KiB，內建切塊（ONNXim 停在 assert，不是植入的錯誤）", True, lambda: sim("sp512", p=pt(128, spad=512))),
        ("Simulator：Conv 的 weight 位址是上游原版", True, lambda: sim("sim_weight", simulator=v["neg_weight"])),
        ("同上，只用涵蓋範圍檢查", True, lambda: sim("sim_weight_cov", simulator=v["neg_weight"], level="debug", check=coverage_errors)),
        ("Simulator：沒有讀殘差相加的輸入（上游原版）", True, lambda: sim("sim_residual", simulator=v["no_residual"])),
        ("Simulator：kernel 切塊沒有上限（上游原版），scratchpad 1 MiB", True, lambda: sim("sim_split", simulator=v["no_split_fix"], p=small)),
        ("Simulator：stride 不同的兩層共用切塊（上游原版）", True, lambda: sim("sim_stride", simulator=v["no_stride_fix"])),
        ("模型：殘差相加寫成獨立的 Add，ONNXim 不認得", True, lambda: sim("model_add", edit=separate_add)),
        ("模型：留著 BatchNormalization，ONNXim 不認得", True, lambda: sim("model_bn", edit=batchnorm)),
        ("模型：有一層少了殘差相加", True, lambda: sim("model_noskip", edit=no_residual)),
        ("同上，和公開的 ONNX 檔比較", True, lambda: public("model_noskip", no_residual)),
        ("模型：stride 放在 1x1（v1）", True, lambda: sim("model_v1", edit=stride_in_1x1)),
        ("同上，和公開的 ONNX 檔比較", True, lambda: public("model_v1", stride_in_1x1)),
        ("模型：少一個 block", True, lambda: sim("model_block", edit=drop_block)),
        ("模型：應為原本的做法，跑成攤平 kernel", True, lambda: sim("model_flat", run_as=FLAT)),
        ("模型：應為攤平 kernel，跑成原本的做法", True, lambda: sim("model_native", FLAT, run_as=NATIVE)),
        ("precision：INT8 設成 2 bytes", True, lambda: sim("precision2", precision=2)),
        ("陣列：應為 128x128，設成 64x64", True, lambda: sim("dim64", core_config=core(core_width=64, core_height=64))),
        ("頻寬：1 個 stack 設成 16 個 channel", True, lambda: sim("channels16", dram_channels=16)),
        ("DMA：應為 256 bytes/cycle，設成 64", True, lambda: sim("dma64", icnt_injection_ports_per_core=2)),
        ("容量：scratchpad 應為 8 MiB，設成 4 MiB", True, lambda: sim("spad4096", core_config=core(spad_size=4096))),
        ("容量：accumulator 應為 1 MiB，設成 256 KiB", True, lambda: sim("acc256", core_config=core(accum_spad_size=256))),
        ("log：少一層（layer2.1.conv2）", True, lambda: sim("control", text_edit=lambda t: drop_op(t, "layer2.1.conv2"))),
        ("log：conv1 的時間改成比陣列最少需要的少 1 cycle", True, lambda: sim("control", text_edit=layer_time("conv1", 1))),
        ("log：總時間改成比搬運量 ÷ 尖峰頻寬少 1 cycle", True, lambda: sim("control", text_edit=finish(lambda b: b // 256 - 1))),
        ("log：DMA 64，總時間改成比搬運量 ÷ DMA 寬度少 1 cycle", True, lambda: sim("control_dma64", p=pt(128, dma=64), text_edit=finish(lambda b: b // 64 - 1))),
        ("log：16x16，總時間改成比 MAC 下限少 1 cycle", True, lambda: sim("control_ws16", p=pt(16), text_edit=finish(lambda b: MACS // 256 - 1))),
        ("results.csv 與 resnet50_ops.csv 沒有修改", False, lambda: table()),
        ("results.csv：少一列", True, lambda: table(drop=True)),
        ("results.csv：model_cycles 被改過", True, lambda: table(lambda r: dict(model_cycles=int(r["sim_cycles"]) - 1000))),
        ("results.csv：陣列欄位和設定檔名不同", True, lambda: table(lambda r: dict(array_dim=64))),
        ("results.csv：P4a 的下限被改過", True, lambda: table(lambda r: dict(p4a_lower_cycles=int(int(r["p4a_lower_cycles"]) * 1.01)))),
        ("results.csv：checker 是 FAIL 卻留著結果", True, lambda: table(lambda r: dict(checker="FAIL"))),
        ("兩個 CSV、兩種算法：activation 讀取量一起少一半", True, lambda: table(both=lambda o: dict(act_read_bytes=int(o["act_read_bytes"]) // 2))),
        ("兩個 CSV、兩種算法：沒有讀 activation", True, lambda: table(both=lambda o: dict(act_read_bytes=0))),
        ("兩個 CSV、兩種算法：所有搬運量一起變成 2 倍", True, lambda: table(both=lambda o: {c: 2 * int(o[c]) for c in ("act_read_bytes", "weight_read_bytes", "skip_read_bytes", "write_bytes")})),
        ("results.csv：閒置比例被改過", True, lambda: table(lambda r: dict(no_compute_fraction=0.9999))),
        ("results.csv：P4a 的限制因素被改過", True, lambda: table(lambda r: dict(p4a_limited_by="bandwidth"))),
        ("results.csv：填了每秒 token 數", True, lambda: table(lambda r: dict(tokens_per_s=9))),
        ("results.csv：log 指到別的檔案", True, lambda: table(lambda r: dict(log="x.log"))),
        ("resnet50_ops.csv：P4a 的運算 cycles 被改過", True, lambda: table(op_edit=lambda o: o.update(p4a_compute_cycles="1"))),
        ("resnet50_ops.csv：conv1 的 weight 讀取量少一半", True, lambda: table(op_edit=lambda o: o.update(weight_read_bytes=int(o["weight_read_bytes"]) // 2))),
    ]


def main():
    stage()
    v = dict(neg_weight=fresh_variant("resnet_neg_weight", lambda: build_variant("resnet_neg_weight", "negative/conv-weight.patch"), "negative/conv-weight.patch"),
             no_residual=fresh_variant("no_residual", lambda: build_variant("no_residual", ["onnxim-0007-conv-flatten.patch", "onnxim-0006-conv-residual.patch"], reverse=True)),
             no_split_fix=fresh_variant("no_split_fix", lambda: build_variant("no_split_fix", "onnxim-0005-conv-tiling.patch", reverse=True, only="src/operations/*")),
             no_stride_fix=fresh_variant("no_stride_fix", lambda: build_variant("no_stride_fix", "onnxim-0005-conv-tiling.patch", reverse=True, only="src/Mapping.h")))
    fresh_variant("given_tiling", lambda: build_variant("given_tiling", TILING_PATCH), TILING_PATCH)
    C = cases(v)
    def one(c):
        try:
            return c[2]()
        except AssertionError as x:          # 設定錯到無法解讀時也算抓到
            return [f"assert：{x}"]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, C))
    rows = []
    for (what, inject, _), e in zip(C, got):
        ok = bool(e) == inject
        rows.append(dict(injected=what if inject else f"（對照組）{what}", expected="FAIL" if inject else "PASS", checker="FAIL" if e else "PASS",
                         as_expected="yes" if ok else "NO", reason="；".join(e[:3])))
        print(("OK  " if ok else "漏抓 " if inject else "誤判 ") + rows[-1]["injected"] + " -> " + (rows[-1]["reason"] or "PASS"))
    results.write(HERE / "resnet50_negative.csv", rows)
    bad = [r for r in rows if r["as_expected"] != "yes"]
    print(f"{len(rows) - len(bad)}/{len(rows)} 符合預期")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
