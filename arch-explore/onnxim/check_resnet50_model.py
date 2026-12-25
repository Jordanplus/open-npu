#!/usr/bin/env python3
"""核對 ResNet-50 的模型形狀，輸出 resnet50_model.csv（一列一層）。結束碼 0 = 全部相同。

用法：.work/onnxim/venv/bin/python check_resnet50_model.py（第一次會下載 51 MB 的公開 ONNX 檔到 .work/onnxim/public_model/）

resnet.py 的 layers() 是自己寫的，這裡和三個來源核對：
  1. torchvision 公布的參數量 25,557,032 與 MAC 數 4,089,184,256
  2. bandwidth/workloads.csv（P4a）每一層的 MAC、weight、輸入與輸出 bytes
  3. 公開的 ONNX 檔：每一層卷積的 weight 形狀、stride、padding，以及殘差相加接到哪裡
也核對送進 ONNXim 的兩個 ONNX 檔的節點種類，沒有 ONNXim 不認得的運算。
"""
import csv, math, sys, urllib.request
import sys; sys.dont_write_bytecode = True  # noqa: E702
from resnet import *
import results

URL = "https://huggingface.co/onnx-community/resnet-50-ONNX/resolve/b6ef686fe842388c9449c7acb7269d02c69bacfb/onnx/model_fp16.onnx"   # 由 microsoft/resnet-50 轉出
SHA256 = "0d21a5b8b9272f47770d9ad1eab741499b0c653f191f37cd5aceebbbe5b25901"
PUBLIC = WORK / "public_model/microsoft_resnet-50_fp16.onnx"
KNOWN = {"Conv", "FusedConv", "MaxPool", "GlobalAveragePool", "Flatten", "MatMul"}      # OperationFactory.cc 認得、而且這裡用到的


def fetch():
    if not PUBLIC.exists():
        PUBLIC.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "generic-client"})) as r:
            PUBLIC.write_bytes(r.read())
    if hashlib.sha256(PUBLIC.read_bytes()).hexdigest() != SHA256:
        sys.exit(f"{PUBLIC.name} 的 SHA-256 不符")


def graph(path):
    """把 ONNX 檔還原成 [(kernel, stride, pad, 輸入 channel, 輸出 channel, 輸入來自第幾層, 殘差相加的另一邊來自第幾層)] 的集合。

    層以「資料流的位置」辨認，不看名稱：Relu、Cast 直接穿過；MaxPool 記為 pool；Add 記為主分支（路徑上卷積較多的一邊）的那一層。
    """
    import onnx
    g = onnx.load(str(path)).graph
    dims = {i.name: list(i.dims) for i in g.initializer}
    src, convs, skips, depth = {i.name: ("in",) for i in g.input}, {}, {}, {"in": 0}
    for n in g.node:
        a = {x.name: list(x.ints) or x.i for x in n.attribute}
        if n.op_type in ("Conv", "FusedConv"):
            M, C, k, k2 = dims[n.input[1]]
            assert k == k2 and len(set(a["strides"])) == len(set(a["pads"])) == 1 and a.get("group", 1) == 1 and set(a.get("dilations", [1])) == {1}
            x = src[n.input[0]]
            node = ("conv", k, a["strides"][0], a["pads"][0], C, M, x)
            depth[node] = depth.get(x, 0) + 1
            convs[node] = 1
            if len(n.input) == 4:
                skips[node] = src[n.input[3]]
            src[n.output[0]] = node
        elif n.op_type == "Add":
            p, q = (src[i] for i in n.input)
            if depth[p] < depth[q]: p, q = q, p
            skips[p] = q; src[n.output[0]] = p
        elif n.op_type == "MaxPool":
            assert (a["kernel_shape"], a["strides"], a["pads"]) == ([3, 3], [2, 2], [1] * 4)
            node = ("pool", src[n.input[0]]); depth[node] = depth[src[n.input[0]]]; src[n.output[0]] = node
        else:
            src[n.output[0]] = src[n.input[0]]
    fc = [dims[i] for n in g.node if n.op_type in ("Gemm", "MatMul") for i in n.input if len(dims.get(i, [])) == 2]
    return {(c, skips.get(c)) for c in convs}, fc, [n.op_type for n in g.node], sum(math.prod(d) for d in dims.values())


def model_errors(name):
    """送進 ONNXim 的 ONNX 檔和公開檔比較。"""
    e, pub = [], graph(PUBLIC)[0]
    own, _, kinds, _ = graph(HOME / f"models/{name}/{name}.onnx")
    if own != pub:
        e.append(f"卷積或殘差相加和公開檔不同（{len(own - pub)} 層）")
    if set(kinds) - KNOWN:
        e.append(f"有 ONNXim 不認得的節點 {sorted(set(kinds) - KNOWN)}")
    if len(own) != len(LAYERS):
        e.append(f"有 {len(own)} 層不同的卷積，應為 {len(LAYERS)}")
    return e


if __name__ == "__main__":
    stage(); fetch(); e = []
    t = totals()
    if (t["macs"], t["params"]) != (MACS, PARAMS):
        e.append(f"總 MAC 與參數量 {t['macs']}／{t['params']}，應為 {MACS}／{PARAMS}")
    p4 = {r["op"]: r for r in csv.DictReader((HERE.parent / "bandwidth/workloads.csv").open()) if r["workload"] == "resnet50"}
    assert len(p4) == N_LAYERS
    size = {"in": 224 ** 2 * 3, "pool": 56 ** 2 * 64, **{l["name"]: out_of(l) ** 2 * l["M"] for l in LAYERS}}
    rows = []
    for l in LAYERS:
        q, n = p4[l["name"]], l["name"]
        rows.append(dict(op=n, input_side=l["H"], kernel=l["k"], stride=l["s"], in_channels=l["C"], out_channels=l["M"], output_side=out_of(l), input_from=l["a"], residual_from=l["skip"] or "",
                         mac_ops=macs_of(l), weight_bytes=weight_of(l), input_bytes=size[l["a"]], residual_bytes=size[l["skip"]] if l["skip"] else 0, output_bytes=size[n]))
        got = (macs_of(l), weight_of(l), out_of(l) ** 2, l["k"] ** 2 * l["C"], l["M"])
        if got != tuple(int(q[k]) for k in ("mac_ops", "weight_bytes", "M", "K", "N")):
            e.append(f"{n} 和 P4a 的 workloads.csv 不同")
    rows.append(dict(op="fc", in_channels=FC_IN, out_channels=FC_OUT, input_from="avg", residual_from="", mac_ops=FC_IN * FC_OUT, weight_bytes=FC_IN * FC_OUT, input_bytes=FC_IN, residual_bytes=0, output_bytes=FC_OUT))
    _, fc, _, params = graph(PUBLIC)
    if fc != [[FC_OUT, FC_IN]] and fc != [[FC_IN, FC_OUT]]:
        e.append(f"公開檔的 fc 形狀 {fc}")
    folded = t["weight"] + sum(l["M"] for l in LAYERS) + FC_OUT        # 公開檔已把 BatchNorm 併入，每個輸出 channel 剩一個 bias
    if params != folded:
        e.append(f"公開檔的參數量 {params}，應為 {folded}")
    for w in RESNETS:
        e += [f"{w}：{x}" for x in model_errors(build_model(w))]
    results.write(HERE / "resnet50_model.csv", rows)
    print("\n".join(e) or f"PASS：{N_LAYERS} 層；MAC {t['macs']:,}；參數 {t['params']:,}（weight {t['weight']:,}）；和 P4a、公開 ONNX 檔（{SHA256[:12]}…）的形狀都相同")
    sys.exit(bool(e))
