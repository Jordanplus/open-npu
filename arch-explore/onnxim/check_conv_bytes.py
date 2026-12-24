#!/usr/bin/env python3
"""說明用的測試（不影響校正的 PASS/FAIL）：ONNXim 的 Conv 少算 weight 的讀取量。

用法：.work/onnxim/venv/bin/python check_conv_bytes.py；輸出 conv_bytes.csv。
原因在 src/operations/ConvWS.cc 的 make_weight_address()：layout 為 NHWC 時，位址只用到 M / core_width（輸出 channel 的組別），
沒有用到 M % core_width，所以同一組的 core_width 個輸出 channel 都對到同一段位址，重複的位址被合併成一次讀取。
單層 Conv：輸入 HxHxC、1x1 kernel、M 個輸出 channel；整層一塊，每筆資料理論上只讀一次。
"""
import csv
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *


def conv_model(H, C, M):
    from onnx import TensorProto, helper
    name = f"conv_{H}x{H}x{C}_{M}"
    d = HOME / "models" / name; d.mkdir(parents=True, exist_ok=True)
    g = helper.make_graph([helper.make_node("Conv", ["A", "W"], ["C"], name="conv", kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1], dilations=[1, 1], group=1)], name,
                          [helper.make_tensor_value_info("A", TensorProto.INT8, [1, C, H, H])], [helper.make_tensor_value_info("C", TensorProto.INT8, [1, M, H, H])],
                          initializer=[TensorProto(name="W", data_type=TensorProto.INT8, dims=[M, C, 1, 1])])
    (d / f"{name}.onnx").write_bytes(helper.make_model(g).SerializeToString())
    return name


if __name__ == "__main__":
    stage()
    rows = []
    H, C, M = 8, 256, 256
    m = conv_model(H, C, M)
    for dim in (16, 32, 64, 128):
        log = LOGS / f"conv_bytes/ws{dim}.log"
        text, err = run_sim(make_config(dim, spad_kib=8192, acc_kib=2048), m, log)
        assert not err, err
        t = re.search(r"\[O\] (.*?) - ", text)[1]
        rd = parse(text)["dram"]["read_bytes"]
        rows.append(dict(array=f"{dim}x{dim}", outer_tiles=t, act_bytes=H * H * C, weight_bytes=C * M, read_bytes=rd,
                         weight_bytes_read=rd - H * H * C, weight_fraction=f"{(rd - H * H * C) / (C * M):.4f}", log=rel(log)))
        print(rows[-1])
    with (HERE / "conv_bytes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
