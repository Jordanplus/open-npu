#!/usr/bin/env python3
"""產生 CIFAR-10 影像包，並用桌面版 TFLite 直譯器算出 golden reference。

影像挑選規則固定，與模型答對與否無關：
  images_100.bin  CIFAR-10 test set 的第 0..99 張
  images_10.bin   每個類別在 test set 中第一次出現的那一張，依類別 0..9 排列

影像包格式 (little-endian)：u32 張數，之後每張為 u32 正確類別 + 3072 bytes。
3072 bytes 是可直接複製到 inference_input 的 int8 資料：32x32x3、HWC、RGB，
值 = 像素 - 128 (即原始 uint8 像素與 0x80 做 XOR)。

golden 檔 (每張 10 個 int8 輸出)：
  golden_<n>.bin       桌面版 TFLite，BUILTIN_REF kernel
  golden_tflm_<n>.bin  host 上的 TFLite Micro reference kernel (host_ref.cc)
  golden_<n>.csv       可讀版本；same_as_tflm=0 表示兩者輸出不同
桌面版 TFLite 的 FULLY_CONNECTED 用一次取整，TFLite Micro 用兩次取整，因此少數影像
的輸出不同。NPU 端跑的是 TFLite Micro，應與 golden_tflm 逐 byte 相同。
golden_accuracy.json 為整個 test set 10000 張的正確率與兩者的差異統計。
"""
import argparse
import csv
import json
import os
import pathlib
import subprocess
import tarfile
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf


def load_cifar(tar_path):
    with tarfile.open(tar_path) as t:
        raw = t.extractfile("cifar-10-batches-bin/test_batch.bin").read()
        names = t.extractfile("cifar-10-batches-bin/batches.meta.txt").read().decode().split()
    rec = np.frombuffer(raw, np.uint8).reshape(10000, 3073)
    labels = rec[:, 0].astype(np.uint32)
    pixels = rec[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # CHW -> HWC
    return labels, pixels, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host-ref", required=True)
    ap.add_argument("--cifar", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    a = ap.parse_args()

    labels, pixels, names = load_cifar(a.cifar)
    assert len(names) == 10 and np.bincount(labels).tolist() == [1000] * 10

    interp = tf.lite.Interpreter(
        model_path=a.model,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    i, o = interp.get_input_details()[0], interp.get_output_details()[0]
    assert i["dtype"] == np.int8 and tuple(i["quantization"]) == (1.0, -128)
    assert o["dtype"] == np.int8 and tuple(o["quantization"]) == (1 / 256, -128)
    inputs = (pixels.astype(np.int16) - 128).astype(np.int8)

    outs = np.empty((len(inputs), 10), np.int8)
    for n, x in enumerate(inputs):
        interp.set_tensor(i["index"], x[None])
        interp.invoke()
        outs[n] = interp.get_tensor(o["index"])[0]
    pred = outs.argmax(1)
    correct = pred == labels

    def write_pack(path, idx):
        with open(path, "wb") as f:
            f.write(np.uint32(len(idx)).astype("<u4").tobytes())
            for n in idx:
                f.write(labels[n].astype("<u4").tobytes() + inputs[n].tobytes())

    with tempfile.TemporaryDirectory() as tmp:
        write_pack(f"{tmp}/all.bin", range(len(labels)))
        subprocess.run([a.host_ref, a.model, f"{tmp}/all.bin", f"{tmp}/out.bin"], check=True)
        tflm = np.fromfile(f"{tmp}/out.bin", np.int8).reshape(outs.shape)
    same = (tflm == outs).all(1)
    tflm_pred = tflm.argmax(1)

    a.out.mkdir(parents=True, exist_ok=True)
    result = {"interpreter": f"TensorFlow {tf.__version__} BUILTIN_REF",
              "images": len(labels), "correct": int(correct.sum()),
              "accuracy": float(correct.mean()), "first_1000": float(correct[:1000].mean()),
              "tflm_correct": int((tflm_pred == labels).sum()),
              "tflm_images_with_different_output": int((~same).sum()),
              "tflm_images_with_different_prediction": int((tflm_pred != pred).sum()),
              "per_class": {names[c]: float(correct[labels == c].mean()) for c in range(10)}}
    packs = {"100": np.arange(100),
             "10": np.array([np.flatnonzero(labels == c)[0] for c in range(10)])}
    for tag, idx in packs.items():
        write_pack(a.out / f"images_{tag}.bin", idx)
        (a.out / f"golden_{tag}.bin").write_bytes(outs[idx].tobytes())
        (a.out / f"golden_tflm_{tag}.bin").write_bytes(tflm[idx].tobytes())
        with open(a.out / f"golden_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pack_index", "cifar_test_index", "label", "predicted", "same_as_tflm"] + [f"out{c}" for c in range(10)])
            for k, n in enumerate(idx):
                w.writerow([k, n, labels[n], pred[n], int(same[n]), *outs[n]])
        result[f"images_{tag}_correct"] = int(correct[idx].sum())
        print(f"images_{tag}.bin：{len(idx)} 張，golden 答對 {int(correct[idx].sum())} 張，"
              f"與 TFLite Micro 輸出不同的有 {int((~same[idx]).sum())} 張 {idx[~same[idx]].tolist()}")
    (a.out / "golden_accuracy.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"golden 正確率：{correct.sum()}/{len(labels)} = {correct.mean():.2%} (前 1000 張 {correct[:1000].mean():.2%})")
    print(f"TFLite Micro reference：{(tflm_pred == labels).sum()}/{len(labels)}；輸出與桌面版不同 "
          f"{(~same).sum()} 張，其中預測類別不同 {(tflm_pred != pred).sum()} 張")


main()
