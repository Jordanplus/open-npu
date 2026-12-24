#!/usr/bin/env python3
"""檢查影像包與 CIFAR-10 原始檔是否相同：張數、每張的正確類別、每張的 3072 個像素。

用法：check_pack.py [--first-of-class <影像包>] [--first-100 <影像包>]
  --first-of-class   內容必須是每個類別在 test set 第一次出現的那一張，依類別 0..9 排列（images_10.bin）
  --first-100        內容必須是 test set 的第 0..99 張（images_100.bin）

為什麼需要：韌體與 demo_log.py 的正確類別都取自影像包，影像包本身錯了，兩者仍會一致。
這裡直接從下載的壓縮檔重新算出預期內容，不使用 make_golden.py 的任何中間結果。

結束碼：0 = 全部相同；1 = 影像包內容不對；2 = 參數錯誤，或原始檔不存在、SHA-256 不符。
"""
import argparse
import hashlib
import pathlib
import struct
import sys
import tarfile

CIFAR = pathlib.Path(__file__).resolve().parents[2] / ".work/npu_fw/dl/cifar-10-binary.tar.gz"
CIFAR_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"  # 與 fw/npu/build.sh 相同
RECORD = 4 + 3072


def compare(path, raw, indices):
    """回傳錯誤清單；raw 每筆 3073 bytes：類別 1 byte，之後 R、G、B 各 1024 bytes。"""
    pack = path.read_bytes()
    n = len(indices)
    if len(pack) != 4 + n * RECORD or struct.unpack_from("<I", pack)[0] != n:
        return [f"張數或檔案大小不對：應為 {n} 張、{4 + n * RECORD} bytes，實際 {len(pack)} bytes"]
    bad = []
    for k, i in enumerate(indices):
        r = raw[i * 3073:(i + 1) * 3073]
        label, = struct.unpack_from("<I", pack, 4 + k * RECORD)
        if label != r[0]:
            bad.append(f"第 {k} 張的正確類別是 {label}，CIFAR-10 test set 第 {i} 張是 {r[0]}")
        pixels = bytes(r[1 + c * 1024 + p] ^ 0x80 for p in range(1024) for c in range(3))
        if pack[8 + k * RECORD:4 + (k + 1) * RECORD] != pixels:
            bad.append(f"第 {k} 張的像素與 CIFAR-10 test set 第 {i} 張不同")
    return bad


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--first-of-class", type=pathlib.Path)
ap.add_argument("--first-100", type=pathlib.Path)
a = ap.parse_args()
if not (a.first_of_class or a.first_100):
    ap.error("沒有指定影像包")
if not CIFAR.is_file():
    print(f"錯誤：找不到 {CIFAR}")
    sys.exit(2)
if hashlib.sha256(CIFAR.read_bytes()).hexdigest() != CIFAR_SHA256:
    print(f"錯誤：SHA-256 不符：{CIFAR}")
    sys.exit(2)
with tarfile.open(CIFAR) as t:
    raw = t.extractfile("cifar-10-batches-bin/test_batch.bin").read()
labels = raw[::3073]

failed = False
for path, indices in ((a.first_of_class, [labels.index(c) for c in range(10)]), (a.first_100, range(100))):
    if path is None:
        continue
    bad = compare(path, raw, indices)
    failed |= bool(bad)
    for b in bad[:10]:
        print(f"FAIL 原因：{path.name}：{b}")
    if not bad:
        print(f"{path.name}：{len(indices)} 張的正確類別與像素都與 CIFAR-10 原始檔相同")
print("PACK: " + ("FAIL" if failed else "PASS"))
sys.exit(failed)
