#!/usr/bin/env python3
"""製作 demo 的影像包。

用法：make_pack.py <輸出檔> <影像>...
  影像可以是：
    cifar:N          CIFAR-10 test set 的第 N 張（0..9999），正確類別取自資料集
    照片.jpg         任何 macOS sips 能讀的圖檔；取中央正方形再縮成 32x32
    照片.jpg=dog     同上，並指定正確類別（類別名稱或 0..9）

格式（little-endian）：u32 張數，之後每張 u32 正確類別（未提供時為 0xFFFFFFFF）
+ 3072 bytes 模型輸入（32x32、HWC、RGB，int8 = 像素 - 128）。
"""
import pathlib
import re
import struct
import subprocess
import sys
import tarfile
import tempfile

CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
CIFAR = pathlib.Path(__file__).resolve().parents[2] / ".work/npu_fw/dl/cifar-10-binary.tar.gz"
NO_LABEL = 0xFFFFFFFF


def cifar(n):
    if not 0 <= n < 10000:
        sys.exit(f"錯誤：CIFAR-10 test set 只有第 0..9999 張，沒有 {n}")
    with tarfile.open(CIFAR) as t:
        raw = t.extractfile("cifar-10-batches-bin/test_batch.bin").read()
    r = raw[n * 3073:(n + 1) * 3073]
    return r[0], bytes(r[1 + c * 1024 + i] for i in range(1024) for c in range(3))


def sips(*args):
    r = subprocess.run(["sips", *map(str, args)], capture_output=True, text=True)
    if r.returncode or "Error" in r.stderr:
        sys.exit(f"錯誤：sips 無法處理圖檔：{(r.stderr or r.stdout).strip()}")
    return r.stdout


def photo(path):
    """回傳 32x32 RGB 像素。用 macOS 內建的 sips 轉成 BMP 再解析，不需要另外安裝套件。"""
    if not path.is_file():
        sys.exit(f"錯誤：找不到圖檔 {path}")
    info = sips("-g", "pixelWidth", "-g", "pixelHeight", path)
    side = min(int(v) for v in re.findall(r"pixel\w+: (\d+)", info))
    with tempfile.TemporaryDirectory() as tmp:
        crop, bmp = pathlib.Path(tmp) / "crop.png", pathlib.Path(tmp) / "out.bmp"
        sips("-s", "format", "png", "-c", side, side, path, "--out", crop)
        sips("-s", "format", "bmp", "-z", 32, 32, crop, "--out", bmp)
        d = bmp.read_bytes()
    off, = struct.unpack_from("<I", d, 10)
    w, h = struct.unpack_from("<ii", d, 18)
    bpp, = struct.unpack_from("<H", d, 28)
    if (w, abs(h)) != (32, 32) or bpp not in (24, 32):
        sys.exit(f"錯誤：sips 輸出的 BMP 格式不符預期（{w}x{h}，{bpp} bpp）")
    step, stride = bpp // 8, (w * bpp // 8 + 3) & ~3
    out = bytearray()
    for y in range(32):
        row = off + (31 - y if h > 0 else y) * stride   # 高度為正時由下往上存
        for x in range(32):
            b, g, r = d[row + x * step:row + x * step + 3]
            out += bytes((r, g, b))
    return bytes(out)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    pack = struct.pack("<I", len(sys.argv) - 2)
    for item in sys.argv[2:]:
        if m := re.fullmatch(r"cifar:(\d+)", item):
            label, rgb = cifar(int(m[1]))
        else:
            name, eq, cls = item.rpartition("=")
            if not eq:
                name, label = item, NO_LABEL
            elif cls in CLASSES or cls in map(str, range(10)):
                label = CLASSES.index(cls) if cls in CLASSES else int(cls)
            else:
                sys.exit(f"錯誤：不認得的類別「{cls}」，可用：{'、'.join(CLASSES)}")
            rgb = photo(pathlib.Path(name))
        pack += struct.pack("<I", label) + bytes(p ^ 0x80 for p in rgb)
        print(f"  {item}：正確類別 {'未提供' if label == NO_LABEL else CLASSES[label]}")
    pathlib.Path(sys.argv[1]).write_bytes(pack)


main()
