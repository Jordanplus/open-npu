#!/usr/bin/env python3
"""產生 STUB 後端專用的測試檔：itcm.bin、dtcm.bin、npu_symbols.h（替代檔）、images.bin。

全部是假資料，只用來在正式 NPU 韌體完成之前測試模組與主機韌體。
用法：gen_stub_images.py <輸出目錄> [--host-ms N] [--entry mpause|ebreak|loop]
  --entry  把 NPU 程式換成單一指令，用來測試主機韌體的錯誤處理路徑
"""
import argparse
import pathlib
import struct

GUARD, INPUT, OUTPUT, STATUS = 0x100000, 0x100010, 0x100C10, 0x100C20
DTCM_SIZE = 0xC30
INSN = {"mpause": 0x08000073, "ebreak": 0x00100073, "loop": 0x0000006F}

ap = argparse.ArgumentParser()
ap.add_argument("out", type=pathlib.Path)
ap.add_argument("--host-ms", type=int, default=50)
ap.add_argument("--entry", choices=INSN)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

if a.entry:
    itcm = struct.pack("<4I", INSN[a.entry], 0, 0, 0)
else:
    # 欄位順序見 stub_backend.cc 的 FakeProgram；假 cycle 數 5,000,000
    itcm = struct.pack("<8I", 0x42555453, INPUT, OUTPUT, STATUS, GUARD, 5_000_000, a.host_ms, 0)
dtcm = bytearray(DTCM_SIZE)
struct.pack_into("<I", dtcm, GUARD - 0x100000, 0x600DDA7A)
dtcm[STATUS - 0x100000] = 0xFF

# (正確類別, 第一個 byte)；stub 以第一個 byte 除以 10 的餘數當作預測，所以最後一張故意答錯
images = [(3, 3), (8, 18), (0, 200), (6, 6), (1, 2)]
pack = struct.pack("<I", len(images))
for label, first in images:
    pack += struct.pack("<I", label) + bytes([first]) + bytes(i * 7 & 0xFF for i in range(1, 3072))

(a.out / "itcm.bin").write_bytes(itcm)
(a.out / "dtcm.bin").write_bytes(dtcm)
(a.out / "images.bin").write_bytes(pack)
(a.out / "npu_symbols.h").write_text(f"""// STUB 測試用的替代檔，由 gen_stub_images.py 產生；不對應任何真實 NPU 程式。
#ifndef NPU_SYMBOLS_H_
#define NPU_SYMBOLS_H_
#define NPU_SYMBOLS_PLACEHOLDER 1
#define NPU_ENTRY 0x00000000u
#define NPU_ITCM_BASE 0x00000000u
#define NPU_ITCM_IMAGE_SIZE {len(itcm)}u
#define NPU_DTCM_BASE 0x00100000u
#define NPU_DTCM_IMAGE_SIZE {len(dtcm)}u
#define NPU_INFERENCE_INPUT_ADDR 0x{INPUT:08x}u
#define NPU_INFERENCE_INPUT_SIZE 3072u
#define NPU_INFERENCE_OUTPUT_ADDR 0x{OUTPUT:08x}u
#define NPU_INFERENCE_OUTPUT_SIZE 10u
#define NPU_INFERENCE_STATUS_ADDR 0x{STATUS:08x}u
#define NPU_INFERENCE_STATUS_SIZE 1u
#endif
""", encoding="utf-8")
print(f"已產生 STUB 測試檔：{a.out}（假資料，{len(images)} 張，預期答對 {len(images) - 1} 張）")
