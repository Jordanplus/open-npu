#!/usr/bin/env python3
"""把 NPU ELF 轉成 itcm.bin / dtcm.bin，並產生 npu_symbols.h，同時檢查大小。

用法：make_images.py <elf> <輸出目錄> <conv kernel 名稱>
"""
import pathlib
import struct
import sys

ITCM, DTCM, TCM_SIZE = 0x00000000, 0x00100000, 0x00100000
SHT_SYMTAB, SHT_NOBITS, SHF_ALLOC = 2, 8, 2


def main():
    elf_path, out, kernel = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
    d = elf_path.read_bytes()
    assert d[:6] == b"\x7fELF\x01\x01", "必須是 little-endian ELF32"
    entry, phoff, shoff = struct.unpack_from("<III", d, 24)
    phentsize, phnum, shentsize, shnum, shstrndx = struct.unpack_from("<HHHHH", d, 42)

    def cstr(off):
        return d[off:d.index(b"\0", off)].decode()

    # flat image：依 PT_LOAD 的檔案內容組成；.bss 由 crt 清除，不放進檔案
    images = {ITCM: bytearray(), DTCM: bytearray()}
    for i in range(phnum):
        ptype, off, vaddr, paddr, filesz, memsz = struct.unpack_from("<6I", d, phoff + i * phentsize)
        if ptype != 1 or memsz == 0:
            continue
        base = ITCM if vaddr < DTCM else DTCM
        if vaddr != paddr or vaddr + memsz > base + TCM_SIZE:
            sys.exit(f"錯誤：segment 0x{vaddr:08x}+0x{memsz:x} 超出 TCM 或 LMA 與 VMA 不同")
        if filesz == 0:
            continue
        img, pos = images[base], vaddr - base
        img.extend(bytes(max(0, pos + filesz - len(img))))
        img[pos:pos + filesz] = d[off:off + filesz]

    sh = [struct.unpack_from("<10I", d, shoff + i * shentsize) for i in range(shnum)]
    names = [cstr(sh[shstrndx][4] + s[0]) for s in sh]
    sizes = {n: s[5] for n, s in zip(names, sh) if s[2] & SHF_ALLOC and s[5]}

    symtab = next(s for s in sh if s[1] == SHT_SYMTAB)
    strtab = sh[symtab[6]]
    syms = {}
    for off in range(symtab[4], symtab[4] + symtab[5], 16):
        name, value, size = struct.unpack_from("<III", d, off)
        syms[cstr(strtab[4] + name)] = (value, size)

    # 內容結束後補零到 16 bytes，方便以匯流排寬度搬移
    for img in images.values():
        img.extend(bytes(-len(img) % 16))
    (out / "itcm.bin").write_bytes(images[ITCM])
    (out / "dtcm.bin").write_bytes(images[DTCM])

    expect = {"inference_input": 3072, "inference_output": 10, "inference_status": 1,
              "inference_arena_used": 4}
    lines = ["// 由 vp/fw/npu/make_images.py 產生，請勿手動修改。",
             "// 位址都是 NPU 位址；host 位址 = window 起點 + NPU 位址。",
             "#ifndef NPU_SYMBOLS_H_", "#define NPU_SYMBOLS_H_", "",
             f'#define NPU_CONV_KERNEL "{kernel}"',
             f"#define NPU_ENTRY 0x{entry:08x}u",
             f"#define NPU_ITCM_BASE 0x{ITCM:08x}u", f"#define NPU_ITCM_IMAGE_SIZE {len(images[ITCM])}u",
             f"#define NPU_DTCM_BASE 0x{DTCM:08x}u", f"#define NPU_DTCM_IMAGE_SIZE {len(images[DTCM])}u", ""]
    for n, want in expect.items():
        value, size = syms[n]
        assert size == want, f"{n} 大小 {size} 不等於 {want}"
        lines += [f"#define NPU_{n.upper()}_ADDR 0x{value:08x}u", f"#define NPU_{n.upper()}_SIZE {size}u"]
    lines += ["", "#endif  // NPU_SYMBOLS_H_", ""]
    (out / "npu_symbols.h").write_text("\n".join(lines), encoding="utf-8")

    dtcm_static = syms["__heap_start__"][0] - DTCM
    stack = sizes[".stack"]
    print(f"entry            0x{entry:08x}")
    print(f"itcm.bin         {len(images[ITCM])} bytes (ITCM 使用率 {len(images[ITCM]) / TCM_SIZE:.1%})")
    print(f"dtcm.bin         {len(images[DTCM])} bytes")
    print(f"DTCM 靜態使用    {dtcm_static} bytes + stack {stack} bytes = {(dtcm_static + stack) / TCM_SIZE:.1%}")
    print("section          " + "  ".join(f"{n}={s}" for n, s in sizes.items()))


main()
