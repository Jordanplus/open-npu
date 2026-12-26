#!/usr/bin/env python3
"""記憶體模型的單元測試、重播比對與 negative test。不需要 Gemmini 的 RTL：mem_tb.v 只有 16 個 SimDRAM。只用標準函式庫。

  build.sh <函式庫目錄>；test.py [函式庫目錄，預設 .work/p5b/memlib/mac]

重播要先執行 ../onnxim_rtl.py build。產物放 .work/p5b/memtest/。全部符合預期時回傳 0。約 1 分鐘。
"""
import os, random, re, shlex, shutil, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import onnxim_rtl  # noqa: E402
LIB = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / ".work/p5b/memlib/mac").resolve()
OUT = Path(os.environ.get("P5B_MEMTEST_DIR", ROOT / ".work/p5b/memtest")).resolve()
RISCV = Path(os.environ.get("RISCV", ROOT / ".work/gemmini/riscv"))
YAML = onnxim_rtl.YAML
SIZE, SPLIT = 16 << 20, 0x81000000                # 測試區；mem_tb.cc 的 BASE + REGION
N = 100_000                                       # 一種請求的筆數（64 bytes 的算一筆，DRAM 是兩筆）
M1, M2 = (lambda lat: ["+mem_model=m1", f"+mem_latency={lat}"]), ["+mem_model=m2", f"+mem_config={YAML}"]


def elf(path, image, symbols):
    """最小的 RISC-V ELF：一個載入區段加符號表，給 load_elf() 讀。symbols：名稱 → 位址。"""
    names = b"\0" + b"".join(k.encode() + b"\0" for k in symbols)
    sym = bytes(24) + b"".join(struct.pack("<IBBHQQ", names.index(b"\0" + k.encode() + b"\0") + 1, 0x10, 0, 1, v, 0) for k, v in symbols.items())
    shstr = b"\0.data\0.symtab\0.strtab\0"
    a, b, c = 4096 + len(image), 4096 + len(image) + len(sym), 4096 + len(image) + len(sym) + len(names)
    sh = [(0,) * 10, (1, 1, 3, SPLIT, 4096, len(image), 0, 0, 64, 0), (7, 2, 0, 0, a, len(sym), 3, 1, 8, 24), (15, 3, 0, 0, b, len(names), 0, 0, 1, 0), (0, 3, 0, 0, c, len(shstr), 0, 0, 1, 0)]
    head = b"\x7fELF\2\1\1" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 2, 243, 1, SPLIT, 64, c + len(shstr), 0, 64, 56, 1, 64, len(sh), 4)
    head += struct.pack("<IIQQQQQQ", 1, 7, 4096, SPLIT, SPLIT, len(image), len(image), 4096)
    path.write_bytes(head.ljust(4096, b"\0") + image + sym + names + shstr + b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in sh))


def build():
    shutil.rmtree(OUT, ignore_errors=True); (OUT / "obj").mkdir(parents=True)
    image = random.Random(1).randbytes(SIZE); (OUT / "image.bin").write_bytes(image)
    sym = {"p5b_args": SPLIT + SIZE, "p5b_out_start": SPLIT, "p5b_out_end": SPLIT + SIZE + 64}      # 存檔範圍包含執行參數，才能一起核對
    elf(OUT / "test.elf", image + b"\xa5" * 64, sym); elf(OUT / "bare.elf", image, {"main": SPLIT})
    ld = f"{(LIB / 'ldflags.txt').read_text().strip()} -L{RISCV}/lib -Wl,-rpath,{RISCV}/lib -lriscv -lfesvr"
    with (OUT / "build.log").open("w") as log:
        for c in (["verilator", "--cc", "--exe", "--vpi", "-O3", "--top-module", "mem_tb", "-Wno-fatal", "-Wno-WIDTH", "--timescale", "1ns/1ps", "-CFLAGS", "-O2 -std=c++17", "-LDFLAGS", ld,
                   "-Mdir", OUT / "obj", "-o", OUT / "mem_tb", HERE / "mem_tb.v", HERE / "p5b_simdram.v", HERE / "mem_tb.cc"], ["make", "-j2", "-C", OUT / "obj", "-f", "Vmem_tb.mk"]):
            if subprocess.run(list(map(str, c)), stdout=log, stderr=log).returncode: sys.exit(f"編譯失敗，見 {OUT / 'build.log'}")


def run(tag, pattern, memory, *extra, n=N, prog="test.elf"):
    """執行一次。回傳 (錯誤清單, TB 行的數字, MEM 開頭行)。內容、通道的請求數、執行參數在這裡核對。"""
    dump, ref = OUT / f"{tag}.dram", OUT / f"{tag}.ref"
    args = [OUT / "mem_tb", f"+tb_pattern={pattern}", f"+tb_n={n}", f"+tb_image={OUT / 'image.bin'}", f"+tb_ref={ref}", f"+loadmem={OUT / prog}", f"+mem_dump={dump}", "+p5b_measure", "+p5b_active=4", "+p5b_inject=6", *memory, *extra]
    r = subprocess.run([str(a) for a in args if a], capture_output=True, text=True, timeout=900)
    (OUT / f"{tag}.log").write_text(shlex.join(map(str, args)) + "\n" + r.stdout + r.stderr)
    err = re.findall(r"(?:TB|MEM) Error: .*", r.stdout)
    tb = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", "".join(re.findall(r"^TB pattern=.*", r.stdout, re.M)))}
    mem = [dict(re.findall(r"(\w+)=(\S+)", l)) for l in re.findall(r"^MEM (?:model|channel)=.*", r.stdout, re.M)]
    if r.returncode or not tb: return err or [f"結束碼 {r.returncode}"], tb, mem
    ch = mem[1:]
    if [int(c["channel"]) for c in ch] != list(range(16)): err.append("結束時沒有剛好印出 16 個通道")
    for k, b in (("reads", "read_beats"), ("writes", "write_beats")):
        if sum(int(c[k]) for c in ch) != tb[b]: err.append(f"MEM 行的 {k} 和 testbench 送出的不同")
    if prog == "test.elf" and dump.read_bytes() != ref.read_bytes() + struct.pack("<8Q", 1, 4, 6, 0, 0, 0, 0, 0): err.append("結束時的內容不同")
    dump.unlink(missing_ok=True); ref.unlink(missing_ok=True)
    return err, tb, mem


def m1(lat, pattern, inject=0):
    err, tb, mem = run(f"m1_l{lat}_{pattern}" + (f"_inj{inject}" if inject else ""), pattern, M1(lat), f"+tb_latency={lat}", inject and f"+mem_inject={inject}")
    if not err and pattern not in ("rand", "ids"):
        # 每 cycle 的 beat 數：連續送的時候，第一個到最後一個 beat 之間不可以有空檔。lat 一次只有一筆，本來就有
        if pattern != "lat" and tb["read_gap"] + tb["write_gap"]: err.append(f"中間有 {tb['read_gap']}／{tb['write_gap']} 個 cycle 沒有資料")
        if pattern == "lat" and (tb["min_latency"], tb["max_latency"]) != (lat, lat): err.append(f"延遲 {tb['min_latency']}～{tb['max_latency']}，應為 {lat}")
    if mem and mem[0].get("latency") != str(lat): err.append("MEM 行的延遲和要求的不同")
    return err, f"延遲 {tb.get('min_latency')}～{tb.get('max_latency')}、讀 {tb.get('read_beats')} 寫 {tb.get('write_beats')} beats、空檔 {tb.get('read_gap')}／{tb.get('write_gap')}"


def m2(pattern, inject=0, variant="rtl", edit=None):
    tag = f"m2_{pattern}" + (f"_inj{inject}" if inject else "") + ("" if variant == "rtl" else f"_{variant}") + ("_edit" if edit else "")
    trace = OUT / f"{tag}.trace"
    err, tb, mem = run(tag, pattern, M2, f"+mem_trace={trace}", inject and f"+mem_inject={inject}")
    if err: return err, ""
    if edit: trace.write_text(edit(trace.read_text()))
    bad, info = onnxim_rtl.replay(trace, variant)
    wait = sum(int(c["order_wait"]) for c in mem[1:])
    if info.get("requests", 0) < N: bad.append("不到 10 萬筆")
    if info.get("requests") != tb["read_beats"] + tb["write_beats"]: bad.append("重播的筆數和送出的不同")
    trace.unlink() if not bad else None
    return bad, f"重播 {info.get('requests')} 筆（讀 {info.get('reads')}、寫 {info.get('writes')}），AXI 延遲 {tb['min_latency']}～{tb['max_latency']}，{tb['cycles']} cycles，因排序多等 {wait}"


def stop(tag, memory, *extra, prog="test.elf"): return run(tag, "seq", memory, *extra, n=1000, prog=prog)[0], ""


def flip(what): return run(f"flip_{what}", "rand", M1(50), f"+tb_flip={what}")[0], ""


def late(text):                                   # 把中間一筆的完成 tick 加 1
    l = text.splitlines(); f = l[len(l) // 2].split(); f[4] = str(int(f[4]) + 1); l[len(l) // 2] = " ".join(f); return "\n".join(l) + "\n"


POSITIVE = [(f"M1 L={lat} {p}", lambda lat=lat, p=p: m1(lat, p)) for lat in (50, 100, 200) for p in ("lat", "seq", "rw", "rand")] \
    + [("M1 L=50 只用 4 個 ID", lambda: m1(50, "ids"))] \
    + [(f"M2 {p}", lambda p=p: m2(p)) for p in ("lat", "seq", "stride", "quad", "rw", "rand", "ids")]
# 每一種都要因為指定的原因被判 FAIL；因為別的原因失敗（例如程式當掉）不算
NEGATIVE = [("M1 少推進一次", "at the wrong cycle", lambda: m1(50, "rw", 1)), ("M1 延遲少 1 cycle", "at the wrong cycle", lambda: m1(50, "seq", 3)), ("M1 不照順序回覆", "R data", lambda: m1(50, "ids", 4)),
            ("M2 少推進一次", "完成 cycle", lambda: m2("rand", 1)), ("M2 通道內的位址沒有拿掉通道位元", "完成 cycle", lambda: m2("rand", 2)), ("ONNXim 用原本的通道雜湊", "通道不同", lambda: m2("seq", variant="hash")),
            ("M2 延遲少算（多推進一次）", "完成 cycle", lambda: m2("rand", 3)), ("M2 不照順序回覆", "R data", lambda: m2("rand", 4)), ("紀錄中一筆的完成 tick 多 1", "1 筆的完成 cycle", lambda: m2("quad", edit=late)),
            ("紀錄少一筆", "完成 cycle|筆數", lambda: m2("quad", edit=lambda t: t[t.index("\n") + 1:])),
            ("checker：兩個 beat 之間插入別的 ID", "another ID", lambda: flip("id")), ("checker：last 錯", "R last", lambda: flip("last")), ("checker：讀回的資料錯 1 bit", "R data", lambda: flip("data")),
            ("checker：沒有照遮罩寫入", "R data|內容不同", lambda: flip("mask")),
            ("通道改由位址 bit 7 起決定", "belongs to channel|two memory ports", lambda: stop("bad_split7", M1(50), "+tb_split=7")),
            ("沒有給 +mem_model", "mem_model must be", lambda: stop("bad_model", [])), ("m1 沒有給延遲", "m1 needs only", lambda: stop("bad_latency", ["+mem_model=m1"])),
            ("m2 沒有給設定", "m2 needs only", lambda: stop("bad_config", ["+mem_model=m2"])), ("參數名稱打錯", "unknown", lambda: stop("bad_name", M1(50), "+mem_latncy=100")),
            ("ELF 沒有輸出區的符號", "needs symbols", lambda: stop("bad_symbol", M1(50), prog="bare.elf"))]


def main():
    build(); wrong = 0
    with ThreadPoolExecutor(2) as pool:
        for (name, _), (err, info) in zip(POSITIVE, pool.map(lambda c: c[1](), POSITIVE)):
            wrong += bool(err); print(f"{'不符預期' if err else '符合預期'}  positive  {'FAIL' if err else 'PASS'}  {name}  {err[0] if err else info}", flush=True)
        for (name, why, _), (err, _) in zip(NEGATIVE, pool.map(lambda c: c[2](), NEGATIVE)):
            hit = [e for e in err if re.search(why, e)]; wrong += not hit
            print(f"{'符合預期' if hit else '不符預期'}  negative  {'FAIL' if err else 'PASS'}  {name}  {(hit or err or ['沒有抓到'])[0]}", flush=True)
    print(f"{len(POSITIVE)} 項 positive test、{len(NEGATIVE)} 項 negative test，不符預期 {wrong} 項"); return wrong != 0


if __name__ == "__main__": sys.exit(main())
