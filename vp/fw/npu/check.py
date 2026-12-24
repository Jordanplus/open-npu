#!/usr/bin/env python3
"""NPU 韌體的 regression test：逐張執行影像包，把 10 個輸出 byte 與參考值比對。

  check.py                       Coral NPU 模擬器 (MPACT，透過 npu_run)，跑 images_10
  check.py --pack 100            跑 images_100
  check.py --backend qemu        改用 qemu-system-riscv32，一般 RISC-V 指令集模擬，
                                 不是 Coral NPU 模型；需先 QEMU_CHECK_ELF=1 ./build.sh --fw-only

PASS 條件：每張都以 mpause 停機、inference_status=0，且輸出與 golden_tflm (host 上的
TFLite Micro reference kernel) 逐 byte 相同。與 golden (桌面版 TFLite) 的差異另外列出，
兩者取整方式不同，說明見 make_golden.py。
"""
import argparse
import concurrent.futures as cf
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
WORK = ROOT / ".work/npu_fw"
MPACT = ROOT / ".work/mpact"
QEMU_CPU = ("rv32i,m=true,f=true,zicsr=true,zifencei=true,zicntr=true,zihpm=true,"
            "zve32f=true,zbb=true,vlen=128,elen=32")


def run_npu(a, image, tmp):
    r = subprocess.run(
        [a.npu_run, "--lib", a.lib, "--write", f"inference_input={image}", "--timeout-s", str(a.timeout),
         "--dump-file", f"inference_output={tmp}/out", "--dump-file", f"inference_status={tmp}/status",
         "--dump-file", f"inference_arena_used={tmp}/arena"] + (["--check-range"] if a.check_range else [])
        + [a.dir / "npu_resnet8.elf"], capture_output=True, text=True, timeout=a.timeout + 60)
    log = f"npu_run exit code {r.returncode} (負值為 signal)\n{r.stdout}{r.stderr}"
    m = re.search(r"GetCycleCount=(\d+)", log)
    if r.returncode or not m:
        return None, log
    tmp = pathlib.Path(tmp)
    if (tmp / "status").read_bytes() != b"\0":
        return None, log
    return ((tmp / "out").read_bytes(), struct.unpack("<I", (tmp / "arena").read_bytes())[0], int(m[1])), log


def run_qemu(a, image, tmp):
    elf = a.dir / "npu_resnet8_qemu.elf"
    nm = subprocess.run([WORK / "toolchain/bin/riscv-none-elf-nm", elf], capture_output=True, text=True, check=True)
    addr = re.search(r"^(\w+) \w inference_input$", nm.stdout, re.M)[1]
    r = subprocess.run(
        ["qemu-system-riscv32", "-machine", "virt", "-cpu", QEMU_CPU, "-bios", "none", "-display", "none",
         "-serial", "stdio", "-monitor", "none", "-icount", "0", "-kernel", elf,
         "-device", f"loader,file={image},addr=0x{addr},force-raw=on"],
        capture_output=True, text=True, timeout=a.timeout)
    m = re.search(r"QEMU_CHECK mpause status=00 output=(\w{20}) arena=(\w+) instret=(\w+)", r.stdout)
    return m and (bytes.fromhex(m[1]), int(m[2], 16), int(m[3], 16)), r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["npu", "qemu"], default="npu")
    ap.add_argument("--pack", choices=["10", "100"], default="10")
    ap.add_argument("--dir", type=pathlib.Path, default=WORK, help="ELF 所在目錄")
    ap.add_argument("--lib", type=pathlib.Path, default=MPACT / "lib/libcoral_mpact.dylib")
    ap.add_argument("--npu-run", type=pathlib.Path, default=MPACT / "bin/npu_run")
    ap.add_argument("--check-range", action="store_true", help="檢查每次資料存取都在 ITCM/DTCM 內 (較慢)")
    ap.add_argument("--timeout", type=int, default=300, help="每張影像的時間上限 (秒)")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()

    pack = (WORK / f"images_{a.pack}.bin").read_bytes()
    golden = (WORK / f"golden_{a.pack}.bin").read_bytes()
    tflm = (WORK / f"golden_tflm_{a.pack}.bin").read_bytes()
    n = struct.unpack_from("<I", pack)[0]
    runner = run_npu if a.backend == "npu" else run_qemu
    s8 = lambda b: list(struct.unpack("10b", b))

    def one(k):
        with tempfile.TemporaryDirectory() as tmp:
            image = pathlib.Path(tmp) / "image"
            image.write_bytes(pack[4 + k * 3076 + 4:4 + (k + 1) * 3076])
            return runner(a, image, tmp)

    passed = same_desktop = correct = 0
    print(f"backend={a.backend} pack=images_{a.pack} 共 {n} 張")
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for k, (res, log) in enumerate(ex.map(one, range(n))):
            label = struct.unpack_from("<I", pack, 4 + k * 3076)[0]
            want, desk = tflm[k * 10:k * 10 + 10], golden[k * 10:k * 10 + 10]
            if not res:
                print(f"[{k:3}] FAIL 沒有正常完成：\n{log.strip()}")
                continue
            out, arena, count = res
            ok = out == want
            pred = max(range(10), key=s8(out).__getitem__)
            passed += ok
            same_desktop += out == desk
            correct += pred == label
            print(f"[{k:3}] {'PASS' if ok else 'FAIL'} label={label} pred={pred} out={s8(out)} count={count} arena={arena}"
                  + ("" if ok else f"\n      golden_tflm={s8(want)}")
                  + ("" if out == desk else f"\n      桌面版 TFLite 為 {s8(desk)}"))
    print(f"與 TFLite Micro reference 逐 byte 相同：{passed}/{n}；與桌面版 TFLite 相同：{same_desktop}/{n}；"
          f"分類正確：{correct}/{n}")
    print("結果：" + ("PASS" if passed == n else "FAIL"))
    sys.exit(passed != n)


main()
