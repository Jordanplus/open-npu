#!/usr/bin/env python3
"""patches/tag-queue-entries.patch（D19）有沒有作用：在 quad16_dp（Q = 6）與 quad16_dp_q12（Q = 12）各跑一次 sw/tagq.c，比運算結果與 cycle 數。約 5 分鐘。

用法（.work/p4d/onnxim/venv/bin/python）：tagq_test.py    需要兩個設定在 Mac 上的模擬器
1x1 卷積，一個指令算一列輸出。寬 1、2、4 像素時，陣列裡同時沒算完的指令會超過 5 個，所以 Q = 12 要比較快（至少 10%）；寬 16（等於 D）時不會，兩者要相差 1% 以內。輸出兩邊都要全部正確。
"""
import re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
import check as c, run, simulate

OUT = c.W / "tagq"


def build():
    """編譯參數同 sw/build.sh，只是沒有資料區。兩個設定用同一個 ELF（標頭檔相同，check_rtl.py 會核對）。"""
    T = c.W / "soc/chipyard/generators/gemmini/software/gemmini-rocc-tests"; common = T / "riscv-tests/benchmarks/common"; inc = OUT / "include"
    inc.mkdir(parents=True, exist_ok=True); (inc / "gemmini_params.h").write_bytes((T / "include/gemmini_params_multi_quad16_dp.h").read_bytes())
    subprocess.run(["bash", "-c", f'source "{c.ROOT}/arch-explore/gemmini/env.sh"; exec riscv64-unknown-elf-gcc "$@"', "gcc", f"-I{OUT}", "-DNHARTS=4",
        *"-DPREALLOCATE=1 -DMULTITHREAD=1 -mcmodel=medany -std=gnu99 -O2 -ffast-math -fno-common -fno-builtin-printf -fno-tree-loop-distribute-patterns -march=rv64gc_zicsr_zifencei -mabi=lp64d -D__thread= -Wl,--no-warn-rwx-segments -Wno-implicit-int -Wno-implicit-function-declaration".split(),
        *(f"-I{p}" for p in (T / "riscv-tests", T / "riscv-tests/env", T, common)), "-DID_STRING=", "-DPRINT_TILE=0", "-nostdlib", "-nostartfiles", "-static", "-T", str(c.HERE / "sw/p5b.ld"), "-DBAREMETAL=1",
        str(c.HERE / "sw/tagq.c"), str(c.HERE / "sw/crt.S"), str(common / "syscalls.c"), "-o", str(OUT / "tagq.elf"), "-lm", "-lgcc"], check=True)


def simulate_one(config):
    """回傳 {影像寬度: (cycles, 不符的個數)}。"""
    work = OUT / config; work.mkdir(parents=True, exist_ok=True)
    r = simulate.execute(run.sim_of(config, "mac")[0], OUT / "tagq.elf", work, dict(model="m1", latency=50, yaml="", measure=True, active=1, inject=0, dump=False, max_cycles=2_000_000), 3600)
    (work / "log").write_text("\n".join(r["lines"]) + f"\nP5B-END rc={r['rc']}\n")
    v = {int(a): (int(b), int(x)) for a, b, x in re.findall(r"AE tagq rows=\d+ cols=(\d+) cycles=(\d+) mismatches=(\d+)", "\n".join(r["lines"]))}
    if r["rc"] or set(v) != {1, 2, 4, 16}: sys.exit(f"{config} 沒有正常結束，看 {c.rel(work / 'log')}")
    return v


def main():
    build()
    with ThreadPoolExecutor(2) as pool: q6, q12 = pool.map(simulate_one, ("quad16_dp", "quad16_dp_q12"))
    bad = 0
    for cols in (1, 2, 4, 16):
        (a, wa), (b, wb) = q6[cols], q12[cols]; good = not wa and not wb and (b * 100 <= 90 * a if cols < 16 else c.cond_q12(b, a)); bad += not good
        print(f"{'PASS' if good else 'FAIL'}  影像寬 {cols}：Q = 6 是 {a}、Q = 12 是 {b} cycles（{(b / a - 1) * 100:+.1f}%），不符的輸出 {wa}、{wb} 個；應{'至少快 10%' if cols < 16 else '相差 1% 以內'}")
    return bad


if __name__ == "__main__": sys.exit(bool(main()))
