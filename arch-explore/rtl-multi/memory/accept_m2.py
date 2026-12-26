#!/usr/bin/env python3
"""記憶體模型 M2 的驗收（project-plan.md §3.6「記憶體模型分兩層」第 1 項）：用 4 個 16x16 的 RTL（quad16_dp）錄請求，重播給 ONNXim 的 DRAM，每一筆的通道與完成 cycle 都要相同。

用法（用 .work/p4d/onnxim/venv/bin/python；先有 quad16_dp 的模擬器與 onnxim_rtl.py build）：
  accept_m2.py run      錄 3 份，在 Mac 上約 15 分鐘，存 .work/p5b/m2/
  accept_m2.py check    重播並印結果
AI4 是連續讀取；D2 是讀寫混合；RAND 是隨機位址的讀寫（../sw/rand_dma.c），它的位址由 host 重算，順便確認 monitor 記的位址沒有錯。
"""
import subprocess, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import check as c          # noqa: E402
import onnxim_rtl as ox    # noqa: E402
import simulate            # noqa: E402
OUT, SIM = c.W / "m2", c.W / "sim/quad16_dp/sim"
ELF = OUT / "rand_dma.elf"
ONE_ROW, MANY_ROWS, STRIDE = 2400, 1200, 64 * 4099       # 4 x (2,400 + 1,200 x 16) x 64 bytes = 172,800 筆 32 bytes
CASES = ("AI4", "D2")


def build():
    """編譯參數同 sw/build.sh，只是沒有資料區。"""
    T = c.W / "soc/chipyard/generators/gemmini/software/gemmini-rocc-tests"; common = T / "riscv-tests/benchmarks/common"; inc = OUT / "include"
    inc.mkdir(parents=True, exist_ok=True); (inc / "gemmini_params.h").write_bytes((T / "include/gemmini_params_multi_quad16_dp.h").read_bytes())
    subprocess.run(["bash", "-c", f'source "{c.ROOT}/arch-explore/gemmini/env.sh"; exec riscv64-unknown-elf-gcc "$@"', "gcc", f"-I{OUT}", "-DNHARTS=4", f"-DONE_ROW={ONE_ROW}", f"-DMANY_ROWS={MANY_ROWS}", f"-DLD_STRIDE={STRIDE}",
        *"-DPREALLOCATE=1 -DMULTITHREAD=1 -mcmodel=medany -std=gnu99 -O2 -ffast-math -fno-common -fno-builtin-printf -march=rv64gc_zicsr_zifencei -mabi=lp64d -D__thread= -Wl,--no-warn-rwx-segments -Wno-implicit-int -Wno-implicit-function-declaration".split(),
        *(f"-I{p}" for p in (T / "riscv-tests", T / "riscv-tests/env", T, common)), "-DID_STRING=", "-DPRINT_TILE=0", "-nostdlib", "-nostartfiles", "-static", "-T", str(HERE.parent / "sw/p5b.ld"), "-DBAREMETAL=1",
        str(HERE.parent / "sw/rand_dma.c"), str(HERE.parent / "sw/crt.S"), str(common / "syscalls.c"), "-o", str(ELF), "-lm", "-lgcc"], check=True)


def record(case):
    if case != "RAND": return subprocess.run([sys.executable, str(HERE.parent / "run.py"), "run", "quad16_dp", case, "m2", "--measure", "--trace", "--force", "--runs", str(OUT)]).returncode
    d = OUT / "measure"; d.mkdir(parents=True, exist_ok=True); work = OUT / "tmp"; work.mkdir(exist_ok=True)
    job = dict(model="m2", latency=None, yaml=str(c.HBM2_YAML), measure=True, active=4, inject=0, dump=True, trace=True, max_cycles=3_000_000)
    cmd = simulate.command
    simulate.command = lambda *a: [x for x in cmd(*a) if not x.startswith("+mem_dump")]          # 這支程式沒有輸出區
    r = simulate.execute(SIM, ELF, work, job, 7200)
    for x, f in r["files"].items(): f.replace(d / f"RAND{x}")
    (d / "RAND.log").write_text("\n".join(r["lines"]) + f"\nP5B-END rc={r['rc']}\n"); print(f"RAND：結束碼 {r['rc']}，{r['wall_s']:.0f} 秒", flush=True)
    return r["rc"]


def rand_addresses(h):
    """rand_dma.c 裡一個陣列的位址，讀與寫各一個 Counter。"""
    m, x, out = 2 ** 64 - 1, 0x9e3779b97f4a7c15 * (h + 1) % 2 ** 64, (Counter(), Counter())
    for i in range(ONE_ROW + MANY_ROWS):
        x ^= x << 13 & m; x ^= x >> 7; x ^= x << 17 & m
        for r in range(1 if i < ONE_ROW else 16): out[i % 4 == 3][0x1082000000 + (x & (1 << 26) - 64) + r * STRIDE] += 1
    return out


def check():
    ok = True
    def say(bad, text): nonlocal ok; ok &= not bad; print(f"{'FAIL' if bad else 'PASS'}  {text}", flush=True)
    for case in (*CASES, "RAND"):
        p = OUT / "measure" / ("RAND" if case == "RAND" else c.stem("quad16_dp", case, "m2", 1))
        if case == "RAND":
            rd, (wr, acks) = c.read_rd(f"{p}.rd"), c.read_wr(f"{p}.wr")
            e = [f"陣列 {h}" for h in range(4) if (Counter(x[1] for x in rd[h]), Counter(x[1] for x in wr[h])) != rand_addresses(h) or len(acks[h]) != len(wr[h])]
            say(e or "P5B done" not in Path(f"{p}.log").read_text(), f"RAND：monitor 記下的讀寫位址和 host 重算的相同 {e or ''}")
        else:
            r, official = c.check_run(str(p)), c.check_run(str(c.RUNS / "measure" / p.name))
            say(r["errors"], f"{case}：輸出、位址、搬運量 {c.verdict(r['errors'])}")
            say(r["meas"].get("cycles") != official["meas"].get("cycles"), f"{case}：錄請求不影響時間，cycles {r['meas'].get('cycles')}，正式量測 {official['meas'].get('cycles')}")
        e, d = ox.replay(f"{p}.trace")
        if not d or d["requests"] < ox.MIN_REQUESTS: e.append(f"不到 {ox.MIN_REQUESTS} 筆")
        say(e, f"{case}：重播 {d} {'；'.join(e)}")
        bad, d = ox.replay(f"{p}.trace", "hash")
        say(not bad, f"{case}：negative test，ONNXim 用原本的通道雜湊要被抓到：{'；'.join(bad)}")
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        build()
        with ThreadPoolExecutor(3) as pool: sys.exit(any(pool.map(record, (*CASES, "RAND"))))
    if sys.argv[1:] == ["check"]: sys.exit(not check())
    sys.exit(__doc__)
