#!/usr/bin/env python3
"""在 P3 的 Gemmini RTL 上量「第一個 preload 到最後一次寫 accumulator」，不含 CPU 發指令與 fence 的時間。

P3 的 T1 含那段時間（約 4～15 cycles），ONNXim 的數字沒有，所以小案例要用這個量法比較。

用法：run_monitor.py          建 monitor 版模擬器（沒有才建，每個約 2～5 分鐘）、跑 8 個點、寫 ../rtl_monitor.csv，共約 15 分鐘
      run_monitor.py collect  只由現有 log 重新產生 CSV
前置條件：.work/gemmini 已依 ../../gemmini/README.md 建好，而且產生過量測輸入。只讀 .work/gemmini，輸出在 .work/onnxim/rtl_monitor。
結束碼 0 表示：每個點的結果比對 PASS、T1 與 ../../gemmini/measurements.csv 相同（證明 monitor 沒有改變時間）。
"""
import csv, os, re, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GEM = HERE.parents[1] / 'gemmini'
GW = Path(os.environ.get('AE_GEMMINI_WORK', ROOT / '.work/gemmini'))
OUT = Path(os.environ.get('AE_ONNXIM_WORK', ROOT / '.work/onnxim')) / 'rtl_monitor'
CASES = ['16x16x16', '32x32x32', '64x64x64', '1x256x256']
POINTS = [(d, c) for d in (16, 32) for c in CASES]


def build(d):
    """用和 P3 相同的 Verilator 參數重建，只多加 ae_monitor.sv。"""
    exe = OUT / f'simulator-mon{d}'
    if exe.exists(): return
    n = f'chipyard.harness.TestHarness.ArchExploreGemmini{d}Config'
    line = next(l for l in (GW / f'chipyard/sims/verilator/generated-src/{n}/{n}/VTestDriver__verFiles.dat').read_text().splitlines() if l.startswith('C '))
    s = line[line.index('"') + 1:line.rindex('"')]
    # Verilator 記錄命令列時，把這兩個多字參數的引號去掉了
    s = re.sub(r'-CFLAGS\s+(.*?-DVERILATOR)', lambda m: '-CFLAGS ' + shlex.quote(m[1]), s, count=1)
    s = re.sub(r'-LDFLAGS\s+(.*?-ldramsim)', lambda m: '-LDFLAGS ' + shlex.quote(m[1]), s, count=1)
    obj = OUT / f'obj{d}'; obj.mkdir(parents=True, exist_ok=True)
    s = re.sub(r'-Mdir \S+', f'-Mdir {obj}', re.sub(r'-o \S+', f'-o {exe}', s))
    with (OUT / f'build{d}.log').open('w') as f:
        subprocess.run(['verilator', *shlex.split(s), str(HERE / 'ae_monitor.sv')], check=True, stdout=f, stderr=f)
        subprocess.run(['make', '-j2', '-C', str(obj), '-f', 'VTestDriver.mk'], check=True, stdout=f, stderr=f)


def run(a):
    d, c = a; M, K, N = c.split('x'); elf, log = OUT / f'elf_{d}_{c}', OUT / f'mon_{d}_{c}.log'
    subprocess.run([str(GEM / 'build_test.sh'), str(d), str(GEM / 'measure/matmul_bench.c'), str(elf), '--', f'-DCASE_M={M}', f'-DCASE_K={K}', f'-DCASE_N={N}',
                    '-DDF_WS=1', '-DINJECT=0', f'-DDATA_DIR="{GW}/measure/data/{c}"'], check=True, capture_output=True, env={**os.environ, 'AE_GEMMINI_WORK': str(OUT / 'gw')})
    cy = GW / 'chipyard'
    with log.open('w') as f:
        subprocess.run([str(OUT / f'simulator-mon{d}'), '+permissive', '+dramsim', f'+dramsim_ini_dir={cy}/generators/testchipip/src/main/resources/dramsim2_ini',
                        '+max-cycles=400000000', f'+loadmem={elf}', '+permissive-off', str(elf)], stdin=subprocess.DEVNULL, stdout=f, stderr=f, timeout=3600)


def collect():
    ref = {(r['array'], r['case']): r for r in csv.DictReader((GEM / 'measurements.csv').open()) if r['dataflow'] == 'WS'}; rows = []
    for d, c in POINTS:
        log = OUT / f'mon_{d}_{c}.log'; t = log.read_text(errors='replace'); r = ref[f'{d}x{d}', c]
        # 第 1 個區間是暖機；第 2～4 個是 P3 T1 採用的三次重複
        win = [dict((k, int(v)) for k, v in re.findall(r'(\w+)=(\d+)', l)) for l in re.findall(r'MON (.*)', t)]
        win = [w for w in win if 2 <= w['win'] <= 4]
        t1 = re.findall(r'AE rec T1 rep=[123] (\w+) cycles=(\d+)', t); bad = []
        if len(win) != 3 or len({w['pre_to_lastacc'] for w in win}) != 1: bad.append('三次重複的 pre_to_lastacc 不同或缺少')
        if [x[0] for x in t1] != ['PASS'] * 3: bad.append('結果比對沒有 PASS')
        elif {x[1] for x in t1} != {r['T1']}: bad.append(f"T1 {t1}，P3 是 {r['T1']}")
        if win and win[0]['ex_only'] != int(r['T1_ex_busy']): bad.append('ex_busy 和 P3 不同')
        rows.append(dict(array=f'{d}x{d}', dataflow='WS', case=c, rtl_t1_cycles=r['T1'], rtl_ex_busy_cycles=r['T1_ex_busy'],
                         rtl_pre_to_lastacc_cycles='' if bad else win[0]['pre_to_lastacc'], checker='FAIL: ' + '；'.join(bad) if bad else 'PASS', log=str(log.relative_to(ROOT))))
    with (HERE.parent / 'rtl_monitor.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, rows[0], lineterminator='\n'); w.writeheader(); w.writerows(rows)
    for r in rows: print(*r.values())
    return all(r['checker'] == 'PASS' for r in rows)


if __name__ == '__main__':
    if sys.argv[1:] != ['collect']:
        (OUT / 'gw/tests').mkdir(parents=True, exist_ok=True)       # 測試程式寫在自己的 gw/，不動 P3 的
        for n in ('chipyard', 'riscv', 'tools', 'home', 't'):
            if not (OUT / 'gw' / n).is_symlink(): (OUT / 'gw' / n).symlink_to(GW / n)
        with ThreadPoolExecutor(2) as ex: list(ex.map(build, (16, 32)))
        with ThreadPoolExecutor(4) as ex: list(ex.map(run, POINTS))
    sys.exit(not collect())
