"""跑 SCALE-Sim 並產生 predictions.csv（由 run_predictions.sh 呼叫）。

矩陣乘法 C(MxN) = A(MxK) x B(KxN)，B 是 weight。欄位定義見同目錄 README.md。
"""
import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

# (M, K, N)
CASES = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (128, 128, 128),
         (256, 64, 64), (64, 256, 64), (64, 64, 256), (1, 256, 256), (128, 1024, 64)]
SQUARE = CASES[:4]
ARRAYS = (16, 32)
BANDWIDTHS = (4, 8, 16, 1024)      # words/cycle，A、B、C 三個介面「各自」都有這麼多
HIGH_BW = 1024
# 對應 Gemmini 預設 256 KiB scratchpad（A、B 各半）、64 KiB accumulator（int32，共 16 Ki 個元素）。
# SCALE-Sim 的 word 固定 1 byte（single_layer_sim.py:252），所以 OFMAP 用「元素數」換算成 16 kB。
IFMAP_KB, FILTER_KB, OFMAP_KB = 128, 128, 16
BIG_OFMAP_KB = 4096                # 診斷用：大到執行期間完全不必寫出 C
TIMEOUT_S = 3600
JOBS = 6

# 手算（不是用公式算）得到的 compute cycles，推導見 README.md「手算核對」
HAND = [  # rows, cols, dataflow, (M, K, N), cycles
    (4, 2, 'ws', (3, 5, 2), 22),
    (4, 2, 'os', (3, 5, 2), 9),
    (16, 16, 'ws', (16, 16, 16), 62),
    (16, 16, 'os', (32, 32, 32), 248),
]


def scalesim_formula(rows, cols, df, m, k, n):
    """從 systolic_compute_ws.py / systolic_compute_os.py 讀出來的 compute cycles。"""
    if df == 'ws':
        return math.ceil(k / rows) * math.ceil(n / cols) * (2 * rows + cols + m - 2)
    return math.ceil(m / rows) * math.ceil(n / cols) * (rows + cols + k - 2)


# 固定的 pipeline 延遲：mesh_output_delay 1 + spad_read_delay 4 + acc_latency 2
# （GemminiConfigs.scala 的預設值）。
PIPE = 1 + 4 + 2


def own_estimate(d, df, m, k, n):
    """自己推導的重疊式估算，與 SCALE-Sim 無關。回傳 (穩態, 含頭尾)。"""
    mb, kb, nb = (math.ceil(x / d) for x in (m, k, n))
    steady = mb * kb * nb * d
    if df == 'ws':
        # 第一次 preload D；中間每個 compute 與下一個 preload 重疊，各 D；
        # 最後一個 compute 只送 A 的有效列數（下限 4，ExecuteController.scala:301）。
        last_rows = max(m - (mb - 1) * d, 4)
        total = d + (mb * kb * nb - 1) * d + last_rows + (2 * d - 1) + PIPE
    else:
        # 第一次 preload D、每個 compute D、最後 flush D 把結果推出陣列
        total = d + steady + d + (2 * d - 1) + PIPE
    return steady, total


CFG = """[general]
run_name = {name}

[architecture_presets]
ArrayHeight: {rows}
ArrayWidth: {cols}
IfmapSramSzkB: {ikb}
FilterSramSzkB: {fkb}
OfmapSramSzkB: {okb}
IfmapOffset: 0
FilterOffset: 10000000
OfmapOffset: 20000000
Dataflow: {df}
Bandwidth: {bw}

[run_presets]
InterfaceBandwidth: USER
UseRamulatorTrace: False
"""


def read_report(path):
    with open(path) as f:
        rows = [[c.strip() for c in line.strip().rstrip(',').split(',')] for line in f if line.strip()]
    assert len(rows) == 2, f'{path}: 應該只有一層'
    return dict(zip(rows[0], (float(x) for x in rows[1])))


def run(work, rows, cols, df, case, bw, ofmap_kb=OFMAP_KB, trace=False):
    m, k, n = case
    name = f'{rows}x{cols}_{df}_M{m}_K{k}_N{n}_bw{bw}_of{ofmap_kb}'
    d = os.path.join(work, 'runs', name)
    done = os.path.join(d, 'DONE')
    if not os.path.exists(done):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        with open(os.path.join(d, 'run.cfg'), 'w') as f:
            f.write(CFG.format(name='out', rows=rows, cols=cols, df=df, bw=bw,
                               ikb=IFMAP_KB, fkb=FILTER_KB, okb=ofmap_kb))
        with open(os.path.join(d, 'topo.csv'), 'w') as f:
            f.write(f'Layer, M, N, K,\ngemm, {m}, {n}, {k},\n')     # 注意 SCALE-Sim 的順序是 M, N, K
        with open(os.path.join(d, 'log.txt'), 'w') as log:
            subprocess.run(
                [sys.executable, os.path.join(work, 'SCALE-Sim/scalesim/scale.py'),
                 '-c', os.path.join(d, 'run.cfg'), '-t', os.path.join(d, 'topo.csv'),
                 '-p', d, '-i', 'gemm', '-s', 'Y' if trace else 'N', '-l', ''],
                cwd=d, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_S, check=True)
        read_report(os.path.join(d, 'out/COMPUTE_REPORT.csv'))
        open(done, 'w').close()
    c = read_report(os.path.join(d, 'out/COMPUTE_REPORT.csv'))
    a = read_report(os.path.join(d, 'out/DETAILED_ACCESS_REPORT.csv'))
    total, stall = int(c['Total Cycles']), int(c['Stall Cycles'])
    return {
        'compute': total - stall, 'stall': stall, 'total': total,
        'incl': int(c['Total Cycles (incl. prefetch)']),
        # 從第一次 DRAM 讀取到最後一個結果離開陣列（不含最後的 C 寫出）
        'from_first_read': total - int(min(a['DRAM IFMAP Start Cycle'], a['DRAM Filter Start Cycle'])),
        'rd_a': int(a['DRAM IFMAP Reads']), 'rd_b': int(a['DRAM Filter Reads']),
        'wr_c': int(a['DRAM OFMAP Writes']),
    }


def hand_check(work):
    ok = True
    for rows, cols, df, case, want in HAND:
        got = run(work, rows, cols, df, case, HIGH_BW, trace=True)['compute']
        ok &= got == want
        print(f'手算核對 {rows}x{cols} {df} M,K,N={case}: 手算 {want}, SCALE-Sim {got} '
              f'{"PASS" if got == want else "FAIL"}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--commit', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fresh', action='store_true')
    args = ap.parse_args()
    if args.fresh:
        shutil.rmtree(os.path.join(args.work, 'runs'), ignore_errors=True)

    if not hand_check(args.work):
        sys.exit('錯誤：手算核對不符，停止')

    points = [(d, 'ws', c) for d in ARRAYS for c in CASES] + \
             [(d, 'os', c) for d in ARRAYS for c in SQUARE]
    jobs = {}
    with ThreadPoolExecutor(JOBS) as ex:
        for d, df, c in points:
            for bw in BANDWIDTHS:
                jobs[d, df, c, bw] = ex.submit(run, args.work, d, d, df, c, bw)
            jobs[d, df, c, 'big'] = ex.submit(run, args.work, d, d, df, c, 8, BIG_OFMAP_KB)
    res = {key: f.result() for key, f in jobs.items()}

    out, bad = [], []
    for d, df, c in points:
        m, k, n = c
        r = {bw: res[d, df, c, bw] for bw in BANDWIDTHS}
        big = res[d, df, c, 'big']
        want = scalesim_formula(d, d, df, m, k, n)
        tag = f'{d}x{d} {df} {c}'
        if any(x['compute'] != want for x in list(r.values()) + [big]):
            bad.append(f'{tag}: compute cycles 與公式 {want} 不符')
        if r[HIGH_BW]['stall'] != 0:
            bad.append(f'{tag}: bw={HIGH_BW} 仍有 stall {r[HIGH_BW]["stall"]}')
        steady, own = own_estimate(d, df, m, k, n)
        row = {'array': f'{d}x{d}', 'dataflow': df.upper(), 'M': m, 'K': k, 'N': n, 'macs': m * k * n,
               'scalesim_compute_cycles': want}
        for bw in BANDWIDTHS:
            label = 'high' if bw == HIGH_BW else str(bw)
            row[f'scalesim_stall_cycles_bw{label}'] = r[bw]['stall']
            row[f'scalesim_total_cycles_bw{label}'] = r[bw]['incl']
        row['scalesim_diag_bw8_no_ofmap_stall'] = big['from_first_read']
        row['scalesim_dram_words_read_A'] = r[8]['rd_a']
        row['scalesim_dram_words_read_B'] = r[8]['rd_b']
        row['scalesim_dram_words_written_C'] = r[8]['wr_c']
        row['own_overlap_steady_cycles'] = steady
        row['own_overlap_total_cycles'] = own
        row['scalesim_commit'] = args.commit[:12]
        out.append(row)
    if bad:
        sys.exit('錯誤：\n' + '\n'.join(bad))
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(out)
    print(f'{len(out)} 列、{len(res)} 次模擬：compute cycles 全部等於原始碼公式，bw={HIGH_BW} 全部沒有 stall')
    print(f'已寫入 {args.out}')


if __name__ == '__main__':
    main()
