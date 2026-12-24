"""用 P3 的 RTL 量測檢查 model.py：T1 要重現，T2 看上下限有沒有包住。只比 WS（掃描只用 WS）。

通過條件（都來自既有文件，不是看了這裡的結果才訂的）：
  T1：運算量 64x64x64 以上誤差 10% 以內、16→32 加速比誤差 5% 以內（project-plan.md §3.1）；所有案例誤差不超過 8 cycles（../README.md）
  載入量：切塊規則算出的 A+B 讀取量要等於 RTL 的 load_bytes
  T2：RTL 不可比下限快；上限沒有通過條件，超過的案例列出來並用量測數字找原因

P3 的 T2 在 C 寫進 L2 時結束（../README.md 的限制）。A、B 從 DRAM 來時走 8 bytes/cycle 的 bus，C 則一律走 16 bytes/cycle 的 DMA。
這和 P4 掃描不同：掃描假設 C 寫回主記憶體，和讀取共用頻寬。
"""
import csv
from pathlib import Path

import model

TOP = Path(__file__).resolve().parent.parent
BUS = 8              # P3 的 memory bus，bytes/cycle
DMA = 16             # P3 的 DMA 寬度（128 bit）
C_BW = DMA           # C 只寫到 L2，不經過 BUS
SPAD, ACC = 256, 64  # KiB
rd = lambda p: list(csv.DictReader((TOP / p).open()))
up = model.up


def dims(case): return tuple(map(int, case.split('x')))


def t1_rows():
    out = []
    for src, name in (('gemmini/measurements.csv', 'main'), ('compare/extra_measurements.csv', 'extra')):
        for r in rd(src):
            if r['dataflow'] != 'WS' or r['checker'] != 'PASS': continue
            D = int(r['array'].split('x')[0]); m = model.t1(D, *dims(r['case'])); t = int(r['T1'])
            out.append(dict(case=r['case'], array_dim=D, source=name, config=r.get('config', 'main'), t1_rtl_cycles=t, t1_model_cycles=m, diff_cycles=m - t))
    return out


def load_bytes_rows():
    """(案例, D, 模型的 A+B 讀取量, RTL 的 load_bytes)。"""
    out = []
    for r in rd('gemmini/measurements.csv'):
        if r['dataflow'] != 'WS': continue
        D = int(r['array'].split('x')[0]); M, K, N = dims(r['case'])
        out.append((r['case'], D, sum(model.tile(D, M, K, N, M * K, False, SPAD * 1024, ACC * 1024 // 4 // 2)), int(r['load_bytes'])))
    return out


def t2_rows():
    """每個端到端量測點的上下限。operands 是 A、B 的來源：dram（8 bytes/cycle）或 l2（受 16 bytes/cycle 的 DMA 限制）；C 都寫到 L2。"""
    pts = []
    for r in rd('gemmini/measurements.csv'):
        if r['dataflow'] == 'WS':
            pts += [(r, 'main', 'dram', 4, int(r['T2'])), (r, 'main', 'l2', 4, int(r['T2_ABC_in_L2']))]
    for r in rd('compare/extra_measurements.csv'):
        if r['dataflow'] == 'WS' and r['config'] == 'base':
            pts += [(r, 'extra', 'dram', 4, int(r['T2'])), (r, 'extra', 'dram', 1, int(r['T2_int8'])), (r, 'extra', 'l2', 4, int(r['T2_ABC_in_L2']))]
    main = {(r['case'], r['array'], r['dataflow']): r for r in rd('gemmini/measurements.csv')}
    main |= {(r['case'], r['array'], r['dataflow']): r for r in rd('compare/extra_measurements.csv') if r['config'] == 'base' and (r['case'], r['array'], r['dataflow']) not in main}
    out = []
    for r, source, place, cb, t2 in pts:
        D = int(r['array'].split('x')[0]); M, K, N = dims(r['case'])
        ab = sum(model.tile(D, M, K, N, M * K, False, SPAD * 1024, ACC * 1024 // 4 // 2)); c = M * N * cb
        comp = model.t1(D, M, K, N); bw = BUS if place == 'dram' else DMA
        move = up(ab, bw) + up(c, C_BW); lo, hi = max(comp, move), comp + move
        idle = int(r['T2_gemmini_idle'])
        if lo <= t2 <= hi: verdict, why = 'inside', ''
        elif t2 > hi:
            verdict = 'above_upper'
            # 單獨載入 A、B 的量測值，比「bytes ÷ 頻寬」多出來的部分（DMA 與記憶體的固定延遲）
            ld = main[r['case'], r['array'], 'WS'].get('load_from_DRAM' if place == 'dram' else 'load_from_L2')
            slow = max(int(ld) - up(ab, bw), 0) if ld else 0
            why = 'cpu_software_time' if t2 - hi <= idle else 'cpu_software_time_and_load_latency' if t2 - hi <= idle + slow else 'unexplained'
        else: verdict, why = 'below_lower', 'unexplained'
        out.append(dict(case=r['case'], array_dim=D, source=source, operands=place, c_bytes_per_element=cb, ab_bytes=ab, ab_bytes_per_cycle=bw,
                        c_bytes=c, c_bytes_per_cycle=C_BW, lower_cycles=lo, upper_cycles=hi, rtl_cycles=t2,
                        verdict=verdict, gap_cycles=t2 - hi if t2 > hi else t2 - lo if t2 < lo else 0,
                        cpu_software_cycles=idle, reason=why))
    return out


def check_t1():
    """回傳錯誤清單；空的是 PASS。"""
    bad, rows = [], t1_rows()
    for r in rows:
        M, K, N = dims(r['case']); e = abs(r['diff_cycles']); tag = f"{r['case']} D={r['array_dim']} {r['config']}"
        if e > 8: bad.append(f'T1 {tag} 差 {r["diff_cycles"]} cycles')
        if M * K * N >= 64 ** 3 and e > 0.1 * r['t1_rtl_cycles']: bad.append(f'T1 {tag} 誤差超過 10%')
    q = {(r['case'], r['array_dim'], r['config']): r for r in rows}
    for (c, D, g), r in q.items():
        M, K, N = dims(c); s = q.get((c, 32, g))
        if D == 16 and s and M * K * N >= 64 ** 3:
            a = r['t1_rtl_cycles'] / s['t1_rtl_cycles']; b = r['t1_model_cycles'] / s['t1_model_cycles']
            if abs(b / a - 1) > 0.05: bad.append(f'加速比 {c} {g} 誤差 {b / a - 1:+.1%}')
    return bad


def check_t2():
    return [f"T2 {r['case']} D={r['array_dim']} {r['operands']} 的 RTL {r['rtl_cycles']} 比下限 {r['lower_cycles']} 快" for r in t2_rows() if r['verdict'] == 'below_lower']


def check_load():
    return [f'載入量 {c} D={D}：模型 {a}，RTL {b}' for c, D, a, b in load_bytes_rows() if a != b]
