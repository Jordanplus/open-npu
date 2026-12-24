#!/usr/bin/env python3
"""P4a 頻寬需求掃描：產生 sweep.csv、workloads.csv、p3_t1.csv、p3_t2.csv，並更新 README.md 裡標記之間的表格。

用法：sweep.py           產生全部檔案
      sweep.py --check   只檢查檔案是否與程式一致（不一致時結束碼 1）
只用 Python 標準函式庫。
"""
import csv, io, math, re, sys
from pathlib import Path

sys.dont_write_bytecode = True
import model, p3_check
from workloads import CONTEXT, PROMPT, WORKLOADS, llama, macs

HERE = Path(__file__).resolve().parent
DIMS = (16, 32, 64, 128)
MEMS = (8, 16, 32, 64, 128, 256, 512, 1024)
DMAS = (16, 32, 64, 128, 256, 512, 1024)
SPADS = (256, 1024, 4096, 8192, 32768)
HBM2 = 256           # 一個 HBM2 stack 的尖峰 256 GB/s，NPU 1 GHz 時的 bytes/cycle
REF_SPAD = 8192      # README 表格的代表容量

R, OPS, MAC = {}, {}, {}        # R：(workload, D, spad) → 合計


def total(o):
    r = {k: sum(x[k] for x in o) for k in ('compute', 'read', 'write', 'one_bank')}
    return dict(ops=o, bytes=r['read'] + r['write'], **r)


def build():
    """用 model.py 算出 R、OPS、MAC。check.py 的 negative test 植入錯誤後會重新呼叫。"""
    model.tile.cache_clear() if hasattr(model.tile, 'cache_clear') else None
    model.attention.cache_clear() if hasattr(model.attention, 'cache_clear') else None
    for w, v in WORKLOADS.items():
        OPS[w] = v['make'](); MAC[w] = sum(map(macs, OPS[w][0]))
        for D in DIMS:
            for s in SPADS: R[w, D, s] = total(model.run_ops(*OPS[w], D, s))


build()


def point(w, D, s, mem, dma):
    r = R[w, D, s]; lo, hi, by = model.bounds(r['compute'], r['bytes'], mem, dma)
    return lo, hi, by, sum(model.bounds(x['compute'], x['read'] + x['write'], mem, dma)[0] for x in r['ops'])


def sweep_rows():
    for w, v in WORKLOADS.items():
        dec = '-decode' in w
        for D in DIMS:
            for mem in MEMS:
                for dma in DMAS:
                    for s in SPADS:
                        r = R[w, D, s]; lo, hi, by, per_op = point(w, D, s, mem, dma)
                        tps = lambda c: f"{v['batch'] * model.NPU_HZ / c:.3f}" if dec else ''
                        yield dict(workload=w, array_dim=D, mem_bytes_per_cycle=mem, dma_bytes_per_cycle=dma, spad_kib=s,
                                   compute_cycles=r['compute'], transfer_bytes=r['bytes'], total_cycles_lower=lo, total_cycles_upper=hi, limited_by=by,
                                   batch=v['batch'], acc_kib=model.acc_kib(D, s), mac_ops=MAC[w], read_bytes=r['read'], write_bytes=r['write'],
                                   total_cycles_op_overlap=per_op, one_bank_cycles=r['one_bank'],
                                   tokens_per_s_at_lower=tps(lo), tokens_per_s_at_upper=tps(hi),
                                   rtl_verified_array='yes' if D in (16, 32) else 'no')


def workload_rows():
    for w, (ops, size) in OPS.items():
        for o in ops:
            attn = o['kind'] == 'attn'; n = o['count'] * o['repeat']
            kv = 2 * o['K'] * o['N'] * n if attn else 0
            yield dict(workload=w, op=o['name'], kind=o['kind'], repeat=o['repeat'], count=o['count'], M=o['M'], K=o['K'], N=o['N'],
                       mac_ops=macs(o), weight_bytes=o['weight'] * o['repeat'], kv_read_bytes=kv,
                       kv_write_bytes=o['c_bytes'] * o['repeat'] if o['name'] in ('k_proj', 'v_proj') else 0,
                       input_activation_bytes=o.get('a_bytes', size.get(o['a'], 0)), output_bytes=o['c_bytes'])


def to_csv(rows):
    rows = list(rows); b = io.StringIO(); w = csv.DictWriter(b, rows[0], lineterminator='\n'); w.writeheader(); w.writerows(rows)
    return b.getvalue()


# ---------- README 的表格 ----------
T = {}
pct = lambda x: f'{100 * x:.0f}%'
num = lambda x: f'{x:.2f}' if x < 1 else f'{x:.1f}' if x < 100 else f'{x:.0f}'
kib = lambda s: f'{s} KiB' if s < 1024 else f'{s // 1024} MiB'


def table(name, head, body):
    T[name] = '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(map(str, b)) + ' |' for b in body])


def tables():
    W = list(WORKLOADS); arr = [f'{D}x{D}' + ('' if D < 64 else '（假設）') for D in DIMS]
    need = lambda w, D, s: R[w, D, s]['bytes'] / R[w, D, s]['compute']
    body = []
    for w in W:
        ops, _ = OPS[w]; n = lambda k: sum(r[k] for r in workload_rows() if r['workload'] == w)
        body.append([w, f'{MAC[w] / 1e9:,.1f}', f"{n('weight_bytes') / 1e6:,.1f}", f"{n('kv_read_bytes') / 1e6:,.1f}", f"{n('kv_write_bytes') / 1e6:,.2f}"])
    table('workloads', ['工作負載', 'MAC（10^9）', 'weight（MB）', 'KV cache 讀（MB）', 'KV cache 寫（MB）'], body)

    table('need', ['工作負載', 'scratchpad'] + arr,
          [[w, kib(s)] + [num(need(w, D, s)) for D in DIMS] for w in W for s in SPADS])

    def grid(w, D, s): return next((str(m) for m in MEMS if point(w, D, s, m, m if m >= 16 else 16)[2] == 'compute'), '>1024')
    table('needgrid', ['工作負載'] + arr, [[w] + [f'{grid(w, D, REF_SPAD)}（{grid(w, D, 1024)}）' for D in DIMS] for w in W])

    body = []
    for w in W:
        for D in DIMS:
            lo, hi, by, per = point(w, D, REF_SPAD, HBM2, HBM2); r = R[w, D, REF_SPAD]
            prev = f"{point(w, D // 2, REF_SPAD, HBM2, HBM2)[0] / lo:.2f}" if D > 16 else '—'
            prev2 = f"{point(w, D // 2, REF_SPAD, HBM2, HBM2)[1] / hi:.2f}" if D > 16 else '—'
            body.append([w, f'{D}x{D}', '運算' if by == 'compute' else '頻寬', f'{lo / 1e6:,.2f}', f'{per / 1e6:,.2f}', f'{hi / 1e6:,.2f}',
                         pct(model.up(r['bytes'], HBM2) / lo), pct(MAC[w] / (D * D * lo)), prev, prev2])
    table('hbm2', ['工作負載', '陣列', '限制', '下限（ms）', '逐 op 重疊（ms）', '上限（ms）', '用到的 HBM2 頻寬', '陣列利用率上限', '比前一個陣列快（下限）', '比前一個陣列快（上限）'], body)

    table('dma16', ['工作負載'] + arr,
          [[w] + [f'{point(w, D, REF_SPAD, HBM2, 16)[0] / point(w, D, REF_SPAD, HBM2, HBM2)[0]:.2f}' for D in DIMS] for w in W])
    mind = lambda w, D, s: next(d for d in DMAS if point(w, D, s, HBM2, d)[0] <= 1.05 * point(w, D, s, HBM2, 1024)[0])
    table('dmaneed', ['工作負載'] + arr, [[w] + [f'{mind(w, D, REF_SPAD)}（{mind(w, D, 1024)}）' for D in DIMS] for w in W])

    body = []
    for w in W[1:4]:
        b = WORKLOADS[w]['batch']; tps = lambda c: num(b * model.NPU_HZ / c)
        limit = b * model.NPU_HZ / model.up(R[w, 128, REF_SPAD]['bytes'], HBM2)
        for dma in (16, HBM2):
            body.append([b, dma] + [f'{tps(point(w, D, REF_SPAD, HBM2, dma)[0])}（{tps(point(w, D, REF_SPAD, HBM2, dma)[1])}）' for D in DIMS]
                        + [num(limit * min(dma, HBM2) / HBM2)])
    table('tokens', ['batch', 'DMA（bytes/cycle）'] + arr + ['只看搬運量的上限'], body)

    table('spad', ['工作負載', '陣列'] + [kib(s) for s in SPADS],
          [[w, f'{D}x{D}'] + [f"{R[w, D, s]['bytes'] / 1e9:,.3f}" for s in SPADS] for w in W for D in (16, 128)])
    table('spadtime', ['工作負載'] + [kib(s) for s in SPADS],
          [[w] + [f"{point(w, 128, s, HBM2, HBM2)[0] / 1e6:,.2f}～{point(w, 128, s, HBM2, HBM2)[1] / 1e6:,.2f}" for s in SPADS] for w in W])
    # scratchpad 與 accumulator 分開變動（不在 sweep.csv）
    split = [(1024, 256), (1024, 1024), (1024, 2048), (4096, 256), (4096, 1024), (8192, 256), (8192, 512), (8192, 1024), (8192, 2048)]
    table('accsplit', ['scratchpad', 'accumulator'] + arr,
          [[kib(s), kib(a)] + [f"{total(model.run_ops(*OPS[W[0]], D, s, a))['bytes'] / 1e9:.1f}" for D in DIMS] for s, a in split])
    every = [(w, D, s) for w in W for D in DIMS for s in SPADS]
    bw = [f'{w}、{D}x{D}、{kib(s)}' for w, D, s in every if point(w, D, s, HBM2, HBM2)[2] == 'bandwidth']
    T['hbm2count'] = f"256 bytes/cycle、DMA 256 bytes/cycle 時，{len(every)} 個（工作負載、陣列、scratchpad）組合中有 {len(bw)} 個受頻寬限制：{'；'.join(bw)}。"
    cut = lambda f: [f'{w}、{D}x{D}、{kib(s)}' for w, D, s in every if R[w, D, s]['compute'] < R[w, D, s]['bytes'] / (HBM2 * f)]
    table('hbm2eff', ['實際可用頻寬', '受頻寬限制的組合數', '組合'], [[f'尖峰的 {pct(f)}', f'{len(cut(f))} / {len(every)}', '；'.join(cut(f))] for f in (1, 0.88, 0.6, 0.5)])
    table('onebank', ['工作負載'] + arr,
          [[w] + [f"{max(R[w, D, REF_SPAD]['one_bank'], point(w, D, REF_SPAD, HBM2, HBM2)[0]) / point(w, D, REF_SPAD, HBM2, HBM2)[0]:.2f}" for D in DIMS] for w in W])

    # 假設改變時的敏感度（不在 sweep.csv）
    body = []
    def sens(label, ops, size):
        v = [label]
        for D in DIMS:
            o = model.run_ops(ops, size, D, REF_SPAD); c = sum(x['compute'] for x in o); b = sum(x['read'] + x['write'] for x in o)
            v += [f'{num(b / c)}／{max(c, model.up(b, HBM2)) / 1e6:,.1f}']
        body.append(v)
    for P in (512, PROMPT, 8192): sens(f'prefill，prompt {P}，batch 1', *llama(1, P, 0))
    sens(f'prefill，prompt {PROMPT}，輸出層每個 token 都算', *llama(1, PROMPT, 0, True))
    for b in (1, 32):
        for C in (512, CONTEXT, 8191): sens(f'decode，batch {b}，已有 {C} tokens', *llama(b, 1, C))
    table('sens', ['情況'] + arr, body)

    t1 = p3_check.t1_rows(); e = [r['diff_cycles'] for r in t1]
    big = [abs(r['diff_cycles']) / r['t1_rtl_cycles'] for r in t1 if math.prod(p3_check.dims(r['case'])) >= 64 ** 3]
    T['t1'] = (f'T1：{len({(r["case"], r["array_dim"]) for r in t1})} 個不同的（案例、陣列），共 {len(t1)} 次 WS 量測（主實驗 {sum(r["source"] == "main" for r in t1)}、加測 {sum(r["source"] == "extra" for r in t1)}），'
               f'誤差 {min(e):+d}～{max(e):+d} cycles；運算量 64x64x64 以上的案例最大誤差 {100 * max(big):.2f}%。')
    t2 = p3_check.t2_rows(); body = []
    for pl, cb, t in (('dram', 4, 'DRAM，C 為 int32'), ('dram', 1, 'DRAM，C 為 int8'), ('l2', 4, 'L2，C 為 int32')):
        q = [r for r in t2 if r['operands'] == pl and r['c_bytes_per_element'] == cb]; n = lambda v: sum(r['verdict'] == v for r in q)
        y = lambda v: sum(r['reason'] == v for r in q)
        body.append([t, len(q), n('inside'), n('above_upper'), n('below_lower'), y('cpu_software_time'), y('cpu_software_time_and_load_latency'), y('unexplained')])
    body.append(['合計'] + [sum(b[i] for b in body) for i in range(1, 8)])
    table('t2sum', ['A、B 的來源', '點數', '包住', 'RTL 比上限慢', 'RTL 比下限快', '甲', '乙', '原因不明'], body)
    size3 = lambda r: math.prod(p3_check.dims(r['case'])); body = []
    for t, f in (('64x64x64 以上', lambda n: n >= 64 ** 3), ('1x256x256', lambda n: 32 ** 3 < n < 64 ** 3), ('32x32x32 以下', lambda n: n <= 32 ** 3)):
        q = [r for r in t2 if f(size3(r))]; m = max(q, key=lambda r: r['rtl_cycles'] / r['upper_cycles'])
        body.append([t, len(q), sum(r['verdict'] == 'above_upper' for r in q), f"{m['rtl_cycles'] / m['upper_cycles']:.2f}", f"{m['case']}、{m['array_dim']}x{m['array_dim']}、{m['operands'].upper()}、C 為 int{8 * m['c_bytes_per_element']}"])
    table('t2ratio', ['案例大小', '點數', 'RTL 比上限慢的點數', 'RTL 最多是上限的幾倍', '最大值出現在'], body)
    why = {'cpu_software_time': '甲', 'cpu_software_time_and_load_latency': '乙', 'unexplained': '原因不明'}
    table('t2out', ['A、B 的來源', 'C', 'case', '陣列', '量測', '下限', 'RTL', '上限', '差距', 'CPU 軟體時間', '原因'],
          [[r['operands'].upper(), f"int{8 * r['c_bytes_per_element']}", r['case'], f"{r['array_dim']}x{r['array_dim']}", {'main': '主實驗', 'extra': '加測'}[r['source']], r['lower_cycles'], r['rtl_cycles'],
            r['upper_cycles'], f"{r['gap_cycles']:+d}", r['cpu_software_cycles'], why[r['reason']]] for r in t2 if r['verdict'] != 'inside'])


def outputs():
    tables()
    files = {'sweep.csv': to_csv(sweep_rows()), 'workloads.csv': to_csv(workload_rows()), 'p3_t1.csv': to_csv(p3_check.t1_rows()), 'p3_t2.csv': to_csv(p3_check.t2_rows())}
    p = HERE / 'README.md'; text = p.read_text(encoding='utf-8') if p.exists() else ''; used = set()
    for name, t in T.items():
        pat = re.compile(rf'(<!-- table:{name} -->\n).*?(<!-- /table:{name} -->)', re.S)
        if pat.search(text): used.add(name)
        text = pat.sub(lambda g: g[1] + t + '\n' + g[2], text)
    if text: files['README.md'] = text
    return files, set(T) - used


def stale():
    """與程式不一致的檔案。"""
    files, missing = outputs()
    return [n for n, t in files.items() if not (HERE / n).exists() or (HERE / n).read_text(encoding='utf-8') != t] + [f'README 缺少表格 {m}' for m in sorted(missing)]


if __name__ == '__main__':
    if '--check' in sys.argv:
        bad = stale(); print('FAIL：' + '、'.join(bad) if bad else 'PASS：CSV 與 README 的表格都與程式一致'); sys.exit(bool(bad))
    files, missing = outputs()
    for n, t in files.items(): (HERE / n).write_text(t, encoding='utf-8')
    if '--print' in sys.argv:
        for n, t in T.items(): print(f'\n### {n}\n{t}')
    print(f"sweep.csv：{files['sweep.csv'].count(chr(10)) - 1} 列；README 缺少的表格：{sorted(missing) or '無'}")
