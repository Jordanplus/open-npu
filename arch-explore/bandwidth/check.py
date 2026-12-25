#!/usr/bin/env python3
"""P4a 的 checker 與 negative test。

用法：check.py                  檢查 sweep.csv、模型對 P3 的結果、模型大小對公開資料、檔案是否過期
      check.py --negative-test  植入錯誤，確認對應的檢查項會 FAIL
結束碼 0 是 PASS。期望值寫死在這裡，或用另外寫的算式計算，不從 sweep.py、model.py 取用，避免兩邊一起錯。
"""
import csv, io, sys
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
import model, p3_check, sweep, workloads

HERE = Path(__file__).resolve().parent
KEY = ['workload', 'array_dim', 'mem_bytes_per_cycle', 'dma_bytes_per_cycle', 'spad_kib']
MUST = KEY + ['compute_cycles', 'transfer_bytes', 'total_cycles_lower', 'total_cycles_upper', 'limited_by']      # docs/data-structures.md §5.1
GRID = dict(array_dim=[16, 32, 64, 128], mem_bytes_per_cycle=[8, 16, 32, 64, 128, 256, 512, 1024],
            dma_bytes_per_cycle=[16, 32, 64, 128, 256, 512, 1024], spad_kib=[256, 1024, 4096, 8192, 32768])

# 公開資料：Meta-Llama-3-8B 的 safetensors 參數量；torchvision ResNet50_Weights 的 num_params 與 GFLOPS（4.089，實為 MAC）
LLAMA_PARAMS, RESNET_PARAMS, RESNET_GMAC = 8_030_261_248, 25_557_032, 4.089
LLAMA_EMBED, LLAMA_NORM = 128256 * 4096, (2 * 32 + 1) * 4096
RESNET_BN_BIAS = 53120 + 1000            # BatchNorm 的 weight 與 bias，加上 fc 的 bias
LLAMA_WEIGHTS = LLAMA_PARAMS - LLAMA_EMBED - LLAMA_NORM      # 每次 forward 至少讀一次的 weight（輸出層與 embedding 沒有共用）
PER_TOKEN = LLAMA_WEIGHTS - LLAMA_EMBED                      # 32 層的 weight，等於每個 token 的 MAC 數（不含 attention 與輸出層）


def decode(b):      # 已有 2048 tokens，加上這一個；attention 每層 2 x 4096 x context 個 MAC，KV cache 每層每 token 2048 bytes
    return b * (LLAMA_WEIGHTS + 32 * 2 * 4096 * 2049), LLAMA_WEIGHTS + b * 32 * 2048 * 2049


# 每個工作負載的 (MAC 數, 至少要搬的 bytes)
EXPECT = {'llama3-8b-prefill-b1': (2048 * PER_TOKEN + LLAMA_EMBED + 32 * 2 * 4096 * 2048 ** 2, LLAMA_WEIGHTS + 2 * 32 * 2048 * 2048),
          'llama3-8b-decode-b1': decode(1), 'llama3-8b-decode-b8': decode(8), 'llama3-8b-decode-b32': decode(32),
          'resnet50': (4_089_184_256, RESNET_PARAMS - RESNET_BN_BIAS)}


def chk_fields(rows):
    bad = [f'缺少欄位 {c}' for c in MUST if c not in rows[0]]
    if bad: return bad
    bad = [f'第 {i} 列的 {c} 是空的或不合法' for i, r in enumerate(rows, 2) for c in MUST[1:9] if not (r[c] or '').isdigit() or int(r[c]) <= 0]
    want = {(w, a, m, d, s) for w in EXPECT for a in GRID['array_dim'] for m in GRID['mem_bytes_per_cycle'] for d in GRID['dma_bytes_per_cycle'] for s in GRID['spad_kib']}
    if bad: return bad
    got = [(r['workload'], *(int(r[c]) for c in KEY[1:])) for r in rows]
    if len(got) != len(set(got)): bad.append('key 重複')
    if set(got) != want: bad.append(f'缺少 {len(want - set(got))} 個設定，多出 {len(set(got) - want)} 個')
    bad += [f"{g} 的 limited_by 不合法" for g, r in zip(got, rows) if r['limited_by'] not in ('compute', 'bandwidth')]
    return bad


def nums(r): return {c: int(r[c]) for c in MUST[1:9] + ['mac_ops']}


def chk_physical(rows):
    """時間不可小於 MAC ÷ PE 數，也不可小於 bytes ÷ 頻寬；bytes 不可小於每個 weight 與 KV cache 讀寫一次。"""
    bad = []
    for r in rows:
        v = nums(r); mac, least = EXPECT[r['workload']]; k = tuple(r[c] for c in KEY); bw = min(v['mem_bytes_per_cycle'], v['dma_bytes_per_cycle'])
        if v['mac_ops'] != mac: bad.append(f"{k} mac_ops {v['mac_ops']}，期望 {mac}")
        if v['transfer_bytes'] < least: bad.append(f"{k} transfer_bytes 小於 {least}")
        if v['compute_cycles'] * v['array_dim'] ** 2 < mac: bad.append(f'{k} compute_cycles 小於 MAC ÷ PE 數')
        if v['total_cycles_lower'] * v['array_dim'] ** 2 < mac: bad.append(f'{k} 下限小於 MAC ÷ PE 數')
        if v['total_cycles_lower'] * bw < v['transfer_bytes']: bad.append(f'{k} 下限小於 bytes ÷ 頻寬')
    return bad


def chk_consistent(rows):
    bad = []
    for r in rows:
        v = nums(r); k = tuple(r[c] for c in KEY); t = -(-v['transfer_bytes'] // min(v['mem_bytes_per_cycle'], v['dma_bytes_per_cycle']))
        if v['total_cycles_lower'] != max(v['compute_cycles'], t) or v['total_cycles_upper'] != v['compute_cycles'] + t: bad.append(f'{k} 上下限和 compute、transfer 不一致')
        if r['limited_by'] != ('compute' if v['compute_cycles'] >= t else 'bandwidth'): bad.append(f'{k} limited_by 不對')
    return bad


def chk_monotone(rows):
    """記憶體頻寬或 DMA 變寬時，上下限都不可變長；scratchpad 變大時搬運量不可變多。"""
    q = {tuple([r['workload']] + [int(r[c]) for c in KEY[1:]]): nums(r) for r in rows}; bad = []
    for axis, cols in ((2, ('total_cycles_lower', 'total_cycles_upper')), (3, ('total_cycles_lower', 'total_cycles_upper')), (4, ('transfer_bytes',))):
        g = GRID[KEY[axis]]; nxt = dict(zip(g, g[1:]))
        for k, v in q.items():
            u = q.get(k[:axis] + (nxt.get(k[axis]),) + k[axis + 1:])
            if u: bad += [f'{k} → {KEY[axis]}={nxt[k[axis]]} 時 {c} 變大' for c in cols if u[c] > v[c]]
    return bad


def chk_public(_=None):
    """模型大小與 MAC 對公開資料。"""
    bad = []; w = lambda ops: sum(o['weight'] * o['repeat'] for o in ops)
    ops, _s = workloads.llama(1, 1, 0); n = w(ops) + LLAMA_EMBED + LLAMA_NORM
    if n != LLAMA_PARAMS: bad.append(f'Llama 3 8B 參數量 {n:,}，公開值 {LLAMA_PARAMS:,}')
    ops, _s = workloads.resnet50(); n = w(ops) + RESNET_BN_BIAS; m = sum(map(workloads.macs, ops)) / 1e9
    if n != RESNET_PARAMS: bad.append(f'ResNet-50 參數量 {n:,}，公開值 {RESNET_PARAMS:,}')
    if round(m, 3) != RESNET_GMAC: bad.append(f'ResNet-50 MAC {m:.3f}G，公開值 {RESNET_GMAC}G')
    return bad


# ---------- 獨立算式：不使用 model.py、workloads.py ----------
def cdiv(a, b): return (a + b - 1) // b


def ref_shapes(w):
    """[(M, K, N, 整個工作負載共幾個)]，依架構手寫。attention 的兩個矩陣乘法分開列。"""
    if w == 'resnet50':
        out = [(112 ** 2, 147, 64, 1), (1, 2048, 1000, 1)]
        for width, n, cin, h_in, h in ((64, 3, 64, 56, 56), (128, 4, 256, 56, 28), (256, 6, 512, 28, 14), (512, 3, 1024, 14, 7)):
            out += [(h * h, cin, 4 * width, 1), (h_in ** 2, cin, width, 1), (h * h, 4 * width, width, n - 1), (h * h, 9 * width, width, n), (h * h, width, 4 * width, n)]
        return out
    b = int(w.rsplit('-b', 1)[1]); new, ctx = (2048, 2048) if 'prefill' in w else (1, 2049); T = b * new
    return [(T, 4096, 4096, 64), (T, 4096, 1024, 64), (T, 4096, 14336, 64), (T, 14336, 4096, 32), (b, 4096, 128256, 1),
            (4 * new, 128, ctx, 256 * b), (4 * new, ctx, 128, 256 * b)]


def ref_blocks(w, D): return sum(cdiv(M, D) * cdiv(K, D) * cdiv(N, D) * n for M, K, N, n in ref_shapes(w))
def ref_compute(w, D): return ref_blocks(w, D) * D + sum((max((M - 1) % D + 1, 4) + 2 * D + 25) * n for M, K, N, n in ref_shapes(w))


@lru_cache(None)
def ref_tile(D, M, K, N, a_bytes, on_chip, room, acc):
    """逐一試所有 I、J（D 的倍數）、A 與 B 各三種留法、兩種迴圈順序，回傳最少的 (讀 A, 讀 B)。"""
    best = None; line = min(K, D)
    for I in range(D, cdiv(M, D) * D + 1, D):
        for J in range(D, min(cdiv(N, D) * D, acc // I) + 1, D):
            ni, nj = cdiv(M, I), cdiv(N, J)
            keep_a = [(0, 0, 0)] if on_chip else [(2 * I * line, nj, nj), (cdiv(a_bytes * min(I, M), M), 1, nj), (a_bytes, 1, 1)]     # (容量, 外圈是 I 時讀幾次, 外圈是 J 時讀幾次)
            keep_b = [(2 * J * line, ni, ni), (K * min(J, N), ni, 1), (K * N, 1, 1)]
            for sa, *ra in keep_a:
                for sb, *rb in keep_b:
                    if sa + sb <= room:
                        for x, y in zip(ra, rb):
                            t = (a_bytes * x, K * N * y)
                            if best is None or sum(t) < sum(best): best = t
    return best


def ref_attention(D, M, K, S, room, acc):
    a, b = ref_tile(D, M, K, S, M * K, False, room, acc), ref_tile(D, M, S, K, M * S, False, room, acc)
    best = (a[0] + b[0], a[1] + b[1], M * S)
    for I in range(D, cdiv(M, D) * D + 1, D):
        rows = min(I, M); left = room - rows * S
        if left <= 0: break
        a, b = ref_tile(D, rows, K, S, rows * K, False, left, acc), ref_tile(D, rows, S, K, rows * S, True, left, acc)
        if a and b and sum(t := (cdiv(a[0] * M, rows), cdiv(M, I) * (a[1] + b[1]), 0)) < sum(best): best = t
    return best


@lru_cache(None)
def ref_prefill(D, spad_kib):
    """prefill 的 (搬運 bytes, one_bank_cycles)。任何容量都沒有 activation 能整段留在 scratchpad：
    每個 activation 至少有一次要和另外兩個同時保留，合計 24 MiB 以上，超過 32 MiB 的一半。"""
    room, acc, Mi, P = spad_kib * 1024, max(spad_kib // 4, 8 * D * D // 1024) * 128, 2 ** 20, 2048
    layer = [(4096, 4096, 0), (4096, 1024, 0), (4096, 1024, 0), (4096, 4096, 8 * Mi), (4096, 14336, 0), (4096, 14336, 28 * Mi), (14336, 4096, 8 * Mi)]     # K、N、另外要讀的 activation
    size, bank = 16 * Mi, 0                                              # embedding 讀 8 MiB、寫 8 MiB
    for K, N, extra in layer:
        a, b = ref_tile(D, P, K, N, P * K, False, room, acc); size += 32 * (a + b + extra + P * N); bank += 32 * cdiv(b, D)
    a, b, score = ref_attention(D, 4 * P, 128, P, room, acc); size += 32 * (8 * (a + b + score) + 8 * Mi); bank += 32 * cdiv(8 * b, D)
    a, b = ref_tile(D, 1, 4096, 128256, 4096, False, room, acc); size += a + b + 128256; bank += cdiv(b, D)
    return size, bank + ref_blocks('llama3-8b-prefill-b1', D) * D


def ref_bank_once(w, D):
    """每個 weight 與 KV cache 都只讀一次時的 one_bank_cycles，也是最小值；attention 的兩個矩陣乘法一起取整數，最多差幾個 cycle。"""
    return ref_blocks(w, D) * D + sum(K * N * n for M, K, N, n in ref_shapes(w)) // D


def chk_reference(rows):
    bad = []
    for r in rows:
        w, D, s = r['workload'], int(r['array_dim']), int(r['spad_kib']); k = tuple(r[c] for c in KEY); bank = int(r['one_bank_cycles'])
        if int(r['compute_cycles']) != ref_compute(w, D): bad.append(f"{k} compute_cycles {r['compute_cycles']}，獨立算式 {ref_compute(w, D)}")
        if r['rtl_verified_array'] != ('no' if w == 'resnet50' else 'yes'): bad.append(f'{k} rtl_verified_array 不對')
        for side in ('lower', 'upper'):
            want = f"{int(w.rsplit('-b', 1)[1]) * 1e9 / int(r['total_cycles_' + side]):.3f}" if '-decode' in w else ''
            if r['tokens_per_s_at_' + side] != want: bad.append(f"{k} tokens_per_s_at_{side} {r['tokens_per_s_at_' + side]}，獨立算式 {want}")
        once = ref_bank_once(w, D)
        if bank < once or ('prefill' not in w and s >= 4096 and bank > once + 64): bad.append(f'{k} one_bank_cycles {bank}，每個 weight 讀一次時應為 {once}')
        if 'prefill' in w and (D >= 64 or s <= 1024):
            size, want = ref_prefill(D, s)
            if int(r['transfer_bytes']) != size: bad.append(f"{k} transfer_bytes {r['transfer_bytes']}，逐一列舉的最小值 {size}")
            if bank != want: bad.append(f'{k} one_bank_cycles {bank}，獨立算式 {want}')
    return bad


Mi = 2 ** 20
HAND = [     # 手算：(D, M, K, N, A 的 bytes, room, accumulator 一半的元素數) → (讀 A, 讀 B)
    # A 8 MiB、B 16 MiB。accumulator 只放得下兩塊 128x128。A 留 128 列（512 KiB）：A 讀 1 次、B 讀 2048/128 = 16 次，共 264 MiB；
    # 反過來留 B 的 128 行：B 1 次、A 32 次，共 272 MiB；兩邊都不留：最少 384 MiB
    ('128x128、1 MiB 的 q_proj', (128, 2048, 4096, 4096, 8 * Mi, Mi, 32768), (8 * Mi, 256 * Mi)),
    # A 最多留 240 列（960 KiB，256 列會用完 1 MiB、沒有空間給 B）：B 讀 ceil(2048/240) = 9 次，共 152 MiB；留 B 的 240 行時 A 讀 18 次，共 160 MiB
    ('16x16、1 MiB 的 q_proj', (16, 2048, 4096, 4096, 8 * Mi, Mi, 32768), (8 * Mi, 144 * Mi)),
    # A 256 KiB 整個留著，B 每次留 128 行：兩邊都只讀一次。accumulator 只放得下 256 列，所以不能靠「一次算完所有列」做到
    ('A 整個留著、B 逐段讀', (128, 4096, 64, 16384, Mi // 4, Mi, 32768), (Mi // 4, Mi)),
    # 128 KiB 的 A 與 128 KiB 的 B 都放得下
    ('全部放得下', (32, 256, 512, 256, Mi // 8, Mi, 32768), (Mi // 8, Mi // 8))]


def chk_reread(_=None):
    """切塊規則對手算案例，以及對小矩陣的逐一列舉。"""
    bad = [f'{n}：讀 {got}，手算 {want}' for n, (D, M, K, N, a, room, acc), want in HAND if (got := model.tile(D, M, K, N, a, False, room, acc)) != want]
    for M, K, N, room, acc, on in product((1, 7, 24, 40), (3, 16, 40), (5, 32, 44), (100, 300, 900), (16, 64, 200), (False, True)):
        want = ref_tile(4, M, K, N, M * K, on, room, acc)
        try: got = model.tile(4, M, K, N, M * K, on, room, acc)
        except ValueError: got = None
        if (got and sum(got)) != (want and sum(want)): bad.append(f'D=4 {M}x{K}x{N} room={room} acc={acc}：{got}，逐一列舉 {want}')
    return bad


CHECKS = {'欄位與設定完整': chk_fields, '物理下限': chk_physical, '欄位彼此一致': chk_consistent, '單調性': chk_monotone,
          '獨立算式': chk_reference, '重讀次數': chk_reread, '模型大小對公開資料': chk_public, 'P3 的 T1': lambda _: p3_check.check_t1(), 'P3 的載入量': lambda _: p3_check.check_load(), 'P3 的 T2 下限': lambda _: p3_check.check_t2(),
          '檔案沒有過期': lambda _: sweep.stale()}


def load(): return list(csv.DictReader((HERE / 'sweep.csv').open(encoding='utf-8')))


def report(name, want, msg, got):
    """不只要 FAIL，錯誤訊息也要是預期的那一種。"""
    hit = next((g for g in got if msg in g), None)
    print(f"{'PASS' if hit else 'FAIL'}  植入：{name} → {want}：" + (f'抓到（{hit}）' if hit else f'沒有出現「{msg}」'))
    return hit is not None


def negative():
    base = load()
    if not main(): print('negative test：FAIL（沒有植入錯誤時就已經 FAIL）'); return False
    ok = True
    hit = next(i for i, r in enumerate(base) if r['workload'] == 'llama3-8b-decode-b1' and r['array_dim'] == '128' and r['mem_bytes_per_cycle'] == '256' and r['dma_bytes_per_cycle'] == '16')     # 受頻寬限制的一列

    def rows(fn):
        def run():
            q = [dict(r) for r in base]; fn(q); return q
        return run

    def setv(q, **kw): q[hit].update({k: str(v(q[hit]) if callable(v) else v) for k, v in kw.items()})
    half = lambda c: lambda r: int(r[c]) // 2
    old_t1, old_resnet, old_tile = model.t1, workloads.resnet50, model.tile

    def big_spad_reads_more(q):          # 整組設定一致地改，只有單調性看得出來
        for r in q:
            if r['workload'] == 'resnet50' and r['spad_kib'] == '32768':
                r['transfer_bytes'] = str(int(r['transfer_bytes']) * 2); t = -(-int(r['transfer_bytes']) // min(int(r['mem_bytes_per_cycle']), int(r['dma_bytes_per_cycle'])))
                c = int(r['compute_cycles']); r.update(total_cycles_lower=str(max(c, t)), total_cycles_upper=str(c + t), limited_by='compute' if c >= t else 'bandwidth')

    def slower_with_more_bw(q):
        for r in q:
            if r['mem_bytes_per_cycle'] == '1024': r['total_cycles_upper'] = str(int(r['total_cycles_upper']) * 2)

    def drop_column(q):
        for r in q: del r['limited_by']

    def resnet_missing_layer():
        ops, size = old_resnet(); return [o for o in ops if o['name'] != 'layer3.2.conv2'], size

    data = [('刪掉一列', '欄位與設定完整', '缺少 1 個設定', rows(lambda q: q.pop(hit))), ('同一列出現兩次', '欄位與設定完整', 'key 重複', rows(lambda q: q.append(dict(q[hit])))),
            ('少一個欄位', '欄位與設定完整', '缺少欄位 limited_by', rows(drop_column)), ('compute_cycles 留空', '欄位與設定完整', 'compute_cycles 是空的', rows(lambda q: setv(q, compute_cycles=''))),
            ('下限少一半（頻寬當成兩倍）', '物理下限', '下限小於 bytes ÷ 頻寬', rows(lambda q: setv(q, total_cycles_lower=half('total_cycles_lower')))),
            ('compute_cycles 比 MAC ÷ PE 數少', '物理下限', 'compute_cycles 小於 MAC', rows(lambda q: setv(q, compute_cycles=lambda r: int(r['mac_ops']) // int(r['array_dim']) ** 2 - 1))),
            ('搬運量少一半（漏算一半的 weight）', '物理下限', 'transfer_bytes 小於', rows(lambda q: [r.update(transfer_bytes=str(int(r['transfer_bytes']) // 2)) for r in q if 'decode' in r['workload']])),
            ('漏算一半的 MAC', '物理下限', 'mac_ops', rows(lambda q: setv(q, mac_ops=half('mac_ops')))),
            ('limited_by 寫反', '欄位彼此一致', 'limited_by 不對', rows(lambda q: setv(q, limited_by='compute'))), ('上限等於下限', '欄位彼此一致', '上下限和', rows(lambda q: setv(q, total_cycles_upper=lambda r: r['total_cycles_lower']))),
            ('頻寬變大，時間變長', '單調性', 'total_cycles_upper 變大', rows(slower_with_more_bw)), ('scratchpad 變大，搬運量變多', '單調性', 'transfer_bytes 變大', rows(big_spad_reads_more)),
            ('CSV 改了一個數字', '檔案沒有過期', 'sweep.csv', None)]
    for name, want, msg, make in data:
        if make is None:
            with mock.patch.object(sweep, 'to_csv', lambda r, f=sweep.to_csv: f(r).replace('compute', 'computE', 1)): got = CHECKS[want](None)
        else: got = CHECKS[want](make())
        ok &= report(name, want, msg, got)
    code = [('T1 用不重疊的公式（每塊 3D + M - 2）', 'P3 的 T1', '誤差超過 10%', (model, 't1', lambda D, M, K, N: model.up(K, D) * model.up(N, D) * (3 * D + M - 2))),
            ('T1 用錯陣列大小（D 當成 2D）', 'P3 的 T1', '誤差超過 10%', (model, 't1', lambda D, M, K, N: old_t1(2 * D, M, K, N))),
            ('T1 少了固定常數', 'P3 的 T1', 'cycles', (model, 't1', lambda D, M, K, N: old_t1(D, M, K, N) - 25)),
            ('每個元素當成 2 bytes', 'P3 的載入量', '載入量', (model, 'tile', lambda *a: tuple(2 * v for v in old_tile(*a)))),
            ('P3 的 C 當成走 8 bytes/cycle 的 bus', 'P3 的 T2 下限', '比下限', (p3_check, 'C_BW', p3_check.BUS)),
            ('重讀次數一律當成 1', '重讀次數', '手算', (model, 'tile', lambda D, M, K, N, a, on, room, acc: (0 if on else a, K * N))),
            ('ResNet-50 少一層', '模型大小對公開資料', 'ResNet-50 MAC', (workloads, 'resnet50', resnet_missing_layer)),
            ('Llama 的 KV head 當成 32', '模型大小對公開資料', 'Llama 3 8B 參數量', (workloads, 'LLAMA', dict(workloads.LLAMA, kv_heads=32)))]
    for name, want, msg, (mod, attr, new) in code:
        with mock.patch.object(mod, attr, new): got = CHECKS[want](None)
        ok &= report(name, want, msg, got)
    # 植入模型錯誤後重新算出整份 sweep.csv，再檢查：檔案彼此一致，只有獨立算式看得出來
    old_tile, old_attn, old_acc, old_ops, old_point = model.tile, model.attention, model.acc_kib, model.run_ops, sweep.sweep_rows
    slow = lambda D, M, K, N: old_t1(D, M, K, N) + (model.blocks(D, M, K, N) * D if D >= 64 else 0)
    fast = lambda D, M, K, N: old_t1(D, M, K, N) - (model.blocks(D, M, K, N) * D // 2 if D >= 64 and min(M, K, N) < D else 0)

    def kv_once(D, M, K, S, on, room, acc):
        a, b, w = old_attn(D, M, K, S, on, room, acc); return a, min(b, 2 * K * S), w

    def each(fn): return lambda: [fn(dict(r)) for r in old_point()]
    def tokens(f): return each(lambda r: {**r, **{c: f"{float(r[c]) * f(r):.3f}" for c in r if c.startswith('tokens') and r[c]}})
    bank = lambda *a: [dict(x, one_bank=model.up(x['read_b'], a[2])) for x in old_ops(*a)]
    full = [('T1 在 D>=64 時變成兩倍', 'compute_cycles', (model, 't1', slow)), ('T1 在 D>=64 且矩陣有一邊小於 D 時少一半', 'compute_cycles', (model, 't1', fast)),
            ('NPU 時脈當成 2 GHz', 'tokens_per_s', (model, 'NPU_HZ', 2 * model.NPU_HZ)), ('tokens/s 沒有乘 batch', 'tokens_per_s', (sweep, 'sweep_rows', tokens(lambda r: 1 / r['batch']))),
            ('rtl_verified_array 全部寫 yes', 'rtl_verified_array', (sweep, 'sweep_rows', each(lambda r: {**r, 'rtl_verified_array': 'yes'}))),
            ('one_bank_cycles 少算讀出', 'one_bank_cycles', (model, 'run_ops', bank)), ('accumulator 容量多算 4 倍', 'transfer_bytes', (model, 'acc_kib', lambda D, s: 4 * old_acc(D, s))),
            ('重讀次數一律當成 1', 'transfer_bytes', (model, 'tile', lambda D, M, K, N, a, on, room, acc: (0 if on else a, K * N))),
            ('attention 重讀 KV cache 時不計次數', 'transfer_bytes', (model, 'attention', kv_once))]
    for name, msg, (mod, attr, new) in full:
        with mock.patch.object(mod, attr, new):
            sweep.build(); q = list(csv.DictReader(io.StringIO(sweep.to_csv(sweep.sweep_rows()))))
        silent = [c for c in ('物理下限', '欄位彼此一致', '單調性') if CHECKS[c](q)]
        ok &= report(name, '獨立算式', msg, CHECKS['獨立算式'](q))
        if silent: print(f"      （{'、'.join(silent)}也抓到）")
    sweep.build()
    if sweep.stale(): print('FAIL  植入的錯誤沒有還原'); ok = False
    print(f"negative test：{'PASS' if ok else 'FAIL'}（{len(data) + len(code) + len(full)} 項）")
    return ok


def main():
    rows, ok = load(), True
    for name, f in CHECKS.items():
        bad = f(rows); ok &= not bad
        print(f"{'FAIL' if bad else 'PASS'}  {name}" + (f'：{len(bad)} 個問題，例如 {bad[0]}' if bad else ''))
        if bad and f is chk_fields: break
    print('結果：' + ('PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    sys.exit(not (negative() if '--negative-test' in sys.argv else main()))
