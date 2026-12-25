"""時間與搬運量的公式。規則的說明在 README.md 的「模型」。"""
from functools import lru_cache

BANKS = 4            # Gemmini 的 scratchpad bank 數
NPU_HZ = 1_000_000_000   # 假設值


def up(a, b): return -(-a // b)


def blocks(D, M, K, N): return up(M, D) * up(K, D) * up(N, D)


def t1(D, M, K, N):
    """P3 的 WS 修正公式。矩陣乘法在 D=16～128 都對過 RTL（P3、P5a）；卷積沒有。"""
    last = max(M - (up(M, D) - 1) * D, 4)
    return blocks(D, M, K, N) * D + last + 2 * D + 25


def sizes(full, D):
    """D 的倍數中，每一種「切成幾塊」所需的最小邊長。同樣的塊數，邊長越小佔用的容量越少，所以不必列舉其他倍數。"""
    n = up(full, D)
    return sorted({up(n, q) * D for q in range(1, n + 1)})


def acc_kib(D, spad_kib):
    """accumulator 是 scratchpad 的 1/4（和 P3 的 256／64 KiB 相同），但至少放得下兩塊 DxD 的 int32。"""
    return max(spad_kib // 4, up(8 * D * D, 1024))


@lru_cache(None)
def tile(D, M, K, N, a_bytes, a_on_chip, room, acc_elems):
    """一個矩陣乘法從記憶體讀取的 (A bytes, B bytes)，在所有可行切法中取合計最小的。

    I、J 涵蓋 D 的所有倍數。C 切成 I x J 的塊，每塊把 K 全部累加完才寫出，所以部分和不會寫到記憶體。
    room 是 scratchpad 可用的 bytes，acc_elems 是 accumulator 一半的元素數（另一半在寫出）。
    A、B 沒有整塊留著時，各需要兩份「K 方向 D 列」的緩衝區。
    """
    mu, nu, kd = up(M, D) * D, up(N, D) * D, min(K, D)
    b_bytes, best = K * N, None
    if a_on_chip: a_bytes = 0
    for i in sizes(M, D):
        ni, buf_a = up(mu, i), 0 if a_on_chip else 2 * i * kd
        hold_a = up(a_bytes * min(i, M), M)          # A 的 I 列全部留著
        for j in sizes(N, D):
            if i * j > acc_elems: break
            nj, buf_b, hold_b = up(nu, j), 2 * j * kd, K * min(j, N)      # hold_b：B 的 J 行全部留著
            for need, ra, rb in ((buf_a + buf_b, nj, ni), (hold_a + buf_b, 1, ni), (hold_b + buf_a, nj, 1), (hold_a + b_bytes, 1, 1), (a_bytes + hold_b, 1, 1)):
                if need <= room:
                    t = (a_bytes * ra, b_bytes * rb)
                    if best is None or sum(t) < sum(best): best = t
    if best is None: raise ValueError(f'放不下：D={D} {M}x{K}x{N} room={room} acc={acc_elems}')
    return best


@lru_cache(None)
def attention(D, M, K, S, q_on_chip, room, acc_elems):
    """一個 KV head：score = Q(MxK) x K^T(KxS)，context = score(MxS) x V(SxK)。回傳 (讀 activation, 讀 KV, 寫 score)。

    做法一：score 整個寫到記憶體再讀回。做法二：Q 一次取 I 列，score 留在 scratchpad，直接算 context；KV 要重讀 M/I 次。
    取搬運量較小的。
    """
    qa, qb = tile(D, M, K, S, M * K, q_on_chip, room, acc_elems)
    sa, sb = tile(D, M, S, K, M * S, False, room, acc_elems)
    best = (qa + sa, qb + sb, M * S)
    for i in sizes(M, D):
        rows = min(i, M); left = room - rows * S; n = up(up(M, D) * D, i)
        if left <= 0: break
        try:
            a, b = tile(D, rows, K, S, rows * K, q_on_chip, left, acc_elems)
            _, v = tile(D, rows, S, K, rows * S, True, left, acc_elems)
        except ValueError: continue
        t = (up(a * M, rows), n * (b + v), 0)
        if sum(t) < sum(best): best = t
    return best


def run_ops(ops, size, D, spad_kib, acc=None):
    """每個 op 的 compute cycles 與搬運量（已乘上 count 與 repeat）。與記憶體頻寬無關。acc 是 accumulator 的 KiB，不給時用 acc_kib()。"""
    spad, acc_elems = spad_kib * 1024, (acc or acc_kib(D, spad_kib)) * 1024 // 4 // 2
    # 一個 activation 要整段留在 scratchpad，條件是用到它的每個 op，live 的合計都不超過一半容量
    fits = [sum(size[t] for t in op['live']) <= spad // 2 for op in ops]
    stay = {t for t in size} - {t for op, ok in zip(ops, fits) if not ok for t in op['live']}
    out = []
    for op in ops:
        M, K, N, n = op['M'], op['K'], op['N'], op['count']
        room = spad - sum(size[t] for t in op['live'] if t in stay)
        cyc = rd_a = rd_b = score = b_rows = 0
        if op['kind'] == 'matmul':
            a_bytes = op.get('a_bytes', size[op['a']])
            rd_a, rd_b = tile(D, M, K, N, a_bytes, op['a'] in stay, room, acc_elems)
            cyc, b_rows = t1(D, M, K, N), blocks(D, M, K, N) * D
        elif op['kind'] == 'attn':
            rd_a, rd_b, score = (n * v for v in attention(D, M, K, N, op['a'] in stay, room, acc_elems))
            cyc = n * (t1(D, M, K, N) + t1(D, M, N, K))
            b_rows = n * (blocks(D, M, K, N) + blocks(D, M, N, K)) * D
        else: rd_a = M * N                        # embedding 查表
        rd_a += sum(size[t] for t in op['extra'] if t not in stay)
        wr = score + (0 if op['c'] in stay else op['c_bytes'])
        r = op['repeat']
        out.append(dict(name=op['name'], compute=cyc * r, read=(rd_a + rd_b) * r, write=wr * r, read_b=rd_b * r,
                        one_bank=(up(rd_b, D) + b_rows) * r))
    return out


def bounds(compute, transfer_bytes, mem, dma):
    """(完全重疊, 完全不重疊, limited_by)。"""
    t = up(transfer_bytes, min(mem, dma))
    return max(compute, t), compute + t, 'compute' if compute >= t else 'bandwidth'
