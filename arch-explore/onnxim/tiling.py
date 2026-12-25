"""切塊大小：ONNXim 內建規則的重算，以及實驗用的「搜尋較好的切塊」。只用標準函式庫。

內建規則照上游原始碼重寫：矩陣乘法與卷積是 src/Mapping.cc 的 gemm_mapping()、calc_conv_mapping()，attention 是 src/operations/Attention.cc 的 calculate_loops()。
每次模擬都核對 log 印出的切塊和這裡相同；check_results.py 再用它從頭算出每個 op 該搬多少，不必有 log。

搜尋的切塊只用在敏感度實驗（variant searched_tiling），用來分辨「容量真的不夠」和「內建規則切得不好」。
容量限制和內建規則相同：scratchpad 與 accumulator 各分兩半輪流用，一塊要放得進一半。搜尋的成本只是粗估，挑出來的不保證最好。
"""
from functools import lru_cache
from math import isqrt

up = lambda a, b: -(-a // b)
HBM = 225            # 一個 stack 連續讀取實際可達的 bytes/cycle（bandwidth.csv）
RUN = 1024           # 矩陣每列只連續讀 k bytes 時，讀取速度約按 k / RUN 打折。粗估：128x128、一個 stack 的模擬中，k <= 256 約 68 bytes/cycle，512 約 105～116


# ---------- ONNXim 內建規則 ----------
def gemm(M, K, N, dim, spad_kib, acc_kib):
    """矩陣乘法 MxK 乘 KxN 的每塊大小 (M, K, N)。單核心。"""
    ij = isqrt(acc_kib * 1024 // (dim * 8) // dim)
    k = spad_kib * 1024 // (dim * 2) // 2 // dim // ij
    def inner(n, blocks):
        pad = up(n, dim)
        x = up(pad * dim, min(pad, up(n, blocks * dim)))
        return x - x % dim
    return inner(M, ij), inner(K, k), inner(N, ij)


def attention(T, S, dk, share, spad_kib, acc_kib):
    """一個 KV head、share 個 query head：每塊 (query 數, context 長度)。放不下整個 context 時，內建規則一次只算一個 query。"""
    spad, acc = spad_kib * 512, acc_kib * 512
    n = max(up(S, acc), up(2 * S * dk, spad - share * dk))
    if n > 1:
        return 1, up(S, n)
    return min(T, acc // ((S + 8) * share), (spad - 2 * S * dk) // (share * dk)), S


def tokens(T, bytes_per_token, spad_kib, reserve=0):
    """逐 token 的運算（SiLU、殘差相加與 normalization）每塊幾個 token。"""
    t = min(spad_kib * 512 // bytes_per_token - reserve, T)
    return t if up(T, t) >= 2 else up(T, 2)


@lru_cache(None)
def conv(key, dim, spad_kib, acc_kib):
    """卷積的每塊大小 {C, M, P, Q, S, R}。key 是 (H, k, stride, pad, C, M)。P、Q 是輸出的兩個邊，S、R 是 kernel 的兩個邊。"""
    H, k, s, pad, C, M = key
    out = (H + 2 * pad - k) // s + 1
    max_spad, max_acc = spad_kib * 1024 // (dim * 2), acc_kib * 1024 // (dim * 8)
    top = [1, out, out, M, k, k, C]                                  # batch、輸出邊 P、輸出邊 Q、輸出 channel、kernel 兩邊、輸入 channel
    half = s == 2 and k == 1 and pad == 0
    def fits(a):
        rows, cols = a[1] * s + a[4] - 1 >> half, a[2] * s + a[5] - 1 >> half
        return up(a[6], dim) * a[0] * rows * cols + up(a[3], dim) * a[5] * a[4] * a[6] <= max_spad and up(a[3], dim) * a[0] * a[1] * a[2] <= max_acc
    a = list(top)
    while not fits(a):
        i = max((i for i in range(7) if not (i == 2 and a[2] <= dim and a[1] > 1)), key=lambda i: (a[i], -i))      # 相同時取最前面的
        a[i] = max(1, a[i] // dim * dim if a[i] % dim else a[i] - dim) if i in (3, 6) else a[i] - 1
    more = lambda i: a[:i] + [a[i] + 1] + a[i + 1:]
    while a[2] < top[2] and fits(more(2)):
        a = more(2)
    grown = True
    while grown:
        grown = False
        for i in range(7):
            size = a[0] * a[3] * a[4] * a[5] * a[6] + a[0] * (a[1] + 2 * pad) * (a[2] + 2 * pad) * a[6]
            if a[i] < top[i] and fits(more(i)) and size * 3 >> 1 <= spad_kib * 512:
                a, grown = more(i), True
    return dict(C=a[6], M=a[3], P=a[1], Q=a[2], S=a[4], R=a[5])


# ---------- 向量單元 ----------
def vector_op(n, unit):
    return up(n, unit)


def add_tree(n, unit):
    return 1 if n <= unit else (r := up(n, unit)) + add_tree(r, unit)


def softmax_cycles(q, s, unit):
    """一塊、一個 query head 的 softmax：找最大值、相減、exp、相加、更新總和、兩次乘除（Attention.cc 的指令順序）。"""
    v = lambda n: vector_op(n, unit)
    return q * (add_tree(s + 1, unit) + add_tree(4 * s, unit)) + v(q * (s + 1)) + v(4 * q * (s + 1)) + 2 * v(4 * q * s) + v(4 * q)


def scale_cycles(q, dk, unit):
    """最後一塊 context 之後，把輸出除以總和：一次除、一次乘。"""
    return vector_op(4 * q, unit) + vector_op(4 * q * dk, unit)


# ---------- 搜尋 ----------
def cost(n, compute, load, dim):
    """n 塊的粗估時間：載入（cycles）和運算重疊，另外加每塊等陣列清空的 2D cycles。"""
    return n * (max(compute, load) + 2 * dim)


def bandwidth(stacks, dma):
    return min(HBM * stacks, dma)


@lru_cache(None)
def search_gemm(M, K, N, dim, spad_kib, acc_kib, bw, packed=False):
    """packed：weight 依切塊存放（連續），否則 weight 和 activation 一樣一列一列存放。"""
    spad, acc, best = spad_kib * 512, acc_kib * 512 // 4, None
    for i in range(1, up(M, dim) + 1):
        m = min(i * dim, M)
        for j in range(1, up(N, dim) + 1):
            n = min(j * dim, N)
            if i * j * dim * dim > acc:
                break
            kmax = min(up(K, dim), spad // ((m + n) * dim))
            for c in sorted({up(up(K, dim), up(up(K, dim), kmax)), kmax} if kmax else ()):          # 盡量大；或平均分成同樣的塊數
                k = min(c * dim, K)
                slow = min(1, k / RUN)
                t = cost(up(M, m) * up(N, n) * up(K, k), i * j * c * dim, (m * k / slow + n * k / (1 if packed else slow)) / bw, dim)
                if best is None or t < best[0]:
                    best = t, (m, k, n)
    return best[1]


@lru_cache(None)
def search_attention(T, S, dk, share, dim, spad_kib, acc_kib, bw):
    spad, acc, best = spad_kib * 512, acc_kib * 512, None
    for s in sorted({min(i * dim, S) for i in range(1, up(S, dim) + 1)}):
        qmax = min(T, acc // ((s + 8) * share), (spad - 2 * s * dk) // (share * dk))
        if qmax < 1:
            break
        for q in {qmax, up(T, up(T, qmax))}:
            r = max(q, 4)
            compute = 2 * up(s, dim) * up(dk, dim) * ((share - 1) * r + max(r, dim)) + share * softmax_cycles(q, s, 4 * dim)
            t = cost(up(T, q) * up(S, s), compute, (2 * s * dk + share * q * dk) / bw, dim)
            if best is None or t < best[0]:
                best = t, (q, s)
    return best[1]


@lru_cache(None)
def search_conv(key, dim, spad_kib, acc_kib, bw, flat):
    """不切 kernel。每塊的 activation 以 channel 補滿 dim 估計，和內建規則相同。"""
    H, k, s, pad, C, M = key
    out = (H + 2 * pad - k) // s + 1
    spad, acc, best = spad_kib * 512, acc_kib * 512 // 4, None
    side = lambda n: n * s + k - 1 if k > 1 else n
    split = lambda n, t: [min(t, n - i) for i in range(0, n, t)]
    chan = lambda n: sorted({n, *range(dim, n, dim), *(up(n, i) for i in range(2, 9))} if n > 1 else {n})
    kernel = lambda c: up(k * k * c, dim) if flat else k * k * up(c, dim)
    for q in sorted({up(out, i) for i in (1, 2, 3, 4, 6, 8)}):
        for p in range(1, out + 1):
            pix = [a * b for a in split(q, dim) for b in split(p, dim)]
            rows = sum(max(x, 4) for x in pix[:-1]) + max(pix[-1], dim)
            area, npq = side(p) * side(q), up(out, p) * up(out, q)
            for c in chan(C):
                a_bytes = up(c, dim) * dim * area
                if a_bytes > spad or c < 2:
                    continue
                for m in chan(M):
                    w = up(m, dim) * dim * k * k * c
                    if a_bytes + w > spad or up(m, dim) * dim * p * q > acc:
                        continue
                    t = cost(npq * up(C, c) * up(M, m), rows * kernel(c) * up(m, dim), (c * area + k * k * c * m) / bw, dim)
                    if best is None or t < best[0]:
                        best = t, dict(C=c, M=m, P=p, Q=q, S=k, R=k)
    return best[1]


def mapping_line(total, tile):
    """ONNXim 的切塊檔的一行。total、tile 是 {N, C, M, P, Q, S, R}，沒寫的是 1；total 可以有 X（卷積的 stride，要 patches/experiments/given-tiling.patch）。"""
    get = lambda d, x: d.get(x, 1)
    row = lambda f: " ".join(f"{x}{f(x)}" for x in "NCMPQSR")
    stride = f" X{total['X']}" if "X" in total else ""
    return f"[T] {row(lambda x: get(total, x))}{stride} - [O] {row(lambda x: up(get(total, x), get(tile, x)))} - [I] {row(lambda x: get(tile, x))}\n"
