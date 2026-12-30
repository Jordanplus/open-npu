#!/usr/bin/env python3
# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""產生測試向量。用法：cases.py <DIM> <組> <輸出目錄> [seed 數]
組：directed（指定的邊界案例）、random（亂數指令，INT4 都是 0）、random_int4（亂數指令，每個指令的 INT4 也是亂數）、random_w4（INT4、W4、WHI 都是亂數）、gemmini（Gemmini RTL 已比對過的案例；DIM 4 沒有）
印出一行 JSON：案例名稱、要求走到的情況有幾種（need）與沒走到的（missing）、走到的情況、Gemmini 案例的期望值和 64-bit 整數計算是否相同。
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
from refcalc import *

ROOT = Path(__file__).resolve().parents[3]
up = lambda a, b: -(-a // b)
rand = lambda rng, *shape: rng.integers(-128, 128, shape)
rand4 = lambda rng, *shape: rng.integers(-8, 8, shape)
pad = lambda x, r, c: np.pad(x, ((0, r - x.shape[0]), (0, c - x.shape[1])))


# ---------- 整個矩陣乘法 ----------
def matmul(v, A, B, fmt=1, shift=0, expect=None, int4=0):
    """C = A x B，切塊送進去。int4：A、B 的元素是 INT4，先打包，之後的切法和 INT8 相同。expect：另外的期望值（Gemmini 案例的），整理成送出的順序寫進 out.bin。回傳 Ref 算出的 C。
    A 一塊最多 4D 列 x 16D 欄，weight 一塊最多 16D 列 x 4D 欄：A 用 bank 0、1，weight 用 bank 2、3，accumulator 剛好用滿。"""
    if int4: A, B = pack4(A), pack4(B.T).T
    D = v.ref.D; (M, K), N = A.shape, B.shape[1]; C = np.zeros((M, N), np.int64)
    for m in range(0, M, 4 * D):
        a = A[m:m + 4 * D]; mm = len(a)
        for n in range(0, N, 4 * D):
            b = B[:, n:n + 4 * D]; nb = up(b.shape[1], D)
            for k in range(0, K, 16 * D):
                x, w = a[:, k:k + 16 * D], b[k:k + 16 * D]; kb = up(x.shape[1], D); x, w = pad(x, mm, kb * D), pad(w, kb * D, nb * D)
                v.load(0, np.concatenate(np.split(x, kb, 1))); v.load(64 * D, np.concatenate(np.split(w, nb, 1)))
                for j in range(nb):
                    for i in range(kb):
                        for r in range(0, mm, D): v.push(MATMUL, min(D, mm - r), sp=i * mm + r, w=(64 + j * kb + i) * D, acc=j * mm + r, wload=int(r == 0), accum=int(k + i > 0), int4=int4)
            out = v.store(0, nb * mm, fmt, shift); C[m:m + mm, n:n + 4 * D] = np.concatenate(np.split(out, nb), 1)[:, :b.shape[1]]
            if expect is not None:
                e = np.concatenate(np.split(pad(expect[m:m + mm, n:n + 4 * D], mm, nb * D), nb, 1)); v.outs[-1] = e.astype("<i4" if fmt else np.int8).tobytes()
    return C


# ---------- 指定的邊界案例 ----------
def shapes(v, D, rng):
    """M、K、N 是 1、不滿一塊、剛好一塊、多一塊；INT32 與 INT8 都做。"""
    ones = sorted({1, 3, 4, D - 1, D, D + 1})
    for M, K, N in [(m, D, D) for m in ones] + [(3, k, D) for k in ones] + [(3, D, n) for n in ones] + [(1, 1, 1), (D + 1, 2 * D + 3, D + 2), (5 * D, 17 * D, 5 * D)][:3 if D < 64 else 2]:
        A, B = rand(rng, M, K), rand(rng, K, N); v.note(f"{M}x{K}x{N}"); n = int(rng.integers(6, 12))
        assert (matmul(v, A, B) == A @ B).all() and (matmul(v, A, B, 0, n) == requant(A @ B, n)).all()


def hand(v, D, rng):
    """規格書的手算例子：期望值直接寫數字，不用公式。"""
    A, B = np.array([[1, -2, 3], [127, -128, 5]]), np.array([[10, -3], [4, 7], [-6, 2]])
    assert matmul(v, A, B).tolist() == [[-16, -11], [728, -1267]] and matmul(v, A, B, 0, 3).tolist() == [[-2, -1], [91, -128]]
    v.push(MATMUL, 2, sp=0, acc=0, accum=1); assert v.store(0, 2)[:, :2].tolist() == [[-32, -22], [1456, -2534]]
    for x, y in ((20, 2), (28, 4), (-20, -2), (-28, -4), (1020, 127), (-1028, -128), (-1036, -128)): assert values(v, D, [x], 3)[0] == y
    v.load(0, np.full((D, D), -128)); v.push(MATMUL, D, sp=0, w=0, wload=1); assert (v.store(0, D) == {4: 65536, 16: 262144, 64: 1048576}[D]).all()


def values(v, D, xs, shift, times=1):
    """讓 accumulator 剛好等於 xs，再用 SHIFT 送出。weight 前四列是 -128、-128、1、1，一次做得到 |x| <= 32,000；更大的值累加 times 次，再加一次餘數。"""
    W = np.zeros((D, D), np.int64); W[:4] = np.array([-128, -128, 1, 1])[:, None]; out = []
    def rows(x):
        A = np.zeros((len(x), D), np.int64); q = np.clip(-np.round(x / 128).astype(np.int64), -255, 254); A[:, 0] = q // 2; A[:, 1] = q - q // 2
        rest = x - A[:, :2] @ W[:2, 0]; A[:, 2] = rest // 2; A[:, 3] = rest - rest // 2; assert (A @ W == x[:, None]).all() and abs(A).max() <= 128
        return A
    v.load(32 * D, W)
    for i in range(0, len(xs), D):
        x = np.array(xs[i:i + D]); base = np.round(x / times).astype(np.int64); n = len(x); v.load(0, rows(base)); v.load(D, rows(x - base * times))
        for t in range(times): v.push(MATMUL, n, sp=0, w=32 * D, acc=0, wload=int(t == 0), accum=int(t > 0))
        if times > 1: v.push(MATMUL, n, sp=D, acc=0, accum=1)
        out += list(v.store(0, n, 0, shift)[:, 0])
    return out


def rounding(v, D, rng):
    """每個 SHIFT：剛好一半與左右各差 1，商是奇偶、正負；捨入後落在 127、128、-128、-129。23 以上由 overflow 走到。"""
    for n in range(23):
        half = (1 << n) // 2; times = 1 << max(0, n - 13); q = [0, 1, 2, 3, -1, -2, -3, -4, 126, 127, -128, -129, -130]
        xs = [y for k in q for y in sorted({(k << n) + half + d for d in (-1, 0, 1)}) if abs(y) <= 32000 * times]; assert values(v, D, xs, n, times) == list(requant(xs, n))
    v.note("絕對值大於 2^24，剛好一半與左右各差 1：先轉成 float32 再縮放會算錯")
    for n in range(18, 23): xs = [s * ((k << n) + (1 << n >> 1) + d) for k in (110, 125) for d in (-1, 0, 1) for s in (1, -1)]; assert min(map(abs, xs)) > 1 << 24 and values(v, D, xs, n, 1 << n - 8) == list(requant(xs, n))


def overflow(v, D, rng):
    """同一列連續累加到 INT32 兩個方向都溢位；途中在 2 的次方停下來，用剛好一半的 SHIFT 送出。欄 0 的 weight 全是 -128。"""
    W = rand(rng, D, D); W[:, 0] = -128; W[:, 1] = 127
    A = np.stack([np.full(D, -128), np.full(D, 64), np.full(D, 127), rand(rng, D)]); v.load(0, A); v.load(32 * D, W)
    unit = D << 14; full = (1 << 31) // unit; stops = {full - 1, full, full + 1, 2 * full + 1} | {full * 128 // 127 + d for d in (0, 1)} | {1 << i for i in range(full.bit_length())} | {3 << i for i in range(full.bit_length() - 2)}
    for i in range(1, max(stops) + 1):
        v.push(MATMUL, 4, sp=0, w=32 * D, acc=2, wload=int(i == 1), accum=int(i > 1))
        if i in stops:
            got = v.store(2, 4)[0, 0]; assert got == (i * unit + 2**31) % 2**32 - 2**31
            e = (i & -i).bit_length() - 1 + unit.bit_length()                # 欄 0 在這個 SHIFT 剛好是一半
            for n in {min(e, 31), min(e + 1, 31), 31, 0, 1}: v.store(2, 4, 0, n)


def address(v, D, rng):
    """最後一列剛好用到、超出 1 列、跨 bank；整個記憶體都寫過再讀。超出容量的每一個位址 bit 各單獨是 1 一次。"""
    SP, ACC = 128 * D, 16 * D; high = lambda size: [1 << b for b in range(16) if 1 << b >= size]; X = rand(rng, SP, D); v.load(0, X)
    for i in range(0, ACC, D): v.push(MATMUL, D, sp=i, w=SP - D, acc=i, wload=int(i == 0))
    v.store(0, ACC); v.store(0, ACC, 0, 9)
    for b in range(32 * D, SP, 32 * D):
        v.load(b - 1, rand(rng, 3, D)); v.push(MATMUL, D, sp=b - D + 1, w=b - 1, acc=8 * D - 1, wload=1); v.store(8 * D - 1, D)
    v.push(MATMUL, 3, sp=SP - 3, w=SP - D, acc=ACC - 3, wload=1); v.store(ACC - 3, 3); v.load(SP - 1, rand(rng, 1, D)); v.push(MATMUL, 1, sp=SP - 1, acc=ACC - 1); v.store(ACC - 1, 1, 0, 8)
    for c in (dict(op=LOAD, rows=2, sp=SP - 1), dict(op=LOAD, rows=SP, sp=1), dict(op=LOAD, rows=1, sp=65535), dict(op=LOAD, rows=SP, sp=65535), dict(op=MATMUL, rows=2, sp=SP - 1), dict(op=MATMUL, rows=1, w=SP - D + 1, wload=1), dict(op=MATMUL, rows=1, w=65535, wload=1),
              dict(op=MATMUL, rows=2, acc=ACC - 1), dict(op=MATMUL, rows=1, sp=65535), dict(op=STORE, rows=2, acc=ACC - 1), dict(op=STORE, rows=ACC, acc=1), dict(op=STORE, rows=1, acc=65535), dict(op=MATMUL, rows=1, acc=65535),
              *(dict(op=op, rows=1, **{k: x}, wload=int(k == "w")) for op, k, size in ((LOAD, "sp", SP), (MATMUL, "sp", SP), (MATMUL, "w", SP), (MATMUL, "acc", ACC), (STORE, "acc", ACC)) for x in high(size))):
        v.push(raw=True, **c); assert v.ref.err == 4; v.rd(); v.wr(ERROR, 4)
    v.note("不看的欄位填任何值都不影響"); all1 = 0xFFFF
    v.load(5, rand(rng, D, D), w=all1, acc=all1, wload=1, accum=1, fmt=1, shift=31); v.push(MATMUL, D, sp=5, w=all1, acc=0, wload=0, fmt=1, shift=31)
    for f in (0, 1): v.store(0, D, f, 7 if f == 0 else 31, sp=all1, w=all1, wload=1, accum=1)


def sequence(v, D, rng):
    """覆寫與累加的順序、沿用 weight、ACC_ADDR 部分重疊。"""
    X = rand(rng, 8 * D, D); v.load(0, X)
    for i in range(5): v.push(MATMUL, D, sp=0, w=D, acc=i * D, wload=int(i == 0))
    for acc in (0, 1, 1, 1): v.push(MATMUL, 1, sp=acc, w=D, acc=0, wload=int(acc == 0), accum=int(acc > 0))
    v.store(0, 1)
    for i, a in enumerate((0, 1, 1, 0, 0, 1)): v.push(MATMUL, D, sp=i, w=2 * D, acc=4, wload=int(i == 0), accum=a); v.store(4, D)
    v.note("沿用的 weight 是載入時的內容，之後改寫 scratchpad 不影響"); v.load(2 * D, rand(rng, D, D)); v.push(MATMUL, D, sp=0, w=2 * D, acc=0); v.store(0, D)
    v.push(MATMUL, D, sp=0, w=2 * D, acc=0, wload=1); v.push(MATMUL, D, sp=D, w=3 * D, acc=0, accum=1); v.push(MATMUL, D, sp=0, w=3 * D, acc=0, wload=1, accum=1); v.store(0, D)
    for i in range(6): v.push(MATMUL, D, sp=i * D, acc=i * 2, accum=int(i % 2))
    v.store(0, D + 10)
    for r in {4, min(13, D)}:
        v.note(f"40 個不換 weight 的 MATMUL，r = {r}")
        for i in range(40): v.push(MATMUL, r, sp=int(rng.integers(0, 7 * D)), acc=i % 4 * r, accum=int(i > 3))
        v.store(0, 4 * r)


def depend(v, D, rng):
    """§3.4 每一個要等的格子：剛好重疊 1 列、剛好相鄰。較舊的指令先停住，後面的都送進佇列再放開。"""
    v.load(0, rand(rng, 32 * D, D)); v.push(MATMUL, D, sp=0, w=D, acc=0, wload=1); v.push(MATMUL, D, sp=0, acc=D); v.push(MATMUL, D, sp=0, acc=2 * D); r = max(D - 1, 3)
    for lap in (1, 0):
        def held(*cmds):                                                     # 第一個 LOAD 不給資料，佇列停住
            v.push(LOAD, 1, sp=100 * D); need = [1]
            for c in cmds: v.push(**c); need += [c["rows"]] if c["op"] == LOAD else []
            v.settle(); v.rd(STATUS); [v.feed(rand(rng, n, D)) for n in need]; v.take(); v.settle(); v.rd(STATUS); v.store(0, 3 * D)
        A0, W0, C0 = 4 * D, 8 * D, D // 2; mm = dict(op=MATMUL, rows=r, sp=A0, w=W0, acc=C0, wload=1); rd = dict(op=STORE, rows=r, acc=C0, fmt=1)
        for sp in (A0 + r - lap, A0 - 2 + lap, W0 + D - lap, W0 - 2 + lap): held(mm, dict(op=LOAD, rows=2, sp=sp))                                     # LOAD 等 MATMUL 的 A、weight
        for sp in (A0 + r - lap, A0 - 2 + lap, W0 + D - lap, W0 - 2 + lap): held(dict(op=LOAD, rows=2, sp=sp), mm)                                     # MATMUL 等 LOAD
        for acc in (C0 + r - lap, C0 - 2 + lap):
            held(mm, dict(mm, rows=2, acc=acc, accum=1)); held(rd, dict(mm, rows=2, acc=acc)); held(mm, dict(rd, rows=2, acc=acc)); held(dict(mm, accum=1), dict(mm, rows=2, acc=acc), dict(rd, fmt=0, shift=8))


def queue(v, D, rng):
    """佇列 0～12 筆；第 13 個被拒絕；最舊的停住時依序釋放。"""
    v.rd(); v.load(0, rand(rng, 4 * D, D)); v.push(MATMUL, D, sp=0, w=D, acc=0, wload=1); v.push(MATMUL, D, sp=D, w=D, acc=D); v.settle(); v.rd(STATUS)
    for i in range(12): v.push(LOAD, 1 + i % 3, sp=2 * D + i); v.rd(STATUS)
    v.silent()
    for c in (dict(op=LOAD, rows=1), dict(op=STORE, rows=1)): v.push(raw=True, **c); v.rd(); assert v.ref.err == 16; v.wr(ERROR, 16); v.rd(ERROR, STATUS)
    for i in range(12): v.feed(rand(rng, 1 + i % 3, D)); v.settle(); v.rd(STATUS)
    v.note("最舊的 STORE 停住：後面做完的 MATMUL 也佔用"); v.push(STORE, D, acc=0)
    for i in range(11): v.push(MATMUL, 1, sp=i, acc=D + i % D, accum=1)
    v.settle(); v.rd(STATUS); v.push(raw=True, op=MATMUL, rows=1, sp=0); v.rd(ERROR); v.wr(ERROR, 0x1F); v.take(D - 1); v.settle(); v.rd(STATUS); v.take(1); v.settle(); v.rd(STATUS); v.store(D, D)


def errors(v, D, rng):
    SP, ACC = 128 * D, 16 * D
    def bad(want, clear=True, **c):
        v.push(raw=True, **c); assert v.ref.err == 1 << ERRORS.index(want), (c, v.ref.err); v.rd()
        if clear: v.wr(ERROR, v.ref.err); v.rd(ERROR)
    w1 = dict(op=MATMUL, wload=1)
    bad("NO_WEIGHT", op=MATMUL, rows=1); bad("BAD_ROWS", rows=D + 1, **w1); bad("BAD_ADDR", rows=1, w=SP, **w1); bad("BAD_ADDR", op=MATMUL, rows=1, acc=ACC); v.note("被拒絕的 WLOAD = 1 不算"); bad("NO_WEIGHT", op=MATMUL, rows=D, sp=SP - D, acc=ACC - D)
    for op, most in ((1, SP), (2, D), (3, ACC)):
        for r in {0, most + 1, 65535} | {(1 << b) + 1 for b in range(16) if 1 << b >= most}: bad("BAD_ROWS", op=op, rows=r, wload=1)
    bad("BAD_OP", op=0, rows=1); bad("BAD_OP", op=0, rows=0, sp=65535); bad("BAD_ROWS", op=LOAD, rows=0, sp=SP + 1); bad("BAD_ROWS", op=STORE, rows=ACC + 1); bad("BAD_ROWS", op=MATMUL, rows=D + 1); bad("BAD_ADDR", op=MATMUL, rows=1, sp=SP)
    v.note("出錯後送的都不收，也不改 ERROR；寫到別的 bit 不會清除"); bad("BAD_ROWS", clear=False, op=LOAD, rows=0)
    for c in (dict(op=0, rows=1), dict(op=LOAD, rows=1, sp=SP), dict(op=LOAD, rows=2, sp=3), dict(op=MATMUL, rows=1, wload=1)): v.push(raw=True, **c); v.rd()
    for x in (0, 0xFFFFFFFD): v.wr(ERROR, x); v.rd(ERROR)
    v.wr(ERROR, 0xFFFFFFFF); v.rd()
    v.note("清除之後，緊接著的那一筆傳輸就能送指令"); v.push(raw=True, op=0, rows=1); v.wr(ERROR, 1); v.push(LOAD, 1); v.rd(STATUS, ERROR); v.feed(rand(rng, 1, D))
    v.note("LOAD 被拒絕，已收進 2 拍；修正後接著送剩下的"); X = rand(rng, 2 * D, D); v.feed(X[:2]); v.settle(); bad("BAD_ROWS", op=LOAD, rows=0); v.push(LOAD, 2 * D, sp=7); v.settle(); v.rd(STATUS); v.feed(X[2:])
    v.push(MATMUL, D, sp=7, w=7 + D, wload=1, acc=0); v.store(0, D); v.push(MATMUL, D, sp=7, acc=0, accum=1); v.store(0, D, 0, 8)
    v.note("BAD_ADDR、QUEUE_FULL 拒絕 LOAD 時，已收的 2 拍也要留著"); X = rand(rng, D, D); v.feed(X[:2]); v.settle(); bad("BAD_ADDR", op=LOAD, rows=1, sp=SP); v.push(STORE, 1, acc=0)
    for i in range(11): v.push(MATMUL, 1, sp=7, acc=ACC - 1)
    bad("QUEUE_FULL", op=LOAD, rows=D, sp=0); v.take(); v.push(LOAD, D, sp=0); v.feed(X[2:]); v.push(MATMUL, D, sp=0, acc=0); v.store(0, D)
    v.note("被拒絕的 WLOAD = 1 不可以換掉 weight"); bad("BAD_ADDR", rows=1, w=0, acc=ACC, **w1); v.push(MATMUL, D, sp=0, acc=0); v.store(0, D)
    v.note("已收下的不受後面的錯誤影響"); v.push(LOAD, D, sp=0); v.push(MATMUL, D, sp=0, acc=D); bad("BAD_OP", False, op=0, rows=1); Y = rand(rng, D, D); v.feed(Y); v.settle(); v.rd(); v.wr(ERROR, 1); v.store(D, D)
    v.note("佇列滿時，前面的檢查先成立"); v.reset(); [v.push(LOAD, 1, sp=i) for i in range(12)]
    for want, c in (("NO_WEIGHT", dict(op=MATMUL, rows=1)), ("BAD_OP", dict(op=0, rows=1)), ("BAD_ROWS", dict(op=LOAD, rows=0)), ("BAD_ADDR", dict(op=LOAD, rows=1, sp=SP)), ("QUEUE_FULL", dict(op=LOAD, rows=1))): bad(want, **c)
    v.note("被拒絕的 WLOAD = 1（佇列滿）不算收下過 weight"); bad("QUEUE_FULL", rows=1, **w1); bad("NO_WEIGHT", op=MATMUL, rows=1); v.feed(rand(rng, 12, D))
    v.note("WLOAD = 1 收下就算，不必等它做完"); v.push(LOAD, 2 * D, sp=0); v.push(MATMUL, 1, sp=0, w=D, wload=1); v.push(MATMUL, 1, sp=1, acc=1); v.rd(STATUS, ERROR); v.feed(rand(rng, 2 * D, D)); v.store(0, 2)


def stall(v, D, rng):
    """輸入分段到、輸出長時間停住；前面有 2 個與 3 個 STORE。"""
    v.load(0, rand(rng, 4 * D, D)); v.push(MATMUL, D, sp=0, w=D, acc=0, wload=1); v.push(MATMUL, D, sp=D, acc=D)
    for n in (2, 3):
        for i in range(n): v.push(STORE, D - i, acc=i, fmt=i % 2, shift=6)
        v.push(MATMUL, D, sp=2 * D, acc=3 * D); v.push(MATMUL, D, sp=0, acc=0, accum=1); v.push(LOAD, 3, sp=0); X = rand(rng, 3, D); v.settle(); v.rd(STATUS); v.feed(X[:2])
        for k in (1, D - 1, 1, D, 2): v.take(k); v.settle(); v.rd(STATUS)
        v.feed(X[2:]); v.take(); v.push(MATMUL, D, sp=0, acc=5 * D); v.store(0, 2 * D); v.store(3 * D, D); v.store(5 * D, D, 0, 7)
    v.note("一拍一拍送"); v.push(LOAD, D, sp=3)
    for b in rand(rng, D, D): v.feed(b); v.settle(); v.rd(STATUS)
    v.push(MATMUL, D, sp=3, w=3, wload=1); v.push(STORE, D, acc=0, fmt=1)
    for _ in range(4 * D): v.take(1); v.rd(STATUS)


def resets(v, D, rng):
    """三種指令做到一半時 reset，之後重做要正確。沒送完的輸入與沒收完的輸出都要丟掉。"""
    def redo(): X = rand(rng, 2 * D, D); v.rd(); v.load(0, X); v.push(MATMUL, D, sp=0, w=D, acc=0, wload=1); v.store(0, D); v.store(0, D, 0, 6)
    redo(); v.push(LOAD, D, sp=0); v.push(MATMUL, D, sp=0, w=D, wload=1); v.push(STORE, 2, acc=0, fmt=1); v.feed(rand(rng, D - 1, D)); v.reset(); v.push(raw=True, op=MATMUL, rows=1); v.rd(); v.reset(); redo()
    v.push(STORE, D, acc=0, fmt=1); v.push(LOAD, 2, sp=0); v.feed(rand(rng, 2, D)); v.take(3); v.settle(); v.rd(STATUS); v.reset(); v.silent(); redo()
    v.feed(rand(rng, 2, D)); v.reset(); redo(); v.push(raw=True, op=0, rows=0); v.reset(); redo()


def apb(v, D, rng):
    """暫存器讀寫、不存在與沒對齊的位址、pstrb 不是 0xF、沒有定義的 bits。"""
    v.rd()
    for x in (0xFFFFFFFF, 0, 0xA5A5A5A5, 0x5A5A5A5A): v.wr(CMD_SP, x); v.wr(CMD_ACC, x); v.rd(CMD_SP, CMD_ACC)
    for i in range(32): v.wr(CMD_SP, 1 << i); v.wr(CMD_ACC, 1 << i); v.rd(CMD_SP, CMD_ACC)
    v.note("先出錯，之後寫 CMD_PUSH 只會存起來"); v.wr(CMD_PUSH, 0); v.rd()
    for x in [0xFFFFFFFF, 0xA5A5A5A5, 0x5A5A5A5A] + [1 << i for i in range(32)]: v.wr(CMD_PUSH, x); v.rd(CMD_PUSH, STATUS, ERROR)
    v.wr(CMD_SP, 0x12345678); v.wr(CMD_ACC, 0x9ABC)
    for a in [0x14, 0x18, 0x1C, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x808, 0xFFC] + [r + k for r in (0, 4, 8, 12, 16) for k in (1, 2, 3)]: v.wr(a, 0xFFFFFFFF); v.rd(a)
    v.rd()
    for strb in range(15):
        for a in (CMD_SP, CMD_ACC, CMD_PUSH, STATUS, ERROR, 0x14, 0x2): v.wr(a, 0x00010001, strb)
    v.rd(); v.wr(ERROR, 1); v.rd(); v.wr(CMD_PUSH, push_word(dict(op=LOAD, rows=1)), 7); v.rd()
    for x in (0, 0xFFFFFFFF): v.wr(STATUS, x); v.rd()
    v.note("讀 CMD_PUSH 不會送出指令"); v.wr(CMD_SP, 0); v.push(LOAD, 1); v.rd(CMD_PUSH, CMD_PUSH, STATUS); v.feed(rand(rng, 1, D))


# ---------- INT4 ----------
def int4_hand(v, D, rng):
    """規格書的手算例子四：打包後的 bytes 與期望值直接寫數字。最後用同樣的 bytes，WLOAD = 0 改成 INT8 再算一次。"""
    A, B = np.array([[-8, 7, 3, -5], [5, -8, -1, 6]]), np.array([[-8, 3], [-2, -8], [7, -1], [-4, 5]])
    assert (pack4(A) % 256).tolist() == [[0x78, 0xB3], [0x85, 0x6F]] and (pack4(B.T).T % 256).tolist() == [[0xE8, 0x83], [0xC7, 0x5F]] and push_word(dict(op=MATMUL, rows=2, wload=1, int4=1)) == 0x20026
    assert matmul(v, A, B, 0, 3, int4=1).tolist() == [[11, -14], [-7, 14]] and matmul(v, A, B, int4=1).tolist() == [[91, -108], [-55, 110]]
    v.push(MATMUL, 2, sp=0, acc=0); assert v.store(0, 2)[:, :2].tolist() == [[1509, -22315], [-3375, 25920]]


def int4_min(v, D, rng):
    """全部是 -8，K = 2 x DIM：陣列總和最大。再做兩塊 K 的累加，與總和最小的 -8 x 7。"""
    m8 = lambda *shape: np.full(shape, -8)
    assert (matmul(v, m8(D, 2 * D), m8(2 * D, D), int4=1) == D * 128).all() and (matmul(v, m8(D, 4 * D), m8(4 * D, D), int4=1) == D * 256).all()
    assert (matmul(v, m8(D, 2 * D), m8(2 * D, D) + 15, int4=1) == -D * 112).all()


def int4_sign(v, D, rng):
    """高低 4 bits 各自的正負。先逐一算過 16 x 16 種乘積，低、高 4 bits 各自單獨不是 0；再讓每一列、每一欄的高低 4 bits 固定，涵蓋四種正負；最後是亂數。"""
    one = np.concatenate([np.kron(np.arange(-8, 8)[:, None], [[1, 0]]), np.kron(np.arange(-8, 8)[:, None], [[0, 1]])]); assert (matmul(v, one, one.T, int4=1) == one @ one.T).all()
    a, w = np.array([[5, -3], [-6, 7], [3, 2], [-8, -1]]), np.array([[4, -7], [-2, 5], [6, 3], [-5, -8]]); assert (matmul(v, np.tile(a, D), np.tile(w, D).T, int4=1) == D * a @ w.T).all()
    A, B = rand4(rng, D, 2 * D), rand4(rng, 2 * D, D); assert (matmul(v, A, B, int4=1) == A @ B).all() and (matmul(v, A, B, 0, 3, int4=1) == requant(A @ B, 3)).all()


def int4_shapes(v, D, rng):
    """K 是 1、奇數、不滿 2 x DIM、剛好、多 1、多塊；INT32 與 INT8 都做。"""
    for M, K, N in [(3, k, D) for k in (1, 3, 2 * D - 1, 2 * D, 2 * D + 1, 4 * D, 4 * D + 3)] + [(1, 1, 1), (D + 1, 4 * D + 3, D + 2), (2 * D + 1, 33 * D + 1, D + 1)][:3 if D < 64 else 2]:
        A, B = rand4(rng, M, K), rand4(rng, K, N); v.note(f"{M}x{K}x{N}"); n = int(rng.integers(1, 5))
        assert (matmul(v, A, B, int4=1) == A @ B).all() and (matmul(v, A, B, 0, n, int4=1) == requant(A @ B, n)).all()


def int4_mix(v, D, rng):
    """INT8 與 INT4 的 MATMUL 輪流 back-to-back。第一個 LOAD 先不給資料，等 11 個 MATMUL 都在佇列內再放開；A 與 weight 在不同 bank，RTL 才會重疊執行。"""
    v.load(0, rand(rng, 11 * D, D)); v.load(32 * D, rand(rng, 4 * D, D))
    for first in (0, 1):
        for wload in (1, 0):
            for r, same in ((D, 0), (1, 0), (D, 1), (4, 1)):                 # same：全部累加到同一個 ACC_ADDR
                v.push(LOAD, D, sp=0)
                for i in range(11): v.push(MATMUL, r, sp=i * D, w=(32 + i % 4) * D, acc=0 if same else i * r, wload=int(wload or i == 0), accum=int(same and i > 0), int4=(first + i) % 2)
                v.settle(); v.rd(STATUS, ERROR); v.feed(rand(rng, D, D)); v.store(0, r if same else 11 * r)


def int4_change(v, D, rng):
    """WLOAD = 0 時 INT4 改變：同樣的 weight bytes，依目前指令的 INT4 解讀。"""
    A, B = rand4(rng, D, 2 * D), rand4(rng, 2 * D, D); a, w = pack4(A), pack4(B.T).T; want = {0: a @ w, 1: A @ B}; assert (want[0] != want[1]).any()
    v.load(0, a); v.load(32 * D, w)
    for m in (0, 1):
        v.push(MATMUL, D, sp=0, w=32 * D, acc=0, wload=1, int4=m); assert (v.store(0, D) == want[m]).all()
        for x in (1 - m, m, m, 1 - m): v.push(MATMUL, D, sp=0, acc=0, int4=x); assert (v.store(0, D) == want[x]).all()
        v.push(MATMUL, D, sp=0, w=32 * D, acc=0, wload=1, int4=m); v.push(MATMUL, D, sp=0, acc=0, accum=1, int4=1 - m); assert (v.store(0, D) == want[0] + want[1]).all()


def int4_ignore(v, D, rng):
    """LOAD 與 STORE 忽略 INT4：256 種 byte 都送一次，乘單位矩陣再送出來，和 INT4 = 0 時相同，ERROR 是 0。"""
    X = np.arange(-128, 128).reshape(-1, D); n = len(X); v.load(32 * D, np.eye(D, dtype=np.int64))
    for load, store in ((0, 0), (1, 0), (0, 1), (1, 1)):
        v.load(0, np.zeros((n, D), np.int64)); v.load(0, X, int4=load)
        for r in range(0, n, D): v.push(MATMUL, min(D, n - r), sp=r, w=32 * D, acc=r, wload=int(r == 0))
        assert (v.store(0, n, int4=store) == X).all() and (v.store(0, n, 0, 0, int4=store) == X).all() and (v.store(0, n, 0, 1, int4=store) == requant(X, 1)).all(); v.rd(ERROR); assert v.ref.err == 0


def int4_limits(v, D, rng):
    """INT4 = 1 時，指令的合法範圍和 INT4 = 0 相同：剛好等於上限時被接受，超出 1 列時被拒絕。"""
    SP, ACC = 128 * D, 16 * D
    def bad(want, **c): v.push(raw=True, int4=1, **c); assert v.ref.err == 1 << ERRORS.index(want), (c, v.ref.err); v.rd(ERROR); v.wr(ERROR, 0x1F)
    bad("NO_WEIGHT", op=MATMUL, rows=1)
    for op, most in ((LOAD, SP), (MATMUL, D), (STORE, ACC)): bad("BAD_ROWS", op=op, rows=most + 1, wload=1); bad("BAD_ROWS", op=op, rows=0, wload=1)
    v.load(0, rand(rng, SP, D), int4=1)
    for i in range(0, ACC, D): v.push(MATMUL, D, sp=SP - ACC + i, w=SP - D, acc=i, wload=int(i == 0), int4=1)          # 最後一個的 A、weight、結果都剛好用到最後一列
    v.store(0, ACC, int4=1); v.store(0, ACC, 0, 6, int4=1)
    for c in (dict(op=LOAD, sp=SP - D + 1), dict(op=MATMUL, sp=SP - D + 1), dict(op=MATMUL, w=SP - D + 1, wload=1), dict(op=MATMUL, acc=ACC - D + 1), dict(op=STORE, acc=ACC - D + 1)): bad("BAD_ADDR", rows=D, **c)


def int4_overflow(v, D, rng):
    """INT4 的 MATMUL 剛好越過 INT32 的上下限。第 0 列往正、第 1 列往負，先用 INT8 累加到界線前，再用一個 INT4 越過。INT8 的 weight 全是 -128。"""
    big, neg = D << 14, 127 * 128 * D; full = 2**31 // big; n, rest = divmod(2**31 - (full - 1) * neg, neg); assert rest % (128 * D) == 0
    row = lambda x: np.full((1, D), x); eight = np.full((D, 2 * D), -8)
    v.load(0, np.concatenate([row(-128), row(127), row(-127), row(rest // (128 * D)), pack4(eight[:1]), pack4(eight[:1] + 15)])); v.load(32 * D, np.full((D, D), -128)); v.load(33 * D, pack4(eight))
    for i in range(full - 1): v.push(MATMUL, 2, sp=0, w=32 * D, acc=0, wload=int(i == 0), accum=int(i > 0))
    v.push(MATMUL, 1, sp=2, acc=0, accum=1)
    for i in range(n): v.push(MATMUL, 1, sp=1, acc=1, accum=1)
    v.push(MATMUL, 1, sp=3, acc=1, accum=1); assert v.store(0, 2)[:, 0].tolist() == [2**31 - 128 * D, -2**31]
    v.push(MATMUL, 2, sp=4, w=33 * D, acc=0, wload=1, accum=1, int4=1); assert v.store(0, 2)[:, 0].tolist() == [-2**31, 2**31 - 112 * D]


# ---------- W4：INT8 的 A 乘 INT4 的 weight ----------
def matmul_w4(v, A, B, fmt=1, shift=0):
    """C = A x B，A 是 INT8，B 是 INT4。一個 weight tile 放 B 的 2 x DIM 列：低 4 bits 是前一半，高 4 bits 是後一半，載入一次用兩次。
    A 一塊最多 4D 列 x 16D 欄，weight 一塊最多 8D 列（B 的 16D 列）x 4D 欄。回傳 Ref 算出的 C。"""
    D = v.ref.D; (M, K), N = A.shape, B.shape[1]; C = np.zeros((M, N), np.int64)
    for m in range(0, M, 4 * D):
        a = A[m:m + 4 * D]; mm = len(a)
        for n in range(0, N, 4 * D):
            b = B[:, n:n + 4 * D]; nb = up(b.shape[1], D)
            for k in range(0, K, 16 * D):
                x, w = a[:, k:k + 16 * D], b[k:k + 16 * D]; kb = up(x.shape[1], D); tb = up(kb, 2); x = pad(x, mm, kb * D); w = pack_w4(pad(w, len(w), nb * D), D)
                v.load(0, np.concatenate(np.split(x, kb, 1))); v.load(64 * D, np.concatenate(np.split(w, nb, 1)))
                for j in range(nb):
                    for i in range(kb):
                        for r in range(0, mm, D): v.push(MATMUL, min(D, mm - r), sp=i * mm + r, w=(64 + j * tb + i // 2) * D, acc=j * mm + r, wload=int(r == 0 and i % 2 == 0), accum=int(k + i > 0), w4=1, whi=i % 2)
            out = v.store(0, nb * mm, fmt, shift); C[m:m + mm, n:n + 4 * D] = np.concatenate(np.split(out, nb), 1)[:, :b.shape[1]]
    return C


def w4_hand(v, D, rng):
    """規格書的手算例子五：打包後的 bytes 與期望值直接寫數字。A 的前兩欄乘低 4 bits，後兩欄（第 DIM 欄起）乘高 4 bits。"""
    a0, a1, b0, b1 = (np.array(x) for x in ([[-128, 127], [5, -7]], [[100, -3], [-128, 64]], [[-8, 3], [7, -2]], [[-4, 5], [6, -8]]))
    tile = pack_w4(np.concatenate([pad(b0, D, 2), pad(b1, D, 2)]), D); assert (tile[:2] % 256).tolist() == [[0xC8, 0x53], [0x67, 0x8E]] and not tile[2:].any()
    word = lambda **k: push_word(dict(op=MATMUL, rows=2, **k)); assert word(wload=1, w4=1) == 0x20046 and word(accum=1, w4=1, whi=1) == 0x200CA
    v.load(0, pad(np.concatenate([a0, a1]), 4, D)); v.load(32 * D, pad(tile, D, D))
    v.push(MATMUL, 2, sp=0, w=32 * D, acc=0, wload=1, w4=1); assert v.store(0, 2)[:, :2].tolist() == [[1913, -638], [-89, 29]]
    v.push(MATMUL, 2, sp=2, acc=0, accum=1, w4=1, whi=1); assert v.store(0, 2)[:, :2].tolist() == [[1495, -114], [807, -1123]] and v.store(0, 2, 0, 4)[:, :2].tolist() == [[93, -7], [50, -70]]
    A, B = (np.zeros(s, np.int64) for s in ((2, D + 2), (D + 2, 2))); A[:, :2], A[:, D:], B[:2], B[D:] = a0, a1, b0, b1; assert (matmul_w4(v, A, B) == [[1495, -114], [807, -1123]]).all()


def w4_min(v, D, rng):
    """陣列總和最大：-128 x -8；最小：127 x -8。低、高 4 bits 各一次，另一半放 7；再做 K = 4 x DIM 的累加。"""
    f = lambda x, *shape: np.full(shape, x); v.load(0, np.concatenate([f(-128, D, D), f(127, D, D)]))
    for h in (0, 1):                                                                      # -8 放在低（h = 0）或高（h = 1）4 bits
        v.load(32 * D, pack_w4(np.concatenate([f(7 if h else -8, D, D), f(-8 if h else 7, D, D)]), D))
        for sp, whi, x in ((0, h, 1024), (D, h, -1016), (0, 1 - h, -896), (D, 1 - h, 889)): v.push(MATMUL, D, sp=sp, w=32 * D, acc=0, wload=int(sp == 0 and whi == h), w4=1, whi=whi); assert (v.store(0, D) == D * x).all()
    assert (matmul_w4(v, f(-128, D, 4 * D), f(-8, 4 * D, D)) == D * 4096).all()


def w4_sign(v, D, rng):
    """逐一算過 256 種 A 乘 16 種 weight，低、高 4 bits 都做；再做亂數。"""
    X = np.zeros((256, D), np.int64); X[:, 0] = np.arange(-128, 128); v.load(0, X)
    for i in range(0, 16, D):
        w = np.zeros((D, D), np.int64); n = min(D, 16 - i); w[0, :n] = np.arange(i - 8, i - 8 + n)
        for h in (0, 1):
            v.load(100 * D, pack_w4(np.concatenate([w, -1 - w] if h == 0 else [-1 - w, w]), D))
            for r in range(0, 256, D): v.push(MATMUL, D, sp=r, w=100 * D, acc=r % (16 * D), wload=int(r == 0), w4=1, whi=h); assert (v.store(r % (16 * D), D) == X[r:r + D] @ w).all()
    A, B = rand(rng, D, 2 * D), rand4(rng, 2 * D, D); assert (matmul_w4(v, A, B) == A @ B).all() and (matmul_w4(v, A, B, 0, 7) == requant(A @ B, 7)).all()


def w4_shapes(v, D, rng):
    """K 是 1、不滿 DIM、剛好 DIM、多 1、不滿 2 x DIM、剛好、多 1、多塊；INT32 與 INT8 都做。"""
    for M, K, N in [(3, k, D) for k in (1, D - 1, D, D + 1, 2 * D - 1, 2 * D, 2 * D + 1, 4 * D + 3)] + [(1, 1, 1), (D + 1, 3 * D + 3, D + 2), (2 * D + 1, 17 * D + 1, D + 1)][:3 if D < 64 else 2]:
        A, B = rand(rng, M, K), rand4(rng, K, N); v.note(f"{M}x{K}x{N}"); n = int(rng.integers(3, 9))
        assert (matmul_w4(v, A, B) == A @ B).all() and (matmul_w4(v, A, B, 0, n) == requant(A @ B, n)).all()


def w4_mix(v, D, rng):
    """INT8、INT4、W4 低、W4 高的 MATMUL 輪流 back-to-back，每一種都接在另外三種後面過。佇列的停法和 int4_mix 相同。"""
    MODES = (dict(), dict(int4=1), dict(w4=1), dict(w4=1, whi=1)); order = [0, 1, 2, 3, 0, 2, 1, 3, 2, 0, 3, 1]      # 12 個一圈，12 種先後都有
    v.load(0, rand(rng, 11 * D, D)); v.load(32 * D, rand(rng, 4 * D, D))
    for first in (0, 6):
        for wload in (1, 0):
            for r, same in ((D, 0), (1, 0), (D, 1), (4, 1)):
                v.push(LOAD, D, sp=0)
                for i in range(11): v.push(MATMUL, r, sp=i * D, w=(32 + i % 4) * D, acc=0 if same else i * r, wload=int(wload or i == 0), accum=int(same and i > 0), **MODES[order[(first + i) % 12]])
                v.settle(); v.rd(STATUS, ERROR); v.feed(rand(rng, D, D)); v.store(0, r if same else 11 * r)


def w4_change(v, D, rng):
    """WLOAD = 0 時模式改變：同樣的 weight bytes，依目前指令的 W4、WHI、INT4 解讀。W4 = 1 時 INT4 不影響結果，W4 = 0 時 WHI 不影響。"""
    a, w = rand(rng, D, D), rand(rng, D, D); u = unpack4(w, 0); i8, i4, lo, hi = a @ w, unpack4(a, 1) @ u, a @ u[0::2], a @ u[1::2]
    ALL = [(dict(int4=x, w4=y, whi=z), (hi if z else lo) if y else i4 if x else i8) for x in (0, 1) for y in (0, 1) for z in (0, 1)]; assert len({x.tobytes() for _, x in ALL}) == 4
    v.load(0, a); v.load(32 * D, w)
    for m, want in ALL:
        v.push(MATMUL, D, sp=0, w=32 * D, acc=0, wload=1, **m); assert (v.store(0, D) == want).all()
        for k, x in ALL: v.push(MATMUL, D, sp=0, acc=0, **k); assert (v.store(0, D) == x).all()
    v.push(MATMUL, D, sp=0, w=32 * D, acc=0, wload=1, w4=1); v.push(MATMUL, D, sp=0, acc=0, accum=1, w4=1, whi=1); assert (v.store(0, D) == lo + hi).all()


def w4_ignore(v, D, rng):
    """LOAD 與 STORE 忽略 W4 與 WHI：做法和 int4_ignore 相同。"""
    X = np.arange(-128, 128).reshape(-1, D); n = len(X); v.load(32 * D, np.eye(D, dtype=np.int64))
    for load, store in ((dict(w4=1), dict(w4=1)), (dict(w4=1, whi=1), dict()), (dict(), dict(w4=1, whi=1)), (dict(whi=1), dict(whi=1)), (dict(int4=1, w4=1, whi=1), dict(int4=1, w4=1))):
        v.load(0, np.zeros((n, D), np.int64)); v.load(0, X, **load)
        for r in range(0, n, D): v.push(MATMUL, min(D, n - r), sp=r, w=32 * D, acc=r, wload=int(r == 0))
        assert (v.store(0, n, **store) == X).all() and (v.store(0, n, 0, 0, **store) == X).all() and (v.store(0, n, 0, 1, **store) == requant(X, 1)).all() and (v.store(0, n, 0, 16, **store) == 0).all(); v.rd(ERROR); assert v.ref.err == 0


def w4_limits(v, D, rng):
    """INT4、W4、WHI 的 7 種不全是 0 的組合：指令的合法範圍、檢查的先後、被拒絕的處理都不變。"""
    SP, ACC = 128 * D, 16 * D
    for x in range(1, 8):
        m = dict(int4=x & 1, w4=x >> 1 & 1, whi=x >> 2); v.reset(); v.note(str(m))
        def bad(want, **c): v.push(raw=True, **m, **c); assert v.ref.err == 1 << ERRORS.index(want), (m, c, v.ref.err); v.rd(ERROR); v.wr(ERROR, 0x1F)
        bad("NO_WEIGHT", op=MATMUL, rows=1); bad("BAD_ADDR", op=MATMUL, rows=1, sp=SP); bad("BAD_OP", op=0, rows=0)
        for op, most in ((LOAD, SP), (MATMUL, D), (STORE, ACC)): bad("BAD_ROWS", op=op, rows=most + 1, wload=1); bad("BAD_ROWS", op=op, rows=0, wload=1)
        X = rand(rng, SP, D); v.feed(X[:2]); v.settle(); bad("BAD_ROWS", op=LOAD, rows=0); v.push(LOAD, SP, sp=0, **m); v.feed(X[2:])     # 已收的 2 拍要留著
        for i in range(0, ACC, D): v.push(MATMUL, D, sp=SP - ACC + i, w=SP - D, acc=i, wload=int(i == 0), **m)
        v.store(0, ACC, **m); v.store(0, ACC, 0, 8, **m)
        for c in (dict(op=LOAD, sp=SP - D + 1), dict(op=MATMUL, sp=SP - D + 1), dict(op=MATMUL, w=SP - D + 1, wload=1), dict(op=MATMUL, acc=ACC - D + 1), dict(op=STORE, acc=ACC - D + 1)): bad("BAD_ADDR", rows=D, **c)
        bad("BAD_ADDR", op=MATMUL, rows=1, w=0, acc=ACC, wload=1); v.push(MATMUL, D, sp=0, acc=0, **m); v.store(0, D)                     # 被拒絕的 WLOAD = 1 不可以換掉 weight
        for i in range(12): v.push(LOAD, 1, sp=i, **m)
        bad("QUEUE_FULL", op=MATMUL, rows=1); v.reset(); v.rd(CMD_PUSH)


def w4_overflow(v, D, rng):
    """W4 的 MATMUL 剛好越過 INT32 的上下限：先用 INT8 累加到離界線不到一次 W4 的地方，再越過。"""
    big = D << 14; full = 2**31 // big; row = lambda x: np.full((1, D), x)
    v.load(0, np.concatenate([row(-128), row(127), row(-112), row(112)])); v.load(32 * D, np.full((D, D), -128)); v.load(33 * D, pack_w4(np.full((2 * D, D), -8), D))
    for i in range(full - 1): v.push(MATMUL, 2, sp=0, w=32 * D, acc=0, wload=int(i == 0), accum=int(i > 0))
    v.push(MATMUL, 2, sp=2, acc=0, accum=1); n, left = divmod(2**31 - (full - 1) * 127 * 128 * D - 112 * 128 * D, 127 * 128 * D)
    for i in range(n): v.push(MATMUL, 1, sp=1, acc=1, accum=1)
    unit = 1016 * D; near = left // unit                     # 第 1 列再用 W4 的 127 x -8 逼近
    for i in range(near): v.push(MATMUL, 1, sp=1, w=33 * D, acc=1, wload=int(i == 0), accum=1, w4=1, whi=i % 2)
    up_, down = v.store(0, 2)[:, 0]; assert 0 < 2**31 - up_ <= 2 * big and down - unit < -2**31 <= down
    for i in range((2**31 - int(up_)) // (1024 * D)): v.push(MATMUL, 1, sp=0, w=33 * D, acc=0, wload=1, accum=1, w4=1, whi=i % 2)
    v.push(MATMUL, 1, sp=1, w=33 * D, acc=1, wload=1, accum=1, w4=1, whi=1); a, b = v.store(0, 2)[:, 0]; assert a == -2**31 and b == down - unit + 2**32
    for i in range(4):                                                                    # INT4、WHI 的 4 種組合：第 0 列往負、往正各越過一次
        for sp in (1, 0): v.push(MATMUL, 1, sp=sp, w=33 * D, acc=0, wload=1, accum=1, w4=1, int4=i & 1, whi=i >> 1); assert v.store(0, 1)[0, 0] == (2**31 - unit + 8 * D * i if sp else -2**31 + 8 * D * (i + 1))


# ---------- 亂數指令 ----------
def random_stream(v, D, rng, bit=dict):
    """位址集中在兩小塊，容易重疊；輸入、輸出隨機分段；約一成的指令不合法。bit()：每個指令另外要填的欄位。"""
    SP, ACC = 128 * D, 16 * D; ns, na = 5 * D, 3 * D
    s0, a0 = (int(rng.choice([0, b - ns // 2, size - n, int(rng.integers(0, size - n))])) for b, size, n in ((32 * D * int(rng.integers(1, 4)), SP, ns), (8 * D, ACC, na)))
    s0, a0 = max(0, min(s0, SP - ns)), max(0, min(a0, ACC - na)); r = v.ref
    gen = lambda n: np.clip(np.rint(rng.normal(0, 90, (n, D))), -128, 127) if rng.random() < .3 else rand(rng, n, D)
    v.load(s0, gen(ns), **bit()); [v.push(MATMUL, D, sp=s0 + i * D, w=s0 + 3 * D, acc=a0 + i * D, wload=int(i == 0), **bit()) for i in range(3)]; owe = 0
    size = lambda most: int(rng.choice([1, 3, 4, D - 1, D, int(rng.integers(1, most + 1))]))
    for _ in range(80 if D < 64 else 40):
        x = rng.random()
        if x < .25 and owe: n = int(rng.integers(1, owe + 1)); v.feed(gen(n)); owe -= n
        elif x < .45 and r.out: v.take(int(rng.integers(1, len(r.out) + 1)))
        elif x < .5: v.settle(); v.rd()
        elif x < .57:
            op = int(rng.integers(0, 4)); v.push(raw=True, op=op, rows=int(rng.choice([0, [1, SP + 1, D + 1, ACC + 1][op], 65535])), sp=int(rng.integers(0, 65536)), w=int(rng.integers(0, 65536)), acc=int(rng.integers(0, 65536)), wload=1, **bit())
            v.settle(); v.rd(); assert r.err; v.wr(ERROR, 0x1F)
        else:
            while not r.free:
                if r.out: v.take(len(r.out))
                else: v.feed(gen(owe)); owe = 0
            op = int(rng.choice([LOAD, MATMUL, MATMUL, STORE])); n = size({LOAD: 2 * D, MATMUL: D, STORE: 2 * D}[op]); free = {k: int(rng.integers(0, 65536)) for k in ("sp", "w", "acc")}; f = {k: int(rng.integers(0, m)) for k, m in (("wload", 2), ("accum", 2), ("fmt", 2), ("shift", 32))}
            if f["fmt"] == 0 and rng.random() < .8: f["shift"] = int(rng.integers(4, 14))
            sp, w, acc = (int(b + rng.integers(0, m - k + 1)) for b, m, k in ((s0, ns, n if op != STORE else 1), (s0, ns, D), (a0, na, n if op != LOAD else 1)))
            if op != STORE: free["sp"] = sp
            if op == MATMUL and f["wload"]: free["w"] = w
            if op != LOAD: free["acc"] = acc
            v.push(op, n, **free, **f, **bit()); owe += n if op == LOAD else 0
    while r.q:
        if r.out: v.take()
        else: v.feed(gen(owe)); owe = 0
    v.store(a0, na)


# ---------- Gemmini 已比對過的案例 ----------
def gemmini(D, out):
    """資料不在就由 arch-explore 的程式用固定的 seed 重建。"""
    big = ROOT / ".work/p5a/data"; own = ROOT / ".work/npu-core/gemmini"; res = []; bins = Counter(); env = dict(os.environ, P5B_CASES_DIR=str(own / "cases"))
    def int32(name):
        M, K, N = map(int, name.split("x")); d = big / name
        if not (d / "gold.bin").exists():
            d = own / name
            if not (d / "gold.bin").exists(): subprocess.run([sys.executable, ROOT / "arch-explore/gemmini/measure/gen_data.py", *map(str, (M, K, N)), d], check=True)
        A, B, G = (np.fromfile(d / f, t).reshape(s).astype(np.int64) for f, t, s in (("A.bin", np.int8, (M, K)), ("B.bin", np.int8, (K, N)), ("gold.bin", "<i4", (M, N))))
        done(f"gemmini_int32_{name}", [(A, B, 1, 0, G)])
    def done(name, jobs):
        v = Vector(name, D); bad = n = 0
        for A, B, fmt, shift, G in jobs: C = matmul(v, A, B, fmt, shift, G); direct = A @ B if fmt else requant(A @ B, shift); bad += int((C != G).sum() + (direct != G).sum()); n += G.size
        v.end(out); bins.update(v.ref.bins); res.append(dict(name=name, elements=n, differ=bad))
    def region(group, case):
        d = ROOT / ".work/p5b/cases" / group
        if not (d / f"{case}.out.bin").exists():
            d = own / "cases" / group
            if not (d / f"{case}.out.bin").exists(): subprocess.run([sys.executable, ROOT / "arch-explore/rtl-multi/cases.py", "build", group, case], check=True, env=env, stdout=subprocess.DEVNULL)
        L = json.loads((d / f"{case}.layout.json").read_text()); image, gold = np.fromfile(d / f"{case}.bin", np.int8), np.fromfile(d / f"{case}.out.bin", np.int8); T = {t["name"]: t for t in L["tensors"]}
        def get(name, *shape):
            t = T[name]; src, base = (gold, L["out_off"]) if t["role"] in ("out", "s") else (image, 0x1000000)
            return src[t["off"] - base:][:t["bytes"]].reshape(shape).astype(np.int64)
        scale = {x.split()[1]: -np.log2(float(x.split()[2].rstrip("f"))) for x in (d / f"{case}.h").read_text().splitlines() if "SCALE" in x}; assert all(x == int(x) for x in scale.values())
        return L, get, {k: int(x) for k, x in scale.items()}
    def int8(group, case):
        L, get, scale = region(group, case); M, K, N = L["shape"]; TK, TN = L["tiles"][0][1:]; jobs = []
        for h in range(L["harts"]): jobs.append((get(f"A{h}", M, K), get(f"W{h}", N // TN, K // TK, TK, TN).transpose(1, 2, 0, 3).reshape(K, N), 0, scale["SCALE"], get(f"O{h}", M, N)))
        done(f"gemmini_int8_{group}_{case}", jobs)
    def attention():
        L, get, scale = region("q16", "D2"); Q, DK, S = L["shape"]; TS, H = L["tiles"][0][2], L["heads"]; one, two = [], []
        for u in range(L["harts"]):
            q, k, val, s, o = get(f"Q{u}", H, Q, DK), get(f"K{u}", H, S // TS, DK, TS), get(f"V{u}", H, S, DK), get(f"S{u}", H, Q, S), get(f"O{u}", H, Q, DK)
            for h in range(H): one.append((q[h], np.concatenate(k[h], 1), 0, scale["S_SCALE"], s[h])); two.append((s[h], val[h], 0, scale["O_SCALE"], o[h]))
        done("gemmini_attention_1_QxK", one); done("gemmini_attention_2_SxV", two)
    if D == 16:
        for n in ("16x16x16", "32x32x32", "64x64x64", "64x256x64", "8x8x32"): int32(n)
        int8("q16", "B"); int8("q16", "C"); attention()
    elif D == 64:
        for n in ("64x64x64", "1x256x256", "128x1024x64"): int32(n)
        int8("o64", "B"); int8("o64", "C")
    return res, bins


DIRECTED = [hand, shapes, rounding, overflow, address, sequence, depend, queue, errors, stall, resets, apb, int4_hand, int4_min, int4_sign, int4_shapes, int4_mix, int4_change, int4_ignore, int4_limits, int4_overflow,
            w4_hand, w4_min, w4_sign, w4_shapes, w4_mix, w4_change, w4_ignore, w4_limits, w4_overflow]      # 位置就是亂數的 seed，新的只加在最後
GROUPS = ["directed", "random", "random_int4", "random_w4"]                                # 同上


def random_int4(v, D, rng): random_stream(v, D, rng, lambda: dict(int4=int(rng.integers(0, 2))))
def random_w4(v, D, rng): random_stream(v, D, rng, lambda: dict(zip(("int4", "w4", "whi"), map(int, rng.integers(0, 2, 3)))))


def main():
    D, group, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 32; bins = Counter(); res = []
    if group == "gemmini": res, bins = gemmini(D, out)
    else:
        for i, (name, f) in enumerate([(f.__name__, f) for f in DIRECTED] if group == "directed" else [(f"{group}_{s:02d}", {"random_int4": random_int4, "random_w4": random_w4}.get(group, random_stream)) for s in range(seeds)]):
            v = Vector(name, D); f(v, D, np.random.default_rng([D, i, GROUPS.index(group)])); v.end(out); bins.update(v.ref.bins); res.append(dict(name=name))
    need = {"directed": required(D), "random_int4": required_int4(), "random_w4": required_w4()}.get(group, [])
    print(json.dumps(dict(cases=res, need=len(need), missing=[x for x in need if not bins[x]], bins={k: n for k, n in bins.items() if n}), ensure_ascii=False))


if __name__ == "__main__": main()
