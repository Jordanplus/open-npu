#!/usr/bin/env python3
"""產生一個 case 的固定亂數運算元 A、B 與期望結果 gold = A x B（在 host CPU 上以整數計算）。
用法：gen_data.py <M> <K> <N> <輸出目錄>
輸出：A.bin（M x K，int8）、B.bin（K x N，int8）、gold.bin（M x N，little-endian int32）、info.txt
亂數種子只由 (M,K,N) 決定，所以兩個陣列大小、WS 與 OS 用的是同一份資料。
只用 Python 標準函式庫。
"""
import random, struct, sys
from operator import mul
from pathlib import Path

M, K, N = map(int, sys.argv[1:4])
out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(M * 1_000_000_007 + K * 10_007 + N)
A = [[rng.randint(-128, 127) for _ in range(K)] for _ in range(M)]
B = [[rng.randint(-128, 127) for _ in range(N)] for _ in range(K)]
cols = list(zip(*B))
gold = [sum(map(mul, row, col)) for row in A for col in cols]
flat = lambda m: struct.pack(f"{len(m) * len(m[0])}b", *(v for r in m for v in r))
(out / "A.bin").write_bytes(flat(A))
(out / "B.bin").write_bytes(flat(B))
(out / "gold.bin").write_bytes(struct.pack(f"<{len(gold)}i", *gold))
peak = max(map(abs, gold))
# OS 的內積整個累加在 PE 內的 20-bit 暫存器，期望值必須落在範圍內，否則 RTL 會 wrap
(out / "info.txt").write_text(f"M={M} K={K} N={N} max_abs_gold={peak} fits_20bit={int(min(gold) >= -2**19 and max(gold) < 2**19)}\n")
