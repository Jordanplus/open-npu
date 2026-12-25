"""產生一個卷積案例的固定亂數資料與期望結果（在 host 上算）。需要 numpy：用 .work/onnxim/venv/bin/python。

輸出到 <輸出目錄>/<案例>/：
  in.bin    int8，[列][行][輸入 channel]，不含 padding
  w.bin     int8，[kernel 列][kernel 行][輸入 channel][輸出 channel]
  bias.bin  int32，[輸出 channel]
  gold.bin  int32 little-endian，[輸出列][輸出行][輸出 channel]
亂數種子只由案例名稱決定，四種陣列用同一份資料。

期望結果算兩次：每個 kernel 位置做一次矩陣乘法；再抽 200 個元素照卷積的定義逐項相加（純 Python 整數），兩者必須相同。
PE 內的累加只有 20 bit（../gemmini/README.md「已知限制」），所以另外檢查每種陣列、每一塊 weight 的部分和都在範圍內。
"""
import random, zlib
from pathlib import Path
import numpy as np
from conv_cases import DIMS


def generate(c, out):
    d = Path(out) / c.name
    if (d / "info.txt").exists() and (d / "info.txt").read_text().split("\n")[0] == str(c):          # 案例定義沒變才沿用
        return d
    d.mkdir(parents=True, exist_ok=True); (d / "info.txt").unlink(missing_ok=True)
    seed = zlib.crc32(c.name.encode())
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, (c.Hr, c.Hc, c.C), dtype=np.int8)
    w = rng.integers(-128, 128, (c.k, c.k, c.C, c.M), dtype=np.int8)
    bias = rng.integers(-2 ** 20, 2 ** 20, c.M, dtype=np.int32)
    pad = np.pad(x, ((c.p, c.p), (c.p, c.p), (0, 0))).astype(np.float64)          # float64 可以精確表示這裡所有的整數
    total, peak = np.zeros((c.R * c.W, c.M)), 0
    for kr in range(c.k):
        part = []                                                                  # part[kc][ch 塊]：最小的塊，由它組成每種陣列的塊
        chunk = min(DIMS)
        for kc in range(c.k):
            a = pad[kr:kr + (c.R - 1) * c.s + 1:c.s, kc:kc + (c.W - 1) * c.s + 1:c.s].reshape(-1, c.C)
            part.append([a[:, i:i + chunk] @ w[kr, kc, i:i + chunk].astype(np.float64) for i in range(0, c.C, chunk)])
        for dim in DIMS:
            n, px = dim // chunk, c.pixels(dim)
            for g in range(0, c.k, px):
                for i in range(0, len(part[0]), n):
                    s = sum(sum(part[kc][i:i + n]) for kc in range(g, min(g + px, c.k)))
                    peak = max(peak, int(s.max()), int(-s.min()) - 1)
        total += sum(sum(p) for p in part)
    assert peak < 2 ** 19, f"{c.name}：PE 內的部分和 {peak} 超過 20 bit"
    gold = (total + bias).astype(np.int64)
    assert np.abs(gold).max() < 2 ** 31
    gold = gold.reshape(c.R, c.W, c.M)
    pick = random.Random(seed)
    for _ in range(200):
        r, q, m = pick.randrange(c.R), pick.randrange(c.W), pick.randrange(c.M)
        t = int(bias[m])
        for kr in range(c.k):
            for kc in range(c.k):
                i, j = r * c.s + kr - c.p, q * c.s + kc - c.p
                if 0 <= i < c.Hr and 0 <= j < c.Hc:
                    t += sum(int(a) * int(b) for a, b in zip(x[i, j], w[kr, kc, :, m]))
        assert t == gold[r, q, m], f"{c.name}：兩種算法的期望值不同（{r},{q},{m}）"
    for name, v in (("in", x), ("w", w), ("bias", bias), ("gold", gold.astype("<i4"))):
        (d / f"{name}.bin").write_bytes(v.tobytes())
    (d / "info.txt").write_text(f"{c}\nmax_block_sum={peak} limit={2 ** 19 - 1}\n")          # 最後才寫，代表完整
    return d
