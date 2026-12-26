"""用 numpy 逐 cycle 模擬 weight-stationary 陣列，確認「每 cycle 載入兩列 weight」的行為可行。

這是行為模型，沒有改 Gemmini。陣列部分另外用 16x16 的 Verilog 核對；ExecuteController、scratchpad、DMA 與 128x128 的 W = 2 沒有 RTL。用法：
  split_load_model.py              全部測試，寫 split_load.csv；加 --check 不寫檔，只確認相同
  split_load_model.py rtl          用 Icarus Verilog 跑 Gemmini 產生的 16x16 Mesh.sv，和 W = 1 的模型逐 cycle 比對；
                                   再把 Mesh.sv 複製一份，只把第 8 列的 weight 輸入改接新的入口，測 W = 2（上下兩半的接法）

D 是陣列邊長，W 是每 cycle 載入幾列 weight。模型裡每個暫存器都對應 Gemmini 原始碼的一個暫存器（行號是上游的檔案）：
  a、b、d、prop、valid   PE 之間的一級 pipeline（Mesh.scala 48～97 行）。a 與 valid 每 cycle 都動，其他只在 valid 時動
  c1、c2                 PE 內的兩份 weight（PE.scala 70～71、118～131 行）。propagate = 1 時用 c2 運算、c1 往下移；0 時相反
  斜向延遲               第 r 列的 a 晚 r cycles，第 c 行的 b、d、控制晚 c cycles（MeshWithDelays.scala 70～91、175～195 行）
W = 2 有兩種接法：
  halves   第 0 列與第 D/2 列各有一個 weight 入口，上下兩半各自往下移
  evenodd  第 0、1 列各有一個入口，weight 一次跳兩列（每一段接線要兩級暫存器，因為控制訊號往下兩列要 2 cycles）
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".work/p4d/wide/split_load"
OUT = HERE / "split_load.csv"
FIRST_LOAD = ROOT / "arch-explore/rtl-scale/matmul_first_load.csv"
MESH = ROOT / (".work/gemmini/chipyard-big/sims/verilator/generated-src/"
               "chipyard.harness.TestHarness.ArchExploreScale16Config/gen-collateral")
FIELDS = "test,array_dim,rows_per_cycle,layout,interval,second_input_delay,expected,result,wrong_elements,note,checker".split(",")


def simulate(a, d, valid, prop, D, layout, delays, skew_d=True, seed=0, trace=None):
    """跑一段輸入，回傳每個 cycle 最下面一列的 (out_b, valid, tag)。

    a[t]、d[w][t] 是第 t 個 cycle 送進斜向延遲之前的一整列；delays[w] 是第 w 個 weight 入口另外延後幾個 cycles。
    tag 是輸入的 cycle 編號，跟著 valid 往下走，作用等於 Gemmini 的 id 與 last，用來認出輸出是哪一列。
    """
    rng = np.random.default_rng(seed)
    n = len(valid)
    total = n + 3 * D + max(delays)
    col = np.arange(D)
    pad = lambda x, fill=0: np.concatenate([x, np.full((total - n,) + x.shape[1:], fill, x.dtype)])
    a, valid, prop = pad(a), pad(valid, False), pad(prop)
    d = [pad(x) for x in d]
    # 開機時暫存器的內容不明，用亂數填，結果不能受影響
    A, B, Dp, C1, C2 = (rng.integers(-128, 128, (D, D)) for _ in range(5))
    extra = rng.integers(-128, 128, (D, D))   # 只有 evenodd 用：weight 跳兩列時中間那一級
    P, V, tag = np.zeros((D, D), int), np.zeros((D, D), bool), np.zeros((D, D), int)
    late = rng.integers(-128, 128, D)         # evenodd 第 1 列入口的第一級
    outs = []

    def skewed(x, t, shift, fill):            # 第 i 個元素晚 shift[i] cycles
        when = t - shift
        return np.where(when >= 0, x[np.maximum(when, 0), col], fill)

    for t in range(total):
        w = np.where(P == 1, C2, C1)
        out_b = B + A * w
        out_c = np.where(P == 1, C1, C2)
        outs.append((out_b[-1].copy(), V[-1].copy(), tag[-1].copy()))
        new_c1, new_c2 = np.where(V & (P == 1), Dp, C1), np.where(V & (P == 0), Dp, C2)
        top_v = np.where(t >= col, valid[np.maximum(t - col, 0)], False)
        up_v = np.vstack([top_v, V[:-1]])
        up = lambda top, x: np.vstack([top, x[:-1]])
        gate = lambda new, old: np.where(up_v, new, old)
        new_a = np.hstack([skewed(a, t, col, 0)[:, None], A[:, :-1]])
        new_b = gate(up(np.zeros(D, int), out_b), B)
        new_p = gate(up(np.where(t >= col, prop[np.maximum(t - col, 0)], 0), P), P)
        new_tag = gate(up(np.maximum(t - col, 0), tag), tag)
        ports = [skewed(d[i], t, (col if skew_d or i == 0 else 0 * col) + delays[i], 0) for i in range(len(d))]
        if trace is not None:
            trace.append((skewed(a, t, col, 0), ports, top_v, np.where(t >= col, prop[np.maximum(t - col, 0)], 0)))
        if layout == "evenodd":
            # 送往下一列的 d 不是給下一列用，而是先存在 extra，再到下下一列
            new_extra = gate(up(ports[1], out_c), extra)
            new_d = gate(up(ports[0], extra), Dp)
            # 第 0 列接入口 0；第 1 列接 extra[0]（入口 1 晚一級）；第 r 列接 r-2 列
        else:
            chain = up(ports[0], out_c)
            for i in range(1, len(d)):
                chain[i * D // len(d)] = ports[i]
            new_extra, new_d = extra, gate(chain, Dp)
        A, B, Dp, C1, C2, P, V, tag, extra = new_a, new_b, new_d, new_c1, new_c2, new_p, up_v, new_tag, new_extra
    return outs


def weight_streams(block, D, W, layout, interval, align="end", swap=False):
    """一塊 D x D 的 weight 拆成每個入口、每個 cycle 的一列。最下面的列先送（ExecuteController.scala 253 行）。"""
    L = D // W
    out = [np.zeros((interval, D), int) for _ in range(W)]
    for w in range(W):
        rows = np.arange(w, D, W) if layout == "evenodd" else np.arange(w * L, (w + 1) * L)
        rows = rows[::-1]
        # 往下移的次數等於這一段的 cycles，所以有用的列要排在最後 L 個 cycles
        k = min(L, interval)
        sel = rows[-k:]
        at = interval - k if align == "end" else 0
        out[w][at:at + k] = block[sel]
    return out[::-1] if swap else out


def multiply(blocks, inputs, first, intervals, D, W=1, layout="halves", second=None, bubbles=False, align="end",
             swap=False, skew_d=True, seed=0, mesh=None):
    """連續計算 inputs[i] x blocks[i]。第一段只載入，之後每一段一邊運算、一邊載入下一塊；intervals[i] 是第 i 塊運算的 cycles。

    mesh：不寫就用模型的輸出；寫了就把同一組輸入交給它（Verilog），改用它的輸出。
    回傳 (每塊的結果, 第一列 A 送進去到最後一列結果出來的 cycles)。
    """
    rng = np.random.default_rng(seed + 1)
    n = len(blocks)
    a, d, valid, prop, where = [], [[] for _ in range(W)], [], [], []
    p = 0
    for i in range(-1, n):
        T = first if i < 0 else intervals[i]
        rows = np.zeros((T, D), int)
        if i >= 0:
            rows[:len(inputs[i])] = inputs[i]
        dd = (weight_streams(blocks[i + 1], D, W, layout, T, align, swap) if i + 1 < n
              else [rng.integers(-128, 128, (T, D)) for _ in range(W)])
        for k in range(T):
            while bubbles and rng.random() < 0.3:      # 輸入中斷一個 cycle（valid = 0），資料線上是亂數
                a.append(rng.integers(-128, 128, D)); valid.append(False); prop.append(p); where.append((-1, 0))
                for w in range(W):
                    d[w].append(rng.integers(-128, 128, D))
            a.append(rows[k]); valid.append(True); prop.append(p); where.append((i, k))
            for w in range(W):
                d[w].append(dd[w][k])
        p ^= 1                                          # COMPUTE_AND_FLIP：每一段都切換 propagate
    delays = [0] + ([second] if W == 2 else [])
    trace = []
    outs = simulate(np.array(a), [np.array(x) for x in d], np.array(valid), np.array(prop), D, layout, delays, skew_d, seed, trace)
    if mesh:
        outs = mesh(trace, outs)
    got = [np.zeros((len(x), D), int) for x in inputs]
    start = where.index((0, 0))
    last = 0
    for t, (row, v, tag) in enumerate(outs):
        for c in np.flatnonzero(v):
            i, k = where[tag[c]]
            if i >= 0 and k < len(inputs[i]):
                got[i][k, c] = row[c]
                if (i, k) == (n - 1, len(inputs[-1]) - 1):
                    last = max(last, t)
    return got, last - start


def trial(D, W, interval, layout="halves", second=None, count=6, first=None, seed=0, flip_expected=False, **kw):
    """count 塊亂數 weight，每 interval cycles 換一塊。回傳 (錯誤元素數, 第一列 A 到最後一列結果的 cycles)。"""
    rng = np.random.default_rng(seed)
    blocks = [rng.integers(-128, 128, (D, D)) for _ in range(count)]
    inputs = [rng.integers(-128, 128, (min(interval, D), D)) for _ in range(count)]
    if second is None:
        second = D // 2 if layout == "halves" else 0    # W = 1 時沒有第二個入口，不會用到
    got, span = multiply(blocks, inputs, first or D // W, [interval] * count, D, W, layout, second, seed=seed, **kw)
    want = [x @ b for x, b in zip(inputs, blocks)]
    if flip_expected:
        want[-1][0, 0] ^= 1
    return sum(int((g != w).sum()) for g, w in zip(got, want)), span


def rtl_schedule(D, M, K, N):
    """和 rtl-scale/matmul_t1.c 相同的順序：逐塊 weight，每塊算 M 列 A；兩塊之間至少 D cycles，最後一塊至少 4 cycles。"""
    rng = np.random.default_rng(1)
    up = lambda x: -(-x // D)
    A, B = np.zeros((up(M) * D, up(K) * D), int), np.zeros((up(K) * D, up(N) * D), int)
    A[:M, :K], B[:K, :N] = rng.integers(-128, 128, (M, K)), rng.integers(-128, 128, (K, N))
    jobs = [(i, j, k) for j in range(up(N)) for k in range(up(K)) for i in range(up(M))]
    rows = lambda i: min(M - i * D, D)
    cut = lambda x: slice(x * D, x * D + D)
    blocks = [B[cut(k), cut(j)] for i, j, k in jobs]
    inputs = [A[i * D:i * D + rows(i), cut(k)] for i, j, k in jobs]
    T = [D] * (len(jobs) - 1) + [max(rows(jobs[-1][0]), 4)]
    got, span = multiply(blocks, inputs, D, T, D)
    C = np.zeros((up(M) * D, up(N) * D), int)
    for (i, j, k), g in zip(jobs, got):
        C[i * D:i * D + len(g), cut(j)] += g            # accumulator
    return int((C[:M, :N] != (A @ B)[:M, :N]).sum()), span


def tests():
    out = []

    def add(test, D, W, layout, interval, second, expected, wrong, note, ok=True):
        result = "correct" if wrong == 0 and ok else "wrong"
        out.append(dict(zip(FIELDS, [test, D, W, layout, interval, second, expected, result, wrong, note,
                                     "PASS" if result == expected else "FAIL"])))

    # 1. W = 1 和 RTL 的量測對照。RTL 由「開始收 A」到「最後一次寫 accumulator」，比模型多 5 cycles（陣列外的 pipeline）
    offsets = set()
    for r in csv.DictReader(FIRST_LOAD.open()):
        D = int(r["array"].split("x")[0])
        wrong, span = rtl_schedule(D, *(int(r[k]) for k in "MKN"))
        rtl = int(r["pre_to_lastacc_cycles"]) - int(r["a_in_cycles"])
        offsets.add(rtl - span)
        add("rtl_timing", D, 1, "single", D, "", "correct", wrong,
            f"{r['M']}x{r['K']}x{r['N']}：RTL {rtl} cycles，模型 {span}，差 {rtl - span}", ok=len(offsets) == 1)

    for D in (8, 16, 32):
        H = D // 2
        for W, layout, L in ((1, "single", D), (2, "halves", H), (2, "evenodd", H)):
            kind = "halves" if W == 1 else layout
            # 2. 掃過每一種間隔：只有不短於 D/W 才對
            for T in range(1, D + 3):
                wrong, span = trial(D, W, T, kind, seed=T)
                add("interval", D, W, layout, T, "" if W == 1 else (H if layout == "halves" else 0),
                    "correct" if T >= L else "wrong", wrong, f"第一次載入 {L} cycles")
                if T >= L:
                    # 3. 結果延遲：一列 A 進去到結果出來固定是 2D - 1 cycles，和 W、接法、間隔都無關
                    want = (6 - 1) * T + min(T, D) - 1 + 2 * D - 1
                    add("latency", D, W, layout, T, "", "correct", 0, f"6 塊：預期 {want} cycles，模型 {span}", ok=span == want)
            # 4. 輸入有中斷時也要對；入口的延遲是固定的 cycles（像 ShiftRegister），不看 valid
            wrong, _ = trial(D, W, L, kind, seed=99, bubbles=True)
            add("bubbles", D, W, layout, L, "", "correct", wrong, "隨機 30% 的 cycles 沒有輸入")
            # 5. 只給 D/W - 1 cycles 做第一次載入
            wrong, _ = trial(D, W, D, kind, first=L - 1, seed=5)
            add("first_load_short", D, W, layout, D, "", "wrong", wrong, f"第一次載入只給 {L - 1} cycles")
        # 6. 掃過下半部的每一種延遲：只有 D/2 才對
        for s in range(0, D + 1):
            wrong, _ = trial(D, 2, H, second=s, seed=s)
            add("second_delay", D, 2, "halves", H, s, "correct" if s == H else "wrong", wrong, "")
        # 7. 植入的錯誤
        for note, layout, T, kw in (("上下兩半的 weight 接反", "halves", H, dict(swap=True)),
                                    ("間隔是 D，weight 排在前 D/2 cycles 而不是後 D/2", "halves", D, dict(align="start")),
                                    ("下半部入口沒有逐行的斜向延遲", "halves", H, dict(skew_d=False)),
                                    ("奇數列入口多延後 1 cycle", "evenodd", H, dict(second=1)),
                                    ("期望值改錯 1 bit，checker 要抓到", "halves", H, dict(flip_expected=True))):
            wrong, _ = trial(D, 2, T, layout, seed=7, **kw)
            add("negative", D, 2, layout, T, "", "wrong", wrong, note)
    # 8. 目標大小
    for W, T in ((1, 128), (2, 64), (2, 63), (2, 128)):
        wrong, span = trial(128, W, T, count=4, seed=3)
        add("interval", 128, W, "single" if W == 1 else "halves", T, "" if W == 1 else 64,
            "correct" if T >= 128 // W else "wrong", wrong, f"第一次載入 {128 // W} cycles")
    return out


UNKNOWN = 1 << 30                                        # Verilog 輸出 x 或 z：一定算錯


def verilog(name, trace, D, second):
    """用 Icarus Verilog 跑 Mesh.sv，回傳每個 cycle 的（最下面一列的輸出, valid）。second：第 D/2 列改接新的 weight 入口。"""
    top = WORK / name
    top.mkdir(parents=True, exist_ok=True)
    source = (MESH / "Mesh.sv").read_text()
    if second:                                            # 第 D/2 列的 in_d 原本接上一列的 out_c（20 bits，由 8 bits 正負號延伸）
        source, n = re.subn(rf"<= _mesh_{D // 2 - 1}_(\d+)_io_out_c_0;", lambda m: f"<= {{{{12{{d2_{m[1]}[7]}}}}, d2_{m[1]}}};", source)
        source, k = re.subn(r"module Mesh\(", "module Mesh(" + "".join(f"input [7:0] d2_{i}, " for i in range(D)), source)
        assert (n, k) == (D, 1), (n, k)
    (top / "Mesh.sv").write_text(source)
    u = lambda x, bits: int(x) & ((1 << bits) - 1)
    with (top / "stim.hex").open("w") as f:
        for ta, ports, tv, tp in trace:
            word = 0
            for i in range(D):
                word |= u(ta[i], 8) << (8 * i) | u(ports[0][i], 8) << (128 + 8 * i) | u(ports[-1][i], 8) << (256 + 8 * i) | int(tv[i]) << (384 + i) | int(tp[i]) << (400 + i)
            f.write(f"{word:0104x}\n")
    pins = [".clock(clock)", ".reset(1'b0)", ".io_out_valid_0_0(v)"]
    for i in range(D):
        pins += [f".io_in_a_{i}_0(s[{8 * i}+:8])", f".io_in_d_{i}_0(s[{128 + 8 * i}+:8])", f".io_in_b_{i}_0(8'd0)",
                 f".io_in_valid_{i}_0(s[{384 + i}])", f".io_in_control_{i}_0_propagate(s[{400 + i}])",
                 f".io_in_control_{i}_0_dataflow(1'b1)", f".io_in_control_{i}_0_shift(5'd0)", f".io_in_id_{i}_0(3'd0)",
                 f".io_in_last_{i}_0(1'b0)", f".io_out_b_{i}_0(o[{20 * i}+:20])"] + ([f".d2_{i}(s[{256 + 8 * i}+:8])"] if second else [])
    (top / "tb.v").write_text(f"""module tb;
  reg clock = 0; reg [415:0] mem [0:{len(trace) - 1}]; reg [415:0] s = 0; wire [319:0] o; wire v; integer t;
  Mesh dut({', '.join(pins)});
  initial begin
    $readmemh("{top / 'stim.hex'}", mem);
    for (t = 0; t < {len(trace)}; t = t + 1) begin
      s = mem[t]; #1 $display("%b %h", v, o); #1 clock = 1; #1 clock = 0; #1;
    end
  end
endmodule
""")
    files = [top / "Mesh.sv"] + [MESH / f"{m}.sv" for m in ("Tile", "PE_256", "MacUnit")]
    subprocess.run(["iverilog", "-g2012", "-DSYNTHESIS", "-o", top / "tb", top / "tb.v", *files], check=True, capture_output=True)
    lines = [x.split() for x in subprocess.run(["vvp", top / "tb"], check=True, capture_output=True, text=True).stdout.splitlines()]
    lines = [x for x in lines if len(x) == 2 and len(x[1]) == 80]
    assert len(lines) == len(trace), (len(lines), len(trace))

    def number(x):
        return UNKNOWN if set(x) & set("xXzZ") else (int(x, 16) ^ (1 << 19)) - (1 << 19)
    return [(np.array([number(h[80 - 5 * (c + 1):80 - 5 * c]) for c in range(D)]), v == "1") for v, h in lines]


def rtl():
    """和真正的 Mesh.sv（16x16）比對。W = 1：逐 cycle 比最下面一列的輸出。W = 2：複製一份，只改一列的接線，比矩陣相乘的結果。"""
    D, bad = 16, 0

    def result(ok, what):
        nonlocal bad
        bad += not ok
        print("PASS" if ok else "FAIL", what)

    rng = np.random.default_rng(2)
    n, T = 12, D
    steps = (n + 1) * T
    a = rng.integers(-128, 128, (steps, D))
    d = rng.integers(-128, 128, (steps, D))
    valid = rng.random(steps) > 0.2
    seen = np.cumsum(valid)
    prop = ((seen - valid) // D) % 2                      # 每收滿 D 列就切換
    trace = []
    outs = simulate(a, [d], valid, prop, D, "halves", [0], trace=trace)
    real = verilog("w1", trace, D, False)

    def compare(shift):
        same = wrong = 0
        for t, (row, v, _) in enumerate(outs):
            if t + shift >= len(real) or t < 3 * D + 2 * T:       # 前兩塊的 weight 是開機亂數，不比
                continue
            for c in np.flatnonzero(v):
                same, wrong = (same + 1, wrong) if real[t + shift][0][c] == row[c] else (same, wrong + 1)
        return same, wrong

    same, wrong = compare(1)                              # Mesh 輸出多一級暫存器（mesh_output_delay = 1，Mesh.scala 122 行）
    result(same > 1000 and wrong == 0, f"W = 1：{same} 個輸出和模型逐 cycle 相同，{wrong} 個不同")
    late = compare(2)[1]
    result(late > 0, f"W = 1，negative test：故意晚 1 cycle 比，{late} 個不同")

    count = 0

    def mesh(trace, outs):
        """Verilog 的輸出晚一級，配上模型的 valid 與 tag 來認出是哪一列；第 0 行另外核對 Verilog 自己的 valid。"""
        nonlocal count
        count += 1
        real = verilog(f"w2_{count}", trace, D, True)
        real = real[1:] + real[-1:]
        assert all(v[0] == w for (_, v, _), (_, w) in zip(outs[:-1], real)), "valid 和模型不同"
        return [(row, v, tag) for (_, v, tag), (row, _) in zip(outs, real)]

    H = D // 2
    cases = [(f"間隔 {T}", T >= H, dict(interval=T)) for T in (H - 2, H - 1, H, H + 1, 12, D)]
    cases += [(f"間隔 {T}，隨機 30% 的 cycles 沒有輸入", T >= H, dict(interval=T, bubbles=True)) for T in (H - 1, H, D)]
    cases += [(f"間隔 {H}，下半部延遲 {s}", s == H, dict(interval=H, second=s)) for s in (0, H - 1, H, H + 1, D)]
    cases += [(f"間隔 {D}，第一次載入 {k} cycles", k >= H, dict(interval=D, first=k)) for k in (H - 1, H)]
    cases += [("上下兩半的 weight 接反", False, dict(interval=H, swap=True)), ("期望值改錯 1 bit", False, dict(interval=H, flip_expected=True))]
    for what, right, kw in cases:
        kw = dict(kw)
        interval = kw.pop("interval")
        wrong, span = trial(D, 2, interval, seed=11, mesh=mesh, **kw)
        model, _ = trial(D, 2, interval, seed=11, **kw)
        # span 用模型的 tag 算，所以由「結果正確」確認 Verilog 在同一個 cycle 輸出
        result((wrong == 0) == right and (model == 0) == right, f"W = 2，{what}：預期{'正確' if right else '算錯'}，Verilog 錯 {wrong} 個，模型錯 {model} 個")
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


def main():
    if sys.argv[1:] == ["rtl"]:
        return rtl()
    rows = tests()
    bad = [r for r in rows if r["checker"] != "PASS"]
    for r in bad:
        print(r)
    if "--check" in sys.argv:
        old = list(csv.DictReader(OUT.open()))
        if old != [{k: str(v) for k, v in r.items()} for r in rows]:
            print("FAIL：和 split_load.csv 不同")
            return 1
    elif not bad:
        with OUT.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for name in dict.fromkeys(r["test"] for r in rows):
        some = [r for r in rows if r["test"] == name]
        print(f"{name}: {sum(r['checker'] == 'PASS' for r in some)}/{len(some)} PASS"
              f"（預期算錯 {sum(r['expected'] == 'wrong' for r in some)}）")
    print("FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
