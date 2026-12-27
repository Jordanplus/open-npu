#!/usr/bin/env python3
"""P5b 的案例：輸入資料、期望值、位址排列、搬運量與位址集合的手算值，以及切塊與 20-bit 累加的檢查。不讀 log、不呼叫模擬器。

用法（用 .work/p4d/onnxim/venv/bin/python）：
  cases.py list [組]            印出每個案例的切塊、方塊數、下限、搬運量
  cases.py build <組> [案例...]  產生 .work/p5b/cases/<組>/ 的 .bin、.out.bin、.h、.layout.json（格式見 docs/data-structures.md §8.6）
  cases.py verify <組> <案例...>  核對編好的 ELF：資料區的內容、符號的位址（sw/build.sh 會呼叫）
  cases.py selftest             檢查規則的測試：不合規則的切塊、會溢位的資料都要被擋下
組：q16 是 4 個 16x16（步驟 1 的縮小版），o64、q64 是 1 個、4 個 64x64（正式版）。形狀見 project-plan.md §3.6「工作負載」。
名稱加 _pad 的三組只有 B、C：輸入矩陣 A 每列多留 64 bytes（§3.7），其餘和沒有 _pad 的相同。
名稱加 _cha、_chb 的是第三版的兩種排法（§3.9）：B 的內容和 _pad 相同，weight 每列隔 1,024 bytes，4 個陣列錯開記憶體通道。另有只載入的 AS、ASCHK（4 個陣列每 64 bytes 交錯，各用 4 個通道）；
  16x16 再加 int32 載入的 AIS、AISCHK（同 AS）與 AIW、AIWCHK（照 64x64 的 weight 排，一列 7 個 mvin）。
環境變數 P5B_CASES_DIR、P5B_ELF_DIR 可以把產物改放別處。
"""
import hashlib, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".work/p5b"
CASES, ELF = (Path(os.environ.get(k, WORK / d)).resolve() for k, d in (("P5B_CASES_DIR", "cases"), ("P5B_ELF_DIR", "elf")))
BASE, DATA = 0x80000000, 0x01000000          # DRAM 起點；資料區相對於它的位置
REPS, USERS, HEADS, LINE = 3, 4, 8, 64       # LINE：匯流排一次 64 bytes
up = lambda a, b: -(-a // b)

GROUPS = {"q16": (16, 4), "o64": (64, 1), "q64": (64, 4)}        # 陣列邊長、陣列數
GROUPS.update({f"{g}_pad": x for g, x in GROUPS.items()})
GROUPS.update({f"{g}_{s}": GROUPS[g] for s in ("cha", "chb") for g in ("q16", "o64", "q64")})
scheme = lambda group: group[-1] if group[-4:-1] == "_ch" else ""      # 第三版的排法：a、b；其他組是空的
ROUND, SHIFT, BANKS = 16 * LINE, 24 * 1024, 256 * 1024       # 通道是位址 [9:6]，隔 1,024 bytes 回到同一個通道；各段再錯開 24 KiB，換到別的 bank；256 KiB 是通道與 bank 的一輪
PAD = 64                                     # _pad 的組：A 每列之後多留幾個 bytes。填 0xA5，不會被讀
MATMUL = {16: {"B": ((8, 1024, 128), (8, 64, 128)), "C": ((32, 640, 128), (32, 128, 64))},        # (M, K, N)、切塊
          64: {"B": ((32, 4096, 448), (32, 256, 448)), "C": ((128, 2560, 512), (128, 512, 256))}}
ATTENTION = {16: (4, 64, 256, 128), 64: (4, 128, 1024, 512)}     # query 列數、head 寬、context、context 每塊
MVINS = {"A": 256, "AI": 1024, "ACHK": 256, "AICHK": 1024, "AS": 256, "ASCHK": 256, "AIS": 1024, "AISCHK": 1024, "AIW": 1008, "AIWCHK": 1008}       # 每個 mvin 是 D 列 x 64 bytes
T1 = {16: ((16, 16, 16), (32, 32, 32), (64, 64, 64), (64, 256, 64)), 64: ((64, 64, 64), (128, 128, 128), (128, 1024, 64))}


def names(group):
    dim, harts = GROUPS[group]
    if group.endswith("_pad"): return ["B", "C"]
    if scheme(group): return ["B"] + (["AS", "ASCHK"] + (["AIS", "AISCHK", "AIW", "AIWCHK"] if dim == 16 else []) if harts == 4 else [])
    return ["A", "ACHK", "B", "C"] + (["AI", "AICHK"] if dim == 16 else []) + (["D2", "D1", "D0"] if harts == 4 else []) \
        + (["T_" + "x".join(map(str, s)) for s in T1[dim]] if group != "q64" else [])


# ---------- 容量與 bank 規則（§3.6「切塊的兩個限制」） ----------
def limits(dim):
    """由硬體容量算：LoopMatmul 同時保留兩塊，一塊用一半；A 與 weight 各不超過 1 個 bank。方塊是 D 列。"""
    spad_rows, acc_rows = dim * dim * 128 // dim, dim * dim * 64 // (4 * dim)      # 64x64 是 512／256 KiB，16x16 是它的 1/16
    return dict(spad=spad_rows // 2 // dim, acc=acc_rows // 2 // dim, act=spad_rows // 4 // dim, weight=spad_rows // 4 // dim)


def blocks(tile, dim):
    m, k, n = (up(x, dim) for x in tile)
    return dict(spad=m * k + k * n, acc=m * n, act=m * k, weight=k * n)


def check_tile(tile, dim):
    b, most = blocks(tile, dim), limits(dim)
    bad = {k: (v, most[k]) for k, v in b.items() if v > most[k]}
    if bad: raise ValueError(f"切塊 {tile} 不符合容量或 bank 規則（方塊數, 上限）：{bad}")
    return b


# ---------- 期望值 ----------
def data(*key, shape):
    """固定的均勻亂數 INT8。用雜湊函式產生，不受 numpy 版本影響；每個 tensor 的名稱不同，資料就不同。"""
    n = int(np.prod(shape))
    return np.frombuffer(hashlib.shake_256(("P5B " + " ".join(map(str, key))).encode()).digest(n), np.int8).reshape(shape)


def matmul(a, w, dim):
    """整數矩陣乘法，並確認陣列內 20-bit 的累加不會溢位：陣列一次加總 D 個乘積，過程中的每一個部分和都要放得下。"""
    out = np.zeros((a.shape[0], w.shape[1]), np.int64)
    for k in range(0, a.shape[1], dim):
        x, y = a[:, k:k + dim].astype(np.float64), w[k:k + dim].astype(np.float64)
        if (np.abs(x) @ np.abs(y)).max() >= 2 ** 19:             # 絕對值的和放得下，部分和就一定放得下；放不下才逐一算
            peak = np.zeros_like(out)
            for i in range(x.shape[1]): peak = peak + np.outer(x[:, i], y[i]).astype(np.int64); overflow(peak)
        out += (x @ y).astype(np.int64)
    if np.abs(out).max() >= 2 ** 24: raise ValueError("總和超過 2^24，轉成 float32 時會先捨入一次")
    return out


def overflow(s):
    if s.max() >= 2 ** 19 or s.min() < -2 ** 19: raise ValueError("陣列內的部分和超過 20 bits")


def scaled(x, spread):
    """accumulator 寫回時的縮放：乘 2 的負次方，四捨六入五取偶，再限制在 INT8。spread 是估計的標準差，讓輸出散布在整個範圍；回傳值與倍率。"""
    shift = max(0, round(np.log2(spread / 48)))
    y = np.clip(np.rint(x / 2.0 ** shift), -128, 127).astype(np.int8)
    if y.std() < 20 or (np.abs(x / 2.0 ** shift) > 127).mean() > 0.1: raise ValueError("輸出的值太集中或太多超出 INT8，比對不容易抓到錯誤")
    return y, 2.0 ** -shift


SIGMA = 73.9                                 # 均勻 INT8 的標準差


# ---------- 位址排列 ----------
class Layout:
    """資料區。規則同 ONNXim 的 allocate_address()（Common.cc）：起點對齊 256 bytes，每個 tensor 之後空 1～256 bytes 到下一個 256 的倍數。"""
    def __init__(self): self.next, self.tensors, self.bytes = 0, [], {}

    def add(self, name, array, role, content, stride):
        raw = content.tobytes()
        t = dict(name=name, array=array, role=role, off=DATA + self.next, bytes=len(raw), stride=stride)
        self.tensors.append(t); self.bytes[name] = raw
        self.skip(len(raw))
        return t

    def skip(self, size): self.next += size; self.next += 256 - self.next % 256

    def spread(self, name, array, role, content, stride, off):
        """一列一列分開放，中間留給別的陣列或空著：從 off 開始，每列 width bytes，相鄰兩列隔 stride。tensor 的 bytes 是第一個到最後一個 byte 的距離。"""
        rows, width = content.shape; t = dict(name=name, array=array, role=role, off=DATA + off, bytes=(rows - 1) * stride + width, stride=stride, width=width)
        self.tensors.append(t); self.bytes[name] = content.tobytes()
        return t

    def __getitem__(self, name): return next(t for t in self.tensors if t["name"] == name)


def piece(t, off=0, size=None, times=1): return dict(off=t["off"] + off, bytes=t["bytes"] if size is None else size, times=times)
def rows_of(t, width, times=1): return dict(off=t["off"], bytes=up(t["bytes"], t["stride"]) * width, times=times, rows=up(t["bytes"], t["stride"]), stride=t["stride"])      # 每列只讀前面 width bytes；bytes 只算真的讀的
def spans(r):
    """一筆讀取是哪幾段連續的位址：[(起點, bytes)]。有 rows 的一列一段，相鄰兩列隔 stride。"""
    n = r.get("rows", 1); return [(r["off"] + i * r.get("stride", 0), r["bytes"] // n) for i in range(n)]
def written(t, off=0, size=None, after=False):
    size = t["bytes"] if size is None else size
    return dict(off=t["off"] + off, bytes=size, rows=size // t["stride"], stride=t["stride"], after_end=after)      # bytes 是全部，每列剛好寫滿 stride


def weight_at(ch, h, size):
    """第三版：第 h 個陣列的 weight 相對於資料區開頭的位置，size 是一段的 bytes。一列放在 8 個通道的位置裡，陣列之間錯開 4 個通道。a：一個陣列一段；b：陣列 0、2 共用第一段，1、3 共用第二段，剛好填進對方空著的一半。"""
    return (h if ch == "a" else h % 2) * (up(size, BANKS) * BANKS + SHIFT) + 4 * LINE * h


def c_array(name, tensors): return f"static const uint32_t {name}[] = {{{', '.join(hex(t['off'] - DATA) for t in tensors)}}};\n"


# ---------- 各種案例。回傳 (Layout, 每個陣列的讀, 寫, layout.json 的其他欄位, 標頭檔的內容, 最後一塊輸出) ----------
def load_case(case, dim, harts, ch=""):
    acc, whole = case.startswith("AI"), case.endswith("CHK")
    n, L = MVINS[case] * dim * LINE, Layout()
    if acc and dim != 16: raise ValueError("int32 一列只有在 16x16 時是 64 bytes")
    full = dim * dim * (64 if acc else 128)                      # accumulator 或 scratchpad 的 bytes
    src = [data(case[:2].rstrip("CS"), dim, h, shape=(n // LINE, LINE)) for h in range(harts)]
    if ch:                                                       # AS、AIS：一列 1 個 mvin，4 個陣列交錯；AIW：一列 7 個 mvin，位置同 64x64 的 weight
        across, stride = (7, ROUND) if case.startswith("AIW") else (1, harts * LINE)
        rows = [x.reshape(-1, across, dim, LINE).swapaxes(1, 2).reshape(-1, across * LINE) for x in src]
        I = [L.spread(f"IN{h}", h, "load", rows[h], stride, weight_at(ch, h, len(rows[h]) * stride) if across > 1 else h * LINE) for h in range(harts)]
        L.skip(max(t["off"] + t["bytes"] for t in I) - DATA)
    else: I = [L.add(f"IN{h}", h, "load", src[h], LINE) for h in range(harts)]
    O = [L.add(f"O{h}", h, "out", src[h] if whole else src[h][-full // LINE:], LINE) for h in range(harts)]
    width = 4 * dim if acc else dim                              # 一列幾個 bytes
    info = dict(shape=None, tiles=None, array_min_cycles=0, dma_min_cycles=up(n, LINE), dma_min_cycles_rows=n // width)
    head = f"#define CASE_KIND 'A'\n#define MVINS {MVINS[case]}\n#define BLOCKS MVINS\n#define TO_ACC {int(acc)}\n#define CHECK_ALL {int(whole)}\n" + (f"#define IN_STRIDE {stride}\n#define IN_COLS {across}\n" if ch else "") + c_array("IN", I) + c_array("OUT", O)
    return L, [[rows_of(t, t["width"]) if ch else piece(t)] for t in I], [[written(t, after=not whole)] for t in O], info, head, None


def array_min(shape, tile, dim):
    """陣列下限：一塊 weight 最少佔 D cycles（A 不滿 D 列也一樣）。"""
    M, K, N = shape
    return sum(up(min(tile[0], M - m), dim) for m in range(0, M, tile[0])) * up(K, dim) * up(N, dim) * dim


def matmul_case(case, dim, harts, pad=0, ch=""):
    """pad：A 每列之後多留幾個 bytes。A 的 tensor 連最後一列後面的也算在內。ch：第三版的排法；1 個陣列時用 4 個陣列裡陣列 0 的位址，所以別的陣列的位置也要空出來。"""
    (M, K, N), tile = MATMUL[dim][case]; TM, TK, TN = tile
    check_tile(tile, dim); assert TM == M and K % TK == 0 and N % TN == 0 and TK % LINE == 0 and TN % LINE == 0
    A = [data(case, dim, "A", h, shape=(M, K)) for h in range(harts)]
    W = [data(case, dim, "W", h, shape=(K, N)) for h in range(harts)]
    L = Layout()
    packed = lambda w: np.concatenate([w[k:k + TK, n:n + TN].ravel() for n in range(0, N, TN) for k in range(0, K, TK)])      # 依切塊連續存放，先切 N 再切 K
    if ch:
        rows, at = K * N // TN, [weight_at(ch, h, K * N // TN * ROUND) for h in range(USERS)]
        tw = [L.spread(f"W{h}", h, "weight", packed(W[h]).reshape(rows, TN), ROUND, at[h]) for h in range(harts)]
        first, step = up(max(at) + rows * ROUND, ROUND) * ROUND, up(M * (K + pad), ROUND) * ROUND + 4 * LINE      # A 也錯開 4 個通道
    else: tw = [L.add(f"W{h}", h, "weight", packed(W[h]), TN) for h in range(harts)]
    ta = []
    for h in range(USERS if ch else harts):
        if ch: L.next = first + h * step
        if h < harts: ta.append(L.add(f"A{h}", h, "act", np.pad(A[h], ((0, 0), (0, pad)), constant_values=0xA5 - 256), K + pad))
        else: L.skip(M * (K + pad))
    O, scale = zip(*(scaled(matmul(A[h], W[h], dim), SIGMA ** 2 * K ** 0.5) for h in range(harts)))
    to = [L.add(f"O{h}", h, "out", O[h], N) for h in range(harts)]
    reads = [[rows_of(ta[h], K, N // TN) if pad else piece(ta[h], times=N // TN), rows_of(tw[h], TN) if ch else piece(tw[h])] for h in range(harts)]
    info = dict(shape=[M, K, N], tiles=[list(tile)], array_min_cycles=array_min((M, K, N), tile, dim),
                onnxim={f"h{h}": {"100": ta[h]["off"], "101": tw[h]["off"], "200": to[h]["off"], **({"100_stride": K + pad} if pad else {}), **({"101_stride": ROUND} if ch else {})} for h in range(harts)})
    head = "#define CASE_KIND 'B'\n" + "".join(f"#define {k} {v}\n" for k, v in dict(M=M, K=K, N=N, TK=TK, TN=TN, BLOCKS=(K // TK) * (N // TN), SCALE=f"{scale[0]!r}f").items()) \
        + (f"#define A_STRIDE {K + pad}\n" if pad else "") + (f"#define W_STRIDE {ROUND}\n" if ch else "") + c_array("ACT", ta) + c_array("WEIGHT", tw) + c_array("OUT", to)
    return L, reads, [[written(t)] for t in to], info, head, (to[-1]["off"] + N - TN, N, O[-1][:, N - TN:])


def attention_case(case, dim, harts):
    Q, DK, S, TS = ATTENTION[dim]; tiles = [(Q, DK, TS), (Q, TS, DK)]      # 第一段切 N、第二段切 K，都是 context
    for t in tiles: check_tile(t, dim)
    assert harts == USERS and S % TS == 0 and DK % LINE == 0 and TS % LINE == 0
    q, k, v = ([data("D", dim, x, u, shape=(HEADS, r, DK)) for u in range(USERS)] for x, r in (("Q", Q), ("K", S), ("V", S)))     # K 是 context x head 寬
    s, o, L = [], [], Layout()
    for u in range(USERS):
        x, s_scale = scaled(np.stack([matmul(q[u][i], k[u][i].T, dim) for i in range(HEADS)]), SIGMA ** 2 * DK ** 0.5)
        y, o_scale = scaled(np.stack([matmul(x[i], v[u][i], dim) for i in range(HEADS)]), SIGMA ** 3 * DK ** 0.5 * s_scale * S ** 0.5)
        s.append(x); o.append(y)
    kt = [np.concatenate([k[u][i, c:c + TS].T.ravel() for i in range(HEADS) for c in range(0, S, TS)]) for u in range(USERS)]     # 每塊存成 head 寬 x TS
    for u in range(USERS): L.add(f"K{u}", u, "weight", kt[u], TS); L.add(f"V{u}", u, "weight", v[u], DK)
    for u in range(USERS): L.add(f"Q{u}", u, "act", q[u], DK)
    for u in range(USERS): L.add(f"O{u}", u, "out", o[u], DK)
    for u in range(USERS): L.add(f"S{u}", u, "s", s[u], S)
    reads, writes = [[] for _ in range(harts)], [[] for _ in range(harts)]
    n = HEADS // harts                                           # D1：4 個陣列合做一個使用者，每個陣列 n 個 head。D2、D0：一個陣列一個使用者
    for h, u, first, heads in [(h, u, h * n, n) for h in range(harts) for u in range(USERS)] if case == "D1" else [(h, h, 0, HEADS) for h in range(harts)]:
        for name, size, times in ((f"K{u}", S * DK, 1), (f"V{u}", S * DK, 1), (f"Q{u}", Q * DK, S // TS), (f"S{u}", Q * S, 1)):
            reads[h].append(piece(L[name], first * size, heads * size, times))
        for name, size in ((f"O{u}", Q * DK), (f"S{u}", Q * S)): writes[h].append(written(L[name], first * size, heads * size))
    stage = array_min((Q, DK, S), tiles[0], dim) + array_min((Q, S, DK), tiles[1], dim)
    info = dict(shape=[Q, DK, S], tiles=[list(t) for t in tiles], heads=HEADS, array_min_cycles=stage * HEADS,
                onnxim={f"u{u}": {"100": L[f"Q{u}"]["off"], "101": L[f"K{u}"]["off"], "102": L[f"V{u}"]["off"], "200": L[f"O{u}"]["off"]} for u in range(USERS)})
    head = f"#define CASE_KIND 'D'\n#define ORDER {case[1]}\n" + "".join(f"#define {a} {b}\n" for a, b in dict(
        Q=Q, DK=DK, CTX=S, TS=TS, HEADS=HEADS, BLOCKS=2 * HEADS * (S // TS), S_SCALE=f"{s_scale!r}f", O_SCALE=f"{o_scale!r}f").items()) \
        + "".join(c_array(c, [L[f"{x}{u}"] for u in range(USERS)]) for c, x in (("QUERY", "Q"), ("KEY", "K"), ("VALUE", "V"), ("LOGIT", "S"), ("OUT", "O")))
    last = L[f"O{USERS - 1}"]
    return L, reads, writes, info, head, (last["off"] + (HEADS - 1) * Q * DK, DK, o[-1][-1])


def make(group, case):
    """回傳要寫的檔案 {檔名: bytes 或 str} 與 layout。"""
    (dim, harts), ch = GROUPS[group], scheme(group)
    if ch and case not in names(group): raise ValueError(f"{group} 沒有 {case}")
    extra = dict(pad=PAD) if group.endswith("_pad") else dict(ch=ch, **({} if case[0] == "A" else dict(pad=PAD))) if ch else {}
    L, reads, writes, info, head, last = (load_case if case[0] == "A" else attention_case if case[0] == "D" else matmul_case)(case, dim, harts, **extra)
    outs = [t for t in L.tensors if t["role"] in ("out", "s")]
    start, end = outs[0]["off"], outs[-1]["off"] + outs[-1]["bytes"]
    sync = up(end, 4096) * 4096
    image = np.full(sync + 4096 - DATA, 0xA5 if ch else 0, np.uint8); image[start - DATA:] = 0xA5      # 輸出區先填滿 0xA5，沒寫到的 byte 看得出來
    gold = np.full(end - start, 0xA5, np.uint8)
    for t in L.tensors:
        x = np.frombuffer(L.bytes[t["name"]], np.uint8)
        if t in outs: gold[t["off"] - start:][:t["bytes"]] = x
        elif "width" in t:
            for i, row in enumerate(x.reshape(-1, t["width"])): image[t["off"] - DATA + i * t["stride"]:][:t["width"]] = row
        else: image[t["off"] - DATA:][:t["bytes"]] = x
    L.tensors.append(dict(name="SYNC", array=-1, role="sync", off=sync, bytes=LINE * harts, stride=LINE))
    arrays = [dict(reads=r, writes=w, read_bytes=sum(x["bytes"] * x["times"] for x in r), write_bytes=sum(x["bytes"] for x in w)) for r, w in zip(reads, writes)]
    a = arrays[0]
    info.setdefault("dma_min_cycles", up(a["read_bytes"] + a["write_bytes"], LINE)); info.setdefault("dma_min_cycles_rows", a["read_bytes"] // dim)
    layout = dict(case=case, dim=dim, harts=harts, reps=REPS, out_off=start, out_bytes=end - start, sync_off=sync, **info, tensors=L.tensors, arrays=arrays)
    layout.setdefault("onnxim", {}); check_layout(layout)
    head = f"// 由 cases.py 產生。位置都相對於 p5b_data_start\n#define CASE_NAME \"{case}\"\n#define REPS {REPS}\n#define OUT_OFF {start - DATA}\n#define OUT_BYTES {end - start}\n#define SYNC_OFF {sync - DATA}\n" + head
    files = {f"{case}.bin": image.tobytes(), f"{case}.out.bin": gold.tobytes()}
    if last:
        off, stride, content = last
        head += f"#define LAST_OFF {off - DATA}\n#define LAST_STRIDE {stride}\n#define LAST_ROWS {content.shape[0]}\n#define LAST_COLS {content.shape[1]}\n"
        files[f"{case}.last.bin"] = content.tobytes()
    files[f"{case}.h"] = head; files[f"{case}.layout.json"] = json.dumps(layout, indent=1) + "\n"
    return files, layout


def held(t): return spans(rows_of(t, t["width"])) if "width" in t else [(t["off"], t["bytes"])]      # 這個 tensor 真的佔哪幾段
def disjoint(parts): p = sorted(parts); return all(sum(a) <= b[0] for a, b in zip(p, p[1:]))


def check_layout(l):
    """不看怎麼排出來的，只檢查結果：對齊、不重疊、順序遞增、讀的範圍都是輸入（或 S）、輸出剛好被寫一次。一列一列分開放的 tensor（有 width）可以互相交錯，但任何兩段都不可以重疊。"""
    ts = l["tensors"]; plain = [t for t in ts if "width" not in t]
    if len(plain) < len(ts):
        assert disjoint(x for t in ts for x in held(t)), "兩個 tensor 重疊"
        assert all(o % LINE == 0 and n % LINE == 0 for t in ts if "width" in t for o, n in held(t)) and max(t["off"] + t["bytes"] for t in ts if "width" in t) <= plain[0]["off"], "分開放的 tensor 沒有對齊，或不在最前面"
    for t, u in zip(plain, plain[1:] + [dict(off=t_end(l))]):
        assert t["off"] % 256 == 0 and t["off"] + t["bytes"] <= u["off"], (t, u)
    count = np.zeros(l["out_bytes"], np.uint8)
    for a in l["arrays"]:
        for r in a["reads"]:
            t = next(t for t in ts if (t["off"] == r["off"] if "width" in t else t["off"] <= r["off"] < t["off"] + t["bytes"])); s = spans(r)
            assert sum(s[-1]) <= t["off"] + t["bytes"] and r.get("stride", t["stride"]) == t["stride"], r
            if "width" in t: assert s == held(t), f"要剛好讀每一列有資料的部分：{r}"
            else: assert "rows" not in r or [r["rows"], s[0][1]] == l["shape"][:2], f"A 要讀 M 列、每列 K bytes：{r}"
            assert t["role"] in ("act", "weight", "load", "s") and all(o % LINE == 0 and n % LINE == 0 for o, n in s) and sum(n for _, n in s) == r["bytes"], r
        for w in a["writes"]:
            assert w["off"] % LINE == 0 and w["stride"] % LINE == 0 and w["rows"] * w["stride"] == w["bytes"], w
            count[w["off"] - l["out_off"]:][:w["bytes"]] += 1
    want = np.zeros_like(count)
    for t in ts:
        if t["role"] in ("out", "s"): want[t["off"] - l["out_off"]:][:t["bytes"]] = 1
    assert (count == want).all(), "輸出區的每個 byte 要剛好由一個陣列寫一次"
    for a, b in ((x["reads"], y["reads"]) for i, x in enumerate(l["arrays"]) for y in l["arrays"][i + 1:]):
        assert all(sum(spans(r)[-1]) <= s["off"] or sum(spans(s)[-1]) <= r["off"] or disjoint(spans(r) + spans(s)) for r in a for s in b), "兩個陣列讀到同一份資料"


def t_end(l): return l["sync_off"] + 4096


def make_t1(group, case, out):
    """T：用 P3 的 gen_data.py 產生和 P5a 相同的資料。A、B、gold 分開給 matmul_t1.c，<案例>.bin 是三個接起來，給執行腳本算雜湊。"""
    dim, harts = GROUPS[group]; M, K, N = map(int, case[2:].split("x")); d = out / case
    subprocess.run([sys.executable, "-B", str(HERE.parent / "gemmini/measure/gen_data.py"), str(M), str(K), str(N), str(d)], check=True)
    a, b = (np.frombuffer((d / f).read_bytes(), np.int8).reshape(s) for f, s in (("A.bin", (M, K)), ("B.bin", (K, N))))
    assert (matmul(a, b, dim) == np.frombuffer((d / "gold.bin").read_bytes(), "<i4").reshape(M, N)).all()
    layout = dict(case=case, dim=dim, harts=harts, reps=4, out_off=0, out_bytes=0, sync_off=0, shape=[M, K, N], tiles=None, dma_min_cycles=0, dma_min_cycles_rows=0,
                  array_min_cycles=array_min((M, K, N), (M, K, N), dim), tensors=[], arrays=[], onnxim={})
    return {f"{case}.bin": b"".join((d / f"{x}.bin").read_bytes() for x in ("A", "B", "gold")), f"{case}.h": "// T 不用標頭檔；sw/build.sh 由檔名取得形狀\n",
            f"{case}.layout.json": json.dumps(layout, indent=1) + "\n"}, layout


def build(group, cases):
    out = CASES / group; out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        files, l = make_t1(group, c, out) if c[0] == "T" else make(group, c)
        for n, x in files.items(): (out / n).write_bytes(x.encode() if isinstance(x, str) else x)
        print(line(group, l))


def line(group, l):
    a = l["arrays"][0] if l["arrays"] else dict(read_bytes=0, write_bytes=0); tiles = l["tiles"] or []
    b = "；".join(f"{'x'.join(map(str, t))} 佔 A {x['act']}、weight {x['weight']}、accumulator {x['acc']} 個方塊" for t in tiles for x in [blocks(t, l["dim"])])
    return f"{group} {l['case']:14s} 每個陣列讀 {a['read_bytes']:,}、寫 {a['write_bytes']:,} bytes；下限：陣列 {l['array_min_cycles']:,}、DMA {l['dma_min_cycles']:,}（依列數 {l['dma_min_cycles_rows']:,}）{'；切塊 ' + b if b else ''}"


# ---------- 核對 ELF ----------
def verify(group, cases):
    tool = lambda t, *a: subprocess.run([str(ROOT / f".work/gemmini/riscv/bin/riscv64-unknown-elf-{t}"), *map(str, a)], check=True, capture_output=True, text=True).stdout
    for c in cases:
        elf, l = ELF / group / f"{c}.elf", json.loads((CASES / group / f"{c}.layout.json").read_text())
        sym = {p[2]: int(p[0], 16) for p in map(str.split, tool("nm", elf).splitlines()) if len(p) == 3}
        assert sym["p5b_args"] % 64 == 0
        if c[0] != "T":
            want = dict(p5b_data_start=DATA, p5b_out_start=l["out_off"], p5b_out_end=l["out_off"] + l["out_bytes"], p5b_sync=l["sync_off"])
            for n, off in want.items(): assert sym[n] == BASE + off, f"{c}：{n} 是 {sym[n]:#x}，應該是 {BASE + off:#x}"
            tmp = elf.with_suffix(".data"); tool("objcopy", "-O", "binary", "-j", ".p5b_data", elf, tmp); raw = tmp.read_bytes(); tmp.unlink()
            assert raw == (CASES / group / f"{c}.bin").read_bytes(), f"{c}：ELF 的資料區和 {c}.bin 不同"
        used = sym["_end"] - BASE
        print(f"PASS  {group}/{c}.elf  程式 {used / 1024:.0f} KiB，SHA-256 {hashlib.sha256(elf.read_bytes()).hexdigest()[:12]}")


# ---------- 測試 ----------
def selftest():
    ok = []
    def reject(what, f):
        try: f(); ok.append(False)
        except (ValueError, AssertionError) as e: ok.append(True); note = str(e)[:90]
        print("PASS" if ok[-1] else "FAIL", f" {what}：{'擋下，' + note if ok[-1] else '沒有擋下'}")
    def same(what, got, want): ok.append(got == want); print("PASS" if ok[-1] else "FAIL", f" {what}：{got}{'' if ok[-1] else f'，應該是 {want}'}")
    # 容量由標頭檔再算一次，limits() 的公式才不是自己證明自己
    for h, dim in (("quad16_dp", 16), ("quad64_dp", 64)):
        f = WORK / f"soc/chipyard/generators/gemmini/software/gemmini-rocc-tests/include/gemmini_params_multi_{h}.h"
        p = {k: int(v) for k, v in re.findall(r"#define (DIM|BANK_NUM|BANK_ROWS|ACC_ROWS) (\d+)", f.read_text())}
        same(f"{h} 的上限", limits(dim), dict(spad=p["BANK_NUM"] * p["BANK_ROWS"] // 2 // p["DIM"], acc=p["ACC_ROWS"] // 2 // p["DIM"], act=p["BANK_ROWS"] // p["DIM"], weight=p["BANK_ROWS"] // p["DIM"]))
    for t in ((32, 896, 256), (32, 512, 448), (4, 128, 704)): reject(f"64x64 的切塊 {t}", lambda: check_tile(t, 64))
    reject("16x16 的切塊 (8, 128, 128)", lambda: check_tile((8, 128, 128), 16))
    big = np.full((4, 64), 127, np.int8)
    reject("64 個 127 x 127", lambda: matmul(big, big[:1].T.repeat(4, 1), 64))
    wave = big.copy(); wave[:, 40:] = -127       # 最後的和放得下（257,000 左右），中間的部分和放不下
    reject("總和放得下、中間的部分和溢位", lambda: matmul(wave, big[:1].T.repeat(4, 1), 64))
    same("16 個 127 x 127 放得下", int(matmul(big[:, :16], big[:1, :16].T, 16)[0, 0]), 127 * 127 * 16)
    # §3.6 寫定的數字
    layouts = {g: {c: make(g, c)[1] for c in ("B", "C", "D2")} for g in ("q16", "q64")}
    nums = lambda l: (l["array_min_cycles"], l["dma_min_cycles"], l["arrays"][0]["read_bytes"], l["arrays"][0]["write_bytes"])
    same("64x64 B", nums(layouts["q64"]["B"]), (28672, 30944, 1966080, 14336))
    same("64x64 C 的下限", nums(layouts["q64"]["C"])[:2], (40960, 31744))
    same("64x64 D", nums(layouts["q64"]["D2"]), (32768, 33984, 8 * (271872 - 4096 - 512), 8 * (4096 + 512)))
    same("16x16 B 的下限", (*nums(layouts["q16"]["B"])[:2], layouts["q16"]["B"]["dma_min_cycles_rows"]), (8192, 2192, 8704))
    same("16x16 C 的下限", (*nums(layouts["q16"]["C"])[:2], layouts["q16"]["C"]["dma_min_cycles_rows"]), (10240, 1984, 7680))
    # D2、D1、D0 只差分工，資料、期望值與合計的搬運都要相同
    d = {c: make("q16", c) for c in ("D2", "D1", "D0")}
    total = lambda l: (sum(a["read_bytes"] for a in l["arrays"]), sum(a["write_bytes"] for a in l["arrays"]))
    same("D2、D1、D0 相同", all(d[c][0][f"{c}{x}"] == d["D2"][0][f"D2{x}"] for c in d for x in (".bin", ".out.bin")) and len({total(d[c][1]) for c in d}) == 1, True)
    # §3.7：A 每列多留 64 bytes
    pad = {g: {c: make(g, c) for c in ("B", "C")} for g in ("q16_pad", "o64_pad", "q64_pad")}
    same("多留時 64x64 B 的下限與搬運量不變", nums(pad["q64_pad"]["B"][1]), (28672, 30944, 1966080, 14336))
    channels = lambda t, rows: len({(t["off"] + i * t["stride"]) // LINE % 16 for i in range(rows)})      # 一個 mvin 是 D 列（B 只有 32 列）；通道是位址的 [9:6]
    for g in pad:
        dim, harts = GROUPS[g]; old = {c: make(g[:-4], c) for c in ("B", "C")}
        for c, (files, l) in pad[g].items():
            (M, K, N), (_, first) = l["shape"], old[c]
            same(f"{g} {c}：每個陣列的下限、讀取量、寫入量和沒有多留的相同", [nums(l), *((a["read_bytes"], a["write_bytes"]) for a in l["arrays"])], [nums(first), *((a["read_bytes"], a["write_bytes"]) for a in first["arrays"])])
            same(f"{g} {c}：tensor、標頭檔、模型用的列距", [l["tensors"][harts]["stride"], int(re.search(r"#define A_STRIDE (\d+)", files[f"{c}.h"])[1]), *(o["100_stride"] for o in l["onnxim"].values())], [K + 64] * (2 + harts))
            image, good = np.frombuffer(files[f"{c}.bin"], np.uint8), True
            for h, a in enumerate(l["arrays"]):
                t, r = l["tensors"][harts + h], a["reads"][0]; whole = image[t["off"] - DATA:][:M * (K + 64)].reshape(M, K + 64)
                read = {x for o, n in spans(r) for x in range(o, o + n, LINE)}; gap = {t["off"] + i * (K + 64) + K for i in range(M)}
                good &= t["name"] == f"A{h}" and len(read) == M * K // LINE and not read & gap and read | gap == set(range(t["off"], t["off"] + t["bytes"], LINE))
                good &= (whole[:, K:] == 0xA5).all() and (whole[:, :K].view(np.int8) == data(c, dim, "A", h, shape=(M, K))).all()
            same(f"{g} {c}：讀的位址不含間隙，間隙都是 0xA5，其餘是原本的 A", bool(good), True)
            same(f"{g} {c}：輸出的期望值和沒有多留的相同", files[f"{c}.out.bin"] == old[c][0][f"{c}.out.bin"], True)
            same(f"{g[:-4]} {c}：標頭檔與 layout.json 沒有多留的欄位", "A_STRIDE" in old[c][0][f"{c}.h"] or "100_stride" in old[c][0][f"{c}.layout.json"], False)
            if dim == 64: same(f"{g} {c}：一個 mvin 的 {min(M, dim)} 列分散在幾個通道，沒有多留、多留", (channels(first["tensors"][harts], min(M, dim)), channels(l["tensors"][harts], min(M, dim))), ({"B": 1, "C": 2}[c], 16))
    for what, change in (("讀取的列距是 K", lambda r: r.update(stride=r["stride"] - 64)), ("讀取連間隙也算在內", lambda r: r.update(bytes=r["rows"] * r["stride"])), ("少讀一列", lambda r: r.update(bytes=r["bytes"] // r["rows"] * (r["rows"] - 1), rows=r["rows"] - 1))):
        l = json.loads(json.dumps(pad["q16_pad"]["B"][1])); change(l["arrays"][1]["reads"][0]); reject(f"多留時{what}", lambda: check_layout(l))
    # §3.9：分用記憶體通道。下面的位址是手算的：64x64 一段 4,096 列 x 1,024 bytes = 4 MiB，加 24 KiB 與 256 bytes 是 4,219,136；16x16 一段 1 MiB
    ch = {(g, x): make(f"{g}_ch{x}", "B") for g in ("q16", "o64", "q64") for x in "ab"}; at = lambda l, c: [t["off"] - DATA for t in l["tensors"] if t["name"][0] == c]
    same("64x64 甲的 weight 起點", at(ch["q64", "a"][1], "W"), [0, 4219136, 8438272, 12657408]); same("64x64 乙的 weight 起點", at(ch["q64", "b"][1], "W"), [0, 4219136, 512, 4219648])
    same("64x64 A 的起點，甲、乙", [at(ch["q64", x][1], "A") for x in "ab"], [[b + h * 133376 for h in range(4)] for b in (16851968, 8414208)])
    same("16x16 weight 的起點，甲、乙", [at(ch["q16", x][1], "W") for x in "ab"], [[0, 1073408, 2146816, 3220224], [0, 1073408, 512, 1073920]])
    lane = lambda t, rows, width: {(t["off"] + i * t["stride"] + b) // LINE % 16 for i in range(rows) for b in range(0, width, LINE)}
    for (g, x), (files, l) in ch.items():
        dim, harts = GROUPS[g]; pf, pl = pad[f"{g}_pad"]["B"]; (M, K, N), T = l["shape"], {t["name"]: t for t in l["tensors"]}; image = np.frombuffer(files["B.bin"], np.uint8); name = f"{g}_ch{x} B"
        same(f"{name}：下限、搬運量、輸出的期望值、輸入與 weight 的內容和第二版相同", nums(l) == nums(pl) and files["B.out.bin"] == pf["B.out.bin"] and files["B.last.bin"] == pf["B.last.bin"] and [l["shape"], l["tiles"]] == [pl["shape"], pl["tiles"]]
             and all((np.lib.stride_tricks.sliding_window_view(image[T[f"W{h}"]["off"] - DATA:], N)[::1024][:K] == np.frombuffer(pf["B.bin"], np.uint8)[pl["tensors"][h]["off"] - DATA:][:K * N].reshape(K, N)).all()
                     and (image[T[f"A{h}"]["off"] - DATA:][:M * (K + 64)] == np.frombuffer(pf["B.bin"], np.uint8)[pl["tensors"][harts + h]["off"] - DATA:][:M * (K + 64)]).all() for h in range(harts)), True)
        used = np.zeros(len(image), bool); reads = np.zeros(len(image), np.uint8)
        for h, a in enumerate(l["arrays"]):
            for r in a["reads"]:
                for o, n in spans(r): reads[o - DATA:][:n] += 1
        for h in range(harts):
            for i in range(K): used[T[f"W{h}"]["off"] - DATA + i * 1024:][:N] = True
            for i in range(M): used[T[f"A{h}"]["off"] - DATA + i * (K + 64):][:K] = True
        same(f"{name}：讀的剛好是有資料的地方，各讀一次，其餘都是 0xA5", bool((reads == used).all() and (image[~used] == 0xA5).all()), True)
        same(f"{name}：陣列 h 的 weight 用通道 4h 起的 {N // LINE} 個，A 從通道 4h 開始", [(lane(T[f"W{h}"], K, N), T[f"A{h}"]["off"] // LINE % 16) for h in range(harts)], [({(4 * h + i) % 16 for i in range(N // LINE)}, 4 * h) for h in range(harts)])
        same(f"{name}：標頭檔與模型用的列距", [int(re.search(rf"#define {k}_STRIDE (\d+)", files["B.h"])[1]) for k in "AW"] + [o[k] for o in l["onnxim"].values() for k in ("100_stride", "101_stride")], [K + 64, 1024] * (1 + harts))
        if g == "o64": same(f"{name}：位址就是 4 個陣列時的陣列 0", l["onnxim"]["h0"], ch["q64", x][1]["onnxim"]["h0"])
        else: same(f"{name}：weight 佔的空間是資料的幾倍", round((max(T[f"W{h}"]["off"] + T[f"W{h}"]["bytes"] for h in range(4)) - T["W0"]["off"]) / (4 * K * N), 2), {("q64", "a"): 2.3, ("q64", "b"): 1.15, ("q16", "a"): 8.14, ("q16", "b"): 4.05}[g, x])
    for g, x in (("q16", "a"), ("q16", "b"), ("q64", "a")):
        dim = GROUPS[g][0]; old = {c: make(g, c) for c in (("A", "AI") if dim == 16 else ("A",))}
        for c in [c for c in names(f"{g}_ch{x}") if c[0] == "A" and not c.endswith("CHK")]:
            files, l = make(f"{g}_ch{x}", c); image = np.frombuffer(files[f"{c}.bin"], np.uint8); T, n = l["tensors"], l["arrays"][0]["read_bytes"]; wide = c == "AIW"
            where = lambda h, m, r: T[h]["off"] - DATA + (m // 7 * dim * 1024 + m % 7 * 64 + r * 1024 if wide else (m * dim + r) * 256)      # 第 m 個 mvin 的第 r 列，照 p5b.c 的 load()
            f0, l0 = old["AI" if c.startswith("AI") else "A"]; first = np.frombuffer(f0[f"{l0['case']}.bin"], np.uint8)
            good = all((image[where(h, m, r):][:64] == first[l0["tensors"][h]["off"] - DATA + (m * dim + r) * 64:][:64]).all() for h in range(4) for m in range(0, n // dim // 64, 5) for r in range(dim))
            same(f"{g}_ch{x} {c}：每個 mvin 讀到的內容和 {l0['case']} 相同，用到的通道", (good, [sorted(lane(T[h], 64, 448 if wide else 64)) for h in range(4)]), (True, [sorted((4 * h + i) % 16 for i in range(7)) if wide else [h, h + 4, h + 8, h + 12] for h in range(4)]))
            if wide: same(f"{g}_ch{x} AIW 的起點，一段 2.25 MiB", at(l, "I"), {"a": [0, 2384128, 4768256, 7152384], "b": [0, 2384128, 512, 2384640]}[x])
    for what, change in (("weight 的列距是 448", lambda l: l["arrays"][1]["reads"][1].update(stride=448)), ("weight 連空的地方也讀", lambda l: l["arrays"][1]["reads"][1].update(bytes=4096 * 512)), ("陣列 2 的 weight 蓋到陣列 0 的最後一個通道", lambda l: [x.update(off=x["off"] - 128) for x in (l["tensors"][2], l["arrays"][2]["reads"][1])]),
                         ("陣列 2 讀陣列 0 的 weight", lambda l: l["arrays"][2]["reads"][1].update(off=l["tensors"][0]["off"])), ("weight 少讀一列", lambda l: l["arrays"][1]["reads"][1].update(rows=4095, bytes=4095 * 448))):
        l = json.loads(json.dumps(ch["q64", "b"][1])); change(l); reject(f"乙，{what}", lambda: check_layout(l))
    reject("第三版的組沒有 C", lambda: make("q64_cha", "C"))
    l = json.loads(json.dumps(layouts["q16"]["B"])); l["arrays"][1]["reads"][0]["off"] = l["arrays"][0]["reads"][0]["off"]
    reject("兩個陣列讀同一份 A", lambda: check_layout(l))
    l = json.loads(json.dumps(layouts["q16"]["B"])); l["arrays"][1]["writes"][0]["off"] += LINE
    reject("寫到範圍外", lambda: check_layout(l))
    def refuse(l): raise AssertionError("有呼叫 check_layout()")
    keep = check_layout; globals()["check_layout"] = refuse
    try: reject("產生案例時一定會檢查位址排列", lambda: make("q16", "B"))
    finally: globals()["check_layout"] = keep
    print("PASS" if all(ok) else "FAIL", f" selftest {sum(ok)}/{len(ok)}"); return all(ok)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or ["help"]
    if cmd == "list": [print(line(g, make(g, c)[1])) for g in a or GROUPS for c in names(g) if c[0] != "T"]
    elif cmd == "build" and a and a[0] in GROUPS: build(a[0], a[1:] if a[1:] not in ([], ["all"]) else names(a[0]))
    elif cmd == "verify" and len(a) > 1: verify(a[0], a[1:])
    elif cmd == "selftest": sys.exit(not selftest())
    else: sys.exit(__doc__)
