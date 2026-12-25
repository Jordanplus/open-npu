"""P4d 的共用函式：加了 tag queue 上限與 Gemmini 指令產生方式的 ONNXim、手算的期望值、多陣列版本的切塊與檢查。

設計與通過條件在 project-plan.md §3.4，格式在 docs/data-structures.md §7。P4b（../onnxim/）與 P5a（../rtl-scale/）的檔案只 import，不修改。
直接執行：.work/p4d/onnxim/venv/bin/python p4d.py build      編譯加了 patch 的 Simulator（setup.sh 會呼叫）
          .work/p4d/onnxim/venv/bin/python p4d.py selftest   只算公式：1 個陣列時和 P4b 的函式相同、和設計時的試算相同
"""
import csv, os, sys, threading
from functools import lru_cache
from math import isqrt
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = ROOT / ".work/p4d"
os.environ["AE_ONNXIM_WORK"] = str(WORK / "onnxim")            # lib.py 在 import 時讀，之後所有產物都在這個副本裡
sys.path[:0] = [str(HERE.parent / "onnxim"), str(HERE.parent / "rtl-scale"), str(HERE)]
import lib  # noqa: E402
import llm  # noqa: E402
import resnet  # noqa: E402
import tiling  # noqa: E402
from tiling import up  # noqa: E402

LIMIT = 5.0                                                    # %，§3.4：卷積每點與加速比
Q_GEMMINI = 6
NEW = str(HERE / "patches/tag-queue-loopconv.patch")
VARIANTS = {"base": [],                                        # 內建切塊、weight 一列一列存放
            "rows": [resnet.ROW_PATCH],                        # 只用來確認 P5a 的 *_row 欄位不變
            "tiles": [llm.TILING_PATCH],                       # 切塊檔
            "packed": [llm.TILING_PATCH, llm.PACKED_PATCH]}    # 切塊檔，weight 依切塊連續存放


def build(variants):
    """編譯 NEW 加上 variants 各自的 patch。已是最新的不重編；先套一次 NEW，其餘只需部分重編。"""
    if all(fresh(n, x) for n, x in variants.items()): return
    with lib.patched(NEW):
        for n, x in variants.items(): lib.fresh_variant(n, lambda: lib.build_variant(n, x), [NEW, *x])


def fresh(name, patches):
    try: return lib.fresh_variant(name, lambda: 1 / 0, [NEW, *patches])
    except ZeroDivisionError: return None


def simulator(name):
    """已編好的 Simulator；和目前的 patch 不符就停止。不在這裡重編，避免影響正在跑的模擬。"""
    return fresh(name, VARIANTS[name]) or sys.exit(f"{name} 和目前的 patch 不符，先執行 setup.sh")


# ---------- 設定 ----------
def point(dim, arrays=1, spad=8192, acc=1024, dma=256, stacks=1, q=0, merge=0):
    """spad、acc（KiB）、dma（bytes/cycle）是整顆晶片的合計，平分給每個陣列。向量單元合計：1 個陣列是 D 個元素（同 P4b），多個陣列是 128 個。
    回傳的 spad、acc、dma、vector 是每個陣列的值，和 llm.py 的 pt() 相容。q：tag queue 筆數，0 是不限；merge：merge_rows。"""
    return dict(dim=dim, stacks=stacks, dma=dma // arrays, spad=spad // arrays, acc=acc // arrays, arrays=arrays, q=q, merge=merge, vector=dim if arrays == 1 else 128 // arrays)


def config(p, **override):
    cfg = lib.make_config(p["dim"], p["stacks"] or 1, p["dma"], p["spad"], p["acc"], cores=p["arrays"], **override)
    for c in cfg["core_config"].values():
        c["vector_process_bit"] = p["vector"] * 32
        if p["q"]: c["tag_queue_entries"] = p["q"]
        if p["merge"]: c["merge_rows"] = 1
    return cfg


def name_of(p):
    return lib.config_name(p["dim"], p["stacks"] or 1, p["dma"], p["spad"], p["acc"], p["arrays"]) + (f"_q{p['q']}" if p["q"] else "") + ("_merge" if p["merge"] else "")


# ---------- 運算指令 ----------
def commands(rows, width, dim, merge=0, call="loopconv"):
    """同一塊 weight 要算的運算指令，每個指令幾個像素。rows、width 是這一塊的輸出列數與寬度。call="matmul"：1x1 當成一長列。"""
    if call == "matmul": return cuts(rows * width, dim)
    if merge and width < dim: return [n * width for n in cuts(rows, dim // width)]
    return cuts(width, dim) * rows


def attention_commands(queries, heads, dim, q, merge):
    if merge: return cuts(heads * queries, dim)
    return (cuts(queries, dim) if q else [queries]) * heads


def cuts(n, size): return [min(size, n - i) for i in range(0, n, size)]


hold = lambda rows, dim, last: 2 * dim + 1 + max(rows, dim if last else 4)      # 一個指令從開始到讓出 tag queue 的位置。last：這塊 weight 的最後一個指令，同時載入下一塊 weight，固定送滿 D 列
plain = lambda cmds, dim: sum(max(x, 4) for x in cmds[:-1]) + max(cmds[-1], 4, dim)      # 沒有上限時，一塊 weight 佔用陣列的 cycles


def block_ends(cmds, blocks, dim, q=0):
    """每塊 weight 什麼時候佔用完陣列（第一個指令開始是 0）。blocks 塊 weight，每塊都是 cmds 這些指令。"""
    t, ends, release = 0, [], []
    for _ in range(blocks):
        for i, x in enumerate(cmds):
            if q and len(release) >= q - 1: t = max(t, release[1 - q])
            release.append(t + hold(x, dim, i == len(cmds) - 1))
            t += max(x, 4, dim if i == len(cmds) - 1 else 0)
        release = release[-64:]; ends.append(t)
    return ends


def compute_only(cmds, blocks, dim, q=0):
    """只算運算的 cycles：第一個指令送進陣列（issue）到最後一筆結果進 accumulator。"""
    x = max(cmds[-1], 4)
    return dim + 15 + block_ends(cmds, blocks, dim, q)[-1] - max(x, dim) + 2 * dim - 2 + x


first_ends = lru_cache(None)(lambda cmds, dim, q: tuple(block_ends(cmds, 16 * q, dim, q)))


def occupied(cmds, blocks, dim, q):
    """blocks 塊 weight 佔用陣列的 cycles，含上限造成的等待。和 compute_only() 同一個公式；塊數多時，16Q 塊之後用最後 8(Q - 1) 塊的平均間隔推算，給搜尋切塊用。"""
    if not q: return blocks * plain(cmds, dim)
    ends = first_ends(cmds, dim, q)
    return ends[blocks - 1] if blocks <= len(ends) else ends[-1] + (blocks - len(ends)) * (ends[-1] - ends[7 - 8 * q]) / (8 * q - 8)


class Load:
    """一個陣列在一個 op 裡分到的運算：MAC 數、指令數、沒有上限時佔用的 cycles、各指令佔用 tag queue 的時間總和、最大列數。"""
    def __init__(self): self.macs = self.gemm = self.plain = self.hold = self.rows = self.extra = 0

    def add(self, macs, cmds, blocks, dim):
        self.macs += macs; self.gemm += blocks * len(cmds); self.plain += blocks * plain(cmds, dim)
        self.hold += blocks * sum(hold(x, dim, i == len(cmds) - 1) for i, x in enumerate(cmds)); self.rows = max(self.rows, *cmds)
        self.extra = max(self.extra, dim - max(cmds[-1], 4))

    def cycles(self, q):
        """陣列最少需要的 cycles。同時最多 Q - 1 個指令，所以全部指令佔用時間的總和 ÷ (Q - 1) 是下限；讓出位置比結果可用晚 3 cycles。
        最後一塊 weight 之後可能沒有下一塊，所以扣掉一次載入 weight 多佔的時間。"""
        return max(self.plain, up(self.hold - self.extra, q - 1) - 3) if q else self.plain


# ---------- 切塊（多陣列） ----------
def gemm(M, K, N, dim, spad, acc, arrays=1):
    """Mapping.cc 的 gemm_mapping()：塊數（不含 K）少於陣列數，或不是陣列數的倍數時，會多切幾塊。"""
    ij = isqrt(acc * 1024 // (dim * 8) // dim)
    k = spad * 1024 // (dim * 2) // 2 // dim // ij
    pad = [up(x, dim) * dim for x in (M, N, K)]
    m, n, c = (min(p // dim, up(x, b * dim)) for p, x, b in zip(pad, (M, N, K), (ij, ij, k)))
    if m * n < arrays:
        more = up(arrays, m * n)
        if N > M and N > arrays: n *= more
        elif M > N and M > arrays: m *= more
    if extra := m * n % arrays:
        if N > M and N > arrays: n += extra
        elif M > N and M > arrays: m += extra
    size = lambda p, t: up(p, t) - up(p, t) % dim
    return size(pad[0], m), size(pad[2], c), size(pad[1], n)


def tokens(T, bytes_per_token, spad, reserve=0, arrays=1):
    """逐 token 的運算每塊幾個 token：至少切成陣列數 x 2 塊。"""
    t = min(spad * 512 // bytes_per_token - reserve, T)
    return t if up(T, t) >= 2 * arrays else up(T, 2 * arrays)


busiest = lambda groups, arrays: max(sum(groups[i::arrays]) for i in range(arrays))       # 塊組輪流分給各陣列


@lru_cache(None)
def search_gemm(M, K, N, dim, spad, acc, bw, arrays=1, packed=False):
    """成本是「整顆晶片的搬運量 ÷ 共用頻寬」與「最忙陣列的運算時間」取大者，再加每塊等陣列清空的 2D cycles。spad、acc 是每個陣列的，bw 是共用的。"""
    room, acc_room, best = spad * 512, acc * 512 // 4, None
    for i in range(1, up(M, dim) + 1):
        m = min(i * dim, M)
        for j in range(1, up(N, dim) + 1):
            n = min(j * dim, N)
            if i * j * dim * dim > acc_room: break
            most = min(up(K, dim), room // ((m + n) * dim))
            for c in sorted({up(up(K, dim), up(up(K, dim), most)), most} if most else ()):
                k = min(c * dim, K); slow = min(1, k / tiling.RUN)
                act, weight, out = M * K * up(N, n), K * N * up(M, m), M * N
                move = (act / slow + weight + out if packed else (act + weight + out) / slow) / bw
                if best and move >= best[0]: continue
                groups = [sum(max(x, 4, dim) for x in cuts(a, dim)) * up(b, dim) for a in cuts(M, m) for b in cuts(N, n)]
                t = max(move, busiest(groups, arrays) * sum(up(x, dim) for x in cuts(K, k))) + 2 * dim * up(len(groups), arrays) * up(K, k)
                if best is None or t < best[0]: best = t, (m, k, n)
    return best[1]


@lru_cache(None)
def search_attention(T, S, dk, heads, kv_heads, dim, spad, acc, bw, arrays, vector, q, merge):
    """每塊（query 數, context 長度）。運算時間照實際的指令切法算；q 只決定指令要不要切成 D 列，不算上限造成的等待。"""
    room, acc_room, best = spad * 512, acc * 512, None
    for s in sorted({min(i * dim, S) for i in range(1, up(S, dim) + 1)}):
        most = min(T, acc_room // ((s + 8) * heads), (room - 2 * s * dk) // (heads * dk))
        if most < 1: break
        for n in {most, up(T, up(T, most))}:
            compute = 2 * up(s, dim) * up(dk, dim) * plain(attention_commands(n, heads, dim, q, merge), dim) + heads * tiling.softmax_cycles(n, s, 4 * vector)
            groups, parts = kv_heads * up(T, n), up(S, s)
            t = parts * (max(up(groups, arrays) * compute, groups * (2 * s * dk + heads * n * dk) / bw) + up(groups, arrays) * 2 * dim)
            if best is None or t < best[0]: best = t, (n, s)
    return best[1]


def conv_blocks(k, m, c, dim):
    """一塊切塊（m 個輸出 channel、c 個輸入 channel、整個 kernel）有幾塊 weight。kernel 同一列可以一起填進陣列的像素合併。"""
    return up(m, dim) * k * up(k, 1 if c > dim else min(k, dim // c)) * up(c, dim)


def conv_compute(key, t, dim, arrays, q, merge, call):
    """最忙的陣列算一層卷積的 cycles：LoopConv 或矩陣乘法的指令切法、換 weight 的佔用時間、同時進行的指令數上限都算。塊組輪流分給各陣列，同一組的輸入 channel 都在同一個陣列。"""
    H, k, s, pad, C, M = key
    out = (H + 2 * pad - k) // s + 1
    group = lru_cache(None)(lambda rows, width, m: sum(occupied(tuple(commands(rows, width, dim, merge, call)), conv_blocks(k, m, c, dim), dim, q) for c in cuts(C, t["C"])))
    return busiest([group(rows, width, m) for rows in cuts(out, t["P"]) for width in cuts(out, t["Q"]) for m in cuts(M, t["M"])], arrays)


def conv_move(key, t):
    """一層卷積的搬運量，粗估，bytes。"""
    H, k, s, pad, C, M = key
    out, side = (H + 2 * pad - k) // s + 1, lambda n: n * s + k - 1 if k > 1 else n
    return (t["C"] * side(t["P"]) * side(t["Q"]) + k * k * t["C"] * t["M"]) * up(out, t["P"]) * up(out, t["Q"]) * up(M, t["M"]) * up(C, t["C"])


def conv_drain(key, t, dim, arrays):
    """每塊等陣列清空的 2D cycles。"""
    H, k, s, pad, C, M = key
    out = (H + 2 * pad - k) // s + 1
    return 2 * dim * up(up(out, t["P"]) * up(out, t["Q"]) * up(M, t["M"]), arrays) * up(C, t["C"])


@lru_cache(None)
def search_conv(key, dim, spad, acc, bw, arrays=1, call="loopconv", q=0, merge=0):
    """不切 kernel；塊組數不少於陣列數。成本同 search_gemm()，運算時間含指令數上限。call="matmul_per_row"：每塊只有一列輸出（上游的 layer2、layer3 downsample）。"""
    H, k, s, pad, C, M = key
    out, one_row = (H + 2 * pad - k) // s + 1, call == "matmul_per_row"
    room, acc_room, best = spad * 512, acc * 512 // 4, None
    side = lambda n: n * s + k - 1 if k > 1 else n
    channels = lambda n: sorted({n, *range(dim, n, dim), *(up(n, i) for i in range(2, 9))} if n > 1 else {n})
    for width in [out] if one_row else sorted({up(out, i) for i in (1, 2, 3, 4, 6, 8)}):
        for rows in range(1, 2 if one_row else out + 1):
            for c in channels(C):
                act = up(c, dim) * dim * side(rows) * side(width)
                if act > room or c < 2: continue
                for m in channels(M):
                    if act + up(m, dim) * dim * k * k * c > room or up(m, dim) * dim * rows * width > acc_room: continue
                    t = dict(C=c, M=m, P=rows, Q=width, S=k, R=k); move = conv_move(key, t) / bw
                    if up(out, rows) * up(out, width) * up(M, m) < arrays or best and move >= best[0]: continue
                    cost = max(move, conv_compute(key, t, dim, arrays, q, merge, call)) + conv_drain(key, t, dim, arrays)
                    if best is None or (cost, move) < best[:2]: best = cost, move, t          # 一樣快時，選搬運量較少的
    return best[2]


bandwidth = lambda p: tiling.bandwidth(p["stacks"] or 1, p["dma"] * p["arrays"])          # 整顆晶片共用


# ---------- log ----------
def parse(text):
    """lib.parse() 之外，另外保留每個陣列在每個 op 的數字（op_cores），以及每個陣列生效的上限（limits）。"""
    r = lib.parse(text)
    pairs = lambda s: dict(zip(s.split()[::2], map(int, s.split()[1::2])))
    names = dict(lib.re.findall(r"\[OPENNPU\] LAYER id (\d+) name (\S+)", text))
    r["op_cores"] = {n: {} for n in names.values()}
    for core, i, x in lib.re.findall(r"\[OPENNPU\] OP core (\d+) id (\d+) (.*)", text): r["op_cores"][names[i]][int(core)] = pairs(x)
    r["limits"] = [pairs(x) for x in lib.re.findall(r"\[OPENNPU\] LIMIT core \d+ (.*)", text)]
    return r


def in_flight(gemm_log, dim, per_block):
    """由 debug log 的每個指令重算同時進行的最大個數，不用 Simulator 自己印的值。per_block：每塊 weight 幾個指令。"""
    starts, most, first = [(g["start"], g["start"] + hold(g["size"], dim, i % per_block == per_block - 1)) for i, g in enumerate(gemm_log)], 0, 0
    for i, (s, _) in enumerate(starts):
        while starts[first][1] <= s: first += 1
        most = max(most, i - first + 1)
    return most


# ---------- 檢查 ----------
def check_setup(text, cfg, p):
    """設定有沒有生效。期望值由 p 決定，不從 cfg 讀。lib.check_setup() 只看第一個陣列的容量，這裡每個都看。"""
    e = lib.check_setup(text, cfg, p["dim"], p["stacks"], p["dma"], p["spad"], p["acc"], p["arrays"])
    got = lib.re.findall(r"\[Core \d+\] Systolic Array Throughput: \S+ GFLOPS, Spad size: (\d+) KB, Accumulator size: (\d+) KB", text)
    if got != [(str(p["spad"]), str(p["acc"]))] * p["arrays"]: e.append(f"各陣列的 scratchpad／accumulator 是 {got}，應為 {p['arrays']} 個 {p['spad']}／{p['acc']} KiB")
    if any(c["vector_process_bit"] != 32 * p["vector"] for c in cfg["core_config"].values()): e.append(f"向量單元不是每個陣列 {p['vector']} 個元素")
    return e


def check_limits(r, p):
    """每個陣列生效的 Q 與 merge_rows、同時進行的指令數、每個指令的列數。"""
    e = []
    got = [(x["tag_queue_entries"], x["merge_rows"]) for x in r["limits"]]
    if got != [(p["q"], p["merge"])] * p["arrays"]: e.append(f"各陣列生效的（Q, merge_rows）是 {got}，應為 {p['arrays']} 個 {(p['q'], p['merge'])}")
    if p["q"]:
        if (n := max((x["max_in_flight"] for x in r["limits"]), default=0)) > p["q"] - 1: e.append(f"同時進行 {n} 個運算指令，上限是 {p['q'] - 1}")
        rows = max((c["max_rows"] for o in r["op_cores"].values() for c in o.values() if "max_rows" in c), default=0)
        if rows > p["dim"]: e.append(f"有運算指令算 {rows} 列，超過陣列邊長 {p['dim']}")
    return e


def check_arrays(name, cores, loads):
    """各陣列在這一層的（MAC 數, 指令數）。ONNXim 每一層由不同的陣列開始分，所以容許整組輪轉。"""
    got = [(cores.get(i, {}).get("macs", 0), cores.get(i, {}).get("gemm", 0)) for i in range(len(loads))]
    want = [(x.macs, x.gemm) for x in loads]
    if set(cores) - set(range(len(loads))) or all(got != want[i:] + want[:i] for i in range(len(want))): return [f"{name} 各陣列的（MAC 數, 運算指令數）是 {[(i, c.get('macs')) for i, c in sorted(cores.items())]}、{got}，應為 {want}"]
    return []


def imbalance(loads):
    total = sum(x.macs for x in loads)
    return max(x.macs for x in loads) * len(loads) / total if total else 1


def check_bounds(cycles, macs, bytes_, p):
    """§3.1 的物理下限：MAC 與 DMA 乘上陣列數，HBM2 是共用的。"""
    e = ["總時間小於 MAC 數 ÷ 每 cycle MAC 數"] if cycles < macs / (p["dim"] ** 2 * p["arrays"]) else []
    if p["stacks"] and cycles < bytes_ / (256 * p["stacks"]): e.append("總時間小於搬運量 ÷ 尖峰頻寬")
    if p["stacks"] and cycles < bytes_ / (p["dma"] * p["arrays"]): e.append("總時間小於搬運量 ÷ DMA 寬度")
    return e


def check_ops(r, want, p, layers=("",)):
    """每一個 op：讀寫量、各陣列的 MAC 數與指令數、向量單元、時間下限。layers：op 名稱的前綴。
    各序列的 attention 會重疊，Simulator 把向量單元的 cycles 記在最後開始的那一個，所以 attention 核對合計。"""
    e, names = [], {x + o for x in layers for o in want}
    if set(r["ops"]) != names: return [f"op 清單不符：多 {sorted(set(r['ops']) - names)[:3]}，少 {sorted(names - set(r['ops']))[:3]}"]
    for x in layers:
        for o, w in want.items():
            g = r["ops"][x + o]
            got = {k: g[f"bytes{k}"] for k in (100, 101, 102, 103) if f"bytes{k}" in g}
            if got != w["reads"] or g.get("bytes200", 0) != w["write"]: e.append(f"{o} 讀寫 {got}／{g.get('bytes200', 0)} bytes，應為 {w['reads']}／{w['write']}")
            if g.get("macs", 0) != w["macs"]: e.append(f"{o} MAC 數 {g.get('macs', 0)}，應為 {w['macs']}")
            if "Attention" not in o and g.get("vector_busy", 0) != w["vector_busy"]: e.append(f"{o} 向量單元工作 {g.get('vector_busy', 0)} cycles，應為 {w['vector_busy']}")
            if w["loads"][0].gemm or g.get("gemm"): e += check_arrays(o, r["op_cores"][x + o], w["loads"])
            least = max(w["array_cycles"], up(w["vector_busy"], p["arrays"]))
            if g["finish"] - g["start"] < least: e.append(f"{o} 時間 {g['finish'] - g['start']} 小於最忙的陣列最少需要的 {least} cycles")
        got, need = (sum(at(o) for o in want if "Attention" in o) for at in (lambda o: r["ops"][x + o].get("vector_busy", 0), lambda o: want[o]["vector_busy"]))
        if got != need: e.append(f"attention 向量單元合計工作 {got} cycles，應為 {need}")
    moved, total = r["dram"]["read_bytes"] + r["dram"]["write_bytes"], len(layers) * sum(sum(w["reads"].values()) + w["write"] for w in want.values())
    if moved != total: e.append(f"DRAM 讀寫合計 {moved} bytes，應為 {total}")
    return e + check_bounds(r["sim_cycles"], len(layers) * sum(w["macs"] for w in want.values()), moved, p)


def with_loads(w, loads, p):
    assert sum(x.macs for x in loads) == w["macs"], w
    return {**w, "vector_busy": int(w.get("vector_busy", 0)), "loads": loads, "array_cycles": max(x.cycles(p["q"]) for x in loads)}


def new_loads(p): return [Load() for _ in range(p["arrays"])]


def gemm_loads(M, K, N, tile, p):
    loads, d, i = new_loads(p), p["dim"], 0
    for m in cuts(M, tile[0]):
        for n in cuts(N, tile[2]):
            for k in cuts(K, tile[1]):          # 一塊 weight 只有一個指令，所以每一段 A 各自重新載入 weight
                for rows in cuts(m, d): loads[i % len(loads)].add(rows * n * k, [rows], up(n, d) * up(k, d), d)
            i += 1
    return loads


# ---------- 矩陣乘法（含輸出層） ----------
def check_matmul(text, errors, cfg, p, M, K, N, tile, limits=True):
    """limits=False：P4b 的 Simulator 跑的 log，沒有印上限。"""
    if errors: return list(errors)
    e, r = check_setup(text, cfg, p), parse(text)
    e += lib.check_run(text, errors, cfg=cfg, dim=p["dim"], M=M, K=K, N=N, tile=tile, spad_kib=p["spad"], acc_kib=p["acc"], dma_bytes=p["dma"], stacks=p["stacks"], cores=p["arrays"])
    e += check_arrays("matmul", r["op_cores"]["matmul"], gemm_loads(M, K, N, tile, p))
    return e + (check_limits(r, p) if limits else []) + check_bounds(r["sim_cycles"], M * K * N, r["dram"]["read_bytes"] + r["dram"]["write_bytes"], p)


# ---------- LLM ----------
KINDS = {"builtin": "base", "searched_packed": "packed"}       # 切塊與 weight 存放方式 → Simulator


def tiles_of(workload, p, kind):
    """每個 op 的切塊，格式同 llm.tiles_of()。"""
    T1, C, b = llm.WORKLOADS[workload]
    T, d, a, m = T1 * b, p["dim"], p["arrays"], (p["spad"], p["acc"])
    if kind == "builtin":
        fc = {n: gemm(T, K, N, d, *m, a) for n, (K, N, _) in llm.FC.items()}
        attn = tiling.attention(T1, C + T1, llm.DK, llm.SHARE, *m)
    else:
        fc = {n: search_gemm(T, K, N, d, *m, bandwidth(p), a, True) for n, (K, N, _) in llm.FC.items()}
        attn = search_attention(T1, C + T1, llm.DK, llm.SHARE, llm.KVH, d, *m, bandwidth(p), a, p["vector"], p["q"], p["merge"])
    return dict(fc=fc, attn=attn, act=tokens(T, 2 * llm.F, p["spad"], 1, a), ln=tokens(T, 2 * llm.H, p["spad"], 0, a), search=kind != "builtin")


def attention_loads(T1, S, tile, p):
    loads, (q, s), d = new_loads(p), tile, p["dim"]
    cmds = attention_commands(q, llm.SHARE, d, p["q"], p["merge"])
    for i in range(llm.KVH * up(T1, q)):          # 不足一塊的最後一塊，ONNXim 仍照整塊算
        loads[i % len(loads)].add(2 * llm.SHARE * q * llm.DK * s * up(S, s), cmds, 2 * up(S, s) * up(s, d) * up(llm.DK, d), d)
    return loads


def expected_llm(workload, p, tiles):
    T1, C, b = llm.WORKLOADS[workload]
    out = {}
    for o, w in llm.expected_ops(p["dim"], workload, tiles, p["vector"] / p["dim"]).items():
        if o in llm.FC: loads = gemm_loads(T1 * b, *llm.FC[o][:2], tiles["fc"][o], p)
        elif "Attention" in o: loads = attention_loads(T1, C + T1, tiles["attn"], p)
        else: loads = new_loads(p)
        out[o] = with_loads(w, loads, p)
    return out


def check_overlap(ops):
    """各序列的 attention 互不相依，下一個要在上一個算完之前開始；和前後的 op 有先後關係，不可以重疊。"""
    a = sorted((o for n, o in ops.items() if "Attention" in n), key=lambda o: o["start"])
    first, last = a[0]["start"], max(o["finish"] for o in a)
    e = ["不同序列的 attention 沒有重疊"] if any(y["start"] >= x["finish"] for x, y in zip(a, a[1:])) else []
    return e + [f"{n} 和 attention 重疊" for n, o in ops.items() if "Attention" not in n and o["start"] < last and o["finish"] > first]


def check_layer(text, errors, cfg, p, workload, tiles, limits=True):
    """一層模擬的檢查。回傳（錯誤清單, parse 的結果, 每個 op 的期望值）。"""
    r = parse(text)
    if errors: return list(errors), r, None
    e = check_setup(text, cfg, p) + (check_limits(r, p) if limits else [])
    if not lib.re.search(r"num sim layer 1$", text, lib.re.M): e.append("不是只模擬 1 層")
    if not llm.logged_tiles(text, workload, tiles): e.append("log 裡的矩陣形狀、序列數或切塊和工作負載不符")
    want, h = expected_llm(workload, p, tiles), llm.hand(workload)
    e += check_ops(r, want, p, ("layer0.",))
    if limits and (p["q"] or p["merge"]): e += check_overlap(r["ops"])
    if sum(want[o]["reads"][101] for o in llm.FC) < h["weight"] or sum(w["macs"] for w in want.values()) < h["macs"]: e.append("weight 讀取量或 MAC 數小於不看切塊的手算值")
    return e, r, want


def run_layer(p, workload, kind, tag="", cfg=None, sim=None, level="info"):
    """跑一層。回傳（錯誤清單, parse 的結果, 期望值, log）。cfg、sim：negative test 用來送進和 p 不同的設定、換 Simulator。"""
    cfg, tiles = cfg or config(p), tiles_of(workload, p, kind)
    log = lib.LOGS / f"p4d/{workload}/{name_of(p)}_{kind}{tag}.log"
    text, err = llm.run_layers(cfg, workload, log, simulator=sim or simulator(KINDS[kind]), edit=llm.write_tiles(workload, tiles) if tiles["search"] else None, level=level)
    return *check_layer(text, err, cfg, p, workload, tiles), log


def attention_gaps(dim, merge, sim=None, tag=""):
    """8 個陣列各算一個 KV head，每個陣列只有一塊 attention。softmax 乘 V 這一段的資料都已經載入，所以時間要等於公式，每塊 weight 不必等前一塊算完。
    向量單元設成每個陣列 1024 個元素：寬度照掃描的設定時，第一塊 weight 要等最後一個 head 的 softmax（真正的資料相依），公式沒有算。"""
    p, workload = {**point(dim, 8, spad=16384, acc=4096, dma=512, stacks=2, q=Q_GEMMINI, merge=merge), "vector": 1024}, "p4d-attention"
    llm.WORKLOADS[workload] = (8, 1000, 1)
    e, r, _, log = run_layer(p, workload, "builtin", tag, sim=sim, level="debug")
    if e: return e
    order, name = sorted(r["op_cores"], key=lambda n: r["ops"][n]["start"]), "layer0.attn.Attention.0"
    want = compute_only(attention_commands(8, llm.SHARE, dim, p["q"], merge), up(1008, dim) * up(llm.DK, dim), dim, p["q"])
    for i in range(8):
        count = [r["op_cores"][n].get(i, {}).get("gemm", 0) for n in order[:order.index(name) + 1]]
        g = [x for x in r["gemm"] if x["core"] == i][sum(count) - count[-1] // 2:sum(count)]       # 後半是 softmax 乘 V
        if (t := max(x["finish"] for x in g) - g[0]["issue"]) != want: e.append(f"陣列 {i} 的 softmax 乘 V 用 {t} cycles，公式是 {want}")
    return e


def lm_head_tile(batch, p, kind):
    a = (batch, llm.H, llm.L["vocab"], p["dim"], p["spad"], p["acc"])
    return gemm(*a, p["arrays"]) if kind == "builtin" else search_gemm(*a, bandwidth(p), p["arrays"], True)


# ---------- ResNet-50 ----------
PER_ROW = ("layer2.0.downsample", "layer3.0.downsample")
MODES = {"loopconv": 1, "matmul": 2, "matmul_per_row": 1}      # 每塊一列輸出時，每個指令就是這一列，兩種寫法相同


def calls(alloc):
    """每一層的執行方式。upstream：照上游 imagenet/resnet50.c；fastest：layer2、layer3 的 downsample 也用 LoopConv。"""
    return {l["name"]: "matmul" if l["k"] == l["s"] == 1 else "matmul_per_row" if alloc == "upstream" and l["name"] in PER_ROW else "loopconv" for l in resnet.LAYERS}


def tiles_of_resnet(p, alloc, rule=None):
    """rule：搜尋時假設的（Q, merge_rows）；不寫就是 p 自己的，也就是這個設定自己的最佳切塊。"""
    how, d, m = calls(alloc), p["dim"], (p["spad"], p["acc"])
    return {**{l["name"]: search_conv(resnet.key_of(l), d, *m, bandwidth(p), p["arrays"], how[l["name"]], *(rule or (p["q"], p["merge"]))) for l in resnet.LAYERS},
            "fc": gemm(1, resnet.FC_IN, resnet.FC_OUT, d, *m, p["arrays"])}


SHARED = (Q_GEMMINI, 0)                                        # R2～R7 共用的切塊：以 Q = 6、一列搜尋


def resnet_points():
    """§3.4 的 R1～R13：（設定, 分配, 搜尋切塊時假設的（Q, merge_rows））。R2～R7 用同一組切塊；R1、R8～R13 各用自己的最佳切塊。"""
    start, own = dict(spad=1024, acc=512), None
    return {"R1": (point(128, q=6), "upstream", own),
            **{f"R{i}": (point(128, q=q, merge=merge), "fastest", SHARED) for i, (q, merge) in enumerate(((6, 0), (12, 0), (24, 0), (0, 0), (6, 1), (0, 1)), 2)},
            "R8": (point(64, q=6), "upstream", own), "R9": (point(64, q=6, merge=1), "fastest", own),
            "R10": (point(64, 4, q=6), "upstream", own), "R11": (point(64, 4, q=6, merge=1), "fastest", own),
            "R12": (point(128, q=6, merge=1, **start), "fastest", own), "R13": (point(64, 4, q=6, merge=1, **start), "fastest", own)}


def resnet_formula(p, alloc, tiles):
    """53 層卷積的公式估計：（只算運算的 cycles, 搜尋用的成本）。fc 的切塊都相同，不算在內。"""
    how, compute, cost = calls(alloc), 0, 0
    for l in resnet.LAYERS:
        key, t = resnet.key_of(l), tiles[l["name"]]
        c = conv_compute(key, t, p["dim"], p["arrays"], p["q"], p["merge"], how[l["name"]])
        compute += c; cost += max(c, conv_move(key, t) / bandwidth(p)) + conv_drain(key, t, p["dim"], p["arrays"])
    return compute, cost


def own_tiles_gain():
    """R2～R7 改用自己的最佳切塊時，公式的（運算時間, 搜尋成本）比共用的切塊少幾 %。"""
    out = {}
    for name, (p, alloc, rule) in resnet_points().items():
        if rule:
            shared, own = (resnet_formula(p, alloc, tiles_of_resnet(p, alloc, x)) for x in (rule, None))
            out[name] = tuple(pct(a, b) for a, b in zip(shared, own))
    return out


def extra_runs(gain, limit=1.0):
    """要多跑一次自己切塊的點：run_resnet(p, alloc)，和共用切塊的結果比，用較快的一個。兩個估計有一個差超過 limit % 就算。"""
    return [name for name, g in gain.items() if max(map(abs, g)) > limit]


def write_resnet(alloc, tiles):
    """寫出模型與切塊檔，回傳模型名稱。切塊檔以形狀查表，形狀相同的層必須用同一種切塊。"""
    how, lines = calls(alloc), {}
    for l in resnet.LAYERS:
        o = resnet.out_of(l)
        total = dict(C=l["C"], M=l["M"], P=o, Q=o, S=l["k"], R=l["k"], X=l["s"])
        assert lines.setdefault(tuple(total.values()), line := tiling.mapping_line(total, tiles[l["name"]])) == line, l["name"]

    def edit(nodes, _):
        from onnx import helper
        for n in nodes:
            if n.name in how: n.attribute.append(helper.make_attribute("open_npu_conv_mode", MODES[how[n.name]]))
    text = "".join(lines.values())
    name = resnet.build_model(resnet.NATIVE, f"resnet50_{alloc}_{llm.hashlib.sha256((str(resnet.LAYERS) + text).encode()).hexdigest()[:12]}", edit)
    llm.put(lib.HOME / f"models/{name}/{name}.mapping", text)
    return name


def conv_loads(l, tile, p, call):
    loads, d, o, k, i = new_loads(p), p["dim"], resnet.out_of(l), l["k"], 0
    assert tile["S"] == tile["R"] == k
    for rows in cuts(o, tile["P"]):
        for width in cuts(o, tile["Q"]):
            cmds = commands(rows, width, d, p["merge"], call)
            for m in cuts(l["M"], tile["M"]):
                for c in cuts(l["C"], tile["C"]):
                    merged = 1 if c > d else min(k, d // c)        # kernel 同一列一起填進陣列的像素數
                    loads[i % len(loads)].add(rows * width * k * k * m * c, cmds, up(m, d) * k * up(k, merged) * up(c, d), d)
                i += 1
    return loads


def expected_resnet(p, alloc, tiles):
    """讀寫量與 MAC 數沿用 P4b 的函式（和運算指令的切法無關），指令數與時間下限照新的切法。"""
    how, out = calls(alloc), {}
    old = resnet.expected_ops(p["dim"], resnet.NATIVE, tiles)
    for l in resnet.LAYERS: out[l["name"]] = with_loads(old[l["name"]], conv_loads(l, tiles[l["name"]], p, how[l["name"]]), p)
    out["fc"] = with_loads(old["fc"], gemm_loads(1, resnet.FC_IN, resnet.FC_OUT, tiles["fc"], p), p)
    return {**out, **{o: with_loads(old[o], new_loads(p), p) for o in resnet.SKIPPED}}


def check_resnet(text, errors, cfg, p, alloc, tiles):
    r = parse(text)
    if errors: return list(errors), r, None
    want = expected_resnet(p, alloc, tiles)
    e = check_setup(text, cfg, p) + check_limits(r, p)
    if not resnet.logged_tiles_ok(text, tiles, True): e.append("fc 的切塊不符，或卷積沒有用切塊檔")
    if sum(w["macs"] for w in want.values()) != resnet.totals()["macs"]: e.append("期望的 MAC 數和各層形狀不符")
    return e + check_ops(r, want, p), r, want


def run_resnet(p, alloc, rule=None):
    """rule 同 tiles_of_resnet()。共用的切塊和自己的切塊寫在不同的 log。"""
    cfg, tiles = config(p), tiles_of_resnet(p, alloc, rule)
    log = lib.LOGS / f"p4d/resnet50-{alloc}/{name_of(p)}{'_shared-tiles' if rule else ''}.log"
    text, err = resnet.run_model(cfg, write_resnet(alloc, tiles), log, simulator("tiles"))
    return *check_resnet(text, err, cfg, p, alloc, tiles), log


# ---------- 只算運算的單層卷積（校正與新案例） ----------
MODEL_LOCK = threading.Lock()


def conv_model(c, mode=1, arrays=1):
    """單層卷積，每個陣列一塊；c 是一個陣列分到的卷積，整層的輸出 channel 是 c.M x 陣列數。和 rtl-scale/conv_predict.py 的 model() 相同（影像轉置，讓一列輸出沿 ONNX 的 H；stride 2 用輸出大小相同的 stride 1 代替），只多了節點屬性。mode=None：不寫屬性。"""
    from onnx import TensorProto, helper
    name, M = f"p4d_mode{mode}_{c.name}" + (f"_x{arrays}" if arrays > 1 else ""), c.M * arrays
    h, w = (o + c.k - 1 - 2 * c.p for o in (c.W, c.R))
    assert h == w or w != c.C
    init = [TensorProto(name="w", data_type=TensorProto.INT8, dims=[M, c.C, c.k, c.k]), TensorProto(name="b", data_type=TensorProto.INT32, dims=[M])]
    n = helper.make_node("Conv", ["in", "w", "b"], ["out"], name="conv", kernel_shape=[c.k] * 2, pads=[c.p] * 4, strides=[1, 1], dilations=[1, 1], group=1, **({"open_npu_conv_mode": mode} if mode else {}))
    g = helper.make_graph([n], name, [helper.make_tensor_value_info("in", TensorProto.INT8, [1, c.C, h, w] if h == w else [1, h, w, c.C])],
                          [helper.make_tensor_value_info("out", TensorProto.INT8, [1, M, c.W, c.R])], initializer=init)
    d = lib.HOME / "models" / name; d.mkdir(parents=True, exist_ok=True)
    data, f = helper.make_model(g).SerializeToString(), d / f"{name}.onnx"
    if not f.exists() or f.read_bytes() != data: f.write_bytes(data)
    t = dict(C=c.C, M=c.M, P=c.R, Q=c.W, S=c.k, R=c.k)
    llm.put(d / f"{name}.mapping", tiling.mapping_line({**t, "M": M}, t))
    return name


def conv_written(c, dim, arrays=1):
    """寫出的 bytes，照 ConvWS.cc 的 MOVOUT 分段：一個指令最多 D x D 個像素、D 個 channel，同一個指令內重複的 32-byte 位址只寫一次。channel 不是 32 的倍數時，相鄰像素會共用位址。"""
    M, n = c.M * arrays, 0
    for q in range(0, c.W, dim):
        for p in range(0, c.R, dim):
            pixels = [(i * c.R + j) * M for i in range(q, min(q + dim, c.W)) for j in range(p, min(p + dim, c.R))]
            for first in range(0, M, c.M):
                for m, size in zip(range(first, first + c.M, dim), cuts(c.M, dim)): n += len({x for a in pixels for x in range((a + m) // 32, (a + m + size - 1) // 32 + 1)})
    return n * 32


def conv_formula(c, dim, q=Q_GEMMINI, merge=0):
    """（只算運算的 cycles, 指令數）。c 是 rtl-scale/conv_cases.py 的 Case。"""
    cmds, blocks = commands(c.R, c.W, dim, merge), up(c.M, dim) * c.k * up(c.k, c.pixels(dim)) * up(c.C, dim)
    return compute_only(cmds, blocks, dim, q), blocks * len(cmds)


def conv_cycles(c, dim, q=Q_GEMMINI, merge=0, sim=None, tag="", mode=1, arrays=1):
    """回傳 dict(cycles, max_in_flight, errors, log)。記憶體設成運算途中不必等資料，和 P5a 相同。期望值是 q、merge 與公式，不看 log。sim：negative test 用的 Simulator。
    arrays：每個陣列各算一個 c，彼此不必等，所以每個陣列的 cycles 都要等於只有 1 個陣列時的公式；cycles 取最慢的陣列。"""
    p = point(dim, arrays, spad=65536 * arrays, acc=32768 * arrays, dma=1024 * arrays, stacks=min(4 * arrays, 8), q=q, merge=merge)          # ONNXim 最多 64 個 channel，也就是 8 個 stack
    with MODEL_LOCK: cfg, name = config(p), conv_model(c, mode, arrays)          # 同一個案例的不同陣列會同時跑，共用一個模型檔
    log = lib.LOGS / f"p4d/conv/{c.name}_{f'{arrays}x' if arrays > 1 else ''}{dim}_q{q}{'_merge' if merge else ''}{tag}.log"
    d = lib.HOME / "models" / name
    text, err = llm.cached(log, cfg, [llm.hashlib.sha256(f.read_bytes()).hexdigest() for f in (d / f"{name}.onnx", d / f"{name}.mapping")], sim or simulator("base"),
                           lambda: lib.run_sim(cfg, name, log, "debug", simulator=sim or simulator("base")))
    if err: return dict(cycles=None, max_in_flight=None, errors=err, log=log)
    r, (want, count) = parse(text), conv_formula(c, dim, q, merge)
    e = check_setup(text, cfg, p) + check_limits(r, p)
    if r["ops"]["conv"]["tiles"] != arrays: e.append(f"切成 {r['ops']['conv']['tiles']} 塊，應為 {arrays}")
    cyc = most = 0
    for i in range(arrays):
        g, at = [x for x in r["gemm"] if x["core"] == i], f"陣列 {i} " if arrays > 1 else ""
        if r["cores"][i]["macs"] != c.macs: e.append(f"{at}MAC 數 {r['cores'][i]['macs']}，應為 {c.macs}")
        if len(g) != count: e.append(f"{at}運算指令數 {len(g)}，應為 {count}")
        if not g: continue
        n, t = in_flight(g, dim, len(commands(c.R, c.W, dim, merge))), max(x["finish"] for x in g) - g[0]["issue"]
        if n != r["limits"][i]["max_in_flight"] or q and n > q - 1: e.append(f"{at}由每個指令重算，同時進行 {n} 個，Simulator 印的是 {r['limits'][i]['max_in_flight']}")
        if t != want: e.append(f"{at}{t} cycles，和手算的指令間隔相加 {want} 不同")
        cyc, most = max(cyc, t), max(most, n)
    size = {"act": (c.R + c.k - 1 - 2 * c.p) * (c.W + c.k - 1 - 2 * c.p) * c.C, "weight": c.k ** 2 * c.C * c.M, "out": c.R * c.W * c.M}
    for x, n_bytes in size.items():             # 讀寫過的位址剛好涵蓋整個 tensor；輸入 channel 是 32 的倍數時，讀取沒有重複
        got, once = r["operand"][x], up(n_bytes, 32) * 32 * arrays
        total = conv_written(c, dim, arrays) if x == "out" else once if c.C % 32 == 0 else got["bytes"]
        if (got["unique_bytes"], got["bytes"]) != (once, total): e.append(f"{x} 讀寫 {got} bytes，應為 {once}（不重複）、{total}")
    return dict(cycles=cyc, max_in_flight=most, errors=e, log=log)


# ---------- 判斷 ----------
pct = lambda a, b: 100 * (a / b - 1)


def judge(rows, limit=LIMIT):
    """rows：同一個 source 的 dict(case, array_dim, cycles, t1_cycles, errors)。加上誤差、和小一級陣列相比的加速比，以及 checker。"""
    at = {(r["case"], r["array_dim"]): r for r in rows}
    for r in rows:
        e, small = list(r.pop("errors")), at.get((r["case"], r["array_dim"] // 2))
        if r["cycles"] and r["t1_cycles"]:
            r["error_pct"] = f"{(x := pct(r['cycles'], r['t1_cycles'])):.2f}"
            if r["limit_pct"] and abs(x) > r["limit_pct"]: e.append(f"誤差 {x:+.1f}% 超過 {r['limit_pct']:g}%")
            if small and small["cycles"] and small["t1_cycles"]:
                r["speedup_error_pct"] = f"{(x := pct(small['cycles'] / r['cycles'], small['t1_cycles'] / r['t1_cycles'])):.2f}"
                if r["speedup_limit"] and abs(x) > limit: e.append(f"加速比誤差 {x:+.1f}% 超過 {limit:g}%")
        else: e.append("沒有 cycle 數")
        r["checker"] = "PASS" if not e else "FAIL: " + "；".join(e[:4])
        r.pop("speedup_limit")
    return rows


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n", restval=""); w.writeheader(); w.writerows(rows)


def selftest():
    """只算公式，約 1 分鐘。"""
    ok = True

    def expect(what, good):
        nonlocal ok; ok &= bool(good); print("PASS " if good else "FAIL ", what, flush=True)
    cfgs = [(d, s, a) for d in (64, 128) for s, a in ((8192, 1024), (1024, 512))]
    shapes = [(T * b, K, N) for T, _, b in llm.WORKLOADS.values() for K, N, _ in llm.FC.values()] + [(b, llm.H, llm.L["vocab"]) for b in (1, 32)]
    expect("1 個陣列時，內建切塊和 P4b 的 tiling.gemm()、tokens() 相同",
           all(gemm(*s, *c) == tiling.gemm(*s, *c) for s in shapes for c in cfgs) and all(tokens(T, 2 * n, s, r) == tiling.tokens(T, 2 * n, s, r) for T in (1, 32, 512) for n, r in ((llm.F, 1), (llm.H, 0)) for s in (1024, 8192)))
    expect("1 個陣列時，attention 的搜尋和 P4b 相同", all(search_attention(T, C + T, llm.DK, llm.SHARE, llm.KVH, d, s, a, 225, 1, d, 0, 0) == tiling.search_attention(T, C + T, llm.DK, llm.SHARE, d, s, a, 225) for T, C, _ in llm.WORKLOADS.values() for d, s, a in cfgs))
    expect("1 個陣列、沒有上限時，attention 的時間下限和 P4b 的 expected_ops() 相同",
           all(expected_llm(w, p, t)["attn.Attention.0"]["array_cycles"] == llm.expected_ops(p["dim"], w, t)["attn.Attention.0"]["array_cycles"]
               for w in llm.WORKLOADS for d, s, a in cfgs for p in [point(d, spad=s, acc=a)] for t in [tiles_of(w, p, "builtin")]))
    expect("4 個 64x64 的內建切塊和設計時試跑的 log 相同（5 個）", gemm(512, 1024, 512, 64, 2048, 256, 4) == (128, 1024, 128) and all(
        gemm(2, K, N, 64, 2048, 256, 4) == t for K, N, t in ((4096, 6144, (64, 4096, 128)), (4096, 4096, (64, 4096, 128)), (4096, 28672, (64, 4096, 128)), (14336, 4096, (64, 3584, 128)))))
    some = [(tuple(commands(rows, width, d, merge)), blocks, d, q) for rows, width in ((56, 14), (14, 56), (7, 7), (1, 28), (19, 4)) for blocks in (5, 700) for d in (64, 128) for q in (6, 12, 24, 0) for merge in (0, 1)]
    expect("搜尋切塊用的運算時間，和逐一計算每個指令的公式相差不到 0.1%", all(abs(pct(occupied(*x), block_ends(*x)[-1])) < 0.1 for x in some))
    for name, (p, alloc, rule) in resnet_points().items():
        t, d, how = tiles_of_resnet(p, alloc, rule), p["dim"], calls(alloc)
        w = expected_resnet(p, alloc, t); compute, _ = resnet_formula(p, alloc, t); worst = max((imbalance(w[l["name"]]["loads"]), l["name"]) for l in resnet.LAYERS)
        fits = True
        for l in resnet.LAYERS:                                # scratchpad 一列 D bytes，accumulator 一列 4D bytes，各分兩半輪流用
            x = t[l["name"]]; image = [x[i] * l["s"] + l["k"] - 1 if l["k"] > 1 else x[i] for i in "PQ"]
            fits &= up(x["C"], d) * image[0] * image[1] + up(x["M"], d) * l["k"] ** 2 * x["C"] <= p["spad"] * 1024 // d // 2 and up(x["M"], d) * x["P"] * x["Q"] <= p["acc"] * 1024 // (4 * d) // 2
        expect(f"{name} {name_of(p)} {alloc}，切塊{'與 R2～R7 共用' if rule else '用自己的'}：放得進兩種 SRAM 的一半；公式的運算時間 {compute / 1e3:.1f} 千 cycles，讀 {sum(sum(x['reads'].values()) for x in w.values()) / 1e6:.2f} MB；"
               f"最忙的陣列是平均的 {worst[0]:.3f} 倍{'（' + worst[1] + '）' if worst[0] > 1 else ''}，上限 1.15",
               fits and worst[0] <= 1.15 and sum(x["macs"] for x in w.values()) == resnet.MACS and all(t[n]["P"] == 1 for n in how if how[n] == "matmul_per_row"))
    key = (20, 3, 1, 1, 128, 256)
    a, b = (conv_compute(key, search_conv(key, 128, 8192, 1024, 225, 4, "loopconv", q), 128, 4, 6, 0, "loopconv") for q in (6, 0))
    expect(f"搜尋有算到指令數上限：一個 20x20 的小卷積，搜尋時不算上限，切出來的在 Q = 6 要 {b:.0f} cycles，算上限是 {a:.0f}", a < 0.99 * b)
    gain = own_tiles_gain()
    print("      R2～R7 改用自己的切塊，公式的（運算時間, 搜尋成本）少：" + "，".join(f"{n} {x:.2f}%、{y:.2f}%" for n, (x, y) in gain.items()) + f"；超過 1%、要多跑一次的：{extra_runs(gain) or '沒有'}")
    expect("差超過 1% 時會列出來", extra_runs({"a": (0, 0), "b": (1.1, 0), "c": (0, 1.1), "d": (-1.1, 0.9)}) == ["b", "c", "d"])
    how = [list(calls(a).values()) for a in ("upstream", "fastest")]
    expect("上游：33 層矩陣乘法、2 層逐列、18 層 LoopConv；最快：33、0、20", [[h.count(k) for k in MODES] for h in how] == [[18, 33, 2], [20, 33, 0]])
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build(VARIANTS)
        for n in VARIANTS: print(f"Simulator：{lib.rel(simulator(n))}")
    elif sys.argv[1:] == ["selftest"]: sys.exit(not selftest())
    else: sys.exit(__doc__)
