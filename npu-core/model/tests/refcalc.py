# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""期望值的計算與測試向量的寫檔。只用 64-bit 整數，不使用模型的任何程式碼。格式見 docs/data-structures.md §4。

Ref   ：依送入順序一次做一個指令，並記錄走到了哪些情況（bins）
Vector：把操作寫成向量檔，期望值同時由 Ref 算出
"""
from collections import Counter, deque
from pathlib import Path
import numpy as np

LOAD, MATMUL, STORE = 1, 2, 3
CMD_SP, CMD_ACC, CMD_PUSH, STATUS, ERROR = 0x0, 0x4, 0x8, 0xC, 0x10
ERRORS = ["BAD_OP", "BAD_ROWS", "BAD_ADDR", "NO_WEIGHT", "QUEUE_FULL"]
QDEPTH = 12
PUSH_BITS = 0xFFFF1FFF                       # CMD_PUSH 有定義的 bits


def wrap(v, bits):
    half = 1 << (bits - 1)
    return (np.asarray(v, np.int64) + half) % (2 * half) - half


def requant(x, n):
    """x / 2^n，四捨六入五取偶，再飽和到 INT8。用餘數和一半比大小，不用規格的位元寫法。"""
    x = np.asarray(x, np.int64); unit = 1 << n
    q, rem = np.floor_divide(x, unit), np.mod(x, unit)
    return np.clip(q + ((2 * rem > unit) | ((2 * rem == unit) & (q % 2 == 1))), -128, 127)


def unpack4(x, axis):
    """每個 byte 拆成兩個有號 INT4，沿 axis 展開成兩倍長，編號小的元素（低 4 bits）在前。A 用 axis = 1，weight 用 axis = 0。"""
    hi, lo = np.divmod(np.mod(np.asarray(x, np.int64), 256), 16); n = np.stack([lo, hi], axis + 1)
    shape = list(np.shape(x)); shape[axis] *= 2; n = n.reshape(shape); return n - 16 * (n > 7)


def pack4(x):
    """沿每一列把相鄰的兩個 INT4 打包成一個 byte，奇數時補 0。weight 是沿欄打包，用 pack4(B.T).T。"""
    x = np.asarray(x, np.int64); assert x.min() >= -8 and x.max() <= 7
    x = np.pad(x, ((0, 0), (0, x.shape[1] % 2))) % 16; b = x[:, 0::2] + 16 * x[:, 1::2]; return b - 256 * (b > 127)


def pack_w4(B, D):
    """W4 模式的 weight tile：B 每 2 × DIM 列一塊，不滿時補 0。這一塊的第 k 列放低 4 bits，第 DIM + k 列放高 4 bits。回傳 (DIM × 塊數) 列。"""
    B = np.asarray(B, np.int64); assert B.min() >= -8 and B.max() <= 7
    B = np.pad(B, ((0, -len(B) % (2 * D)), (0, 0))) % 16; t = B.reshape(-1, 2, D, B.shape[1]); b = (t[:, 0] + 16 * t[:, 1]).reshape(-1, B.shape[1]); return b - 256 * (b > 127)


def push_word(c): return c["op"] | c.get("wload", 0) << 2 | c.get("accum", 0) << 3 | c.get("fmt", 0) << 4 | c.get("int4", 0) << 5 | c.get("w4", 0) << 6 | c.get("whi", 0) << 7 | c.get("shift", 0) << 8 | c["rows"] << 16


class Ref:
    def __init__(s, dim):
        s.D = dim; s.SP, s.ACC, s.SUM_W = 128 * dim, 16 * dim, 16 + dim.bit_length() - 1
        s.sp, s.acc = np.zeros((s.SP, dim), np.int64), np.zeros((s.ACC, dim), np.int64)
        s.bins = Counter(); s.reset(first=True)

    def reset(s, first=False):
        if not first:
            for i, c in enumerate(s.q): s.bins[f"reset/{'執行中' if i == 0 else '等待中'}/{c['op']}"] += 1
        s.reg = {CMD_SP: 0, CMD_ACC: 0, CMD_PUSH: 0}; s.err = 0; s.q = deque(); s.fed = deque(); s.out = deque(); s.w = None; s.has_w = False
        s.sp_ok, s.acc_ok = np.zeros(s.SP, bool), np.zeros(s.ACC, bool); s.old = deque(maxlen=QDEPTH - 1); s.nw = 0; s.written = {}; s.lastm = None
    free = property(lambda s: QDEPTH - len(s.q))

    # ---------- 暫存器 ----------
    def read(s, addr):
        if addr == STATUS: s.bins[f"free/{s.free}"] += 1
        if addr not in (0, 4, 8, 12, 16): s.bins["apb/讀" + ("沒對齊" if addr % 4 else "不存在")] += 1
        return {**s.reg, STATUS: s.free, ERROR: s.err}.get(addr, 0)

    def write(s, addr, data, strb=0xF):
        """回傳 pslverr。"""
        if strb != 0xF: s.bins["apb/pstrb，位址" + ("存在" if addr in (0, 4, 8, 12, 16) else "不存在")] += 1; return 1
        if addr in (CMD_SP, CMD_ACC): s.reg[addr] = data & (0xFFFFFFFF if addr == CMD_SP else 0xFFFF)
        elif addr == ERROR:
            if s.err: s.bins["err/清除" if data & s.err else "err/寫到別的 bit"] += 1
            s.err &= ~data
        elif addr == CMD_PUSH: s.reg[addr] = data & PUSH_BITS; s.push()
        else: s.bins["apb/寫 STATUS" if addr == STATUS else "apb/寫" + ("沒對齊" if addr % 4 else "不存在")] += 1
        return 0

    def push(s):
        p, D, B = s.reg[CMD_PUSH], s.D, s.bins
        c = dict(op=p & 3, wload=p >> 2 & 1, accum=p >> 3 & 1, fmt=p >> 4 & 1, int4=p >> 5 & 1, w4=p >> 6 & 1, whi=p >> 7 & 1, shift=p >> 8 & 31, rows=p >> 16, sp=s.reg[CMD_SP] & 0xFFFF, w=s.reg[CMD_SP] >> 16, acc=s.reg[CMD_ACC])
        op, r = c["op"], c["rows"]; limit = {0: 1 << 16, LOAD: s.SP, MATMUL: D, STORE: s.ACC}[op]
        over = {k: v for k, on, v in (("SP", op in (LOAD, MATMUL), c["sp"] + r - s.SP), ("W", op == MATMUL and c["wload"], c["w"] + D - s.SP), ("ACC", op in (MATMUL, STORE), c["acc"] + r - s.ACC)) if on}      # 超出幾列
        cond = [op == 0, not 1 <= r <= limit, any(v > 0 for v in over.values()), op == MATMUL and not c["wload"] and not s.has_w, s.free == 0]
        if s.err: B["err/出錯後送的不收"] += 1; return
        hit = [e for e, x in zip(ERRORS, cond) if x]
        if hit:
            s.err = 1 << ERRORS.index(hit[0]); B["err/" + hit[0]] += 1
            for other in hit[1:]: B[f"err/{hit[0]} 先於 {other}"] += 1
            if hit[0] == "BAD_ROWS": B[f"rows/{op}/{'0' if r == 0 else '超出 1' if r == limit + 1 else '超出'}"] += 1
            if hit == ["BAD_ADDR"]:
                for k, v in over.items():
                    if v == 1: B[f"addr/{op}/{k} 超出 1 列"] += 1
            if op == LOAD and len(s.fed) == 2: B[f"err/{hit[0]} 拒絕 LOAD，已收 2 拍"] += 1
            return
        # ---------- 收下：先記錄情況 ----------
        if op != MATMUL and r == limit: B[f"rows/{op}/最大"] += 1
        if op == MATMUL: B[f"rows/{op}/{r}"] += 1
        for k, base, n, size in (("SP", c["sp"], r, s.SP // 4), ("W", c["w"], D, s.SP // 4), ("ACC", c["acc"], r, s.ACC // 2)):
            if k not in over: continue
            if over[k] == 0: B[f"addr/{op}/{k} 剛好用到最後一列"] += 1
            if base // size != (base + n - 1) // size: B[f"addr/{op}/{k} 跨 bank"] += 1
        c["use"] = [(k, m, base, n) for k, m, base, n, on in (("LOAD", "sp", c["sp"], r, op == LOAD), ("A", "sp", c["sp"], r, op == MATMUL), ("weight", "sp", c["w"], D, op == MATMUL and c["wload"]), ("MATMUL", "acc", c["acc"], r, op == MATMUL), ("STORE", "acc", c["acc"], r, op == STORE)) if on]
        for o in s.old:
            for kn, mn, bn, nn in c["use"]:
                for ko, mo, bo, no in o["use"]:
                    if mn != mo or (kn, ko) not in WAIT or (kn == ko and bn == bo): continue
                    lap = min(bn + nn, bo + no) - max(bn, bo)
                    if lap in (0, 1): B[f"dep/{kn} 等 {ko}/{'相鄰' if lap == 0 else '重疊 1 列'}"] += 1
                    if kn == ko and lap > 0: B["seq/ACC_ADDR 部分重疊"] += 1
        if op != MATMUL and c["int4"]: B[f"int4/{op} 的 INT4 = 1"] += 1
        if op == MATMUL and s.old and s.old[-1]["op"] == MATMUL and s.old[-1]["int4"] != c["int4"]: B[f"int4/緊接著的 MATMUL 換成 INT4 = {c['int4']}，WLOAD = {c['wload']}"] += 1
        if op != MATMUL and (c["w4"] or c["whi"]): B[f"w4/{op} 的 W4、WHI 不是 0"] += 1
        if op == MATMUL and c["w4"] and c["int4"]: B["w4/W4 = 1 時 INT4 = 1"] += 1
        if op == MATMUL and c["whi"] and not c["w4"]: B[f"w4/W4 = 0 時 WHI = 1，{mode(c)}"] += 1
        if op == MATMUL and s.old and s.old[-1]["op"] == MATMUL and mode(s.old[-1]) != mode(c) and "W4" in mode(c) + mode(s.old[-1]): B[f"w4/{mode(s.old[-1])} 之後緊接著 {mode(c)}，WLOAD = {c['wload']}"] += 1
        s.old.append(c)
        if op == MATMUL:
            s.has_w = True; s.nw = 0 if c["wload"] else s.nw + 1
            if s.nw == 2: B["seq/連續 2 個不換 weight"] += 1
            key = (c["acc"], r); prev = s.written.get(key)
            if prev is not None: B[f"seq/{'累加' if prev else '覆寫'}後{'累加' if c['accum'] else '覆寫'}"] += 1
            if c["accum"] and r == 1 and s.lastm == (c["acc"], 1): B["seq/r = 1 連續累加同一列"] += 1
            s.written[key] = c["accum"]; s.lastm = key
        s.q.append(c); s.run()

    # ---------- 執行 ----------
    def run(s):
        while s.q:
            c = s.q[0]; op, r = c["op"], c["rows"]
            if op == LOAD:
                if len(s.fed) < r: return
                s.sp[c["sp"]:c["sp"] + r] = [s.fed.popleft() for _ in range(r)]; s.sp_ok[c["sp"]:c["sp"] + r] = True
            elif op == MATMUL: s.matmul(c)
            else:
                if "beats" not in c:
                    a = slice(c["acc"], c["acc"] + r); assert s.acc_ok[a].all(), "STORE 讀了沒寫過的列"
                    x = s.acc[a]; c["beats"] = True
                    y = x.astype("<i4") if c["fmt"] else requant(x, c["shift"]).astype(np.int8)
                    if not c["fmt"]: s.note(x, c["shift"])
                    s.out.extend(np.frombuffer(y.tobytes(), np.int8).reshape(-1, s.D))
                if s.out: return
            s.q.popleft()

    def matmul(s, c):
        D, B, r = s.D, s.bins, c["rows"]
        if c["wload"]:
            assert s.sp_ok[c["w"]:c["w"] + D].all(), "weight 用了沒寫過的列"
            s.w = s.sp[c["w"]:c["w"] + D].copy()
        assert s.sp_ok[c["sp"]:c["sp"] + r].all(), "A 用了沒寫過的列"
        a = slice(c["acc"], c["acc"] + r); A, W = s.sp[c["sp"]:c["sp"] + r], s.w
        if c["w4"]:                                                          # 先取出 weight 的一半，再做一般的矩陣乘法
            W = unpack4(W, 0)[c["whi"]::2]
            for i in (-1, 1):
                for j in (-1, 1): B[f"w4/{'低高'[c['whi']]} 4 bits，A {'負 正'[i + 1]}、weight {'負 正'[j + 1]}"] += int((np.sign(A) == i).sum(0) @ (np.sign(W) == j).sum(1))
        elif c["int4"]:                                                      # 先展開成 K = 2 × DIM 的整數矩陣，再做一般的矩陣乘法
            for k, x in (("A", A), ("weight", W.T)):
                x = np.sign(unpack4(x, 1)); lo, hi = x[:, 0::2], x[:, 1::2]
                for i in (-1, 1):
                    for j in (-1, 1): B[f"int4/{k} 低{'負 正'[i + 1]}高{'負 正'[j + 1]}"] += int(((lo == i) & (hi == j)).sum())
            A, W = unpack4(A, 1), unpack4(W, 0)
        p = A @ W
        if c["w4"]:
            for x, y in (("最大", 1024), ("最小", -1016)): B[f"w4/陣列總和{x}"] += int((p == D * y).any())
        if not c["w4"] and c["int4"] and (p == D << 7).any(): B["int4/陣列總和最大"] += 1
        if (p == D << 14).any(): B["num/陣列總和最大"] += 1
        assert (wrap(p, s.SUM_W) == p).all()
        if c["accum"]: assert s.acc_ok[a].all(), "累加到沒寫過的列"; p = p + s.acc[a]
        x = wrap(p, 32); kind = "w4" if c["w4"] else "int4" if c["int4"] else "num"; B[kind + "/INT32 正向溢位"] += int((x < p).any()); B[kind + "/INT32 負向溢位"] += int((x > p).any())
        s.acc[a] = x; s.acc_ok[a] = True

    def note(s, x, n):
        s.bins[f"shift/{n}"] += 1; u = 1 << n; q, rem = np.floor_divide(x, u), np.mod(x, u); t = q + ((2 * rem > u) | ((2 * rem == u) & (q % 2 == 1)))
        tie = (2 * rem == u) & (np.abs(q) < 127)
        for neg in (0, 1):
            for odd in (0, 1): s.bins[f"num/剛好一半，商{'負' if neg else '正'}{'奇' if odd else '偶'}"] += int((tie & ((x < 0) == neg) & (q % 2 == odd)).sum())
        for v in (127, 128, -128, -129): s.bins[f"num/捨入後 {v}"] += int((t == v).sum())

    def feed(s, beats): s.fed.extend(np.asarray(beats, np.int8).reshape(-1, s.D)); s.run()

    def take(s, n):
        got = []
        for _ in range(n):
            got.append(s.out.popleft())
            if not s.out: s.run()
        return np.array(got, np.int8)


# 要等的組合（新的，較舊的）
WAIT = {("LOAD", "A"), ("LOAD", "weight"), ("A", "LOAD"), ("weight", "LOAD"), ("MATMUL", "MATMUL"), ("MATMUL", "STORE"), ("STORE", "MATMUL")}


def mode(c): return f"W4 {'低高'[c['whi']]}" if c["w4"] else "INT4" if c["int4"] else "INT8"


def required(D):
    """每一種 DIM 至少要走到一次的情況。沒走到就是測試不完整。"""
    want = [f"rows/2/{r}" for r in {1, 3, 4, D - 1, D}] + [f"rows/{o}/{k}" for o in (1, 2, 3) for k in ("0", "超出 1")] + ["rows/1/最大", "rows/3/最大"]
    for o, ks in ((1, ["SP"]), (2, ["SP", "W", "ACC"]), (3, ["ACC"])): want += [f"addr/{o}/{k} {x}" for k in ks for x in ("剛好用到最後一列", "超出 1 列", "跨 bank")]
    want += ["num/" + x for x in ["陣列總和最大", "INT32 正向溢位", "INT32 負向溢位"] + [f"剛好一半，商{a}{b}" for a in "正負" for b in "奇偶"] + [f"捨入後 {v}" for v in (127, 128, -128, -129)]]
    want += [f"shift/{n}" for n in range(32)] + [f"free/{n}" for n in range(13)]
    want += ["seq/" + x for x in ("覆寫後累加", "累加後覆寫", "累加後累加", "連續 2 個不換 weight", "r = 1 連續累加同一列", "ACC_ADDR 部分重疊")]
    want += [f"dep/{n} 等 {o}/{k}" for n, o in WAIT for k in ("相鄰", "重疊 1 列")]
    pairs = [(0, 1), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    want += ["err/" + e for e in ERRORS + [f"{ERRORS[a]} 先於 {ERRORS[b]}" for a, b in pairs] + ["清除", "寫到別的 bit", "出錯後送的不收"] + [f"{e} 拒絕 LOAD，已收 2 拍" for e in ("BAD_ROWS", "BAD_ADDR", "QUEUE_FULL")]]
    want += ["apb/" + x for x in ("讀不存在", "讀沒對齊", "寫不存在", "寫沒對齊", "寫 STATUS", "pstrb，位址存在", "pstrb，位址不存在")] + ["reset/執行中/1", "reset/執行中/3", "reset/等待中/2"]
    return want + required_int4() + ["int4/" + x for x in ("陣列總和最大", "INT32 正向溢位", "INT32 負向溢位")] + required_w4() + ["w4/" + x for x in ("陣列總和最大", "陣列總和最小", "INT32 正向溢位", "INT32 負向溢位")]


def required_int4():
    """INT4 的亂數指令也要走到的情況。"""
    return [f"int4/{k} 低{a}高{b}" for k in ("A", "weight") for a in "負正" for b in "負正"] + [f"int4/緊接著的 MATMUL 換成 INT4 = {m}，WLOAD = {w}" for m in (0, 1) for w in (0, 1)] + [f"int4/{op} 的 INT4 = 1" for op in (LOAD, STORE)]


def required_w4():
    """W4 的亂數指令也要走到的情況。"""
    modes = ("INT8", "INT4", "W4 低", "W4 高")
    return [f"w4/{h} 4 bits，A {a}、weight {b}" for h in "低高" for a in "負正" for b in "負正"] + [f"w4/{a} 之後緊接著 {b}，WLOAD = {w}" for a in modes for b in modes if a != b and "W4" in a + b for w in (0, 1)] + [f"w4/{op} 的 W4、WHI 不是 0" for op in (LOAD, STORE)] + ["w4/W4 = 1 時 INT4 = 1", "w4/W4 = 0 時 WHI = 1，INT8", "w4/W4 = 0 時 WHI = 1，INT4"]


class Vector:
    """calm：RTL 的 FREE 此時和時間無關（已經停下來，之後只送了排在停住的指令後面的指令）。不是的話，讀 STATUS 之前先等。"""
    def __init__(s, name, dim):
        s.name, s.ref, s.lines, s.ins, s.outs, s.calm = name, Ref(dim), [], [], [], False
        s.reset()

    def note(s, text): s.lines.append("# " + text)
    def wr(s, addr, data, strb=0xF): s.lines.append(f"W {addr:x} {data:x} {strb:x} {s.ref.write(addr, data, strb)}")
    def rd(s, *addrs):
        for a in addrs or (CMD_SP, CMD_ACC, CMD_PUSH, STATUS, ERROR):
            if a == STATUS and not s.calm: s.settle()
            s.lines.append(f"R {a:x} {s.ref.read(a):x} 0")
    def settle(s): s.lines.append("Q"); s.calm = True
    def reset(s): s.settle(); s.lines.append("X"); s.ref.reset()
    def silent(s): s.settle(); s.lines.append("N")

    def push(s, op, rows, raw=False, **k):
        """送一個指令；和目前內容相同的 CMD_SP、CMD_ACC 不重寫。raw：不先等 FREE > 0，也不檢查會不會被收下。"""
        c = dict(op=op, rows=rows, **k); r = s.ref
        for a, v in ((CMD_SP, c.get("w", 0) << 16 | c.get("sp", 0)), (CMD_ACC, c.get("acc", 0))):
            if r.reg[a] != v: s.wr(a, v)
        if raw: s.wr(CMD_PUSH, push_word(c)); return
        assert r.free > 0; r.write(CMD_PUSH, push_word(c)); assert not r.err, (s.name, c, r.err); s.lines.append(f"P {push_word(c):x}"); s.calm &= bool(r.q)

    def feed(s, beats):
        b = np.asarray(beats, np.int8).reshape(-1, s.ref.D)
        if len(b): s.ins.append(b.tobytes()); s.ref.feed(b); s.lines.append(f"I {len(b)}"); s.calm = False

    def take(s, n=None):
        """n 省略時收完目前所有的輸出。回傳收到的 beat。"""
        got = []
        while (n is None and s.ref.out) or (n or 0) > len(got): got.extend(s.ref.take(1))
        if got: s.outs.append(np.array(got, np.int8).tobytes()); s.lines.append(f"O {len(got)}"); s.calm = False
        return np.array(got, np.int8).reshape(-1, s.ref.D)

    def load(s, sp, data, **k): s.push(LOAD, len(data), sp=sp, **k); s.feed(data)

    def store(s, acc, rows, fmt=1, shift=0, **k):
        s.push(STORE, rows, acc=acc, fmt=fmt, shift=shift, **k); b = s.take()
        return np.frombuffer(b.tobytes(), "<i4" if fmt else np.int8).reshape(rows, s.ref.D).astype(np.int64)

    def end(s, folder):
        r = s.ref; s.take(); assert not r.q and not r.fed, s.name
        s.rd(STATUS, ERROR); s.silent(); d = Path(folder); d.mkdir(parents=True, exist_ok=True)
        (d / f"{s.name}.txt").write_text("\n".join(s.lines) + "\n"); (d / f"{s.name}.in.bin").write_bytes(b"".join(s.ins)); (d / f"{s.name}.out.bin").write_bytes(b"".join(s.outs))
        return r.bins
