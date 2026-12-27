#!/usr/bin/env python3
"""P5b：由 RTL 模擬的原始輸出重算結果，依 project-plan.md §3.6、§3.7、§3.9 判斷。只讀檔案，不執行模擬。檔案格式見 docs/data-structures.md §8。

用法（都用 .work/p4d/onnxim/venv/bin/python，需要 numpy）：
  check.py selftest                 用編造的 log 測試每一條規則，不需要模擬器（測試在 check_test.py）
  check.py run <前綴>               檢查一次模擬，印出錯誤與數字。前綴是檔名去掉副檔名
  check.py functional               .work/p5b/runs/func/ 與第三版的 runs-v3/func/ → functional.csv
  check.py measure                  .work/p5b/runs/measure/ 與第三版的 runs-v3/measure/ → measurements.csv、supply.csv（64x64 量完之後再加 overall.csv，第三版是 overall3.csv）
  check.py choice                   §3.9：印出候選甲（cha）、乙（chb）的比較，並確認 CANDIDATE 就是照規則該選的那一種
  check.py judge                    先由 log 重算，確認 CSV 相同，再逐條印出通過條件；有 64x64 的結果時，每一版另外印只列出的數字、換算的整體時間與 §3.6 該寫的結論
  check.py q12                      .work/p5b/runs-q12/ → q12.csv，並和 Q = 6 比（D19：B4、C4、D2 相差 1% 以內）。不影響上面的 CSV
  check.py compare <目錄甲> <目錄乙>  兩個目錄（例如 Mac 與 Modal）裡同名的模擬，原始輸出要完全相同

「checker」與「條件」分開：checker 是這次模擬可不可以採計（輸出、搬運量、位址、先後…），不是 PASS 就沒有 cycle 數；
條件是採計之後和門檻比，沒過仍然列出數字。百分比都用整數或分數比較，剛好等於門檻算通過。

64x64 有三版：第一版 N = 128、輸入矩陣 A 連續存放；第二版（§3.7，名稱有 _n256）N = 256、B 與 C 的 A 每列多留 64 bytes。這兩版已經結束，只剩採計舊的 log。
第三版（§3.9，名稱有 _n256_ch）用第二版的模擬器，只有 B 的位址不同；C、D、A、T 和第二版是同一份檔案，cycle 數也要相同，不同就停下來查。案例 AS（§3.9 的 A4S）只列出，不可以當成條件 4 的 A4。
第三版 B1、B4 的比較對象是 predictions2.csv 已經公開的值（§3.9「量測前的修改」，D23），不是新位址的 ONNXim；換成別的值，frozen_errors() 會擋下。
條件與門檻三版相同，結果放同一份 CSV，用 config 分。judge 三版都印；結束碼只看有 64x64 結果的最新一版。
one64_dp_pad、one64_dp_n256_nopad 是各只改一項的對照，只列出，不影響任何一條判斷。
"""
import csv, hashlib, json, multiprocessing, os, re, subprocess, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
W = ROOT / ".work/p5b"
RUNS = W / "runs"
HBM2_YAML = ROOT / "arch-explore/onnxim/configs/ramulator2_configs/HBM2_2Gbps.yaml"
up = lambda a, b: -(-a // b)

# ---------- 名稱 ----------
# n：max_in_flight_mem_reqs，由 check_rtl.py 對 Verilog 核對。pad：B、C 的輸入矩陣每列多留 64 bytes
CONFIGS = {f"{c}_{p}{s}": dict(group=g, dim=d, harts=h, dp=p == "dp", version=v, n=n, pad=v == 2) for v, s, n in ((1, "", 128), (2, "_n256", 256)) for c, g, d, h in (("quad16", "q16", 16, 4), ("one64", "o64", 64, 1), ("quad64", "q64", 64, 4)) for p in ("dp", "sp")}
for x in ("one64_sp", "one64_sp_n256", "quad16_sp_n256"): del CONFIGS[x]      # 沒有這幾份
COMPARE = ("one64_dp_pad", "one64_dp_n256_nopad")                      # §3.7 的對照，只列出。RTL 與模擬器用去掉 _pad、_nopad 的那一份
CONFIGS |= {COMPARE[0]: {**CONFIGS["one64_dp"], "version": 2, "pad": True}, COMPARE[1]: {**CONFIGS["one64_dp_n256"], "pad": False}}
CANDIDATES = ("cha", "chb")                                            # §3.9 的候選甲、乙
CANDIDATE = "chb"              # 選中的候選。照 §3.9 的規則選完，才改成 "cha" 或 "chb"（check.py choice 會核對）；固定預測之後不可以再改
CONFIGS |= {f"{x}_ch": {**CONFIGS[x], "version": 3} for x in ("one64_dp_n256", "quad64_dp_n256", "quad64_sp_n256")} | {f"quad16_dp_n256_{x}": {**CONFIGS["quad16_dp_n256"], "version": 3, "ch": x} for x in CANDIDATES}      # RTL 與模擬器用去掉 _ch、_cha、_chb 的那一份
NAMES = {v: dict(one=f"one64_dp{s}", dp=f"quad64_dp{s}", sp=f"quad64_sp{s}") for v, s in ((1, ""), (2, "_n256"), (3, "_n256_ch"))}      # 每一版要判斷的設定
NOW = 3                        # 還可以執行的那一版，之前的都已經結束
MEMORIES = {"m1_l50": 50, "m1_l100": 100, "m1_l200": 200, "m2": None}
Q12 = ("quad16_dp_q12", "quad64_dp_q12", "quad64_dp_n256_q12")                               # Q = 12（D19），其餘參數和去掉 _q12 的設定相同
SPREAD = ("AS", "ASCHK", "AIS", "AISCHK", "AIW", "AIWCHK")            # §3.9 的 A4S 與它的功能測試；AI 開頭的是 16x16 載入 int32 的，AIW 照 64x64 的 weight 排
MOVED = ("B", *SPREAD)                                                 # 第三版位址和第二版不同的案例，其餘是同一份檔案
FOUR = ("D2", "D1", "D0", "ACHK", "AICHK", *SPREAD)                    # 名稱沒有陣列數，固定用全部 4 個陣列
SUPPLY = ("A", "AI", "AS", "AIS", "AIW")
ALIAS, MEM_BASE, MEM_SIZE = 0x10_0000_0000, 0x8000_0000, 0x1000_0000
FILE_LIMIT, LOG_LIMIT = 200 * 1000 * 1000, 10 * 1000 * 1000

# 以下容許值 §3.6 沒有寫，是在這裡定的；除了第一個，都沒有在看到 RTL 結果之後改過
LATENCY_EXTRA = (0, 49)        # M1：單獨一筆讀取的延遲減 L_mem。三種設定至少差 50，所以延遲沒有生效時一定會超出。原本寫 (10, 60)，是由試建的 34 猜的；第一次量到 7 之後改成只看能不能分辨
START_SPREAD = 512             # 4 個陣列過 barrier 之後開始的時間最多差幾 cycles。先後執行時至少差一個工作（8,000 以上）
WINDOW_SLACK = 64              # CPU 讀到 mcycle 到 monitor 看到指令，中間的延遲
SYNC_LIMIT = 16                # 這個是 §3.6 寫的


def config_of(name): return CONFIGS[name.removesuffix("_q12") if name in Q12 else name]
def version_of(config): return config_of(config)["version"]
def rtl_of(config): return re.sub("_(nopad|pad|ch[ab]?)$", "", config)
def runs_of(config): return RUNS.with_name("runs-q12") if config in Q12 else RUNS.with_name("runs-v3") if version_of(config) == 3 else RUNS      # Q = 12 的結果分開放，正式的 CSV 才不會混進去；第三版的放新目錄，不動前兩版的


def split_case(case):
    """案例 → (ELF 的名稱, 同時工作的陣列數)。"""
    if case in FOUR: return case, 4
    if re.fullmatch(r"T_\d+x\d+x\d+", case): return case, 1
    if m := re.fullmatch(r"(AI|A|B|C)([14])|(ACHK)(1)", case): return m[1] or m[3], int(m[2] or m[4])      # ACHK1 給只有 1 個陣列的 one64_dp、one64_dp_n256
    raise ValueError(f"不認得的案例 {case}")


def stem(config, case, memory, run): return f"{config}_{case}_{memory}_run{run}"


def split_stem(s):
    m = re.fullmatch(r"((?:quad|one)\d+_[ds]p(?:_n256)?(?:_q12|_pad|_nopad|_ch[ab]?)?)_(.+)_(m1_l\d+|m2)_run(\d+)", s)
    if not m or m[1] not in (*CONFIGS, *Q12) or m[3] not in MEMORIES: raise ValueError(f"檔名不合格式：{s}")
    split_case(m[2])
    return m[1], m[2], m[3], int(m[4])


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
OTHER_PLACES = ("P5B_SIM_DIR", "P5B_CASES_DIR", "P5B_ELF_DIR")          # 試別的模擬器或 ELF 時才設的環境變數，名稱和 build_rtl.sh、cases.py 相同。只准用在 16x16
def place(env, name): return Path(os.environ.get(env, W / name))
def sim_dir(): return place("P5B_SIM_DIR", "sim")
def group_of(config, base):
    c = config_of(config)
    if c["version"] == 3 and base in MOVED:
        if not (ch := c.get("ch", CANDIDATE)): raise ValueError("還沒有選候選甲或乙（check.py 的 CANDIDATE），第三版的 B 與 AS 沒有案例")
        return f"{c['group']}_{ch}"
    return c["group"] + ("_pad" if c["pad"] and base in ("B", "C") else "")
def files_of(config, base):
    g = group_of(config, base); d = place("P5B_CASES_DIR", "cases") / g
    return dict(elf=place("P5B_ELF_DIR", "elf") / g / f"{base}.elf", data=d / f"{base}.bin", out=d / f"{base}.out.bin", layout=d / f"{base}.layout.json")
def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def expected_ids(config, base):
    """這次模擬該用的 RTL、程式、資料的 SHA-256，由現在的檔案算。sim：16x16 可以是 Mac 或 Modal 編的那一份；64x64 只認 Modal 的，功能測試與量測才會是同一個模擬器。"""
    f, r = files_of(config, base), rtl_of(config); sims = [sim_dir() / f"{r}_modal/sim.json"] if config_of(config)["dim"] == 64 else [sim_dir() / r / "sim.json", sim_dir() / f"{r}_modal/sim.json"]
    metas = [json.loads(s.read_text()) for s in sims if s.exists()]
    return dict(rtl=sha(W / f"rtl/{r}.sha256"), elf=sha(f["elf"]), data=sha(f["data"]) if f["data"].exists() else "-", sim=[m["sim_sha256"] for m in metas])


# ---------- 讀檔 ----------
C = r"(\d+|-)"
KV = lambda s: dict(x.split("=", 1) for x in s.split() if "=" in x)


def read_log(path):
    t = Path(path).read_text(errors="replace").splitlines()
    r = dict(header={}, rc=None, args={}, done=False, sync={}, reps={}, mem={}, channels={}, ae=[], lines=t)
    if t and t[0].startswith("P5B-RUN "): r["header"] = KV(t[0])
    if t and (m := re.fullmatch(r"P5B-END rc=(-?\d+)", t[-1])): r["rc"] = int(m[1])
    num = lambda v: None if v == "-" else int(v)
    for l in t:
        if l.startswith("P5B args "): r["args"] = KV(l)
        elif l == "P5B done": r["done"] = True
        elif m := re.fullmatch(rf"P5B sync hart=(\d+) cpu={C}", l): r["sync"][int(m[1])] = num(m[2])
        elif m := re.fullmatch(rf"P5B rep=(\d+) hart=(\d+) start={C} issued={C} end={C} barrier={C}", l):
            k = int(m[1]), int(m[2])
            if k in r["reps"]: r["reps"]["重複的行"] = {}
            r["reps"][k] = dict(zip(("start", "issued", "end", "barrier"), map(num, m.groups()[2:])))
        elif l.startswith("MEM model="): r["mem"] = KV(l)
        elif l.startswith("MEM channel="): v = KV(l); r["channels"][int(v["channel"])] = v
        elif l.startswith("AE "): r["ae"].append(l)
    return r


# 功能測試的 log 只准有這幾種行，不合的一律當成可能有 cycle 數
QUIET = [re.compile(p) for p in (
    r"P5B-RUN config=\S+ case=\S+ memory=\S+ run=\d+ stage=func .*", r"P5B-END rc=-?\d+", r"P5B args measure=0 active=\d+ inject=\d+ harts=\d+ dim=\d+ case=\S+",
    r"P5B sync hart=\d+ cpu=-", r"P5B rep=\d+ hart=\d+ start=- issued=- end=- barrier=-", r"P5B done",
    r"MEM model=\S+ latency=(\d+|-) channels=\d+ beat=\d+ id_bits=\d+ config_sha256=\S+ inject=\d+", r"MEM channel=\d+ reads=\d+ writes=\d+ order_wait=-", r"MEM args=missing",
    r"AE case M=\d+ K=\d+ N=\d+ DIM=\d+ df=WS inject=\d+ poison_bad=\d+", r"AE rec T1 rep=\d PASS cycles=- issue=- ex_busy=-", r"AE rec T1 rep=\d FAIL mismatches=\d+/\d+", r"AE result (PASS|FAIL)",
    r"[^\d]*(Error|error:|Assertion|FAILED)[^\d]*", r"")]


def has_cycles(prefix):
    """功能測試的輸出裡有沒有 cycle 數。回傳錯誤清單。"""
    p, e = str(prefix), []
    if bad := [l for l in Path(p + ".log").read_text(errors="replace").splitlines() if not any(q.fullmatch(l) for q in QUIET)]: e.append(f"功能測試的 .log 有不准出現的行，共 {len(bad)} 行")
    e += [f"功能測試不可以有 {x}" for x in (".stall", ".trace") if Path(p + x).exists()]
    for ext, pat in ((".rd", re.compile(r"\d+ - [0-9a-f]+ \d+ -")), (".wr", re.compile(r"\d+ (- [0-9a-f]+ [0-9a-f]+ [0-9a-f]+|ack -)"))):
        if Path(p + ext).exists():
            with open(p + ext) as f:
                if any(not pat.fullmatch(l.rstrip("\n")) for l in f): e.append(f"功能測試的 {ext} 有 cycle 數，或格式不符")
    return e


def read_rd(path):
    """讀取，依收完的順序。每個陣列一個 list：(發出的 cycle, 位址, bytes, 收完的 cycle)。"""
    num, out = (lambda v: None if v == "-" else int(v)), {}
    with open(path) as f:
        for l in f:
            h, t, a, n, d = l.split()
            out.setdefault(int(h), []).append((num(t), int(a, 16), int(n), num(d)))
    return out


def read_wr(path):
    """寫入 → {陣列: [(cycle, 這個 beat 的起點, 遮罩, 64 bytes)]}、{陣列: [回覆的 cycle]}。資料最右邊是最低位址，這裡轉成位址由低到高。"""
    num, beats, acks = (lambda v: None if v == "-" else int(v)), {}, {}
    with open(path) as f:
        for l in f:
            v = l.split()
            if v[1] == "ack": acks.setdefault(int(v[0]), []).append(num(v[2]))
            else: beats.setdefault(int(v[0]), []).append((num(v[1]), int(v[2], 16) & ~63, int(v[3], 16), bytes.fromhex(v[4])[::-1]))
    return beats, acks


# ---------- 功能：輸出、搬運量、位址 ----------
OFF = lambda addr: addr - ALIAS - MEM_BASE
span = lambda w: [(w["off"] + r * w.get("stride", 0), w["bytes"] // max(1, w.get("rows", 1))) for r in range(max(1, w.get("rows", 1)))]      # bytes 是整個範圍的合計，rows 列平分


def owners(L, active):
    """輸出區每個 byte 由哪個陣列寫，-1 是不該寫。"""
    own = np.full(L["out_bytes"], -1, np.int8)
    for h in range(active):
        for w in L["arrays"][h]["writes"]:
            for o, n in span(w): own[o - L["out_off"]:o - L["out_off"] + n] = h
    return own


def check_writes(beats, L, gold, active):
    """重組每次重複的輸出再逐 byte 比對。同一個 byte 第 k 次被寫到就是第 k 次重複，所以沒有 cycle 也能逐次檢查。"""
    own, n, reps = owners(L, active), L["out_bytes"], L["reps"]
    count, r = np.zeros(n, np.int32), dict(compared_bytes=int((own >= 0).sum()) * reps, wrong_bytes=0, missing_bytes=0, outside_bytes=0)
    for h, bs in beats.items():
        for _, addr, mask, data in bs:
            idx = np.flatnonzero(np.unpackbits(np.frombuffer(mask.to_bytes(8, "little"), np.uint8), bitorder="little")) + (OFF(addr) - L["out_off"])
            ok = (idx >= 0) & (idx < n)
            ok[ok] = own[idx[ok]] == h                                 # 寫到別的陣列的範圍也算範圍外
            ok[ok] = count[idx[ok]] < reps                             # 多寫一次也是
            r["outside_bytes"] += int((~ok).sum()); good = idx[ok]
            d = np.frombuffer(data, np.uint8)[idx - (OFF(addr) - L["out_off"])][ok]
            r["wrong_bytes"] += int((d != gold[good]).sum()); count[good] += 1
    r["missing_bytes"] = int((reps - count[own >= 0]).sum())
    return r


def check_dram(dump, L, gold, active):
    """模擬結束時 DRAM 裡的輸出區。沒有工作的陣列的範圍與空隙要維持 0xA5。"""
    want = np.where(owners(L, active) >= 0, gold, 0xA5).astype(np.uint8)
    return len(dump) == len(want) and bool((np.frombuffer(dump, np.uint8) == want).all())


def read_lines(ranges):
    """一次重複該讀的 64 bytes → 次數。"""
    c = Counter()
    for x in ranges:
        for o, n in span(x):
            for a in range(o // 64 * 64, o + n, 64): c[a] += x.get("times", 1)
    return c


def split_reads(rd, L, active):
    """去掉對時的那一筆，再依固定的筆數切成每次重複。每次重複結尾都有 fence，所以不同次不會交錯。回傳 ({(次, 陣列): [...]}, {陣列: 對時的那一筆}, 錯誤)。"""
    e, out, sync = [], {}, {}
    for h in range(L["harts"]):
        r = rd.get(h, [])
        if not r or OFF(r[0][1]) != L["sync_off"] + 64 * h: e.append(f"陣列 {h} 的第一筆讀取不是對時用的那一筆"); continue
        if bad := sum(x[2] != 64 for x in r): e.append(f"陣列 {h} 有 {bad} 筆讀取不是 64 bytes")      # 下面都用筆數乘 64
        sync[h], r = r[0], r[1:]
        want = read_lines(L["arrays"][h]["reads"]) if h < active else Counter()
        n = sum(want.values())
        if len(r) != n * L["reps"]: e.append(f"陣列 {h} 讀了 {len(r) * 64} bytes，手算是 {n * 64 * L['reps']}")
        for k in range(L["reps"]):
            part = r[k * n:(k + 1) * n]; out[k + 1, h] = part
            if Counter(OFF(x[1]) for x in part) != want: e.append(f"陣列 {h} 第 {k + 1} 次重複讀的位址和案例清單不同")
    if extra := set(rd) - set(range(L["harts"])): e.append(f"有不存在的陣列 {sorted(extra)}")
    return out, sync, e


def split_writes(beats, L, active):
    """同樣用筆數切成每次重複；筆數由遮罩的 bytes 累計，到手算的寫入量就是一次。"""
    out, e = {}, []
    for h, bs in beats.items():
        total = sum(n for w in L["arrays"][h]["writes"] for _, n in span(w)) if h < active else 0
        k, got = 1, 0
        for i, b in enumerate(bs):
            out.setdefault((k, h), []).append((i, *b)); got += b[2].bit_count()
            if total and got == total: k, got = k + 1, 0
        if got or k != L["reps"] + 1: e.append(f"陣列 {h} 的寫入量切不成 {L['reps']} 次各 {total} bytes")
    if missing := [h for h in range(active) if L["arrays"][h]["writes"] and h not in beats]: e.append(f"陣列 {missing} 沒有寫入")
    return out, e


def check_path(rd, beats):
    """每一筆 DMA 都要走 L2 別名，而且落在 DRAM 裡。"""
    bad = sum(not ALIAS + MEM_BASE <= a < ALIAS + MEM_BASE + MEM_SIZE for x in (rd, beats) for r in x.values() for _, a, *_ in r)
    return [f"{bad} 筆 DMA 不在 L2 別名的範圍"] if bad else []


def check_channels(channels, rd, beats):
    """每個通道收到的筆數不可以少於 monitor 看到的 DMA（CPU 的存取也算在裡面，所以可以多）。通道 = 位址 [9:6]，一筆 32 bytes。"""
    if sorted(channels) != list(range(16)): return [f"記憶體通道是 {sorted(channels)}，應為 0～15"]
    r, w = Counter(), Counter()
    for x in rd.values():
        for _, a, *_ in x: r[OFF(a) >> 6 & 15] += 2
    for x in beats.values():
        for _, a, mask, _ in x: w[OFF(a) >> 6 & 15] += bool(mask & 0xffffffff) + bool(mask >> 32)
    return [f"通道 {c} 的{n}筆數比 DMA 少" for n, k, d in (("讀取", "reads", r), ("寫入", "writes", w)) for c in range(16) if int(channels[c][k]) < d[c]]


# ---------- 時間 ----------
def check_time(log, reads, sync, writes, acks, L, active):
    """時間起點、barrier、每次重複的讀寫都在 CPU 記的區間內、S 的先後。只有正式量測才有 cycle。"""
    e = []
    if sorted(log["sync"]) != list(range(L["harts"])): return ["對時的行數不符"]
    shift = {h: sync[h][0] - log["sync"][h] for h in sync}             # monitor 的 cycle 減 CPU 的 cycle
    if max(shift.values()) - min(shift.values()) > SYNC_LIMIT: e.append(f"各陣列的時間起點差 {max(shift.values()) - min(shift.values())} cycles，上限 {SYNC_LIMIT}")
    end_s = L["out_off"] + L["out_bytes"]
    second = [(t["off"], t["off"] + t["bytes"]) for t in L["tensors"] if t["role"] == "s" or t["name"].startswith("V")]          # attention 第二段讀的是 S 與 V
    for k in range(1, L["reps"] + 1):
        rep = [log["reps"][k, h] for h in range(active)]
        if any(not r["barrier"] <= r["start"] <= r["issued"] <= r["end"] for r in rep): e.append(f"第 {k} 次重複的 barrier、start、issued、end 順序不對")
        if max(r["barrier"] for r in rep) > min(r["start"] for r in rep) + SYNC_LIMIT: e.append(f"第 {k} 次重複有陣列還沒到 barrier，別的陣列就開始了")
        if (d := max(r["start"] for r in rep) - min(r["start"] for r in rep)) > START_SPREAD: e.append(f"第 {k} 次重複，各陣列開始的時間差 {d} cycles，不是同時工作")
        for h, r in enumerate(rep):
            lo, hi, rs = r["start"] + shift[h] - WINDOW_SLACK, r["end"] + shift[h], reads.get((k, h), [])
            if any(not lo <= x[0] <= x[3] <= hi for x in rs): e.append(f"陣列 {h} 第 {k} 次重複有讀取落在 start～end 之外")
            late = [o - L["out_off"] for w in L["arrays"][h]["writes"] if not w.get("after_end") for o, _ in span(w)[:1]]
            ws, my = writes.get((k, h), []), acks.get(h, [])
            if late and any(not lo <= w[1] <= hi for w in ws): e.append(f"陣列 {h} 第 {k} 次重複有寫入落在 start～end 之外")
            if late and ws and (len(my) <= ws[-1][0] or my[ws[-1][0]] > hi): e.append(f"陣列 {h} 第 {k} 次重複，end 時寫入還沒全部收到回覆")
            # S 讀回之前，寫它的那個 beat 要已經收到回覆：到那時收到的回覆數，要包含它與它之前的全部寫入
            last, area = {}, [t for t in L["tensors"] if t["role"] == "s"]
            for i, _, a, *_ in ws:
                if any(t["off"] <= OFF(a) + 63 and OFF(a) < t["off"] + t["bytes"] for t in area): last[OFF(a)] = i
            if last:
                if any(OFF(x[1]) in last and (last[OFF(x[1])] >= len(my) or my[last[OFF(x[1])]] >= x[0]) for x in rs): e.append(f"陣列 {h} 第 {k} 次重複，S 還沒寫完就讀回")
                if L["case"] == "D2" and (t := [x[0] for x in rs if any(a <= OFF(x[1]) < b for a, b in second)]) and min(t) <= my[max(last.values())]:
                    e.append(f"陣列 {h} 第 {k} 次重複，第二段的第一筆讀取早於第一段最後一筆寫入的回覆")
    return e


def read_stall(path, lo, hi):
    """完全落在 [lo, hi] 內的 256-cycle 區間相加 → {陣列: (bank 被擋住的 cycles, 閒置的 cycles)}。頭尾不滿一個區間的不算，所以會略少。"""
    out = {}
    for l in Path(path).read_text().splitlines():
        h, i, *b, idle = map(int, l.split())
        if lo <= i * 256 and (i + 1) * 256 <= hi: a = out.setdefault(h, [0, 0]); a[0] += sum(b); a[1] += idle
    return out


def supply(reads, sync, active, rep, row_bytes, n_reads):
    """資料供應。共同區間：最晚開始的陣列的第一個 beat 之後 1,024 cycles，到最早結束的陣列的最後一個 beat 之前 1,024 cycles。一筆就是一個 beat。
    回傳每個陣列 dict。row_bytes：scratchpad 或 accumulator 一列的 bytes，每 cycle 只能寫一列。n_reads：N，只用在公式。"""
    beats = [sorted(x[3] for x in reads[rep, h]) for h in range(active)]
    lo, hi = max(b[0] for b in beats) + 1024, min(b[-1] for b in beats) - 1024
    out = []
    for h, b in enumerate(beats):
        inside, lat = [t for t in b if lo < t <= hi], sync[h][3] - sync[h][0]
        w = Counter((t - lo - 1) // 256 for t in inside)
        out.append(dict(array=h, latency_cycles=lat, window_cycles=hi - lo, window_bytes=64 * len(inside), bytes_per_cycle=round(64 * len(inside) / (hi - lo), 2) if hi > lo else 0,
                        min_window=min((w[i] / 4 for i in range((hi - lo) // 256)), default=0), formula_bytes_per_cycle=round(min(row_bytes, 64 * min(1, n_reads / lat)), 2)))
    return out


WINDOW_MIN = 12000
def window_error(rows): return [f"4 個陣列共同的區間只有 {rows[0]['window_cycles']} cycles，至少要 {WINDOW_MIN}"] if len(rows) == 4 and rows[0]["window_cycles"] < WINDOW_MIN else []
def supply_ok(row): return row["window_cycles"] > 0 and row["window_bytes"] * 10 >= 576 * row["window_cycles"]          # 57.6 bytes/cycle


# ---------- 一次模擬 ----------
def check_header(log, config, case, memory, run, stage, ids, inject=0):
    h, (base, active), cfg, e = log["header"], split_case(case), config_of(config), []
    want = dict(config=config, case=case, memory=memory, run=str(run), stage=stage, inject=str(inject), mem_model=memory[:2], mem_latency=str(MEMORIES[memory] or "-"))
    if bad := [k for k, v in want.items() if h.get(k) != v]: e.append(f"第一行的 {'、'.join(bad)} 和檔名不符")
    if bad := [k for k in ("rtl", "elf", "data") if h.get(k) != ids[k]]: e.append(f"{'、'.join(bad)} 的 SHA-256 和現在的檔案不同")
    if h.get("sim") not in ids["sim"]: e.append("模擬器的 SHA-256 和 sim.json 不同")
    m = log["mem"]
    want = dict(model=memory[:2], latency=str(MEMORIES[memory] or "-"), channels="16", beat="32", id_bits="6", inject="0", config_sha256=sha(HBM2_YAML)[:12] if memory == "m2" else "-")
    if bad := [k for k, v in want.items() if m.get(k) != v]: e.append(f"記憶體模型實際的 {'、'.join(bad)} 和檔名不符")
    if log["rc"] != 0: e.append(f"結束碼是 {log['rc']}")
    want = dict(measure=str(int(stage == "measure")), active=str(active), inject=str(inject), harts=str(cfg["harts"]), dim=str(cfg["dim"]), case=base)
    if bad := [k for k, v in want.items() if log["args"].get(k) != v]: e.append(f"程式收到的 {'、'.join(bad)} 和檔名不符")
    return e


def check_t(log, case, dim, stage):
    """T：P5a 的程式自己逐元素比對。cycles 取第 1～3 次重複的中位數，同 P5a；第 0 次是暖機。"""
    M, K, N = map(int, case[2:].split("x")); t, e = "\n".join(log["ae"]), []
    if f"AE case M={M} K={K} N={N} DIM={dim} df=WS inject=0 poison_bad=0" not in t: e.append("T 的形狀或設定不符")
    v = re.findall(rf"^AE rec T1 rep=(\d) PASS cycles={C} issue={C} ex_busy={C}$", t, re.M)
    if [x[0] for x in v] != list("0123") or not t.endswith("AE result PASS"): return e + ["T 的四次重複沒有全部通過比對"], {}
    if stage == "func": return e, {}
    if any("-" in x for x in v): return e + ["T 沒有 cycle 數"], {}
    cyc = [int(x[1]) for x in v[1:]]
    return e, dict(cycles=sorted(cyc)[1], cycles_rep3=cyc[2], issue_cycles=int(v[2][2]))


def check_run(prefix, ids=None, inject=0):
    """檢查一次模擬。回傳 dict(key…, errors, func, meas, supply)。errors 不是空的時候，meas 與 supply 只供找原因，不可以寫進 CSV。"""
    p = str(prefix); config, case, memory, run = split_stem(Path(p).name)
    (base, active), cfg = split_case(case), config_of(config)
    out = dict(config=config, case=case, memory=memory, active_arrays=active, run=run, log=rel(p + ".log"), errors=[], func={}, meas={}, supply=[], max_read_latency=None)
    e = out["errors"]
    if not Path(p + ".log").exists(): e.append("沒有 .log"); return out
    log = read_log(p + ".log"); stage = log["header"].get("stage")
    if stage not in ("func", "measure"): e.append("第一行不合格式"); return out
    if big := [x for x, n in ((".log", LOG_LIMIT), *((x, FILE_LIMIT) for x in (".rd", ".wr", ".stall"))) if Path(p + x).exists() and Path(p + x).stat().st_size > n]: e.append(f"{big} 超過大小上限"); return out
    e += check_header(log, config, case, memory, run, stage, ids or expected_ids(config, base), inject)
    if stage == "func": e += has_cycles(p)
    if base.startswith("T_"):
        bad, out["meas"] = check_t(log, case, cfg["dim"], stage); e += bad
        M, K, N = map(int, case[2:].split("x")); out["func"] = dict(compared_bytes=4 * M * N * 4, wrong_bytes=0 if not bad else "", missing_bytes=0 if not bad else "", outside_bytes="", dram_match="")
        if out["meas"] and out["meas"]["cycles"] < up(M, cfg["dim"]) * up(K, cfg["dim"]) * up(N, cfg["dim"]) * cfg["dim"]: e.append("cycle 數小於陣列下限")
        return out
    if missing := [x for x in (".rd", ".wr", ".dram", *((".stall",) if stage == "measure" else ())) if not Path(p + x).exists()]: e.append(f"沒有 {'、'.join(missing)}"); return out
    f = files_of(config, base); L = json.loads(f["layout"].read_text()); gold = np.frombuffer(f["out"].read_bytes(), np.uint8)
    if L["dim"] != cfg["dim"] or L["harts"] != cfg["harts"] or len(gold) != L["out_bytes"]: e.append("layout.json 和設定不符"); return out
    if not log["done"] or set(log["reps"]) != {(k, h) for k in range(1, L["reps"] + 1) for h in range(active)}: e.append("程式沒有印完每個陣列的每次重複")
    rd, (beats, acks) = read_rd(p + ".rd"), read_wr(p + ".wr")
    out["func"] = {**check_writes(beats, L, gold, active), "dram_match": "yes" if check_dram(Path(p + ".dram").read_bytes(), L, gold, active) else "no"}
    if bad := [n for k, n in (("wrong_bytes", "值不對"), ("missing_bytes", "沒寫到"), ("outside_bytes", "寫到範圍外")) if out["func"][k]]: e.append("輸出有 byte " + "、".join(bad))
    if out["func"]["dram_match"] == "no": e.append("模擬結束時 DRAM 的輸出區不對")
    e += check_path(rd, beats) + check_channels(log["channels"], rd, beats)
    reads, sync, bad = split_reads(rd, L, active); e += bad
    writes, bad = split_writes(beats, L, active); e += bad
    if bad := [h for h in beats if len(beats[h]) != len(acks.get(h, []))]: e.append(f"陣列 {bad} 的寫入回覆筆數和寫入不同")
    if stage == "func" or e: return out                                # 有錯時不算時間，免得用錯的切法算出數字
    out["max_read_latency"] = max(x[3] - x[0] for v in reads.values() for x in v)      # 三次重複裡最長的；不寫進 CSV，只由 judge 列出
    out["start_spread"] = [max(s) - min(s) for k in range(1, L["reps"] + 1) for s in [[log["reps"][k, h]["start"] for h in range(active)]]]      # 每次重複，最晚與最早開始的陣列差幾 cycles；同樣只列出
    e += check_time(log, reads, sync, writes, acks, L, active)
    if MEMORIES[memory] and not all(MEMORIES[memory] + LATENCY_EXTRA[0] <= x[3] - x[0] <= MEMORIES[memory] + LATENCY_EXTRA[1] for x in sync.values()): e.append("單獨一筆讀取的延遲和 L_mem 不符，記憶體延遲可能沒有生效")
    t = {k: [log["reps"][k, h] for h in range(active)] for k in range(1, L["reps"] + 1)}
    took = lambda k: max(r["end"] for r in t[k]) - min(r["start"] for r in t[k])
    first = lambda k: min(x[0] for h in range(active) for x in reads[k, h])
    last = lambda k: max(acks[h][writes[k, h][-1][0]] for h in range(active)) if all((k, h) in writes for h in range(active)) else None
    gaps = [first(k + 1) - last(k) for k in range(1, L["reps"]) if last(k) is not None]
    shift = sync[0][0] - log["sync"][0]
    stall = read_stall(p + ".stall", min(r["start"] for r in t[2]) + shift, max(r["end"] for r in t[2]) + shift)
    stall = {h: v for h, v in stall.items() if h < active}             # 沒有工作的陣列一直閒置，不可以算進來
    moved = [(sum(x[2] for x in reads[2, h]), sum(w["bytes"] for w in L["arrays"][h]["writes"] if not w.get("after_end"))) for h in range(active)]
    out["meas"] = dict(cycles=took(2), cycles_rep3=took(3), last_array=max(range(active), key=lambda h: t[2][h]["end"]), issue_cycles=max(r["issued"] - r["start"] for r in t[2]),
                       barrier_cycles=max(r["start"] - r["barrier"] for r in t[2]), switch_cycles=max(gaps) if gaps else "", idle_cycles=max((v[1] for v in stall.values()), default=0),
                       bank_stall_cycles=max((v[0] for v in stall.values()), default=0), read_bytes=max(r for r, _ in moved), write_bytes=max(w for _, w in moved),
                       id_order_cycles=sum(int(c["order_wait"]) for c in log["channels"].values()) if memory == "m2" else "")
    least = max(L.get("array_min_cycles") or 0, up(max(r + w for r, w in moved), 64))
    if min(took(k) for k in t) < least: e.append(f"cycle 數 {min(took(k) for k in t)} 小於下限 {least}")
    if base in SUPPLY:
        out["supply"] = supply(reads, sync, active, 2, cfg["dim"] * (4 if base.startswith("AI") else 1), cfg["n"]); e += window_error(out["supply"])
    return out


def same_output(a, b):
    """兩次模擬的原始輸出是不是完全相同。第一行有開始時間與模擬器的雜湊，不比。"""
    diff = []
    for x in (".log", ".rd", ".wr", ".stall", ".dram"):
        f = [Path(str(p) + x) for p in (a, b)]
        if [g.exists() for g in f] == [False, False]: continue
        if not all(g.exists() for g in f): diff.append(x); continue
        g = [y.read_bytes() for y in f]
        if x == ".log": g = [y.split(b"\n", 1)[-1] for y in g]
        if g[0] != g[1]: diff.append(x)
    return diff


# ---------- 固定的預測 ----------
def section(path, title, text=None):
    """一節的文字：由標題到下一個同級或更高級標題之前。text：不讀檔，直接給內容。"""
    t = (Path(path).read_text() if text is None else text).splitlines(keepends=True)
    i = next((n for n, l in enumerate(t) if re.match(rf"#+ {re.escape(title)}", l)), None)
    if i is None: raise ValueError(f"{path} 沒有「{title}」這一節")
    level = len(t[i]) - len(t[i].lstrip("#"))
    j = next((n for n in range(i + 1, len(t)) if re.match(rf"#{{1,{level}}} ", t[n])), len(t))
    return "".join(t[i:j])


def frozen_hash(root, name):
    path, _, title = name.partition("#")
    return hashlib.sha256(section(root / path, title).encode()).hexdigest() if title else sha(root / path)


RTL_MULTI = "arch-explore/rtl-multi/"
FROZEN = {1: RTL_MULTI + "frozen.sha256", 2: RTL_MULTI + "frozen2.sha256", 3: RTL_MULTI + "frozen3.sha256"}
PREDICTIONS = {1: RTL_MULTI + "predictions.csv", 2: RTL_MULTI + "predictions2.csv", 3: RTL_MULTI + "predictions3.csv"}
CAUSE = RTL_MULTI + "cause_model.csv"           # 找原因的模型對兩種候選的 B1、B4 的預測（§3.9），欄位 candidate,case,start,cycles；start 是開始時間的名稱，見 STARTS。用來選候選，量完再列出差多少
SECTIONS = {1: ("project-plan.md#3.6", RTL_MULTI + "README.md#量測前已經看過的數字")}
SECTIONS[2] = (SECTIONS[1][0], "project-plan.md#3.7", SECTIONS[1][1], RTL_MULTI + "README.md#第二版量測前已經看過的數字")
SECTIONS[3] = (*SECTIONS[2][:2], "project-plan.md#3.9", *SECTIONS[2][2:], RTL_MULTI + "README.md#第三版量測前已經看過的數字")
SOURCES = ("arch-explore/rtl-scale/matmul_measurements.csv", rel(HBM2_YAML))          # 條件 1 的比較對象、HBM2 的設定
# 會影響結果或判斷的程式。predict.py freeze 會列這個目錄的全部程式，這裡是少了就不准量的
PROGRAMS = tuple(RTL_MULTI + n for n in ("ArchExploreMultiConfigs.scala", "build_rtl.sh", "cases.py", "check.py", "check_rtl.py", "dma_monitor.sv", "memory/build.sh", "memory/p5b_mem.cc", "memory/p5b_simdram.v",
           "onnxim_rtl.py", *sorted(f"patches/{f.name}" for f in (HERE / "patches").glob("*.patch")), "predict.py", "run.py", "simulate.py", "sw/build.sh", "sw/crt.S", "sw/p5b.c", "sw/p5b.ld", "sw/t1.c"))


def sim_name(config): return f".work/p5b/sim/{rtl_of(config)}_modal/sim.json"      # 64x64 唯一可以採計的模擬器


def names_of(config, base):
    """這個設定的這個案例用到的檔案，在固定清單裡的名稱。T 的期望值在 ELF 裡，沒有 .out.bin。"""
    g = group_of(config, base); case = f".work/p5b/cases/{g}/{base}"
    return dict(rtl=f".work/p5b/rtl/{rtl_of(config)}.sha256", elf=f".work/p5b/elf/{g}/{base}.elf", data=f"{case}.bin", layout=f"{case}.layout.json", **({} if base.startswith("T_") else dict(out=f"{case}.out.bin")))


def must_freeze():
    """frozen3.sha256 至少要有的項目。第三版不編譯，三個 64x64 的模擬器都已經有了，所以也要列。前兩版的清單不會再產生，也不用這裡的規則，但它們的預測檔與清單本身要列。"""
    n = NAMES[NOW]; used = {(conf, case) for conf in n.values() for case in (*(x for x, _ in POINTS_64.get(conf, ())), *FUNC_4.get(conf, FUNC_1))} | {(n["one"], x) for x in STEP4_T_MORE}
    files = {x for conf, case in used for x in names_of(conf, split_case(case)[0]).values()} | {sim_name(conf) for conf in n.values()}
    return [PREDICTIONS[NOW], *(x[v] for v in PREDICTIONS if v < NOW for x in (PREDICTIONS, FROZEN)), CAUSE, RTL_MULTI + "fit.csv", RTL_MULTI + "fit_ops.csv", *SOURCES, *PROGRAMS, *sorted(files), *SECTIONS[NOW]]


LISTED = ("listed_new_address", "listed_new_address_hash", "listed_cause_model")      # predictions3.csv 才有，只有 B1、B4 有值，都不影響判斷：原本的 ONNXim 用新位址的值（和 RTL 相同的通道、原本的雜湊）、找原因的模型三組開始時間的中位數
SAME_AS_2 = ("model_cycles", "model_cycles_hash", "supply_bytes_per_cycle", "array_min_cycles", "dma_min_cycles", "read_bytes", "write_bytes")


def reference_errors(rows, root):
    """第三版的比較對象（§3.9、D23）：B1、B4 要是第二版已經公開的值，不可以換成新位址的 ONNXim 或其他值；C、D、A、T 沒有改位址，也要和第二版是同一個值。AS 第二版沒有，不比。"""
    e = []
    try: old = predictions(Path(root) / PREDICTIONS[2])
    except (KeyError, ValueError) as x: return [f"讀不到第二版公開的值：{x}"]
    for (conf, case, m), r in rows.items():
        moved = split_case(case)[0] in MOVED; o = old.get((rtl_of(conf), case, m), {})
        if case != "AS": e += [f"{conf} {case} {m} 的 {k} 是 {r.get(k)}，第二版公開的是 {o.get(k)}{'；B1、B4 的比較對象要用第二版的值（D23）' if moved else ''}" for k in SAME_AS_2 if r.get(k) != o.get(k)]
        if case != "AS" and moved and (r.get("model") != "predictions2" or not all(re.fullmatch(r"[1-9]\d*", r.get(k) or "") for k in LISTED)): e.append(f"{conf} {case} {m} 的來源要寫 predictions2，而且要列出 {'、'.join(LISTED)}")
        elif (case == "AS" or not moved) and any(r.get(k) for k in LISTED): e.append(f"{conf} {case} {m} 沒有改位址，不該有只列出的值")
    return e


def missing_predictions(path, root=ROOT):
    """第三版 64x64 每一個要預測的點都要有一列，而且有數字：A 與 AS 是資料供應，其餘是模型 cycle 數。D0 只列出，模型沒有對應，有那一列就好。都有之後，再核對比較對象（reference_errors()）。"""
    try: rows = predictions(path)
    except KeyError: return [f"{Path(path).name} 的欄位不對"]
    except ValueError as x: return [str(x)]
    def good(conf, case, memory):
        r = rows.get((conf, case, memory)); v = r and r.get("supply_bytes_per_cycle" if split_case(case)[0] in SUPPLY else "model_cycles")
        return r is not None and (case == "D0" or bool(re.fullmatch(r"\d+(\.\d+)?", v or "")) and float(v) > 0)
    bad = [f"{conf} {case} {m}" for conf, points in POINTS_64.items() if version_of(conf) == NOW for case, m in points if not good(conf, case, m)]
    if bad: return [f"{Path(path).name} 少了 {len(bad)} 點的預測：{'、'.join(bad[:3])}{'…' if len(bad) > 3 else ''}"]
    return [f"{Path(path).name} 的比較對象不對，共 {len(e)} 處，例如 {e[0]}"] if (e := reference_errors(rows, root)) else []


def frozen_rows(root, v): return {n: h for h, n in (l.split("  ", 1) for l in (Path(root) / FROZEN[v]).read_text().splitlines() if l)}


def not_frozen(root, rows, names):
    """names 裡和固定時不同，或沒有列在清單裡的。"""
    def same(n):
        try: return frozen_hash(Path(root), n) == rows.get(n)
        except (OSError, ValueError): return False
    return [f"{n} 的 SHA-256 和固定時不同" for n in names if not same(n)]


def other_places():
    bad = [k for k in OTHER_PLACES if k in os.environ]
    return [f"設了環境變數 {'、'.join(bad)}，64x64 只能用正式的目錄"] if bad else []


def frozen_errors(root=ROOT):
    """第三版：frozen3.sha256 列的每一項都要和現在相同，must_freeze() 的每一項都要列，而且預測要完整。也不可以用環境變數換成別的 ELF、資料、模擬器：那些不是固定的那一份。"""
    if e := other_places(): return e
    if CANDIDATE not in CANDIDATES: return ["還沒有選候選甲或乙（check.py 的 CANDIDATE），不可以固定預測，也不可以量"]
    if not (Path(root) / FROZEN[NOW]).exists(): return ["還沒有固定預測（沒有 frozen3.sha256）"]
    rows = frozen_rows(root, NOW)
    return [f"frozen3.sha256 沒有 {n}" for n in must_freeze() if n not in rows] + not_frozen(root, rows, rows) + missing_predictions(Path(root) / PREDICTIONS[NOW], root)


def push_state(root=ROOT):
    """第三版的預測有沒有 commit 並 push，而且固定清單裡公開的檔案（不在 .work/ 的）在遠端的 main 都是固定的那一份。直接問遠端，不看本機記的 origin/main。回傳 (commit, commit 時間, 錯誤清單)。"""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    names = [FROZEN[NOW], PREDICTIONS[NOW]]
    if git("ls-files", "--error-unmatch", *names).returncode or git("status", "--porcelain", "--", *names).stdout.strip(): return "-", None, ["預測或 frozen3.sha256 還沒有 commit，或 commit 之後改過"]
    commit, when = git("log", "-1", "--format=%H %cI", "--", *names).stdout.split()
    r = git("ls-remote", "origin", "refs/heads/main")
    if r.returncode or not r.stdout.strip(): return commit, when, ["問不到遠端的 main，不能確認已經 push"]
    if git("merge-base", "--is-ancestor", commit, head := r.stdout.split()[0]).returncode: return commit, when, ["預測還沒有 push 到遠端的 main"]
    bad = []
    for n, h in frozen_rows(root, NOW).items():
        path, _, title = n.partition("#")
        if path.startswith(".work/"): continue
        got = subprocess.run(["git", "-C", str(root), "show", f"{head}:{path}"], capture_output=True)      # 用 bytes 比：有的 patch 有 CRLF，當成文字讀會被換掉
        try: good = got.returncode == 0 and hashlib.sha256(section(path, title, got.stdout.decode()).encode() if title else got.stdout).hexdigest() == h
        except ValueError: good = False
        if not good: bad.append(n)
    return commit, when, [f"遠端的 main 沒有固定的那一份 {'、'.join(bad[:3])}{'…' if len(bad) > 3 else ''}，共 {len(bad)} 個檔案"] if bad else []


@lru_cache(None)
def frozen_state(root):
    """(commit, commit 時間, 錯誤清單)。要問遠端，所以同一次執行只問一次。"""
    if e := frozen_errors(root): return "-", None, e
    return push_state(root)


def later(start, commit):
    """開始時間晚於 commit。缺欄位或格式不對算沒有。"""
    try: return datetime.fromisoformat(start) > datetime.fromisoformat(commit)
    except (TypeError, ValueError): return False


def finished_version_errors(h, config, base, root):
    """第一、二版已經結束，程式後來改過，所以不要求清單裡的程式和現在相同。改成確認：清單就是第一行寫的那個 commit 裡的那一份、那個 commit 在現在的歷史裡、
    開始時間比它晚，而且預測、條件文字與這次用到的檔案（RTL 清單、ELF、資料、期望值、位址表、1 個 64x64 的模擬器）都還是固定的那一份。"""
    if e := other_places(): return e
    v = version_of(config); f, name, commit, e = Path(root) / FROZEN[v], Path(FROZEN[v]).name, h.get("predictions_commit") or "-", []
    if not f.exists(): return [f"沒有 {name}"]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True)
    if h.get("frozen") != sha(f): e.append(f"第一行的 {name} 雜湊不符")
    if not re.fullmatch("[0-9a-f]{40}", commit) or git("merge-base", "--is-ancestor", commit, "HEAD").returncode: e.append("第一行的預測 commit 不在現在的歷史裡")
    else:
        if git("show", f"{commit}:{FROZEN[v]}").stdout != f.read_bytes(): e.append(f"第一行的預測 commit 裡的 {name} 不是現在這一份")
        if not later(h.get("start_utc"), git("show", "-s", "--format=%cI", commit).stdout.decode().strip()): e.append("開始時間早於預測的 commit，或第一行沒有開始時間")
    return e + not_frozen(root, frozen_rows(root, v), [PREDICTIONS[v], *SECTIONS[v], *SOURCES, *names_of(config, base).values(), *([sim_name(config)] if config_of(config)["harts"] == 1 else [])])


def check_frozen_header(log, config, case, root=ROOT):
    """64x64 的正式 log：第一行的預測 commit、固定清單的雜湊要對，開始時間要晚於那個 commit；RTL、ELF、資料、模擬器都要是固定的那一份（前兩版的 4 個 64x64 固定時還沒有編，清單裡沒有它的模擬器）。
    期望值與位址表也確認現在的檔案就是固定的，check_run() 用的就是它們。第一行缺欄位就是不符。"""
    h, v, base = log["header"], version_of(config), split_case(case)[0]
    if v < NOW: e = finished_version_errors(h, config, base, root)
    else: commit, when, e = frozen_state(root); e = list(e)
    if e: return e
    if v == NOW and (h.get("predictions_commit") != commit or h.get("frozen") != sha(Path(root) / FROZEN[v])): e.append(f"第一行的預測 commit 或 {Path(FROZEN[v]).name} 的雜湊不符")
    if v == NOW and not later(h.get("start_utc"), when): e.append("開始時間早於預測的 commit，或第一行沒有開始時間")
    rows, names = frozen_rows(root, v), names_of(config, base)
    for what, k in (("RTL", "rtl"), ("ELF", "elf"), ("資料", "data")):
        if h.get(k) is None or rows.get(names[k]) != h[k]: e.append(f"{what} 和固定時不同")
    if (v == NOW or config_of(config)["harts"] == 1) and json.loads((Path(root) / sim_name(config)).read_text())["sim_sha256"] != h.get("sim"): e.append("模擬器和固定時不同")
    return e


# ---------- 結果表 ----------
KEY = ["config", "case", "memory", "active_arrays"]
FUNC = KEY + ["run", "compared_bytes", "wrong_bytes", "missing_bytes", "outside_bytes", "dram_match", "checker", "log"]
MEAS = KEY + ["run", "cycles", "cycles_rep3", "model_cycles", "error_pct", "last_array", "issue_cycles", "barrier_cycles", "switch_cycles", "idle_cycles", "bank_stall_cycles", "id_order_cycles",
              "read_bytes", "write_bytes", "runs_identical", "condition", "checker", "log"]
SUPP = KEY + ["run", "array", "latency_cycles", "window_cycles", "bytes_per_cycle", "min_window", "formula_bytes_per_cycle", "condition", "checker", "log"]
OVER = ["scratchpad", "ratio_b", "ratio_c", "ratio_d", "switch_cycles", "t256_before", "t256_after", "t256_one128", "ratio_before", "ratio_after", "t256_one128_d18", "ratio_before_d18", "ratio_after_d18", "result"]
Q12_FIELDS = KEY + ["run", "stage", "compared_bytes", "wrong_bytes", "missing_bytes", "outside_bytes", "dram_match", "cycles", "cycles_rep3", "cycles_q6", "diff_pct", "checker", "log"]


def read_csv(path):
    with open(path, newline="") as f: return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = Path(path).with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n", extrasaction="ignore", restval=""); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def predictions(path=None):
    """{(設定, 案例, 記憶體): 一列}。16x16 的預測只用來找問題，由 predict.py small 寫在 .work/，不是正式的預測。"""
    out, version = {}, {Path(x).name: v for v, x in PREDICTIONS.items()}
    for f in [path] if path else [W / "predict/predictions_q16.csv", *(ROOT / x for x in PREDICTIONS.values())]:
        if not Path(f).exists(): continue
        rows, v = {(r["config"], r["case"], r["memory"]): r for r in read_csv(f)}, version.get(Path(f).name)
        # 每一版的檔案只能有那一版要量的點，否則第二版的檔案可以蓋掉第一版的預測
        if v and (bad := [x for x in rows if x[0] not in POINTS_64 or version_of(x[0]) != v or x[1:] not in POINTS_64[x[0]]]): raise ValueError(f"{Path(f).name} 有不該有的點：{'、'.join(' '.join(map(str, x)) for x in bad[:3])}")
        out |= rows
    return out


def model_of(pred, config, case, memory):
    """單 port 的模型值和雙 port 相同（模型沒有 port 的限制），Q = 12 也是。T 和記憶體無關。"""
    return pred.get((config.removesuffix("_q12").replace("_sp", "_dp"), case, memory), {})


def condition_of(config, case, memory):
    """這一列用在 §3.6 的哪個通過條件；只列出的是空字串，§3.7 的對照與 §3.9 的 AS 也是。16x16 只有步驟 1 的條件，N = 256 的 16x16 沒有條件。"""
    c, (base, active) = config_of(config), split_case(case)
    if not c["dp"] or "_q12" in config or config in COMPARE or c["dim"] == 16 and c["version"] > 1: return ""
    if c["dim"] == 16: return "step1" if (case, memory) == ("AI4", "m1_l50") or base in ("B", "C") and memory == "m2" or base.startswith("T_") else ""
    if base.startswith("T_"): return "1"
    if base == "A" and memory in ("m1_l50", "m2"): return "2" if active == 1 else "4"
    return {"B1": "3;6", "C1": "3;6", "B4": "5;6", "C4": "5;6", "D2": "5;7", "D1": "7"}.get(case, "") if memory == "m2" else ""


def use(*places):
    global W, RUNS, CANDIDATE
    W, RUNS, CANDIDATE = places


def check_runs(prefixes):
    """依序檢查，結果的順序不變。數量多時分給 2 個行程（環境變數 P5B_JOBS 可以改），只為了快。"""
    n = int(os.environ.get("P5B_JOBS", 2))
    if n < 2 or len(prefixes) < 16: return [check_run(p) for p in prefixes]
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=use, initargs=(W, RUNS, CANDIDATE)) as pool: return list(pool.map(check_run, prefixes, chunksize=2))


def scan(stage, root=None, config=""):
    """一個階段的全部模擬（可以只看一個設定），依檔名排序；沒有指定目錄時，先是前兩版的，再接第三版的。有原始輸出但沒有 .log 的（中途失敗）也要列出來。"""
    out = []
    for top in [Path(root)] if root else [runs_of(config)] if config else [RUNS, RUNS.with_name("runs-v3")]:
        d = top / stage
        stems = sorted({f.name.rsplit(".", 1)[0] for f in d.glob(f"{config}*") if f.suffix in (".log", ".rd", ".wr", ".stall", ".dram")}) if d.exists() else []
        stems = [s for s in stems if not config or split_stem(s)[0] == config]      # one64_dp 不可以連 one64_dp_n256 也算進來
        for s, r in zip(stems, check_runs([d / s for s in stems])):
            if not root and runs_of(r["config"]) != top: r["errors"].append(f"放錯目錄，{r['config']} 的結果要在 {runs_of(r['config']).name}/")
            if r["meas"] and config_of(r["config"])["dim"] == 64: r["errors"] += check_frozen_header(read_log(d / f"{s}.log"), r["config"], r["case"])
            out.append(r)
    return out


verdict = lambda e: "PASS" if not e else "FAIL: " + "；".join(e[:4]).replace(",", "，")


def functional_rows(results): return [{**{k: r[k] for k in (*KEY, "run", "log")}, **r["func"], "checker": verdict(r["errors"])} for r in results]


def measure_rows(results, pred, root=None):
    """measurements.csv 與 supply.csv 的內容。checker 不是 PASS 的列不寫 cycle 與頻寬。"""
    rows, sup = [], []
    runs = {}
    for r in results: runs.setdefault((r["config"], r["case"], r["memory"]), []).append(r)
    for (config, case, memory), rs in runs.items():
        d = Path(root or runs_of(config)) / "measure"
        diff = [x for r in rs[1:] for x in same_output(d / stem(config, case, memory, rs[0]["run"]), d / stem(config, case, memory, r["run"]))]
        for r in rs:
            e = r["errors"] + ([f"重跑的 {'、'.join(sorted(set(diff)))} 和第一遍不同"] if diff else [])
            key = {k: r[k] for k in (*KEY, "run", "log")} | dict(condition=condition_of(config, case, memory), checker=verdict(e))
            m = model_of(pred, config, case, memory).get("model_cycles", "") if not e else ""
            v = {**r["meas"], "model_cycles": m, "error_pct": f"{(r['meas']['cycles'] / int(m) - 1) * 100:.2f}" if m else ""} if not e else {}
            rows.append({**key, **v, "runs_identical": ("no" if diff else "yes") if len(rs) > 1 else ""})
            for s in r["supply"]: sup.append({**key, "array": s["array"], **({k: s[k] for k in s if k in SUPP} if not e else {})})
            if split_case(case)[0] in SUPPLY and not r["supply"]: sup.append({**key, "array": ""})
    return rows, sup


# ---------- 通過條件（§3.6）。每個函式只收數字，selftest 才能測剛好等於門檻的情況 ----------
within = lambda a, b, num, den=100: abs(a - b) * den <= b * num        # |a ÷ b − 1| ≤ num/den


def cond1(rtl, p5a): return abs(rtl - p5a) <= 4 or within(rtl, p5a, 1)
def cond3(rtl, model): return within(rtl, model, 10)
def cond5_d2(rtl, overlap, apart): return cond3(rtl, overlap) and 2 * rtl <= overlap + apart + 2 * 1024          # 1,024：S 寫回再讀，模型沒有算
def cond6(rtl4, rtl1, model4, model1): return within(Fraction(rtl4 * model1), Fraction(rtl1 * model4), 5)
def cond7(d1, d2, overlap, apart): return Fraction(d1, d2) >= 1 + Fraction(1, 2) * (Fraction(apart, overlap) - 1)
def step1_limit(cycles, array_min, dma_min): return cycles * 10 <= 11 * max(array_min, dma_min)


def p5a_reference(dim):
    return {f"T_{r['M']}x{r['K']}x{r['N']}": int(r["t1_cycles"]) for r in read_csv(ROOT / "arch-explore/rtl-scale/matmul_measurements.csv") if r["array"] == f"{dim}x{dim}" and r["checker"] == "PASS"}


def good_rows(rows, config):
    """{(案例, 記憶體): 第 1 遍的那一列}，只收這個設定裡每一遍的 checker 都是 PASS 的。"""
    mine = [r for r in rows if r["config"] == config]
    bad = {(r["case"], r["memory"]) for r in mine if r["checker"] != "PASS"}
    return {(r["case"], r["memory"]): r for r in reversed(mine) if (r["case"], r["memory"]) not in bad}


STEP1_T = ("T_16x16x16", "T_32x32x32", "T_64x64x64", "T_64x256x64")
STEP4_T = ("T_64x64x64", "T_128x128x128", "T_128x1024x64")
TWICE = {"quad16_dp": (("T_32x32x32", "m1_l50"), ("AI4", "m2"), ("B4", "m2"), ("D2", "m2")),
         **{n["one"]: (("T_128x128x128", "m1_l50"),) for n in NAMES.values()}, **{n["dp"]: (("A4", "m2"), ("B4", "m2"), ("D2", "m2")) for n in NAMES.values()}}


# 64x64 要先固定預測的點，三版相同；第三版的 4 個陣列多一點只列出的 AS。單 port 的預測和雙 port 相同。最後是第二版只列出的對照
POINTS_64 = {**{n["one"]: [(t, "m1_l50") for t in STEP4_T] + [("A1", m) for m in MEMORIES] + [("B1", "m2"), ("C1", "m2")] for n in NAMES.values()},
             **{n["dp"]: [("A4", m) for m in ("m1_l50", "m1_l100", "m2")] + [(a, "m2") for a in ("B4", "C4", "D2", "D1", "D0")] for n in NAMES.values()}, **{x: [("B1", "m2"), ("C1", "m2")] for x in COMPARE}}
POINTS_64[NAMES[3]["dp"]].append(("AS", "m2"))
STEP4_T_MORE = ("T_16x16x16", "T_32x32x32", "T_256x64x64", "T_64x256x64", "T_64x64x256", "T_1x256x256")      # §3.6：T 有任何一個沒過，就跑 P5a 的全部 9 個
WORK_4 = ("B4", "C4", "D2")                                            # 單 port 與 Q = 12 要量的
# 64x64 的功能測試，兩種記憶體各一次。全部 PASS 才可以量同一個設定（§3.6 步驟 5、§3.7）。單 port 只測要量的案例與 scratchpad 的內容
FUNC_1 = ("ACHK1", "A1", "B1", "C1", *STEP4_T)
ALL_4 = ("ACHK", "A4", "B4", "C4", "D2", "D1", "D0")
FUNC_4 = {k: x for n in NAMES.values() for k, x in ((n["dp"], ALL_4), (n["sp"], ("ACHK", *WORK_4)), (n["dp"] + "_q12", ALL_4)) if k in (*CONFIGS, *Q12)}
FUNC_4[NAMES[3]["dp"]] += ("AS", "ASCHK")
FUNC_16 = {"cha": ("B1", "B4", "AIW", "AIWCHK", "AS", "ASCHK", "AIS", "AISCHK"), "chb": ("B1", "B4", "AIW", "AIWCHK")}      # 4 個 16x16 的功能測試，只有新的位址。AS、AIS 兩種候選是同一份 ELF，只跑一次；choice() 會確認真的相同
FUNC_MEMORIES = ("m1_l50", "m2")


def judge_step1(rows, results, layouts):
    """步驟 1 的 cycle 數條件，不含功能測試、negative test 與 Mac 對 Modal。回傳 [(條件, 說明, True／False／None)]，None 是沒有可採計的結果。
    B、C 用兩種 DMA 下限各算一次：①bytes ÷ 64（§3.6 的公式）②讀進 scratchpad 的列數。16x16 一列只有 16 bytes，②才是物理下限。"""
    g, out, p5a = good_rows(rows, "quad16_dp"), [], p5a_reference(16)
    r = next((x for x in results if (x["config"], x["case"], x["memory"], x["run"]) == ("quad16_dp", "AI4", "m1_l50", 1) and not x["errors"]), None)
    out.append(("AI4 每個陣列至少 57.6 bytes/cycle", "、".join(str(s["bytes_per_cycle"]) for s in r["supply"]) if r else "沒有結果", all(map(supply_ok, r["supply"])) if r else None))
    for c in ("B1", "B4", "C1", "C4"):
        row, L = g.get((c, "m2")), layouts[c[0]]
        for name, k in (("①bytes ÷ 64", "dma_min_cycles"), ("②列數", "dma_min_cycles_rows")):
            top = max(L["array_min_cycles"], L[k]); limit = 11 * top // 10
            out.append((f"{c} 不超過下限的 1.10 倍，DMA 下限用{name}", f"{row['cycles']}，上限 {limit}" if row else f"沒有結果，上限 {limit}", step1_limit(int(row["cycles"]), L["array_min_cycles"], L[k]) if row else None))
    for t in STEP1_T:
        row = g.get((t, "m1_l50"))
        out.append((f"{t} 和 P5a 相差 4 cycles 或 1% 以內", f"{row['cycles']}，P5a {p5a[t]}" if row else "沒有結果", cond1(int(row["cycles"]), p5a[t]) if row else None))
    for c, m in TWICE["quad16_dp"]: out.append(repeat_row(rows, "quad16_dp", c, m))
    return out


def repeat_row(rows, config, case, memory):
    v = [r for r in rows if (r["config"], r["case"], r["memory"]) == (config, case, memory)]
    return f"{config} {case} {memory} 重跑一遍，原始輸出相同", f"跑了 {len(v)} 遍", all(r["runs_identical"] == "yes" and r["checker"] == "PASS" for r in v) if len(v) >= 2 else None


def judge_64(rows, results, pred, v):
    """§3.6 的通過條件 0～7。v：哪一版。"""
    ONE, DP = NAMES[v]["one"], NAMES[v]["dp"]; one, four, out, p5a = good_rows(rows, ONE), good_rows(rows, DP), [], p5a_reference(64)
    model = lambda c, conf=DP: int(pred[conf, c, "m2"]["model_cycles"])
    cyc = lambda g, c: int(g[c, "m2"]["cycles"]) if (c, "m2") in g else None
    mine = [r for r in rows if r["config"] in NAMES[v].values() and split_case(r["case"])[0] not in SPREAD]      # AS 只列出，不屬於任何條件
    out.append(("0 功能：每次量測都通過檢查", f"{sum(r['checker'] == 'PASS' for r in mine)}/{len(mine)}", all(r["checker"] == "PASS" for r in mine) if mine else None))
    out += [("0 " + a, b, c) for conf in (ONE, DP) for x in TWICE[conf] for a, b, c in [repeat_row(rows, conf, *x)]]
    for t in (*STEP4_T, *(t for t in STEP4_T_MORE if any((r["config"], r["case"]) == (ONE, t) for r in rows))):
        row = one.get((t, "m1_l50"))
        out.append((f"1 {t} 和 P5a 相差 4 cycles 或 1% 以內", f"{row['cycles']}，P5a {p5a[t]}" if row else "沒有結果", cond1(int(row["cycles"]), p5a[t]) if row else None))
    def supplied(n, conf, case):
        for m in ("m1_l50", "m2"):
            r = next((x for x in results if (x["config"], x["case"], x["memory"], x["run"]) == (conf, case, m, 1) and not x["errors"]), None)
            out.append((f"{n} {case} {m} 每個陣列至少 57.6 bytes/cycle", "、".join(str(s["bytes_per_cycle"]) for s in r["supply"]) if r else "沒有結果", all(map(supply_ok, r["supply"])) if r else None))
    def compare(n, g, conf, c):
        a = cyc(g, c)
        out.append((f"{n} {c} 和模型相差 10% 以內", f"{a}，模型 {model(c, conf)}{'（第二版公開的值，D23）' if v == 3 and c[0] == 'B' else ''}", cond3(a, model(c, conf)) if a else None))
    supplied(2, ONE, "A1")
    for c in ("B1", "C1"): compare(3, one, ONE, c)
    supplied(4, DP, "A4")
    for c in ("B4", "C4", "D2"): compare(5, four, DP, c)
    d1, d2, (over, apart) = cyc(four, "D1"), cyc(four, "D2"), (model("D2"), model("D1"))
    out.append(("5 D2 不超過重疊與不重疊的模型值各加 1,024 之後的中點", f"{d2}，上限 {(over + apart) / 2 + 1024:.1f}", cond5_d2(d2, over, apart) if d2 else None))
    for c in "BC":
        a, b, ma, mb = cyc(four, c + "4"), cyc(one, c + "1"), model(c + "4"), model(c + "1", ONE)
        out.append((f"6 {c}：4 個陣列 ÷ 1 個陣列，和模型相差 5% 以內", f"{a / b:.4f}，模型 {ma / mb:.4f}" if a and b else "沒有結果", cond6(a, b, ma, mb) if a and b else None))
    out.append(("7 D1 ÷ D2 至少有模型一半的好處", f"{d1 / d2:.4f}，至少 {1 + (apart / over - 1) / 2:.4f}" if d1 and d2 else "沒有結果", cond7(d1, d2, over, apart) if d1 and d2 else None))
    return out


def judge_step4(rows, results, pred, v):
    """步驟 4 的條件：0～3，只看這一版的 1 個 64x64。"""
    one = lambda x: [r for r in x if r["config"] == NAMES[v]["one"]]
    return [x for x in judge_64(one(rows), one(results), pred, v) if x[0][0] in "0123" and "quad64" not in x[0]]


def missing_points(rows, *configs):
    """§3.6 要量的點（含只列出的與重跑的）裡，還沒有可採計結果的。"""
    want = {conf: [(a, m, 1) for a, m in POINTS_64[conf]] + [(a, m, 2) for a, m in TWICE[conf]] for n in NAMES.values() for conf in (n["one"], n["dp"])} | {n["sp"]: [(a, "m2", 1) for a in WORK_4] for n in NAMES.values()}
    have = {(r["config"], r["case"], r["memory"], int(r["run"])) for r in rows if r["checker"] == "PASS"}
    return [stem(conf, *x) for conf in configs for x in want[conf] if (conf, *x) not in have]


def changed_errors(rows):
    """第三版的 C、D、A、T 和第二版是同一份 ELF 與模擬器，cycle 數要完全相同（§3.9）。不同，或第二版沒有可以比的結果，都要停下來查。"""
    e = []
    for k in NAMES[3]:
        new, old = (good_rows(rows, NAMES[v][k]) for v in (3, 2))
        for (case, m), r in sorted(new.items()):
            if split_case(case)[0] in MOVED: continue
            if not (o := old.get((case, m))): e.append(f"{NAMES[3][k]} {case} {m}：第二版沒有可採計的結果，不能比")
            elif bad := [f"{x} 是 {r.get(x)}，第二版 {o.get(x)}" for x in ("cycles", "cycles_rep3") if str(r.get(x)) != str(o.get(x))]: e.append(f"{NAMES[3][k]} {case} {m} 的 {'、'.join(bad)}")
    return e


def step3_errors(root=ROOT):
    """§3.9 的步驟 3（1 個 64x64）通過才准做步驟 4，只列出的點也要有結果，C、A、T 的 cycle 數也要和第二版相同。由 log 重算，不看 CSV。"""
    one, pred = NAMES[NOW]["one"], predictions(Path(root) / PREDICTIONS[NOW]); res = scan("measure", config=one); rows = measure_rows(res, pred)[0]
    bad = [what for what, _, ok in judge_step4(rows, res, pred, NOW) if not ok] + [f"{x} 沒有可採計的結果" for x in missing_points(rows, one)] + changed_errors(rows + measure_rows(scan("measure", config=NAMES[2]["one"]), {})[0])
    return [f"步驟 3 還沒有通過，不可以做步驟 4（4 個 64x64）；沒過或沒有結果的有 {len(bad)} 條，例如「{bad[0]}」"] if bad else []


def func_ok(config, case, memory):
    """這個案例的功能測試有沒有 PASS，由原始輸出重新檢查。第三版沒有改位址的案例，可以沿用第二版的功能測試，但那一次用的 RTL、ELF、資料、模擬器都要等於第三版現在要用的。"""
    if not check_run(runs_of(config) / "func" / stem(config, case, memory, 1))["errors"]: return True
    base, old = split_case(case)[0], rtl_of(config)
    return version_of(config) == 3 and base not in MOVED and (runs_of(old) / "func" / f"{stem(old, case, memory, 1)}.log").exists() and not check_run(runs_of(old) / "func" / stem(old, case, memory, 1), expected_ids(config, base))["errors"]


def func_errors(config):
    """64x64 的功能測試（4 個陣列的含 attention 的 D2、D1、D0）全部 PASS，才准量同一個設定。不看 CSV。"""
    todo = [(case, m) for case in FUNC_4.get(config, FUNC_1) for m in FUNC_MEMORIES]; bad = [stem(config, *x, 1) for x in todo if not func_ok(config, *x)]
    return [f"{config} 的功能測試還沒有全部 PASS，不可以量；沒過、沒有結果或不能沿用第二版的有 {len(bad)}/{len(todo)} 個，例如 {bad[0]}"] if bad else []


# ---------- 選候選甲或乙（§3.9） ----------
STARTS = ("rtl1", "rtl2", "rtl3")      # 找原因的模型用 RTL 量到的三組開始時間，選擇時取中位數；cause_model.csv 裡其他名稱的只列出
def pick_candidate(pairs):
    """pairs：[(甲的 B4, 乙的 B4)]，找原因的模型一對、4 個 16x16 的 RTL 一對。乙在兩對都不比甲慢超過 2%（剛好 2% 算可以）就用乙，否則用甲。"""
    return "chb" if all(b * 100 <= a * 102 for a, b in pairs) else "cha"


def cause_rows(root=ROOT):
    """cause_model.csv → {(候選, 案例): {開始時間: cycles}}。少了任何一點、少了 STARTS 的任何一組、甲與乙的開始時間不同，都停止。"""
    f = Path(root) / CAUSE; out = {}
    if not f.exists(): raise ValueError(f"沒有 {f.name}")
    for r in read_csv(f):
        if set(r) != {"candidate", "case", "start", "cycles"} or (r["candidate"], r["case"]) not in {(x, y) for x in CANDIDATES for y in ("B1", "B4")} or not re.fullmatch(r"[1-9]\d*", r["cycles"] or ""): raise ValueError(f"{f.name} 有不合格式的列：{r}")
        if r["start"] in out.setdefault((r["candidate"], r["case"]), {}): raise ValueError(f"{f.name} 的 {r['candidate']} {r['case']} {r['start']} 重複")
        out[r["candidate"], r["case"]][r["start"]] = int(r["cycles"])
    for case in ("B1", "B4"):
        a, b = (out.get((x, case), {}) for x in CANDIDATES)
        if not set(STARTS) <= set(a) or set(a) != set(b): raise ValueError(f"{f.name} 的 {case}：兩種候選要有相同的開始時間，而且要有 {'、'.join(STARTS)}")
    return out


NEGATIVE = {**{x: f"4 個 16x16，第三版 {x}：" for x in CANDIDATES}, "one64": "1 個 64x64，第三版：", "quad64": "4 個 64x64，第三版："}      # negative_tests.csv 裡第三版各部分的開頭


def negative_errors(part, root=ROOT):
    """§3.9 步驟 1、4 的 negative test 做完了沒有：5 個植入錯誤與 2 個改過的期望值都判 FAIL，2 個對照都 PASS。"""
    f = Path(root) / RTL_MULTI / "negative_tests.csv"; mine = [r for r in read_csv(f) if r["injected"].removeprefix("（對照組）").startswith(NEGATIVE[part])] if f.exists() else []
    good = Counter(r["expected"] for r in mine) == Counter(FAIL=7, PASS=2) and all(r["as_expected"] == "yes" and r["checker"] == r["expected"] for r in mine)
    return [] if good else [f"「{NEGATIVE[part]}」的 negative test 還沒有做完，或有不符預期的（negative_tests.csv 有 {len(mine)} 列）"]


def cause_middle(cause, ch, case):
    """找原因的模型，三組開始時間（STARTS）的中位數。"""
    return sorted(cause[ch, case][s] for s in STARTS)[1]


def choice(root=ROOT):
    """回傳 (要印的行, 錯誤清單)。錯誤：步驟 1 還沒有做完、有沒過的，或 CANDIDATE 不是照規則該選的。"""
    lines, e, small = [], [], {x: f"quad16_dp_n256_{x}" for x in CANDIDATES}
    try: cause = cause_rows(root)
    except ValueError as x: cause, e = {}, [str(x)]
    for x, conf in small.items():
        if bad := [stem(conf, case, m, 1) for case in FUNC_16[x] for m in FUNC_MEMORIES if check_run(runs_of(conf) / "func" / stem(conf, case, m, 1))["errors"]]: e.append(f"{conf} 的功能測試還沒有全部 PASS：{len(bad)}/{len(FUNC_16[x]) * len(FUNC_MEMORIES)} 個，例如 {bad[0]}")
    rows = [r for conf in small.values() for r in measure_rows(scan("measure", config=conf), {})[0]]; got = {x: good_rows(rows, conf).get(("B4", "m2")) for x, conf in small.items()}
    if lost := [conf for x, conf in small.items() if not got[x]]: e.append(f"{'、'.join(lost)} 的 B4（m2）沒有可採計的結果")
    pairs = ([("找原因的模型，三組開始時間的中位數", *(cause_middle(cause, x, "B4") for x in CANDIDATES))] if cause else []) + ([] if lost else [("4 個 16x16 的 RTL，HBM2", *(int(got[x]["cycles"]) for x in CANDIDATES))])
    lines += [f"B4，{what}：甲 {a}，乙 {b}，乙慢 {(b / a - 1) * 100:+.2f}%（上限 2%）" for what, a, b in pairs]
    lines += [f"只列出：找原因的模型，{case}，開始時間 {s}：甲 {a}，乙 {cause['chb', case][s]}" for case in ("B1", "B4") for s, a in cause.get(("cha", case), {}).items()]
    same = lambda *f: all(x.exists() for x in f) and len(set(map(sha, f))) == 1
    if bad := [x for x in FUNC_16["cha"] if x not in FUNC_16["chb"] and not same(*(files_of(conf, x)["elf"] for conf in small.values()))]: e.append(f"兩種候選的 {'、'.join(bad)} 不是同一份 ELF，不能只測一種")
    if not e:
        want = pick_candidate([x[1:] for x in pairs]); lines.append(f"照 §3.9 的規則該選 {want}")
        if CANDIDATE != want: e.append(f"check.py 的 CANDIDATE 是 {CANDIDATE}，照規則該是 {want}")
        e += negative_errors(want, root)
    return lines, e


@lru_cache(None)
def choice_errors(root=ROOT): return [f"§3.9 的步驟 1 還沒有通過：{'；'.join(e)}"] if (e := choice(root)[1]) else []


def is_64(r, v): return config_of(r["config"])["dim"] == 64 and version_of(r["config"]) == v      # 這一版的 64x64，含只列出的對照


LONG_READ = 2000               # 步驟 1 最長 1,121 cycles；超過這個值就提醒，不判 PASS／FAIL
def listed_64(rows, results, v):
    """這一版的 64x64 只列出、不判斷的數字（§3.6）。回傳要印的行。"""
    out, name = [], lambda r: f"{r['config']} {r['case']} {r['memory']}"
    for r in results:
        if is_64(r, v) and r["run"] == 1 and not r["errors"] and r["max_read_latency"]:
            out.append(f"讀取延遲最大值 {name(r)}：{r['max_read_latency']} cycles" + (f"，超過 {LONG_READ}，先查 TLToAXI4 是不是讀取回覆一直輪不到（README「修正後的限制」）" if r["max_read_latency"] > LONG_READ else ""))
    dp, sp = good_rows(rows, NAMES[v]["dp"]), good_rows(rows, NAMES[v]["sp"])
    for r in results:
        if (r["config"], r["case"]) == (NAMES[v]["dp"], "AS") and not r["errors"]: out.append(f"AS（§3.9 的 A4S，每 64 bytes 交錯）{r['memory']} 每個陣列 {'、'.join(str(s['bytes_per_cycle']) for s in r['supply'])} bytes/cycle；只列出，不是條件 4")
        if v == 3 and is_64(r, 3) and r.get("start_spread") and r["active_arrays"] == 4 and not r["errors"]: out.append(f"4 個陣列開始的時間最多差 {name(r)}（第 {r['run']} 遍）：三次重複是 {'、'.join(map(str, r['start_spread']))} cycles")
    for k in ((c, "m2") for c in WORK_4):
        if k in dp: out.append(f"{k[0]} 換一次運算的代價 {dp[k]['switch_cycles']} cycles、陣列閒置 {dp[k]['idle_cycles']} cycles、為了照 ID 順序多等 {dp[k]['id_order_cycles']} cycles（16 個通道合計）")
        if k in dp and k in sp: out.append(f"{k[0]} 單 port 比雙 port 慢 {(int(sp[k]['cycles']) / int(dp[k]['cycles']) - 1) * 100:.1f}%；bank 要讀但被寫入擋住：單 port {sp[k]['bank_stall_cycles']}、雙 port {dp[k]['bank_stall_cycles']} cycles")
    return out


def compare_table(rows):
    """§3.7 的對照：B1、C1（HBM2）的 cycles，以及和同一種位址排列的模型差多少，分出兩項修改各自的效果。只列出。"""
    def cell(config, case):
        r = good_rows(rows, config).get((case, "m2")); return f"{r['cycles']}（模型 {r['model_cycles']}，差 {float(r['error_pct']):+.2f}%）" if r else "沒有可採計的結果"
    return [f"{case}，{n}：A 連續存放 {cell(a, case)}；每列多留 64 bytes {cell(b, case)}" for case in ("B1", "C1") for n, a, b in (("N = 128", NAMES[1]["one"], COMPARE[0]), ("N = 256", COMPARE[1], NAMES[2]["one"]))]


def conclusion(rows, results, pred, over, v):
    """§3.6「結論怎麼寫」的那張表，回傳（代號, 該寫的結論）。None 是沒有結果，不可以當成沒過，也不可以當成通過。"""
    n, four, every = NAMES[v], judge_step4(rows, results, pred, v), judge_64(rows, results, pred, v)
    pick = lambda v, n, bad: [w for w, _, ok in v if w[0] in n and ok is bad]
    text = lambda v: "、".join(f"「{w}」" for w in v)
    if x := pick(four, "01", False): return "no_result", f"沒有結論，先修：{text(x)}沒有通過。不做步驟 5"
    if x := pick(four, "0123", None) or missing_points(rows, n["one"]): return "incomplete", f"步驟 4 還沒有做完，沒有結果的是{text(x)}"
    if x := pick(four, "23", False): return "stop_step4", f"停在步驟 4：單一陣列沒有達到，多陣列沒有量。沒過的是{text(x)}。照 §3.6「沒過時怎麼辦」找原因，不編譯也不執行 4 個 64x64{'；照 §3.7 回報，由使用者決定要不要做第二輪修正' if v == 2 else ''}"
    if not any(r["config"] in (n["dp"], n["sp"]) for r in rows): return "step5", "步驟 4 通過，可以做步驟 5"
    if x := pick(every, "01", False): return "no_result", f"沒有結論，先修：{text(x)}沒有通過"
    dp = next((o for o in over if o["scratchpad"] == "dp"), None)
    if (x := pick(every, "01234567", None) or missing_points(rows, n["dp"], n["sp"])) or not dp: return "incomplete", f"步驟 5 還沒有做完，沒有結果的是{text(x) or '換算的整體時間'}"
    ratio = f"換算的比值 {dp['ratio_after']}"
    if x := pick(every, "234567", False): return "not_met", f"沒有達到：{text(x)}沒過，{ratio}（{'超過' if dp['result'] == 'ask_user' else '不超過'} 1.10）。寫明差多少與原因，照 §3.6「沒過時怎麼辦」處理{'；數字交給使用者重新決定' if dp['result'] == 'ask_user' else ''}"
    if dp["result"] == "ask_user": return "ask_user", f"各項都在容許範圍內，但合起來比 1 個 128x128 慢超過 10%（{ratio}），由使用者決定"
    return "keep", f"在這些工作上，用雙 port scratchpad{'、N = 256、輸入每列多留 64 bytes ' if v == 2 else ' '}的 4 個 64x64 達到模型假設的資料供應，cycle 數和模型相差 10% 以內；{ratio}，D18 維持"


LIMITS_3 = "decode 的比較對象是第二版公開的模型值（D23）。4 個陣列在量測時幾乎同時開始，這個結果不涵蓋開始時間差很多的情況"


def conclusion3(rows, results, pred, over):
    """§3.9「結論怎麼寫」的那張表，回傳（代號, 該寫的結論）。三種結論是 keep_except_a4、not_met、ask_user，其餘是還沒有做完或要先查。條件 4 用連續存放的 A4，AS 不參與。"""
    n, four, every = NAMES[3], judge_step4(rows, results, pred, 3), judge_64(rows, results, pred, 3)
    pick = lambda v, n, bad: [w for w, _, ok in v if w[0] in n and ok is bad]
    text = lambda v: "、".join(f"「{w}」" for w in v)
    if x := changed_errors(rows): return "check_first", f"停下來查，沒有結論：和第二版同一份程式與模擬器，cycle 數卻不能確認相同，共 {len(x)} 點，例如 {x[0]}"
    if x := pick(four, "01", False): return "no_result", f"沒有結論，先修：{text(x)}沒有通過。不做步驟 4"
    if x := pick(four, "0123", None) or missing_points(rows, n["one"]): return "incomplete", f"步驟 3 還沒有做完，沒有結果的是{text(x)}"
    stop = "停下來，由使用者決定要不要改硬體，不再改軟體重試"
    if x := pick(four, "23", False): return "not_met", f"沒有達到：步驟 3 的{text(x)}沒過，不做步驟 4。{stop}"
    if not any(r["config"] in (n["dp"], n["sp"]) for r in rows): return "step4", "步驟 3 通過，可以做步驟 4"
    if x := pick(every, "01", False): return "no_result", f"沒有結論，先修：{text(x)}沒有通過"
    dp = next((o for o in over if o["scratchpad"] == "dp"), None)
    if (x := pick(every, "01234567", None) or missing_points(rows, n["dp"], n["sp"])) or not dp: return "incomplete", f"步驟 4 還沒有做完，沒有結果的是{text(x) or '換算的整體時間'}"
    ratio, failed = f"換算的比值 {dp['ratio_after']}", pick(every, "234567", False); a4 = [w for w in failed if w.startswith("4 A4 m2 ")]
    if x := [w for w in failed if w not in a4]: return "not_met", f"沒有達到：{text(failed)}沒過，{ratio}（{'超過' if dp['result'] == 'ask_user' else '不超過'} 1.10）。{stop}{'；數字交給使用者重新決定' if dp['result'] == 'ask_user' else ''}。{LIMITS_3}"
    if not a4: return "check_first", "停下來查，沒有結論：A4（HBM2）和第二版是同一份程式與模擬器，第二版沒過，這次卻通過"
    if dp["result"] == "ask_user": return "ask_user", f"除了{text(a4)}以外都在容許範圍內，但合起來比 1 個 128x128 慢超過 10%（{ratio}），由使用者重新決定。{LIMITS_3}"
    return "keep_except_a4", f"decode、prefill、attention 的 cycle 數和模型相差 10% 以內，前提是 decode 的資料照這種方式放；4 個陣列各自讀連續存放的資料時，供應沒有達到（{text(a4)}沒過）；{ratio}，D18 維持。{LIMITS_3}"


def listed_3(rows, cause, pred):
    """第三版另外列出、不判斷的：和第二版相同的點數，以及找原因的模型、原本的 ONNXim 用新位址，對 B1、B4 的預測和量到的差。cause：cause_rows() 的結果。"""
    new = [(NAMES[3][k], x) for k in NAMES[3] for x in good_rows(rows, NAMES[3][k]) if split_case(x[0])[0] not in MOVED]; e = changed_errors(rows)
    out = [f"C、D、A、T 的 cycle 數和第二版{'不能確認相同' if e else '完全相同'}（{len(new)} 點）", *e]
    for k, case in (("one", "B1"), ("dp", "B4")):
        r, p = good_rows(rows, NAMES[3][k]).get((case, "m2")), cause.get((CANDIDATE, case), {})
        out.append(f"找原因的模型預測 {case}：" + ("、".join(f"開始時間 {s} 是 {x}" + (f"（量到的 {int(r['cycles'])}，差 {(int(r['cycles']) / x - 1) * 100:+.2f}%）" if r else "") for s, x in p.items()) or "沒有") + ("" if r else "；沒有可採計的量測結果"))
        x = pred.get((NAMES[3][k], case, "m2"), {}); out.append(f"原本的 ONNXim 用新位址預測 {case}：{x.get(LISTED[0]) or '沒有'}" + (f"（量到的差 {(int(r['cycles']) / int(x[LISTED[0]]) - 1) * 100:+.2f}%）" if r and x.get(LISTED[0]) else "") + f"；原本的通道雜湊是 {x.get(LISTED[1]) or '沒有'}。只列出，比較對象是 {x.get('model_cycles')}")
    return out


# ---------- Q = 12（D19） ----------
def cond_q12(q12, q6): return within(q12, q6, 1)


def q12_table(base):
    """runs-q12/ 的每個模擬一列，功能測試與量測都放。base：Q = 6 的 measurements.csv 的列。"""
    d, out = runs_of(Q12[0]), []
    for stage in ("func", "measure"):
        res = scan(stage, d)
        for f, m in zip(functional_rows(res), measure_rows(res, {}, d)[0] if stage == "measure" else [{}] * len(res)):
            q6 = good_rows(base, f["config"].removesuffix("_q12")).get((f["case"], f["memory"]), {}).get("cycles", "") if m else ""
            cyc = m.get("cycles", ""); out.append({**f, **{k: m[k] for k in ("cycles", "cycles_rep3") if k in m}, "stage": stage, "checker": m.get("checker", f["checker"]), "cycles_q6": q6, "diff_pct": f"{(int(cyc) / int(q6) - 1) * 100:.2f}" if cyc and q6 else ""})
    return out


def judge_q12(rows):
    """[(條件, 說明, True／False／None)]。只看有結果的陣列大小；16x16 只用來確認 patch，64x64 才是 D19 要的。"""
    out = []
    for conf in (c for c in Q12 if any(r["config"] == c for r in rows)):
        mine = [r for r in rows if r["config"] == conf]; func = [r for r in mine if r["stage"] == "func"]
        miss = [f"{case} {m}" for case in ALL_4 for m in FUNC_MEMORIES if (case, m) not in {(r["case"], r["memory"]) for r in func}]
        out.append((f"{conf} 的功能測試", f"{sum(r['checker'] == 'PASS' for r in func)}/{len(func)} PASS" + (f"，還沒有 {'、'.join(miss)}" if miss else ""), None if miss else all(r["checker"] == "PASS" for r in func)))
        for case in WORK_4:
            r = next((r for r in mine if (r["stage"], r["case"], r["memory"], r["checker"]) == ("measure", case, "m2", "PASS") and r["cycles_q6"]), None)
            out.append((f"{conf} {case} 和 Q = 6 相差 1% 以內", f"{r['cycles']}，Q = 6 是 {r['cycles_q6']}" if r else "沒有結果", cond_q12(int(r["cycles"]), int(r["cycles_q6"])) if r else None))
    return out


# ---------- 換算成整體時間（§3.6） ----------
FC = ("attn.QKVgen", "attn.proj", "ffn.fc1", "ffn.fc2")
# D18 的 1 個 128x128：切塊不受容量限制，attention 實際放不下。取自 arch-explore/arch-params/README.md 的事後試跑（2 個 stack、每 cycle 兩列）。只用來另外列一種分母，不參與判斷
ONE128_D18 = dict(prefill=7356367, decode=1554370)


def overall(name, b, c, d, g, fit, ops):
    """b、c、d：（RTL, 模型）。小於 1 的比值用 1。g：換一次運算的代價。fit、ops：步驟 0 的兩個 CSV。
    判斷用的分母是步驟 0 的 1 個 128x128；另外列出用 D18 的 cycle 數當分母的比值（輸出層同步驟 0），它的 128x128 比較快，比值會比較大。
    decode 的「其餘不變」含整層與各運算相加的差額；prefill 的「全部的時間」用整層的 cycles（data-structures.md §8.5）。"""
    r = {k: max(Fraction(1), Fraction(*v)) for k, v in zip("bcd", (b, c, d))}
    whole = {x["point"]: int(x["cycles"]) for x in fit}
    op = {(x["point"], x["op"]): int(x["cycles"]) for x in ops}
    count = lambda p: sum(k[0] == p for k in op)
    def total(side, prefill, decode): return 32 * prefill + whole[f"{side}-output1"] + Fraction(256 * (32 * decode + whole[f"{side}-output32"]), 32)
    fc, att, layer = sum(op["4x64-decode", n] for n in FC), op["4x64-decode", "attn.Attention"], whole["4x64-decode"]
    decode = fc * r["b"] + att * r["d"] + (layer - fc - att) + g * count("4x64-decode")
    prefill = whole["4x64-prefill"] * r["c"] + g * count("4x64-prefill")
    before, after, one = total("4x64", whole["4x64-prefill"], layer), total("4x64", prefill, decode), total("1x128w2", whole["1x128w2-prefill"], whole["1x128w2-decode"])
    d18, show = total("1x128w2", *ONE128_D18.values()), lambda v: f"{float(v):.4f}"
    return dict(scratchpad=name, **{f"ratio_{k}": f"{float(v):.4f}" for k, v in r.items()}, switch_cycles=g, t256_before=round(before), t256_after=round(after), t256_one128=round(one),
                ratio_before=show(before / one), ratio_after=show(after / one), t256_one128_d18=round(d18), ratio_before_d18=show(before / d18), ratio_after_d18=show(after / d18), result="keep" if after * 10 <= 11 * one else "ask_user")


def overall_rows(rows, pred, v):
    """雙 port 用來判斷，單 port 只列出。B4、C4、D2 有任何一個沒有可採計的結果就不換算。g 取三個工作裡最大的。"""
    out = []
    for p in ("dp", "sp"):
        g = good_rows(rows, NAMES[v][p]); got = [g.get((c, "m2")) for c in WORK_4]
        if all(got): out.append(overall(p, *((int(r["cycles"]), int(model_of(pred, r["config"], r["case"], "m2")["model_cycles"])) for r in got), max(int(r["switch_cycles"]) for r in got), read_csv(HERE / "fit.csv"), read_csv(HERE / "fit_ops.csv")))
    return out


# ---------- 命令 ----------
OVERALL = {2: "overall.csv", 3: "overall3.csv"}
def tables():
    """由 log 重算全部的表 → {檔名: (列, 欄位)}，以及 judge 要用的原始結果。第一版沒有量 4 個 64x64，所以沒有換算的整體時間；第二、三版各一個檔。"""
    func, meas, pred = scan("func"), scan("measure"), predictions()
    rows, sup = measure_rows(meas, pred)
    t = {"functional.csv": (functional_rows(func), FUNC), "measurements.csv": (rows, MEAS), "supply.csv": (sup, SUPP)}
    for v, name in OVERALL.items():
        if o := overall_rows(rows, pred, v): t[name] = (o, OVER)
    return t, meas, pred


def compare_tables(t, root=HERE):
    """CSV 的每一格都要等於由 log 重算的。"""
    e = []
    for name, (rows, fields) in t.items():
        if not (root / name).exists(): e.append(f"沒有 {name}"); continue
        got, want = read_csv(root / name), [{k: str(r.get(k, "")) for k in fields} for r in rows]
        if len(got) != len(want): e.append(f"{name} 有 {len(got)} 列，重算是 {len(want)} 列")
        e += [f"{name} 第 {i} 列的 {k} 是 {a.get(k)}，重算是 {b[k]}" for i, (a, b) in enumerate(zip(got, want), 1) for k in fields if a.get(k) != b[k]]
    return e


def show(items):
    for what, note, ok in items: print(f"{'沒有結果' if ok is None else 'PASS' if ok else '沒過'}  {what}：{note}")
    return all(ok for *_, ok in items)


def compare(a, b):
    """a、b 都有的模擬，原始輸出要完全相同。"""
    names = [{f.stem for f in Path(d).glob("*.log")} for d in (a, b)]; both, bad = sorted(names[0] & names[1]), 0
    for s in both:
        d = same_output(Path(a) / s, Path(b) / s); bad += bool(d); print(f"{'不同：' + '、'.join(d) if d else '相同'}  {s}")
    print(f"{len(both)} 個同名的模擬，{len(both) - bad} 個完全相同；只有一邊有的 {len(names[0] ^ names[1])} 個")
    return bool(both) and not bad


def judge_version(v, rows, meas, pred, over):
    """印出一版 64x64 的每一條判斷、只列出的數字與結論。回傳有沒有通過。"""
    name = {1: "第一版（N = 128，A 連續存放）", 2: "第二版（N = 256，B、C 的 A 每列多留 64 bytes）", 3: "第三版（N = 256，decode 的資料分用記憶體通道）"}[v]; s = 3 if v == 3 else 4      # §3.9 把 1 個、4 個 64x64 叫做步驟 3、4
    print(f"{name}步驟 {s}（1 個 64x64）："); ok = show(judge_step4(rows, meas, pred, v))
    if any(r["config"] in (NAMES[v]["dp"], NAMES[v]["sp"]) for r in rows): print(f"{name}步驟 {s}、{s + 1} 合起來："); ok &= show(judge_64(rows, meas, pred, v))
    print("只列出，不判斷："); print("\n".join([*listed_64(rows, meas, v), *(compare_table(rows) if v == 2 else listed_3(rows, cause_rows(), pred) if v == 3 else [])]))
    for o in over: print(f"換算成整體時間，{o['scratchpad']}{'（只列出）' if o['scratchpad'] == 'sp' else ''}：和步驟 0 的 1 個 128x128 比，由 {o['ratio_before']} 變成 {o['ratio_after']} → {o['result']}；分母改用 D18 的 cycle 數（只列出），由 {o['ratio_before_d18']} 變成 {o['ratio_after_d18']}")
    code, note = conclusion3(rows, meas, pred, over) if v == 3 else conclusion(rows, meas, pred, over, v); print(f"{name}結論（{code}）：{note}")
    return code in ("keep_except_a4", "step4") if v == 3 else ok and code in ("keep", "step5")      # 第三版預期條件 4 的 A4 沒過


def main(a):
    if a == ["selftest"]:
        sys.modules["check"] = sys.modules["__main__"]                 # 測試共用這一份，不要再載入一次
        import check_test; return check_test.main()
    if a[:1] == ["run"] and len(a) == 2:
        r = check_run(a[1]); print(verdict(r["errors"])); print("\n".join(r["errors"][4:])); print(json.dumps({k: r[k] for k in ("func", *(() if r["errors"] else ("meas", "supply")))}, ensure_ascii=False, indent=1)); return not r["errors"]
    if a[:1] == ["compare"] and len(a) == 3: return compare(*a[1:])
    if a == ["functional"]:
        rows = functional_rows(scan("func")); write_csv(HERE / "functional.csv", rows, FUNC); bad = [r for r in rows if r["checker"] != "PASS"]
        print(f"functional.csv：{len(rows)} 列，{len(rows) - len(bad)} 列 PASS"); print("\n".join(f"{stem(*(r[k] for k in ('config', 'case', 'memory', 'run')))}：{r['checker']}" for r in bad)); return bool(rows) and not bad
    if a == ["measure"]:
        t, *_ = tables(); del t["functional.csv"]
        for n, (rows, fields) in t.items(): write_csv(HERE / n, rows, fields); print(f"{n}：{len(rows)} 列，{sum(r.get('checker', 'PASS') == 'PASS' for r in rows)} 列 PASS")
        bad = [r for r in t["measurements.csv"][0] if r["checker"] != "PASS"]
        print("\n".join(f"{r['config']} {r['case']} {r['memory']} run{r['run']}：{r['checker']}" for r in bad)); return bool(t["measurements.csv"][0]) and not bad
    if a == ["judge"]:
        t, meas, pred = tables()
        if e := compare_tables(t): print("\n".join(e[:30])); print(f"FAIL：CSV 和由 log 重算的有 {len(e)} 處不同"); return False
        rows, ok = t["measurements.csv"][0], True
        if any(config_of(r["config"])["dim"] == 16 and version_of(r["config"]) == 1 for r in rows):
            print("步驟 1（4 個 16x16）："); ok &= show(judge_step1(rows, meas, {c: json.loads(files_of("quad16_dp", c)["layout"].read_text()) for c in "BC"}))
        for v in NAMES:
            if any(is_64(r, v) for r in rows): done = judge_version(v, rows, meas, pred, t.get(OVERALL.get(v), ([], 0))[0]); ok = done if v > 1 else ok and done      # 結束碼只看有結果的最新一版
        # 前兩版沒過不影響結束碼，但它們的 log 要一直可以採計；預測或條件文字被改到時這裡會發現
        for v, name in ((1, "第一版"), (2, "第二版")):
            if bad := [r for r in rows if is_64(r, v) and r["checker"] != "PASS"]: print(f"FAIL：{name}的 64x64 有 {len(bad)} 個 log 不採計，例如 {bad[0]['config']} {bad[0]['case']}：{bad[0]['checker']}"); ok = False
        return ok
    if a == ["choice"]:
        lines, e = choice(); print("\n".join([*lines, *e])); print("PASS" if not e else "FAIL"); return not e
    if a == ["q12"]:
        rows = q12_table(measure_rows(scan("measure"), predictions())[0]); write_csv(HERE / "q12.csv", rows, Q12_FIELDS); print(f"q12.csv：{len(rows)} 列")
        print("\n".join(f"{r['config']} {r['case']} {r['memory']} {r['stage']}：{r['checker']}" for r in rows if r["checker"] != "PASS")); return bool(rows) and show(judge_q12(rows))
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1:]))
