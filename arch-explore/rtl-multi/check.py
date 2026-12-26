#!/usr/bin/env python3
"""P5b：由 RTL 模擬的原始輸出重算結果，依 project-plan.md §3.6 判斷。只讀檔案，不執行模擬。檔案格式見 docs/data-structures.md §8。

用法（都用 .work/p4d/onnxim/venv/bin/python，需要 numpy）：
  check.py selftest                 用編造的 log 測試每一條規則，不需要模擬器（測試在 check_test.py）
  check.py run <前綴>               檢查一次模擬，印出錯誤與數字。前綴是檔名去掉副檔名
  check.py functional               .work/p5b/runs/func/ → functional.csv
  check.py measure                  .work/p5b/runs/measure/ → measurements.csv、supply.csv（64x64 量完之後再加 overall.csv）
  check.py judge                    先由 log 重算，確認三個 CSV 相同，再逐條印出通過條件
  check.py compare <目錄甲> <目錄乙>  兩個目錄（例如 Mac 與 Modal）裡同名的模擬，原始輸出要完全相同

「checker」與「條件」分開：checker 是這次模擬可不可以採計（輸出、搬運量、位址、先後…），不是 PASS 就沒有 cycle 數；
條件是採計之後和門檻比，沒過仍然列出數字。百分比都用整數或分數比較，剛好等於門檻算通過。
"""
import csv, hashlib, json, os, re, subprocess, sys
from collections import Counter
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
CONFIGS = {f"{n}_{p}": dict(group=g, dim=d, harts=h, dp=p == "dp") for n, g, d, h in (("quad16", "q16", 16, 4), ("one64", "o64", 64, 1), ("quad64", "q64", 64, 4)) for p in ("dp", "sp")}
del CONFIGS["one64_sp"]                                                # 沒有這一份
MEMORIES = {"m1_l50": 50, "m1_l100": 100, "m1_l200": 200, "m2": None}
FOUR = ("D2", "D1", "D0", "ACHK", "AICHK")                             # 名稱沒有陣列數，固定用全部 4 個陣列
SUPPLY = ("A", "AI")
N_READS = 128                                                          # max_in_flight_mem_reqs，由 check_rtl.py 對 Verilog 核對
ALIAS, MEM_BASE, MEM_SIZE = 0x10_0000_0000, 0x8000_0000, 0x1000_0000
FILE_LIMIT, LOG_LIMIT = 200 * 1000 * 1000, 10 * 1000 * 1000

# 以下容許值 §3.6 沒有寫，是在這裡定的；除了第一個，都沒有在看到 RTL 結果之後改過
LATENCY_EXTRA = (0, 49)        # M1：單獨一筆讀取的延遲減 L_mem。三種設定至少差 50，所以延遲沒有生效時一定會超出。原本寫 (10, 60)，是由試建的 34 猜的；第一次量到 7 之後改成只看能不能分辨
START_SPREAD = 512             # 4 個陣列過 barrier 之後開始的時間最多差幾 cycles。先後執行時至少差一個工作（8,000 以上）
WINDOW_SLACK = 64              # CPU 讀到 mcycle 到 monitor 看到指令，中間的延遲
SYNC_LIMIT = 16                # 這個是 §3.6 寫的


def config_of(name): return CONFIGS[name.removesuffix("_q12")]


def split_case(case):
    """案例 → (ELF 的名稱, 同時工作的陣列數)。"""
    if case in FOUR: return case, 4
    if re.fullmatch(r"T_\d+x\d+x\d+", case): return case, 1
    if m := re.fullmatch(r"(AI|A|B|C)([14])|(ACHK)(1)", case): return m[1] or m[3], int(m[2] or m[4])      # ACHK1 給只有 1 個陣列的 one64_dp
    raise ValueError(f"不認得的案例 {case}")


def stem(config, case, memory, run): return f"{config}_{case}_{memory}_run{run}"


def split_stem(s):
    m = re.fullmatch(r"((?:quad|one)\d+_[ds]p(?:_q12)?)_(.+)_(m1_l\d+|m2)_run(\d+)", s)
    if not m or m[1].removesuffix("_q12") not in CONFIGS or m[3] not in MEMORIES: raise ValueError(f"檔名不合格式：{s}")
    split_case(m[2])
    return m[1], m[2], m[3], int(m[4])


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def place(env, name): return Path(os.environ.get(env, W / name))                # 試別的模擬器或 ELF 時才設環境變數，名稱和 build_rtl.sh、cases.py 相同
def sim_dir(): return place("P5B_SIM_DIR", "sim")
def files_of(config, base):
    g = config_of(config)["group"]; d = place("P5B_CASES_DIR", "cases") / g
    return dict(elf=place("P5B_ELF_DIR", "elf") / g / f"{base}.elf", data=d / f"{base}.bin", out=d / f"{base}.out.bin", layout=d / f"{base}.layout.json")
def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name


def expected_ids(config, base):
    """這次模擬該用的 RTL、程式、資料的 SHA-256，由現在的檔案算；sim 可以是 Mac 或 Modal 編的那一份。"""
    f, sims = files_of(config, base), [sim_dir() / config / "sim.json", sim_dir() / f"{config}_modal/sim.json"]
    metas = [json.loads(s.read_text()) for s in sims if s.exists()]
    return dict(rtl=sha(W / f"rtl/{config}.sha256"), elf=sha(f["elf"]), data=sha(f["data"]) if f["data"].exists() else "-", sim=[m["sim_sha256"] for m in metas])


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


def supply(reads, sync, active, rep, row_bytes):
    """資料供應。共同區間：最晚開始的陣列的第一個 beat 之後 1,024 cycles，到最早結束的陣列的最後一個 beat 之前 1,024 cycles。一筆就是一個 beat。
    回傳每個陣列 dict。row_bytes：scratchpad 或 accumulator 一列的 bytes，每 cycle 只能寫一列。"""
    beats = [sorted(x[3] for x in reads[rep, h]) for h in range(active)]
    lo, hi = max(b[0] for b in beats) + 1024, min(b[-1] for b in beats) - 1024
    out = []
    for h, b in enumerate(beats):
        inside, lat = [t for t in b if lo < t <= hi], sync[h][3] - sync[h][0]
        w = Counter((t - lo - 1) // 256 for t in inside)
        out.append(dict(array=h, latency_cycles=lat, window_cycles=hi - lo, window_bytes=64 * len(inside), bytes_per_cycle=round(64 * len(inside) / (hi - lo), 2) if hi > lo else 0,
                        min_window=min((w[i] / 4 for i in range((hi - lo) // 256)), default=0), formula_bytes_per_cycle=round(min(row_bytes, 64 * min(1, N_READS / lat)), 2)))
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
    out = dict(config=config, case=case, memory=memory, active_arrays=active, run=run, log=rel(p + ".log"), errors=[], func={}, meas={}, supply=[])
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
        out["supply"] = supply(reads, sync, active, 2, cfg["dim"] * (4 if base == "AI" else 1)); e += window_error(out["supply"])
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
def section(path, title):
    """一節的文字：由標題到下一個同級或更高級標題之前。"""
    t = Path(path).read_text().splitlines(keepends=True)
    i = next((n for n, l in enumerate(t) if re.match(rf"#+ {re.escape(title)}", l)), None)
    if i is None: raise ValueError(f"{path} 沒有「{title}」這一節")
    level = len(t[i]) - len(t[i].lstrip("#"))
    j = next((n for n in range(i + 1, len(t)) if re.match(rf"#{{1,{level}}} ", t[n])), len(t))
    return "".join(t[i:j])


def frozen_hash(root, name):
    path, _, title = name.partition("#")
    return hashlib.sha256(section(root / path, title).encode()).hexdigest() if title else sha(root / path)


FROZEN = "arch-explore/rtl-multi/frozen.sha256"
PREDICTIONS = "arch-explore/rtl-multi/predictions.csv"
SECTIONS = ("project-plan.md#3.6", "arch-explore/rtl-multi/README.md#量測前已經看過的數字")
# 會影響結果或判斷的程式。predict.py freeze 會列這個目錄的全部程式，這裡是少了就不准量的
PROGRAMS = tuple("arch-explore/rtl-multi/" + n for n in ("ArchExploreMultiConfigs.scala", "build_rtl.sh", "cases.py", "check.py", "check_rtl.py", "dma_monitor.sv", "memory/build.sh", "memory/p5b_mem.cc", "memory/p5b_simdram.v",
           "onnxim_rtl.py", "patches/rtl-addresses.patch", "patches/rtl-channel-map.patch", "patches/tltoaxi4-b-delay.patch", "predict.py", "run.py", "simulate.py", "sw/build.sh", "sw/crt.S", "sw/p5b.c", "sw/p5b.ld", "sw/t1.c"))


def must_freeze():
    """frozen.sha256 至少要有的項目。4 個 64x64 的模擬器要等步驟 4 通過才編譯，固定時還沒有，所以只列 RTL 清單；run.py 會確認模擬器是用它編的。"""
    elf = sorted({f".work/p5b/elf/{config_of(conf)['group']}/{split_case(case)[0]}.elf" for conf, points in POINTS_64.items() for case, _ in points})
    return [PREDICTIONS, "arch-explore/rtl-multi/fit.csv", "arch-explore/rtl-multi/fit_ops.csv", *PROGRAMS, *(f".work/p5b/rtl/{x}.sha256" for x in ("one64_dp", "quad64_dp", "quad64_sp")), ".work/p5b/sim/one64_dp_modal/sim.json", *elf, *SECTIONS]


def missing_predictions(path):
    """64x64 每一個要預測的點都要有一列，而且有數字：A 是資料供應，其餘是模型 cycle 數。D0 只列出，模型沒有對應，有那一列就好。"""
    try: rows = predictions(path)
    except KeyError: return ["predictions.csv 的欄位不對"]
    def good(conf, case, memory):
        r = rows.get((conf, case, memory)); v = r and r.get("supply_bytes_per_cycle" if split_case(case)[0] == "A" else "model_cycles")
        return r is not None and (case == "D0" or bool(re.fullmatch(r"\d+(\.\d+)?", v or "")) and float(v) > 0)
    bad = [f"{conf} {case} {m}" for conf, points in POINTS_64.items() for case, m in points if not good(conf, case, m)]
    return [f"predictions.csv 少了 {len(bad)} 點的預測：{'、'.join(bad[:3])}{'…' if len(bad) > 3 else ''}"] if bad else []


def frozen_errors(root=ROOT):
    """frozen.sha256 列的每一項都要和現在相同，must_freeze() 的每一項都要列，而且預測要完整。"""
    f = Path(root) / FROZEN
    if not f.exists(): return ["還沒有固定預測（沒有 frozen.sha256）"]
    rows = [l.split("  ", 1) for l in f.read_text().splitlines() if l]
    e = [f"frozen.sha256 沒有 {n}" for n in must_freeze() if n not in {r[1] for r in rows}]
    for h, n in rows:
        try: good = frozen_hash(Path(root), n) == h
        except (OSError, ValueError): good = False
        if not good: e.append(f"{n} 的 SHA-256 和固定時不同")
    return e + missing_predictions(Path(root) / PREDICTIONS)


def push_state(root=ROOT):
    """預測有沒有 commit 並 push。直接問遠端，不看本機記的 origin/main。回傳 (commit, commit 時間, 錯誤清單)。"""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True)
    names = [FROZEN, PREDICTIONS]
    if git("ls-files", "--error-unmatch", *names).returncode or git("status", "--porcelain", "--", *names).stdout.strip(): return "-", None, ["預測或 frozen.sha256 還沒有 commit，或 commit 之後改過"]
    commit, when = git("log", "-1", "--format=%H %cI", "--", *names).stdout.split()
    r = git("ls-remote", "origin", "refs/heads/main")
    if r.returncode or not r.stdout.strip(): return commit, when, ["問不到遠端的 main，不能確認已經 push"]
    if git("merge-base", "--is-ancestor", commit, r.stdout.split()[0]).returncode: return commit, when, ["預測還沒有 push 到遠端的 main"]
    return commit, when, []


@lru_cache(None)
def frozen_state(root):
    """(commit, commit 時間, 錯誤清單)。要問遠端，所以同一次執行只問一次。"""
    if e := frozen_errors(root): return "-", None, e
    return push_state(root)


def check_frozen_header(log, root=ROOT):
    """64x64 的正式 log：第一行的預測 commit、frozen.sha256 的雜湊要對，開始時間要晚於那個 commit。"""
    commit, when, e = frozen_state(root); h, e = log["header"], list(e)
    if e: return e
    if h.get("predictions_commit") != commit or h.get("frozen") != sha(Path(root) / FROZEN): e.append("第一行的預測 commit 或 frozen.sha256 的雜湊不符")
    if datetime.fromisoformat(h["start_utc"]) <= datetime.fromisoformat(when): e.append("開始時間早於預測的 commit")
    rows = {n: x for x, n in (l.split("  ", 1) for l in (Path(root) / FROZEN).read_text().splitlines() if l)}
    if (n := f".work/p5b/rtl/{h['config']}.sha256") not in rows or rows[n] != h.get("rtl"): e.append("RTL 和固定時不同")
    return e


# ---------- 結果表 ----------
KEY = ["config", "case", "memory", "active_arrays"]
FUNC = KEY + ["run", "compared_bytes", "wrong_bytes", "missing_bytes", "outside_bytes", "dram_match", "checker", "log"]
MEAS = KEY + ["run", "cycles", "cycles_rep3", "model_cycles", "error_pct", "last_array", "issue_cycles", "barrier_cycles", "switch_cycles", "idle_cycles", "bank_stall_cycles", "id_order_cycles",
              "read_bytes", "write_bytes", "runs_identical", "condition", "checker", "log"]
SUPP = KEY + ["run", "array", "latency_cycles", "window_cycles", "bytes_per_cycle", "min_window", "formula_bytes_per_cycle", "condition", "checker", "log"]
OVER = ["scratchpad", "ratio_b", "ratio_c", "ratio_d", "switch_cycles", "t256_before", "t256_after", "t256_one128", "ratio_after", "result"]


def read_csv(path):
    with open(path, newline="") as f: return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = Path(path).with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n", extrasaction="ignore", restval=""); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def predictions(path=None):
    """{(設定, 案例, 記憶體): 一列}。16x16 的預測只用來找問題，由 predict.py small 寫在 .work/，不是 predictions.csv。"""
    out = {}
    for f in [path] if path else [W / "predict/predictions_q16.csv", HERE / "predictions.csv"]:
        if Path(f).exists(): out |= {(r["config"], r["case"], r["memory"]): r for r in read_csv(f)}
    return out


def model_of(pred, config, case, memory):
    """單 port 的模型值和雙 port 相同（模型沒有 port 的限制），Q = 12 也是。T 和記憶體無關。"""
    dp = config.removesuffix("_q12").removesuffix("_sp").removesuffix("_dp") + "_dp"
    return pred.get((dp, case, memory), {})


def condition_of(config, case, memory):
    """這一列用在 §3.6 的哪個通過條件；只列出的是空字串。16x16 只有步驟 1 的條件。"""
    c, (base, active) = config_of(config), split_case(case)
    if not c["dp"] or "_q12" in config: return ""
    if c["dim"] == 16: return "step1" if (case, memory) == ("AI4", "m1_l50") or base in ("B", "C") and memory == "m2" or base.startswith("T_") else ""
    if base.startswith("T_"): return "1"
    if base == "A" and memory in ("m1_l50", "m2"): return "2" if active == 1 else "4"
    return {"B1": "3;6", "C1": "3;6", "B4": "5;6", "C4": "5;6", "D2": "5;7", "D1": "7"}.get(case, "") if memory == "m2" else ""


def scan(stage, root=None, config=""):
    """一個階段的全部模擬（可以只看一個設定），依檔名排序。有原始輸出但沒有 .log 的（中途失敗）也要列出來。"""
    d = Path(root or RUNS) / stage
    stems = sorted({f.name.rsplit(".", 1)[0] for f in d.glob(f"{config}*") if f.suffix in (".log", ".rd", ".wr", ".stall", ".dram")}) if d.exists() else []
    out = []
    for s in stems:
        r = check_run(d / s)
        if r["meas"] and config_of(r["config"])["dim"] == 64: r["errors"] += check_frozen_header(read_log(d / f"{s}.log"))
        out.append(r)
    return out


verdict = lambda e: "PASS" if not e else "FAIL: " + "；".join(e[:4]).replace(",", "，")


def functional_rows(results): return [{**{k: r[k] for k in (*KEY, "run", "log")}, **r["func"], "checker": verdict(r["errors"])} for r in results]


def measure_rows(results, pred, root=None):
    """measurements.csv 與 supply.csv 的內容。checker 不是 PASS 的列不寫 cycle 與頻寬。"""
    d, rows, sup = Path(root or RUNS) / "measure", [], []
    runs = {}
    for r in results: runs.setdefault((r["config"], r["case"], r["memory"]), []).append(r)
    for (config, case, memory), rs in runs.items():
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
TWICE = {"quad16_dp": (("T_32x32x32", "m1_l50"), ("AI4", "m2"), ("B4", "m2"), ("D2", "m2")), "one64_dp": (("T_128x128x128", "m1_l50"),), "quad64_dp": (("A4", "m2"), ("B4", "m2"), ("D2", "m2"))}


# 64x64 要先固定預測的點。單 port 的預測和雙 port 相同
POINTS_64 = {"one64_dp": [(t, "m1_l50") for t in STEP4_T] + [("A1", m) for m in MEMORIES] + [("B1", "m2"), ("C1", "m2")],
             "quad64_dp": [("A4", m) for m in ("m1_l50", "m1_l100", "m2")] + [(a, "m2") for a in ("B4", "C4", "D2", "D1", "D0")]}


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


def judge_64(rows, results, pred):
    """§3.6 的通過條件 0～7。"""
    one, four, out, p5a = good_rows(rows, "one64_dp"), good_rows(rows, "quad64_dp"), [], p5a_reference(64)
    model = lambda c, conf="quad64_dp": int(pred[conf, c, "m2"]["model_cycles"])
    cyc = lambda g, c: int(g[c, "m2"]["cycles"]) if (c, "m2") in g else None
    mine = [r for r in rows if config_of(r["config"])["dim"] == 64]
    out.append(("0 功能：每次量測都通過檢查", f"{sum(r['checker'] == 'PASS' for r in mine)}/{len(mine)}", all(r["checker"] == "PASS" for r in mine) if mine else None))
    out += [("0 " + a, b, c) for conf in ("one64_dp", "quad64_dp") for x in TWICE[conf] for a, b, c in [repeat_row(rows, conf, *x)]]
    for t in STEP4_T:
        row = one.get((t, "m1_l50"))
        out.append((f"1 {t} 和 P5a 相差 4 cycles 或 1% 以內", f"{row['cycles']}，P5a {p5a[t]}" if row else "沒有結果", cond1(int(row["cycles"]), p5a[t]) if row else None))
    def supplied(n, conf, case):
        for m in ("m1_l50", "m2"):
            r = next((x for x in results if (x["config"], x["case"], x["memory"], x["run"]) == (conf, case, m, 1) and not x["errors"]), None)
            out.append((f"{n} {case} {m} 每個陣列至少 57.6 bytes/cycle", "、".join(str(s["bytes_per_cycle"]) for s in r["supply"]) if r else "沒有結果", all(map(supply_ok, r["supply"])) if r else None))
    def compare(n, g, conf, c):
        a = cyc(g, c)
        out.append((f"{n} {c} 和模型相差 10% 以內", f"{a}，模型 {model(c, conf)}", cond3(a, model(c, conf)) if a else None))
    supplied(2, "one64_dp", "A1")
    for c in ("B1", "C1"): compare(3, one, "one64_dp", c)
    supplied(4, "quad64_dp", "A4")
    for c in ("B4", "C4", "D2"): compare(5, four, "quad64_dp", c)
    d1, d2, (over, apart) = cyc(four, "D1"), cyc(four, "D2"), (model("D2"), model("D1"))
    out.append(("5 D2 不超過重疊與不重疊的模型值各加 1,024 之後的中點", f"{d2}，上限 {(over + apart) / 2 + 1024:.1f}", cond5_d2(d2, over, apart) if d2 else None))
    for c in "BC":
        a, b, ma, mb = cyc(four, c + "4"), cyc(one, c + "1"), model(c + "4"), model(c + "1", "one64_dp")
        out.append((f"6 {c}：4 個陣列 ÷ 1 個陣列，和模型相差 5% 以內", f"{a / b:.4f}，模型 {ma / mb:.4f}" if a and b else "沒有結果", cond6(a, b, ma, mb) if a and b else None))
    out.append(("7 D1 ÷ D2 至少有模型一半的好處", f"{d1 / d2:.4f}，至少 {1 + (apart / over - 1) / 2:.4f}" if d1 and d2 else "沒有結果", cond7(d1, d2, over, apart) if d1 and d2 else None))
    return out


def judge_step4(rows, results, pred):
    """步驟 4 的條件：0～3，只看 1 個 64x64。"""
    one = lambda v: [x for x in v if x["config"] == "one64_dp"]
    return [x for x in judge_64(one(rows), one(results), pred) if x[0][0] in "0123" and "quad64" not in x[0]]


def step4_errors(root=ROOT):
    """步驟 4 通過才准執行 4 個 64x64。由 log 重算，不看 CSV。"""
    pred, res = predictions(Path(root) / PREDICTIONS), scan("measure", config="one64_dp")
    bad = [what for what, _, ok in judge_step4(measure_rows(res, pred)[0], res, pred) if not ok]
    return [f"步驟 4 還沒有通過，不可以量 4 個 64x64；沒過或沒有結果的有 {len(bad)} 條，例如「{bad[0]}」"] if bad else []


# ---------- 換算成整體時間（§3.6） ----------
FC = ("attn.QKVgen", "attn.proj", "ffn.fc1", "ffn.fc2")


def overall(name, b, c, d, g, fit, ops):
    """b、c、d：（RTL, 模型）。小於 1 的比值用 1。g：換一次運算的代價。fit、ops：步驟 0 的兩個 CSV。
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
    return dict(scratchpad=name, **{f"ratio_{k}": f"{float(v):.4f}" for k, v in r.items()}, switch_cycles=g, t256_before=round(before), t256_after=round(after), t256_one128=round(one),
                ratio_after=f"{float(after / one):.4f}", result="keep" if after * 10 <= 11 * one else "ask_user")


def overall_rows(rows, pred):
    """雙 port 用來判斷，單 port 只列出。B4、C4、D2 有任何一個沒有可採計的結果就不換算。g 取三個工作裡最大的。"""
    out = []
    for p in ("dp", "sp"):
        g = good_rows(rows, f"quad64_{p}"); v = [g.get((c, "m2")) for c in ("B4", "C4", "D2")]
        if all(v): out.append(overall(p, *((int(r["cycles"]), int(model_of(pred, r["config"], r["case"], "m2")["model_cycles"])) for r in v), max(int(r["switch_cycles"]) for r in v), read_csv(HERE / "fit.csv"), read_csv(HERE / "fit_ops.csv")))
    return out


# ---------- 命令 ----------
def tables():
    """由 log 重算全部的表 → {檔名: (列, 欄位)}，以及 judge 要用的原始結果。"""
    func, meas, pred = scan("func"), scan("measure"), predictions()
    rows, sup = measure_rows(meas, pred)
    t = {"functional.csv": (functional_rows(func), FUNC), "measurements.csv": (rows, MEAS), "supply.csv": (sup, SUPP)}
    if o := overall_rows(rows, pred): t["overall.csv"] = (o, OVER)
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
        if any(config_of(r["config"])["dim"] == 16 for r in rows):
            print("步驟 1（4 個 16x16）："); ok &= show(judge_step1(rows, meas, {c: json.loads(files_of("quad16_dp", c)["layout"].read_text()) for c in "BC"}))
        if any(config_of(r["config"])["dim"] == 64 for r in rows):
            print("步驟 4、5（64x64）："); ok &= show(judge_64(rows, meas, pred))
            for o in t.get("overall.csv", ([], 0))[0]: print(f"換算成整體時間，{o['scratchpad']}：比值 {o['ratio_after']} → {o['result']}"); ok &= o["scratchpad"] == "sp" or o["result"] == "keep"
        return ok
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1:]))
