#!/usr/bin/env python3
"""1 個 128x128、每 cycle 載入兩列 weight（W = 2）的模擬與判斷。條件、點與規則見 project-plan.md §3.5，欄位見 docs/data-structures.md §7.6。
W = 2 是假設的硬體，沒有 RTL 可以對照。

用法（都用 .work/p4d/onnxim/venv/bin/python）：
  wide.py build            編譯加了 patches/wide-weight-load.patch 的 Simulator，含植入錯誤的。已是最新的不重編
  wide.py selftest         模型的通過條件與 negative test，寫 wide_tests.csv；全部符合預期才寫 wide_frozen.sha256。不跑任何 W 點
  wide.py list             列出 W1～W126，不模擬
  wide.py run [-j N]       跑 W1～W126，同時最多 N 個模擬（預設、上限都是 4），寫 wide.csv、wide_ops.csv。中斷後再執行會接著跑
                           開始前核對 wide_frozen.sha256（含 §3.5 的文字），而且這些檔案都要已經 commit 並 push
  wide.py check            由 log 與公式重算兩個 CSV
  wide.py report           先 check，再依 §3.5 的規則印出結論與對照
p4d.py 不改：model(W) 把它另外載入一份，只換掉 FORMULAS 列出的幾個式子。每一份有自己的函式與快取，所以 W = 1 和 W = 2 的切塊與期望值不會混在一起。
"""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TOP = ROOT / ".work/p4d/wide"
os.environ["AE_ONNXIM_WORK"] = str(ROOT / ".work/p4d/onnxim")
sys.path[:0] = [str(HERE.parent / "onnxim"), str(HERE)]
import lib  # noqa: E402
lib.LOGS = TOP / "logs"                    # 要在其他模組 import lib 之前改：P4d 的 log 是結果 CSV 的依據，不可以被這裡覆蓋
import sweep  # noqa: E402
import csv, itertools, re, subprocess, types  # noqa: E401, E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from fractions import Fraction  # noqa: E402
sys.path.insert(0, str(HERE))              # 其他模組改過搜尋路徑，../onnxim/ 也有 run_negative.py
import p4d, check, calibrate, holdout, run_negative  # noqa: E401, E402
assert Path(run_negative.__file__).parent == Path(check.__file__).parent == HERE
from p4d import llm, resnet, up, cuts, write_csv  # noqa: E402
from check import over, slower, read  # noqa: E402
from conv_cases import CASES  # noqa: E402

PATCH = str(HERE / "patches/wide-weight-load.patch")
BROKEN = {f"wide-{x}": [PATCH, str(HERE / f"patches/wide-negative/{x}.patch")] for x in ("ignored", "release-not-changed", "interval-not-changed", "extra-row", "idle-load-not-changed")}
ACT = str(HERE / "followup-activation-packed.patch")
VARIANTS = {**{f"wide-{n}": [PATCH, *x] for n, x in p4d.VARIANTS.items()}, "wide-one-sequence": [PATCH, sweep.ONE], "wide-one-sequence-packed": [PATCH, llm.TILING_PATCH, llm.PACKED_PATCH, sweep.ONE],
            "wide-activation-packed": [PATCH, llm.TILING_PATCH, llm.PACKED_PATCH, ACT]}

# ---------- W 對應的公式 ----------
# p4d.py 裡和「一塊 weight 要載入幾 cycles」有關的式子：（原本的, 換成的）。每一個都必須剛好出現一次，p4d.py 改過就會停止
FORMULAS = [
    ("2 * dim + 1 + max(rows, dim if last else 4)", "2 * dim + 1 + max(rows, load(dim) if last else 4)"),                                  # hold()：佔用 tag queue 的時間
    ("+ max(cmds[-1], 4, dim) ", "+ max(cmds[-1], 4, load(dim)) "),                                                                       # plain()：一塊 weight 佔用陣列的時間
    ("t += max(x, 4, dim if i == len(cmds) - 1 else 0)", "t += max(x, 4, load(dim) if i == len(cmds) - 1 else 0)"),                        # block_ends()：逐一計算每個指令
    ("return dim + 15 + block_ends(cmds, blocks, dim, q)[-1] - max(x, dim) + 2 * dim - 2 + x", "return load(dim) + 15 + block_ends(cmds, blocks, dim, q)[-1] - max(x, load(dim)) + 2 * dim - 2 + x"),     # compute_only()
    ("self.extra = max(self.extra, dim - max(cmds[-1], 4))", "self.extra = max(self.extra, load(dim) - max(cmds[-1], 4))"),                # Load：時間下限
    ("sum(max(x, 4, dim) for x in cuts(a, dim))", "sum(max(x, 4, load(dim)) for x in cuts(a, dim))"),                                      # search_gemm()。search_attention()、conv_compute() 用上面的函式
]


def bind(name, module):
    """另外載入一份 name.py，它的 from p4d import * 拿到的是 module。"""
    m = types.ModuleType(f"{name}_{module.__name__}"); m.__file__ = str(HERE / f"{name}.py")
    old, sys.modules["p4d"] = sys.modules["p4d"], module
    try: exec(compile((HERE / f"{name}.py").read_text(), m.__file__, "exec"), m.__dict__)
    finally: sys.modules["p4d"] = old
    return m


def model(W, written=True):
    """每 cycle 載入 W 列時的 p4d。written=False：公式照 W = 1，設定檔不寫 weight_rows_per_cycle。"""
    text, tag = (HERE / "p4d.py").read_text(), f"w{W}" if written else "unset"
    for a, b in FORMULAS:
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    m = types.ModuleType(f"p4d_{tag}"); m.__file__ = str(HERE / "p4d.py"); m.load = lambda dim: dim // W
    exec(compile(text, f"p4d.py（{tag}）", "exec"), m.__dict__)
    config, name_of, check_limits = m.config, m.name_of, m.check_limits

    def new_config(p, **override):
        cfg = config(p, **override)
        if written:
            for c in cfg["core_config"].values(): c["weight_rows_per_cycle"] = W
        return cfg

    def new_check(r, p):
        got = [x.get("weight_rows_per_cycle") for x in r["limits"]]
        return check_limits(r, p) + ([f"各陣列生效的 W 是 {got}，應為 {p['arrays']} 個 {W}"] if got != [W] * p["arrays"] else [])
    m.config, m.check_limits, m.name_of = new_config, new_check, lambda p: name_of(p) + (f"_w{W}" if written else "")
    m.simulator = lambda name: simulator(f"wide-{name}")
    m.lib = types.SimpleNamespace(**{**vars(lib), "LOGS": lib.LOGS / tag})
    m.MODEL_LOCK = p4d.MODEL_LOCK          # 幾份會同時寫同一個模型檔
    return m


def fresh(name): return p4d.fresh(name, {**VARIANTS, **BROKEN}[name])
def simulator(name): return fresh(name) or sys.exit(f"{name} 和目前的 patch 不符，先執行 wide.py build")


def build():
    every = {**VARIANTS, **BROKEN}
    if all(map(fresh, every)): return True
    with lib.patched([p4d.NEW, PATCH]):          # 先套一次，其餘只需部分重編
        for n, x in every.items(): lib.fresh_variant(n, lambda: lib.build_variant(n, x[1:]), [p4d.NEW, *x])
    return all(map(fresh, every))


M0, M1, M2 = model(1, written=False), model(1), model(2)
S2, C2 = bind("sweep", M2), bind("check", M2)                 # sweep.py 的 run_point()、check.py 的 check_point() 都改用 W = 2 的公式


def simulator_of(x):
    if x["act"]: return simulator("wide-activation-packed")
    if x["overlap"] == "no": return simulator("wide-one-sequence" + ("-packed" if x["tiling"] == sweep.B else ""))
    return M2.simulator("tiles" if x["kind"] == "resnet" else p4d.KINDS[x["tiling"]])


S2.simulator_of = simulator_of

# ---------- 點的清單 ----------
CAP = dict(large=dict(spad=8192, acc=1024), middle=dict(spad=2048, acc=1024), start=dict(spad=1024, acc=512))
CAPS = {"large": "8 MiB／1 MiB", "middle": "2 MiB／1 MiB", "start": "1 MiB／512 KiB"}
QS, TWO, ONE_ROW = (6, 12), dict(stacks=2, dma=512), dict(dma=128)      # ONE_ROW：1 個 128x128 每 cycle 只能寫一列（128 bytes）進 scratchpad，用 DMA 寬度代替
DEC640 = "llama3-8b-decode-c640-b32"
llm.WORKLOADS[DEC640] = (1, 640, 32)                           # 和 followup.py 的 F21～F25 相同
FULL = dict(prefill=check.FULL["prefill"], decode=check.FULL["decode"], decode1=check.FULL["decode1"], decode640=DEC640)
A, B = sweep.A, sweep.B


def points(w=FULL):
    """§3.5 的表。w：工作負載的名稱（FULL，或小案例的）。"""
    out = []
    one, four = lambda cap, q, merge=1, **k: M2.point(128, q=q, merge=merge, **CAP[cap], **k), lambda cap, q, merge=1, **k: M2.point(64, 4, q=q, merge=merge, **CAP[cap], **k)

    def add(topic, cap, p, kind, workload, tiling, overlap="", **k):
        out.append(dict(dict(topic=topic, cap=cap, p=p, kind=kind, workload=workload, tiling=tiling, overlap=overlap, act=False, question="", config=M2.name_of(p), batch=None, rule=None, load=workload, hw=topic), **k))

    def layers(topic, make, caps, loads, tilings=(B,), overlap="yes", **k):
        for cap, load, q, t in itertools.product(caps, loads, QS, tilings): add(topic, cap, make(cap, q), "layer", w[load], t, overlap, **k)

    def outputs(topic, make, caps):
        for cap, b, q in itertools.product(caps, (1, llm.WORKLOADS[w["decode"]][2]), QS): add(topic, cap, make(cap, q, 0), "output", f"lm_head-b{b}", B, batch=b)
    both = ("prefill", "decode")
    layers("llm", one, CAP, both, (A, B)); outputs("output_layer", one, CAP)
    for cap in CAP:
        for q, merge in ((6, 0), (12, 0), (24, 0), (0, 0), (6, 1), (0, 1)): add("resnet", cap, one(cap, q, merge), "resnet", "resnet50-fastest", "searched", alloc="fastest")
    layers("four_llm", four, ("middle",), both, (A, B)); outputs("four_output_layer", four, ("middle",))
    layers("four_two_stacks", lambda c, q: four(c, q, **TWO), ("middle",), both); layers("two_stacks", lambda c, q: one(c, q, **TWO), CAP, both)
    layers("context", one, CAP, ("decode640",)); layers("no_overlap", one, ("large", "middle"), ("decode",), (A, B), "no")
    layers("batch1", one, ("large",), ("decode1",)); layers("activation", one, ("start",), both, act=True)
    narrow = lambda cap, q, merge=1: one(cap, q, merge, **ONE_ROW)
    layers("one_row", narrow, CAP, both); outputs("one_row_output", narrow, CAP)
    return {f"W{i}": x for i, x in enumerate(out, 1)}


def expected_list(w=FULL):
    """§3.5 的表另外寫一份，只給 check 比對：[(用途, 設定檔名, 工作負載, 切塊, 重疊, activation 連續存放)]。"""
    sizes = {"大": ("sp8192_acc1024", "sp2048_acc256"), "中": ("sp2048_acc1024", "sp512_acc256"), "起": ("sp1024_acc512", "sp256_acc128")}
    pre, dec, batch = w["prefill"], w["decode"], llm.WORKLOADS[w["decode"]][2]
    ws128, ws64 = lambda c, tail, stack="hbm2x1_dma256": f"ws128_c1_{stack}_{sizes[c][0]}{tail}_w2", lambda c, tail, stack="hbm2x1_dma64": f"ws64_c4_{stack}_{sizes[c][1]}{tail}_w2"
    out = [("llm", ws128(c, f"_q{q}_merge"), x, t, "yes", "no") for c in "大中起" for x in (pre, dec) for q in (6, 12) for t in ("builtin", "searched_packed")]
    out += [("output_layer", ws128(c, f"_q{q}"), f"lm_head-b{b}", "searched_packed", "", "no") for c in "大中起" for b in (1, batch) for q in (6, 12)]
    out += [("resnet", ws128(c, t), "resnet50-fastest", "searched", "", "no") for c in "大中起" for t in ("_q6", "_q12", "_q24", "", "_q6_merge", "_merge")]
    out += [("four_llm", ws64("中", f"_q{q}_merge"), x, t, "yes", "no") for x in (pre, dec) for q in (6, 12) for t in ("builtin", "searched_packed")]
    out += [("four_output_layer", ws64("中", f"_q{q}"), f"lm_head-b{b}", "searched_packed", "", "no") for b in (1, batch) for q in (6, 12)]
    out += [("four_two_stacks", ws64("中", f"_q{q}_merge", "hbm2x2_dma128"), x, "searched_packed", "yes", "no") for x in (pre, dec) for q in (6, 12)]
    out += [("two_stacks", ws128(c, f"_q{q}_merge", "hbm2x2_dma512"), x, "searched_packed", "yes", "no") for c in "大中起" for x in (pre, dec) for q in (6, 12)]
    out += [("context", ws128(c, f"_q{q}_merge"), w["decode640"], "searched_packed", "yes", "no") for c in "大中起" for q in (6, 12)]
    out += [("no_overlap", ws128(c, f"_q{q}_merge"), dec, t, "no", "no") for c in "大中" for q in (6, 12) for t in ("builtin", "searched_packed")]
    out += [("batch1", ws128("大", f"_q{q}_merge"), w["decode1"], "searched_packed", "yes", "no") for q in (6, 12)]
    out += [("activation", ws128("起", f"_q{q}_merge"), x, "searched_packed", "yes", "yes") for x in (pre, dec) for q in (6, 12)]
    out += [("one_row", ws128(c, f"_q{q}_merge", "hbm2x1_dma128"), x, "searched_packed", "yes", "no") for c in "大中起" for x in (pre, dec) for q in (6, 12)]
    return out + [("one_row_output", ws128(c, f"_q{q}", "hbm2x1_dma128"), f"lm_head-b{b}", "searched_packed", "", "no") for c in "大中起" for b in (1, batch) for q in (6, 12)]


def source_of(x, table):
    """換算整個模型用的輸出層：同樣陣列、容量、DMA 寬度、Q、batch 的點。ResNet-50、輸出層本身與 2 個 stack 的點沒有。"""
    p = x["p"]
    if x["kind"] != "layer" or p["stacks"] != 1: return ""
    same = lambda y: y["kind"] == "output" and y["batch"] == llm.WORKLOADS[x["workload"]][2] and all(y["p"][k] == p[k] for k in ("arrays", "spad", "acc", "dma", "q"))
    return next(n for n, y in table.items() if same(y))


# ---------- 執行 ----------
FIELDS = ["point", "topic", "config", "workload", "weight_rows_per_cycle", "activation_packed", *sweep.FIELDS[4:]]
OP_FIELDS = sweep.OP_FIELDS
logs_of = lambda x, logs: logs.with_name(logs.name + "-activation-packed") if x["act"] else logs


def blank(name, x): return {**S2.blank_row(name, x), "topic": x["topic"], "weight_rows_per_cycle": 2, "activation_packed": "yes" if x["act"] else "no"}


def save(done, table, everything, out):
    """每跑完一點寫一次；先寫暫存檔再換名。輸出層還沒跑完的點，model_cycles 先留空。"""
    rows = []
    for name, x in table.items():
        row = {**blank(name, x), **{k: v for k, v in done[name][0].items() if k in FIELDS}} if name in done else blank(name, x)
        if row.get("cycles") and x["kind"] == "resnet": row["model_cycles"] = row["cycles"]
        source = source_of(x, everything)
        if row.get("cycles") and source in done and (head := done[source][0].get("cycles")): row.update(model_cycles=32 * row["cycles"] + head, output_layer_cycles=head, output_layer_source=source)
        rows.append({k: row.get(k, "") for k in FIELDS})
    for f, data, fields in ((out / "wide.csv", rows, FIELDS), (out / "wide_ops.csv", [o for n in table if n in done for o in done[n][1]], OP_FIELDS)):
        tmp = f.with_suffix(".tmp"); write_csv(tmp, data, fields); os.replace(tmp, f)
    return rows


def simulate(table, everything, logs, out, jobs, show=True):
    """跑 table 的點。everything：全部的點，用來找輸出層。回傳是不是都 PASS。show=False：不印 cycle 數。"""
    if not 1 <= jobs <= 4: sys.exit("同時最多 4 個模擬")
    lib.stage(); out.mkdir(parents=True, exist_ok=True)
    for x in table.values():
        simulator_of(x)
        if x["kind"] == "output": S2.output_model(x, write=True)
    done, lock = {}, p4d.threading.Lock()
    save(done, table, everything, out)

    def one(name):
        got = S2.run_point(name, table[name], logs_of(table[name], logs))
        with lock: done[name] = got; save(done, table, everything, out)
        print(f"{name:5}{got[0]['config']} {got[0]['workload']} {got[0]['tiling']}: {got[0].get('cycles', '-') if show else ''} {got[0]['checker']}", flush=True)
    with ThreadPoolExecutor(jobs) as pool: list(pool.map(one, table))
    bad = [n for n in table if done[n][0]["checker"] != "PASS"]
    print(f"{len(table) - len(bad)}/{len(table)} 點 PASS" + (f"，沒有通過：{bad}" if bad else "")); return not bad


# ---------- 檢查 ----------
def verify(rows, ops, table, everything, cache):
    """由 log 與公式重算兩個 CSV。cache：公式的結果，重複檢查時不必再算。回傳錯誤清單。"""
    if [r["point"] for r in rows] != list(table): return ["wide.csv 的點和 §3.5 不同"]
    e, at, by = [f"wide_ops.csv 有多餘的點 {n}" for n in {o["point"] for o in ops} - set(table)], {r["point"]: r for r in rows}, {}
    for o in ops: by.setdefault(o["point"], []).append(o)
    for name, x in table.items():
        row, bad = at[name], []
        want = dict(topic=x["topic"], weight_rows_per_cycle=2, activation_packed="yes" if x["act"] else "no")
        bad += [f"{k} 是 {row[k]}，應為 {v}" for k, v in want.items() if row[k] != str(v)]
        if row["checker"] == "PASS":
            if name not in cache: cache[name] = C2.formula(name, x)
            log = ROOT / row["log"]
            if log.exists():
                got = {c.get("weight_rows_per_cycle") for c in C2.read_log(log)["limits"].values()}
                if got != {2}: bad.append(f"log 印出的 W 是 {got}")
                if ("activation-packed" in log.parent.parent.name) != x["act"]: bad.append("log 的目錄和 activation 的存放方式不符")
            head = at.get(source_of(x, everything), {}).get("cycles", "") if x["kind"] == "layer" else ""
            source = source_of(x, everything) if head else ""
            model = row["cycles"] if x["kind"] == "resnet" else str(32 * int(row["cycles"]) + int(head)) if head and row["cycles"] else ""
            bad += [f"{k} 是 {row[k]}，應為 {v}" for k, v in dict(model_cycles=model, output_layer_cycles=head, output_layer_source=source).items() if row[k] != v]
        e += [f"{name}：{m}" for m in bad + C2.check_point(name, x, row, by.get(name, []), cache.get(name))]
    return e


def check_files(folder=HERE):
    if missing := [f for f in ("wide.csv", "wide_ops.csv") if not (folder / f).exists()]: print(f"FAIL：還沒有 {'、'.join(missing)}"); return None
    table, (rows, ops) = points(), (read(folder / f) for f in ("wide.csv", "wide_ops.csv"))
    e = ([] if listed(table) == expected_list() else ["點的清單和 §3.5 的表不同"]) + verify(rows, ops, table, table, {})
    if e: print("\n".join(e[:30])); print(f"FAIL：{len(e)} 項不符，不下結論"); return None
    print(f"PASS：{len(rows)} 點由 log 與公式重算都相同"); return rows


listed = lambda table: [(x["topic"], x["config"], x["workload"], x["tiling"], x["overlap"], "yes" if x["act"] else "no") for x in table.values()]


# ---------- 判斷（§3.5「怎麼下結論」） ----------
TOKENS, N = check.TOKENS, check.CHOICE_N
SAME, SAME_ARRAYS = 5, 10                                      # %
WAIT, CLOSE = 1, 3                                             # %：Q = 12 的等待超過 WAIT，就不能當作不限；大容量的差距離 10% 不到 CLOSE，可能受切塊影響
SIDE = {"4x64": "4 個 64x64 快 10% 以上", "1x128": "1 個 128x128（W = 2）快 10% 以上", "same": "相差 10% 以內", None: "一處快 10% 以上，另一處慢 10% 以上"}
FINAL = {"4x64": "維持 4 個 64x64", "1x128": "改建議 1 個 128x128、每 cycle 載入兩列 weight", "undecided": "速度不能決定，由使用者決定"}
T = lambda t, n=N, batch=32: Fraction(t["prefill"]) + Fraction(n * t["decode"], batch)          # §3.4 的 T(N)


def smallest(times):
    """夠用的最小容量：T(256) 比自己的 8 MiB／1 MiB 慢 5% 以內。"""
    return next((c for c in ("start", "middle") if not over(times[c], times["large"], SAME)), "large")


def side(one, four):
    """1 個 128x128 與 4 個 64x64 的時間 → 哪一種快 10% 以上；都沒有是 same。"""
    return "4x64" if over(one, four, SAME_ARRAYS) else "1x128" if over(four, one, SAME_ARRAYS) else "same"


def rules(four, one):
    """four（W = 1）、one（W = 2）都是 {容量: dict(prefill, decode)}，整個模型的 cycles。回傳規則一、二與結論。"""
    t4, t1 = ({c: T(x[c]) for c in CAP} for x in (four, one))
    each = [side(t1[c], t4[c]) for c in ("large", "start")]
    first = None if {"4x64", "1x128"} <= set(each) else next((s for s in each if s != "same"), "same")
    c4, c1 = smallest(t4), smallest(t1)
    second = side(t1[c1], t4[c4])
    return dict(first=first, original=check.choose([(t1[c], t4[c]) for c in ("large", "start")])[0], second=second, cap4=c4, cap1=c1, final=first if first == second and first in ("4x64", "1x128") else "undecided")


def resnet_queue(t):
    """§3.4 的第 1、2 題。t：{(一列或多列, Q): cycles}，Q = 0 是不限。回傳（多列還是一列, Q；None 是沒有找到, 一列夠用的 Q）。"""
    q = next((q for q in (6, 12, 24) if not over(t["one", q], t["one", 0], SAME)), None)
    if not over(t["one", q or 0], t["many", 6], SAME): return "one", q, q
    return "many", None if over(t["many", 6], t["many", 0], SAME) else 6, q


def decide(four, wide, res):
    """four：{容量: dict(prefill, decode)}；wide：{Q: 同上}；res：{容量: resnet_queue() 的輸入}。"""
    q = 6 if all(not over(T(wide[6][c]), T(wide[12][c]), SAME) for c in CAP) else 12
    r = rules(four, wide[q])
    queues = {c: resnet_queue(res[c]) for c in CAP}
    need = queues[r["cap1"]][1]
    return dict(r, llm_q=q, with_12=rules(four, wide[12])["final"], resnet=queues, hardware_q=max(q, need) if need else None)


def still_waiting(table, waits, cycles):
    """Q = 12 時，每個陣列平均因上限而等待的 cycles 超過這一點 WAIT% 的點。"""
    return {n: f"{100 * share:.1f}%" for n, x in table.items() if x["kind"] != "resnet" and x["p"]["q"] == 12 and (share := Fraction(waits[n], x["p"]["arrays"] * cycles[n])) * 100 > WAIT}


def report(rows=None):
    """rows：測試用的編造資料；不寫就先檢查並讀 wide.csv。"""
    if rows is None: rows = check_files()
    if rows is None: return False
    table = points()
    old = {r["point"]: r for r in read(HERE / "sweep.csv") + read(HERE / "followup.csv")}
    if any(r["checker"] != "PASS" for r in old.values()): sys.exit("FAIL：sweep.csv 或 followup.csv 有沒通過的點")
    m, c, waits = ({r["point"]: int(r[k] or 0) for r in rows} for k in ("model_cycles", "cycles", "limit_wait_cycles"))
    pick = lambda topic, cap=None, workload=None, q=None, value=m: min(value[n] for n, x in table.items() if x["topic"] == topic and cap in (None, x["cap"]) and workload in (None, x["workload"]) and q in (None, x["p"]["q"]))
    pre, dec = FULL["prefill"], FULL["decode"]
    names = lambda s: {k: min(int(old[n]["model_cycles"]) for n in ns) for k, ns in s.items()}
    four = dict(large=names(dict(prefill=("L8", "L9"), decode=("L6", "L7"))), middle=names(dict(prefill=("C1", "C2"), decode=("C3", "C4"))), start=names(dict(prefill=("L18", "L19"), decode=("L16", "L17"))))
    one1 = dict(large=names(dict(prefill=("L4", "L5"), decode=("L2", "L3"))), start=names(dict(prefill=("L14", "L15"), decode=("L12", "L13"))))
    wide = {q: {cap: dict(prefill=pick("llm", cap, pre, q), decode=pick("llm", cap, dec, q)) for cap in CAP} for q in QS}
    res = {cap: {("many" if x["p"]["merge"] else "one", x["p"]["q"]): c[n] for n, x in table.items() if x["topic"] == "resnet" and x["cap"] == cap} for cap in CAP}
    d = decide(four, wide, res); q, one = d["llm_q"], wide[d["llm_q"]]
    ratios = lambda a, b: "、".join(f"{float(T(a, n) / T(b, n)):.3f}" for n in TOKENS)
    print(f"\n比值都是 4 個 64x64 ÷ 1 個 128x128，小於 1 表示 4 個 64x64 較快；三個數字依序是 N = {TOKENS}，用 N = {N} 判斷。W = 2 沒有 RTL 對照。\n")
    print(f"1. LLM 的 Q：Q = 6 的 T({N}) 比 Q = 12 慢 " + "、".join(f"{slower(T(wide[6][cap]), T(wide[12][cap])):.2f}%（{CAPS[cap]}）" for cap in CAP) + f"，用 Q = {q}")
    late = still_waiting(table, waits, c)
    if late: print(f"   Q = 12 仍因上限而等待，超過 {WAIT}% 的點：{late}")
    if any(table[n]["topic"] in ("llm", "output_layer") for n in late): print("FAIL：Q = 12 不能當作不限。先補跑 Q = 24，用它取代不限，再下結論"); return False
    for cap in CAP: print(f"   ResNet-50，{CAPS[cap]}：" + "、".join(f"{'一列' if k == 'one' else '多列'} Q = {n or '不限'} {t / 1e3:.0f}" for (k, n), t in res[cap].items()) + f" 千 cycles → {'多列' if d['resnet'][cap][0] == 'many' else '一列'}、Q = {d['resnet'][cap][1]}")
    print(f"   硬體要的 Q（用 {CAPS[d['cap1']]} 的答案）：{d['hardware_q'] or '沒有找到，由使用者決定'}")
    print("2. 規則一：" + "；".join(f"{CAPS[cap]} {ratios(four[cap], one[cap])}" for cap in ("large", "start")) + f" → {SIDE[d['first']]}（§3.4 原本的規則會選：{check.LABEL[d['original']]}）")
    for what, t in (("4 個 64x64", four), ("1 個 128x128，W = 2", one)): print(f"   {what}：T({N}) 比自己的 8 MiB／1 MiB 慢 " + "、".join(f"{slower(T(t[cap]), T(t['large'])):.1f}%（{CAPS[cap]}）" for cap in ("middle", "start")))
    print(f"3. 規則二：4 個 64x64 用 {CAPS[d['cap4']]}，1 個 128x128 用 {CAPS[d['cap1']]}：{ratios(four[d['cap4']], one[d['cap1']])} → {'速度相當' if d['second'] == 'same' else SIDE[d['second']]}")
    print(f"結論：{FINAL[d['final']]}")
    if d["with_12"] != d["final"]: print(f"   用 Q = 12 時不同：{FINAL[d['with_12']]}")
    if d["first"] != d["second"]: print(f"   規則一（{SIDE[d['first']]}）和規則二（{SIDE[d['second']]}）不同，寫結論時兩者的比值都要列出")
    if abs(slower(*sorted((T(four["large"]), T(one["large"])), reverse=True)) - SAME_ARRAYS) < CLOSE: print(f"   規則一的大容量離 {SAME_ARRAYS}% 門檻不到 {CLOSE}%：可能受切塊影響（4 個 64x64 大容量的切塊不是最快的，T({N}) 約可再快 2.5%）")
    if d["final"] == "undecided":
        print("   固定並列這幾項，建議是看過結果之後的判斷，不是規則得出的：")
        print("   (1) 要改哪些 RTL：見 §3.5「假設的硬體」與 hw_cost.csv")
        print(f"   (2) SRAM 容量：4 個 64x64 用 {CAPS[d['cap4']]}，1 個 128x128 用 {CAPS[d['cap1']]}")
        print("   (3) 邏輯閘與暫存器：hw_cost.csv 的 total，要連同範圍與沒有估的項目一起寫")
        print("   (4) ResNet-50：followup.csv 的 F4～F10、sweep.csv 的 R11、R13 對上面第 1 點")
        print("   (5) 對軟體的要求：4 個陣列要分配工作；Q 與多列的要求見上面第 1 點")

    # 前提：1 個 128x128 每 cycle 要能寫兩列進 scratchpad
    narrow = {cap: dict(prefill=pick("one_row", cap, pre, q), decode=pick("one_row", cap, dec, q)) for cap in CAP}
    n = rules(four, narrow)
    print(f"\n前提：1 個 128x128 每 cycle 能寫兩列（256 bytes）進 scratchpad。現有的 Gemmini 做不到，要改 RTL（§3.5）；4 個 64x64 每個陣列只要一列。")
    print(f"   如果每 cycle 只能寫一列（DMA 128）：大容量 {ratios(four['large'], narrow['large'])}，起點 {ratios(four['start'], narrow['start'])}，各自選容量（{CAPS[n['cap4']]} 對 {CAPS[n['cap1']]}）{ratios(four[n['cap4']], narrow[n['cap1']])} → 同樣的規則會得到：{FINAL[n['final']]}")

    print(f"\n對照，不參與規則。用 N = {N} 與 {SAME_ARRAYS}% 門檻分成三類，和規則二不同的會標出：")
    differ = []

    def contrast(name, a, b, cap=None):
        """a：4 個 64x64；b：1 個 128x128。都是 dict(prefill, decode)，或只比一步的 cycles。cap：同容量的正式點拿來對照。"""
        whole = isinstance(a, dict)
        s = side(T(b), T(a)) if whole else side(b, a)
        text = f"   {name}：{ratios(a, b) if whole else f'{a / b:.3f}'} → {'相當' if s == 'same' else SIDE[s]}"
        if s != d["second"]:
            differ.append(name); text += "；和規則二不同"
            if cap and side(T(one[cap]), T(four[cap])) == s: text += "（同容量的正式點也是這樣，不是這個對照造成的）"
        print(text)
    for cap in ("large", "start"): print(f"   加寬讓 1 個 128x128 快多少（{CAPS[cap]}）：prefill {slower(one1[cap]['prefill'], one[cap]['prefill']):.1f}%，decode {slower(one1[cap]['decode'], one[cap]['decode']):.1f}%，T({N}) {slower(T(one1[cap]), T(one[cap])):.1f}%")
    both = {k: pick("four_llm", "middle", w, q) for k, w in (("prefill", pre), ("decode", dec))}
    print(f"   加寬讓 4 個 64x64 快多少（{CAPS['middle']}）：T({N}) {slower(T(four['middle']), T(both)):.1f}%")
    contrast(f"兩種都加寬，{CAPS['middle']}", both, one["middle"], "middle")
    f = lambda a, b: dict(prefill=int(old[a]["cycles"]), decode=int(old[b]["cycles"]))
    two4, two1 = {"large": f("F13", "F14"), "middle": f("F15", "F16"), "start": f("F17", "F18")}, {cap: {k: pick("two_stacks", cap, w, q, c) for k, w in (("prefill", pre), ("decode", dec))} for cap in CAP}
    for cap in CAP: contrast(f"2 個 stack、DMA 512，只算 32 層，{CAPS[cap]}", two4[cap], two1[cap], cap)
    contrast(f"2 個 stack，兩種都加寬，{CAPS['middle']}", {k: pick("four_two_stacks", None, w, q, c) for k, w in (("prefill", pre), ("decode", dec))}, two1["middle"], "middle")
    borrow = lambda point, like: 32 * int(old[point]["cycles"]) + int(old[like]["output_layer_cycles"])
    for cap, point, like in (("large", "F23", "L7"), ("middle", "F24", "C4"), ("start", "F25", "L17")):
        contrast(f"decode 的 context 改成 640，{CAPS[cap]}", {**four[cap], "decode": borrow(point, like)}, {**one[cap], "decode": pick("context", cap, None, q)}, cap)
    for cap, point, like in (("large", "F26", "L7"), ("middle", "F27", "C4")): contrast(f"不同序列的 attention 不重疊，{CAPS[cap]}", {**four[cap], "decode": borrow(point, like)}, {**one[cap], "decode": pick("no_overlap", cap, None, q)}, cap)
    contrast(f"decode batch 1，{CAPS['large']}，只比 decode 一步", int(old["O2"]["model_cycles"]), pick("batch1", None, None, q))
    packed = {k: pick("activation", None, w, q) for k, w in (("prefill", pre), ("decode", dec))}
    contrast(f"activation 的讀取也連續存放，{CAPS['start']}", dict(prefill=borrow("F28", "L19"), decode=borrow("F29", "L17")), packed, "start")
    contrast(f"同上，4 個 64x64 改用 {CAPS['middle']}（prefill 用 F30；decode 沒有連續存放的點，用 C4）", dict(prefill=borrow("F30", "C2"), decode=four["middle"]["decode"]), packed)
    print("和規則二不同的對照：" + ("、".join(differ) or "沒有"))
    return True


# ---------- 凍結 ----------
FROZEN, PLAN = HERE / "wide_frozen.sha256", ROOT / "project-plan.md"


def rules_text():
    """project-plan.md 的 §3.5，由標題到 §4 之前。"""
    text = PLAN.read_text()
    return text[text.index("\n### 3.5 ") + 1:text.index("\n## 4. ") + 1]


def fingerprint():
    files = [HERE / f for f in ("wide.py", "wide_test.py", "p4d.py", "sweep.py", "check.py", "sweep.csv", "followup.csv", "followup-activation-packed.patch")] + [Path(PATCH), Path(p4d.NEW), Path(sweep.ONE)]
    files += [HERE.parent / "onnxim" / f for f in ("lib.py", "llm.py", "resnet.py", "tiling.py")] + [HERE.parent / "onnxim/patches" / f for f in (llm.TILING_PATCH, llm.PACKED_PATCH)] + [simulator(n) for n in VARIANTS]
    return "".join(f"{llm.hashlib.sha256(f.read_bytes()).hexdigest()}  {lib.rel(f)}\n" for f in files) + f"{llm.hashlib.sha256(rules_text().encode()).hexdigest()}  project-plan.md#3.5\n"


def unpublished(files, root=ROOT):
    """還沒有 push，或 push 之後改過的檔案。看的是目前分支對應的遠端分支，在本機記錄的位置。"""
    git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True).returncode
    if git("rev-parse", "--verify", "@{upstream}"): return ["目前的分支沒有對應的遠端分支"]
    return [f for f in files if git("cat-file", "-e", f"@{{upstream}}:{f}") or git("diff", "--quiet", "@{upstream}", "--", f)]


def unchanged():
    if not FROZEN.exists(): sys.exit("FAIL：還沒有 wide_frozen.sha256，先執行 wide.py selftest")
    if changed := set(fingerprint().splitlines()) ^ set(FROZEN.read_text().splitlines()): sys.exit("FAIL：和通過測試時不同，先重跑 wide.py selftest：" + "、".join(sorted({x.split()[1] for x in changed})))


def allowed():
    """跑正式點之前：檔案和通過測試時相同，而且規則、程式都已公開，證明它們早於結果。"""
    unchanged()
    names = [x.split()[1] for x in FROZEN.read_text().splitlines()]
    if missing := unpublished([n for n in names if not n.startswith(".work/") and "#" not in n] + ["project-plan.md", lib.rel(FROZEN)]): sys.exit("FAIL：先 commit 並 push，才能證明規則早於結果：" + "、".join(missing))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["build"]: ok = build()
    elif a == ["selftest"]:
        sys.modules["wide"] = sys.modules["__main__"]          # 測試寫在 wide_test.py，共用這一份，不要再載入一次
        import wide_test; ok = wide_test.main()
    elif a == ["list"]:
        for n, x in points().items(): print(f"{n:5}{x['topic']:18}{x['config']:62} {x['workload']:26} {x['tiling']:16}{x['overlap']:4}{'activation 連續存放' if x['act'] else ''}")
        ok = True
    elif a[:1] == ["run"] and (len(a) == 1 or len(a) == 3 and a[1] == "-j"): allowed(); ok = simulate(points(), points(), lib.LOGS / "formal", HERE, int(a[2]) if a[1:] else 4)
    elif a == ["check"]: ok = check_files() is not None
    elif a == ["report"]: ok = report()
    else: sys.exit(__doc__)
    sys.exit(not ok)
