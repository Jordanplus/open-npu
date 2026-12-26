"""wide.py 的測試：模型的通過條件、negative test、判斷程式。條件見 project-plan.md §3.5。由 wide.py selftest 執行，寫 wide_tests.csv。

都不是 W 點：用不等記憶體的單層卷積與小矩陣、很小的 LLM 與卷積網路，以及 §3.4 已經跑過的 W = 1 的點。小案例的 cycle 數不印出來。
"""
import io, json, tempfile
from contextlib import redirect_stdout
from collections import Counter
from wide import *  # noqa: F403
from wide import C2, M0, M1, M2, S2
from run_calibration import CASES as MATMUL, FAST  # noqa: E402

rows = []
END_TO_END = ("L2", "L7", "L10", "L15", "L17", "C2", "R3", "R13")
SHORT = next(c for c in holdout.CASES if c.name == "p4d_1x1_4x1")       # 每塊 weight 4 個很短的指令，Q = 6 時一定會因上限而等待


def record(group, what, errors, inject=False):
    ok = bool(errors) == inject
    rows.append(dict(group=group, injected=what if inject else f"（對照組）{what}", expected="FAIL" if inject else "PASS", checker="FAIL" if errors else "PASS", as_expected="yes" if ok else "NO", reason="；".join(map(str, errors[:3]))[:400]))
    print(("OK    " if ok else "漏抓  " if inject else "誤判  ") + rows[-1]["injected"] + " -> " + (rows[-1]["reason"] or "PASS"), flush=True)


# ---------- 手算每一個運算指令 ----------
def by_hand(size, last, D, W, Q):
    """由規則一個一個算：（開始, 結束），第一個指令送出（issue）是 0。size：每個指令幾列；last：是不是這塊 weight 的最後一個。不使用 p4d.py 的公式。"""
    load, out = D // W, []
    rows_in = [max(4, n, load if z else 0) for n, z in zip(size, last)]          # RTL 的 total_rows
    for i, n in enumerate(size):
        t = load + 15 if i == 0 else out[-1][0] + rows_in[i - 1]
        if Q and i >= Q - 1: t = max(t, out[i - (Q - 1)][0] + 2 * D + 1 + rows_in[i - (Q - 1)])
        out.append((t, t + 2 * D - 2 + max(4, n)))
    return out


def schedule(text, D, W, Q, cmds=None, blocks=None):
    """log 的每一個運算指令和手算比對。cmds、blocks：每塊 weight 的指令與塊數；不寫時每塊一個指令，列數用 log 的。"""
    e, every = [], p4d.parse(text)["gemm"]
    for core in sorted({g["core"] for g in every}):
        g = [x for x in every if x["core"] == core]
        size = list(cmds) * blocks if cmds else [x["size"] for x in g]
        if [x["size"] for x in g] != size: e.append(f"陣列 {core} 的指令列數不符"); continue
        n = len(cmds) if cmds else 1
        want = by_hand(size, [i % n == n - 1 for i in range(len(size))], D, W, Q)
        bad = [(i, x["start"] - g[0]["issue"], x["finish"] - g[0]["issue"], w) for i, (x, w) in enumerate(zip(g, want)) if (x["start"] - g[0]["issue"], x["finish"] - g[0]["issue"]) != w]
        if bad: e.append(f"陣列 {core} 有 {len(bad)}/{len(g)} 個指令和手算不同，第一個是第 {bad[0][0] + 1} 個：{bad[0][1:3]}，手算 {bad[0][3]}")
    return e


def conv(m, W, c, D, Q, merge=0, arrays=1, **k):
    r = m.conv_cycles(c, D, q=Q, merge=merge, arrays=arrays, **k)
    if r["cycles"] is None: return r["errors"]
    return r["errors"] + schedule(r["log"].read_text(), D, W, Q, m.commands(c.R, c.W, D, merge), m.conv_formula(c, D, Q, merge)[1] // len(m.commands(c.R, c.W, D, merge)))


def matmul(m, W, D, case, Q):
    """一塊放得下的小矩陣，記憶體很快，所以是連續的一串運算指令，每塊 weight 一個。"""
    p = m.point(D, spad=1024, acc=512, stacks=None, q=Q)
    cfg, tile, name = m.config(p, **FAST), m.gemm(*case, D, 1024, 512), "matmul_" + "x".join(map(str, case))
    log = m.lib.LOGS / f"p4d/matmul/{name}_{D}_q{Q}.log"
    text, err = llm.cached(log, cfg, [name, "debug"], m.simulator("base"), lambda: lib.run_sim(cfg, name, log, "debug", simulator=m.simulator("base")))
    e = m.check_matmul(text, err, cfg, p, *case, tile)
    if err: return e
    M, K, N = case
    if Counter(g["size"] for g in p4d.parse(text)["gemm"]) != Counter(n for n in cuts(M, D) for _ in range(up(K, D) * up(N, D))): e.append("各指令的列數不符")
    return e + schedule(text, D, W, Q)


# ---------- W 不寫或 W = 1 時和 §3.4 相同 ----------
def trace(path):
    """log 裡 [OPENNPU] 的每一行：每一層、每個陣列、每個指令的開始與結束。拿掉新加的 W。"""
    return [re.sub(r" weight_rows_per_cycle \d+$", "", x) for x in re.findall(r"\[OPENNPU\] (.*)", path.read_text())]


def regression(m, what, pool):
    group = "W 不寫或 W = 1"
    c = bind("calibrate", m)
    if m is M1: c.unchanged = lambda pool: []                # P4b、P5a 自己的設定，沒有 W 可以寫
    old, new = c.collect()
    if m is M0: record(group, f"{what}：unchanged.csv 的 {len(old)} 點 cycle 數完全相同", [] if calibrate.same(HERE / "unchanged.csv", old, calibrate.UNCHANGED) else ["和 unchanged.csv 不同"])
    e, was = [], read(HERE / "calibration.csv")
    if len(was) != len(new): e.append(f"點數 {len(new)}，應為 {len(was)}")
    for a, b in zip(was, new):
        if any(a[k] != str("" if b.get(k) is None else b[k]) for k in a if k != "log"): e.append(f"{a['source']} {a['case']} {a['array_dim']}：{b['cycles']}，原本 {a['cycles']}，{b['checker']}")
        elif trace(ROOT / a["log"]) != trace(ROOT / b["log"]): e.append(f"{a['source']} {a['case']} {a['array_dim']}：cycle 數相同，但有指令或統計不同")
    record(group, f"{what}：calibration.csv 的 {len(new)} 點 cycle 數完全相同，log 裡每個指令也相同", e)
    s, e, was = bind("sweep", m), [], {r["point"]: r for r in read(HERE / "sweep.csv")}
    table = {n: x for n, x in s.points(check.FULL).items() if n in END_TO_END}
    for x in table.values():
        if x["kind"] == "output": s.output_model(x, write=True)
    for n, (row, _) in zip(table, pool.map(lambda n: s.run_point(n, table[n], m.lib.LOGS / "sweep"), table)):
        if row["checker"] != "PASS": e.append(f"{n} {row['checker']}")
        elif diff := [k for k in ("cycles", "read_bytes", "write_bytes", "max_in_flight", "limit_wait_cycles") if was[n][k] != str(row[k])]: e.append(f"{n} 的 {diff} 不同")
        elif trace(ROOT / was[n]["log"]) != trace(ROOT / row["log"]): e.append(f"{n} 的 cycle 數相同，但有一層的統計不同")
    record(group, f"{what}：端到端 {len(table)} 點（{'、'.join(table)}）每一層的統計完全相同", e)


# ---------- 公式 ----------
def formulas():
    group = "公式"
    cfgs = [(128, 1, 8192, 1024), (128, 1, 1024, 512), (64, 4, 8192, 1024), (64, 4, 1024, 512)]
    some = [(tuple(p4d.commands(rows, width, d, merge)), blocks, d, q) for rows, width in ((56, 14), (14, 56), (7, 7), (1, 28), (19, 4), (4, 1)) for blocks in (1, 5, 200) for d in (64, 128) for q in (6, 12, 0) for merge in (0, 1)]
    e = [f"{x}" for x in some if M1.compute_only(*x) != p4d.compute_only(*x) or M1.occupied(*x) != p4d.occupied(*x)]
    for d, n, s, a in cfgs:
        p = p4d.point(d, n, s, a, q=6, merge=1)
        for w in ("llama3-8b-decode-b32", "llama3-8b-prefill-p512-b1"): e += [f"{w} {kind} 的切塊" for kind in p4d.KINDS if M1.tiles_of(w, p, kind) != p4d.tiles_of(w, p, kind)]
    record(group, "W = 1 的公式與切塊和 p4d.py 完全相同", e)
    for W, m in ((1, M1), (2, M2)):
        e = []
        for cmds, blocks, d, q in some:
            t = by_hand(list(cmds) * blocks, [i % len(cmds) == len(cmds) - 1 for i in range(len(cmds) * blocks)], d, W, q)
            if m.compute_only(cmds, blocks, d, q) != t[-1][1]: e.append(f"{cmds[:3]}…x{blocks} D={d} Q={q}：{m.compute_only(cmds, blocks, d, q)}，手算 {t[-1][1]}")
        record(group, f"W = {W}：公式算的總時間和逐一手算每個指令相同，{len(some)} 種", e)
    grid = [(tuple(p4d.commands(rows, width, d)), blocks, d, q) for d in (64, 128) for q in (6, 12, 24) for width in (1, 4, 5, 7, 14, 28, 56) for rows in (1, 2, 4, 7, 14, 28) for blocks in (260, 701)]
    for W, m, limit in ((1, M1, 0.1), (2, M2, 1)):          # W = 2 時，每個指令只有 4 列以下、Q = 6 或 12 的情況，平均間隔收斂得比較慢。只影響選哪一種切塊
        record(group, f"W = {W}：搜尋切塊用的運算時間（塊數多時用推算的），和逐一計算相差不到 {limit}%，{len(grid)} 種", [f"{x}" for x in grid if abs(p4d.pct(m.occupied(*x), m.block_ends(*x)[-1])) > limit])
    # 兩種 W 同時搜尋，結果要和各自單獨算的相同
    shapes = [(m_, k, n, 128, s, a, 225, 1, True) for m_, k, n in ((32, 512, 2048), (300, 1024, 1024), (64, 4096, 1024)) for s, a in ((1024, 512), (512, 256))]
    alone = {(W, x): model(W).search_gemm(*x) for W in (1, 2) for x in shapes}
    both, jobs = {}, [(W, x) for x in shapes * 3 for W in (1, 2)]

    def one(j): both.setdefault(j, set()).add({1: M1, 2: M2}[j[0]].search_gemm(*j[1]))
    with ThreadPoolExecutor(8) as pool: list(pool.map(one, jobs))
    record(group, "W = 1 和 W = 2 在多執行緒同時搜尋切塊，結果和各自單獨算的相同", [f"{k}" for k, v in both.items() if v != {alone[k]}])
    record(group, "W = 1 與 W = 2 的搜尋沒有共用快取", ["共用"] if M1.search_gemm is M2.search_gemm or M1.first_ends is M2.first_ends else [])
    table, e = points(), []
    for n, x in table.items():          # 只算切塊與讀寫量，不模擬，也不印時間
        p, hand = x["p"], C2.formula(n, x); room, acc = p["spad"] * 512, p["acc"] * 512
        for op, (f, _) in hand.items():
            t, D = [int(v) for v in f["tile"].split("x")], p["dim"]; pad = lambda v: up(v, D) * D
            if x["kind"] == "resnet" and op != "fc":
                l = next(l for l in resnet.LAYERS if l["name"] == op); side = lambda v: v * l["s"] + l["k"] - 1 if l["k"] > 1 else v
                if pad(t[0]) * side(t[2]) * side(t[3]) + pad(t[1]) * l["k"] ** 2 * t[0] > room or pad(t[1]) * t[2] * t[3] * 4 > acc: e.append(f"{n} {op} 的切塊 {f['tile']} 放不下")
            elif len(t) == 3 and ((t[0] + t[2]) * pad(t[1]) > room or pad(t[0]) * pad(t[2]) * 4 > acc): e.append(f"{n} {op} 的切塊 {f['tile']} 放不下")
    record(group, "126 點的切塊都算得出來，矩陣乘法與卷積都放得進兩種 SRAM 的一半（沒有模擬）", e)
    record(group, "點的清單和另外寫的一份相同，共 126 點", [] if listed(table) == expected_list() and list(table) == [f"W{i}" for i in range(1, 127)] else ["不同"])


# ---------- 端到端的小案例 ----------
SMALL_DIR = TOP / "small"


def small_flow(jobs):
    """用很小的工作負載走完 run 與 check：每種用途各取幾點。回傳（點, 兩個 CSV 的內容, 公式的快取）。"""
    everything = points({**{k: sweep.SMALL[k] for k in ("prefill", "decode", "decode1")}, "decode640": "wide-small-c48-b4"})
    keep = {}
    for n, x in everything.items():
        first = next(y["cap"] for y in everything.values() if y["topic"] == x["topic"])
        cap = "start" if x["topic"] in ("llm", "output_layer", "resnet", "context", "one_row", "one_row_output") else first
        if x["cap"] == cap and (x["kind"] == "resnet" or x["p"]["q"] == 6): keep[n] = x
    ok = simulate(keep, everything, lib.LOGS / "small", SMALL_DIR, jobs, show=False)
    got = [read(SMALL_DIR / f) for f in ("wide.csv", "wide_ops.csv")]
    return ok, keep, everything, got


def end_to_end(pool):
    group = "端到端的小案例，W = 2"
    n2 = bind("run_negative", M2)
    llm.WORKLOADS.update(n2.SMALL); lib.write_model(*n2.MATMUL)
    with n2.small_resnet(): four, one, done = n2.small_jobs(pool)
    rows.extend(dict(group=group, **r) for r in n2.rows)
    wide_ = M2.point(128, q=6, merge=1)
    for kind in p4d.KINDS: record(group, f"1 個 128x128、Q = 6、合併 head，LLM 一層，切塊是 {kind}", M2.run_layer(wide_, "p4d-short", kind)[0])
    for dim, merge in ((64, 0), (64, 1), (128, 0), (128, 1)): record(group, f"attention，{dim}x{dim}，{'合併 head' if merge else '每個 head 一個指令'}：softmax 乘 V 的時間等於公式", M2.attention_gaps(dim, merge))
    # 設定只有一部分生效
    cfg = M2.config(four)
    for i in (1, 2, 3): del cfg["core_config"][f"core_{i}"]["weight_rows_per_cycle"]
    record("negative test", "4 個陣列只有一個 W = 2", n2.matmul_errors(four, n2.matmul(four, "_one_w", cfg)), True)
    record("negative test", "設定漏寫 W：log 印出生效的 W", n2.matmul_errors(four, n2.matmul(four, "_no_w", M0.config(four))), True)
    # 時間下限：把 log 裡一層的結束時間改短
    e, r, want, log = M2.run_layer(wide_, "p4d-short", "searched_packed")
    text, op = log.read_text(), "layer0.ffn.fc1"
    start, least, narrow = r["ops"][op]["start"], want["ffn.fc1"]["array_cycles"], M1.expected_llm("p4d-short", wide_, M2.tiles_of("p4d-short", wide_, "searched_packed"))["ffn.fc1"]["array_cycles"]

    def shortened(n):
        got = M2.check_layer(re.sub(rf"(LAYER id \d+ name {re.escape(op)} .*?finish )\d+", rf"\g<1>{start + n}", text), [], M2.config(wide_), wide_, "p4d-short", M2.tiles_of("p4d-short", wide_, "searched_packed"))[0]
        return [x for x in got if "ffn.fc1" in x and "最少需要" in x]
    record("negative test", "log：fc1 的時間比 W = 2 的下限少 1 cycle", shortened(least - 1), True)
    record("negative test", "log：fc1 的時間剛好等於 W = 2 的下限", shortened(least))
    record("negative test", "W = 2 的下限比 W = 1 的低（沒有誤用 W = 1 的下限）", [] if least < narrow else [f"{least} 對 {narrow}"])
    llm.WORKLOADS["wide-small-c48-b4"] = (1, 48, 4)
    with sweep.small_case():
        ok, keep, everything, (r0, o0) = small_flow(4)
        record(group, f"小案例走完 run 與 check，{len(keep)} 點，每種用途都有", ([] if ok else ["有點沒有通過"]) + ([] if {x["topic"] for x in keep.values()} == {x["topic"] for x in everything.values()} else ["缺少用途"]))
        cache = {}
        record(group, "同上，由 log 與公式重算 CSV 都相同", verify(r0, o0, keep, everything, cache))
        i = next(i for i, r in enumerate(r0) if r["topic"] == "llm" and r["tiling"] == "searched_packed"); act = next(i for i, r in enumerate(r0) if r["topic"] == "activation")

        def edited(edit):
            a, b = json.loads(json.dumps(r0)), json.loads(json.dumps(o0)); edit(a, b)
            return verify(a, b, keep, everything, cache)
        for what, edit in (("cycle 數加 1", lambda a, b: a[i].update(cycles=str(int(a[i]["cycles"]) + 1))), ("W 改成 1", lambda a, b: a[i].update(weight_rows_per_cycle="1")),
                           ("設定名稱拿掉 _w2", lambda a, b: a[i].update(config=a[i]["config"].removesuffix("_w2"))), ("Q 改成 12", lambda a, b: a[i].update(tag_queue_entries="12")),
                           ("model_cycles 加 1", lambda a, b: a[i].update(model_cycles=str(int(a[i]["model_cycles"]) + 1))), ("activation_packed 改成 no", lambda a, b: a[act].update(activation_packed="no")),
                           ("少一點", lambda a, b: a.pop()), ("一層的陣列最少 cycles 改掉", lambda a, b: b[0].update(array_min_cycles="1")),
                           ("log 換成另一點的", lambda a, b: a[i].update(log=a[act]["log"]))):
            record("negative test", f"結果 CSV 被改過：{what}", edited(edit), True)


# ---------- 植入錯誤的 Simulator ----------
def injected(pool):
    group = "negative test"
    broken = {n.removeprefix("wide-"): simulator(n) for n in BROKEN}
    for name, what in (("ignored", "W 沒有生效（讀了設定、log 也印出 2，但時間沒有用到）"), ("release-not-changed", "只改間隔，沒有改 tag queue 佔用時間"), ("interval-not-changed", "只改 tag queue 佔用時間，沒有改間隔"),
                       ("extra-row", "多載入一列"), ("idle-load-not-changed", "閒置後第一次載入仍是 D + 15")):
        for D in (64, 128): record(group, f"{what}，{D}x{D}", conv(M2, 2, SHORT, D, 6, sim=broken[name], tag=f"_{name}"), True)
    for D in (64, 128):
        log = M2.conv_cycles(SHORT, D)["log"].read_text(); cmds = M2.commands(SHORT.R, SHORT.W, D); blocks = M2.conv_formula(SHORT, D)[1] // len(cmds)
        record(group, f"用 W = 1 的公式檢查 W = 2 的 log，{D}x{D}", schedule(log, D, 1, 6, cmds, blocks), True)
        record(group, f"用 Q = 7 的公式檢查 Q = 6 的 log（W = 2），{D}x{D}", schedule(log, D, 2, 7, cmds, blocks), True)
    err = M2.conv_cycles(SHORT, 64, sim=simulator("wide-base"), tag="_again")["errors"]
    record(group, "正確的 Simulator", err)


def every_instruction(pool):
    group = "每個運算指令等於手算"
    cases = [*CASES, *holdout.CASES]
    def run(what, jobs, f):
        got = list(pool.map(f, jobs))
        record(group, f"{what}，{len(jobs)} 次模擬", [f"{j[0] if isinstance(j[0], tuple) else j[0].name} {j[1:]}：{x}" for j, e in zip(jobs, got) for x in e])
    run("W = 1，卷積，64x64、128x128，Q = 6", [(c, D) for c in cases for D in (64, 128)], lambda j: conv(M1, 1, *j, 6))
    for D in (64, 128):
        for Q in (6, 12, 0):
            for merge in (0, 1): run(f"W = 2，卷積，{D}x{D}，Q = {Q or '不限'}，{'多列' if merge else '一列'}", [(c, D, Q, merge) for c in cases], lambda j: conv(M2, 2, *j))
    run("W = 2，卷積，4 個 64x64，Q = 6", [(c, 64, 6, merge) for c in cases[:6] for merge in (0, 1)], lambda j: conv(M2, 2, *j, arrays=4))
    small = [c for c in MATMUL if c != (128, 1024, 64)]          # 這一個要切成好幾塊，塊與塊之間會等資料
    run("W = 2，矩陣乘法，64x64、128x128，Q = 6、不限", [(c, D, Q) for c in small for D in (64, 128) for Q in (6, 0)], lambda j: matmul(M2, 2, j[1], j[0], j[2]))
    lost = []
    for D in (64, 128):          # 每塊 weight 的最後一個指令幾列：這個指令同時載入下一塊 weight
        last = {M2.commands(c.R, c.W, D, merge)[-1] for c in cases for merge in (0, 1)} | {cuts(c[0], D)[-1] for c in small}
        lost += [f"{D}x{D} 沒有{what}的案例" for what, hit in (("小於 D/2", any(n < D // 2 for n in last)), ("大於 D/2、小於 D", any(D // 2 < n < D for n in last)), ("等於 D", D in last)) if not hit]
    record(group, "案例涵蓋：載入 weight 的那個指令，列數小於 D/2、在 D/2 與 D 之間、等於 D", lost)


# ---------- 判斷程式 ----------
def decisions():
    """編造的資料。時間都用 T(256) = prefill + 8 x decode；decode 固定成 100，用 prefill 調出想要的 T。"""
    group = "判斷程式"
    make = lambda large, middle, start: {c: dict(prefill=t - 800, decode=100) for c, t in zip(CAP, (large, middle, start))}
    flat = {("one", 6): 100, ("one", 12): 100, ("one", 24): 100, ("one", 0): 100, ("many", 6): 100, ("many", 0): 100}
    res = {c: flat for c in CAP}
    run = lambda four, one, slow=None, res=res: decide(four, {6: slow or one, 12: one}, res)

    def expect(what, got, **want): record(group, what, [f"{k} 是 {got[k]}，應為 {v}" for k, v in want.items() if got[k] != v])
    same = make(10000, 10000, 10000)
    expect("兩條規則都說 4 個 64x64 快", run(same, make(12000, 12000, 12000)), first="4x64", second="4x64", final="4x64")
    expect("兩條規則都說 1 個 128x128 快", run(make(12000, 12000, 12000), same), first="1x128", second="1x128", final="1x128")
    expect("都一樣快：§3.4 原本會選 1 個 128x128，這裡是不能決定", run(same, same), first="same", second="same", original="1x128", final="undecided")
    expect("規則一是 128x128、規則二相當", run(make(10000, 10200, 12000), make(10000, 10000, 10000)), first="1x128", second="same", cap4="middle", cap1="start", final="undecided")
    expect("規則一兩處相反", run(make(10000, 10000, 13000), make(12000, 12000, 11000)), first=None, original=None, final="undecided")
    expect("4 個 64x64 縮小容量都不夠用時，規則二用它的大容量", run(make(10000, 11000, 11000), make(11500, 11500, 11500)), first="4x64", final="4x64", cap4="large", second="4x64")
    expect("剛好慢 10%：算 10% 以內", run(same, make(11000, 11000, 11000)), first="same", second="same", final="undecided")
    expect("慢 10.01%：算 10% 以上", run(same, make(11001, 11001, 11001)), first="4x64", second="4x64", final="4x64")
    expect("剛好快 10%：算 10% 以內", run(make(11000, 11000, 11000), same), first="same", final="undecided")
    expect("快 10.01%：算 10% 以上", run(make(11001, 11001, 11001), same), final="1x128")
    expect("容量：起點剛好慢 5%，選起點", run(same, make(10000, 10000, 10500)), cap1="start", cap4="start")
    expect("容量：起點慢 5.01%，選中間", run(same, make(10000, 10500, 10501)), cap1="middle")
    expect("容量：中間也慢 5.01%，選大容量", run(same, make(10000, 10501, 10501)), cap1="large")
    expect("LLM 的 Q：Q = 6 剛好慢 5%，用 6", run(same, same, make(10500, 10500, 10500)), llm_q=6)
    expect("LLM 的 Q：一種容量慢 5.01%，用 12", run(same, same, make(10000, 10501, 10000)), llm_q=12, hardware_q=12)
    expect("用 Q = 6 與 Q = 12 結論不同時要列出來", run(same, make(9100, 9100, 9100), make(9090, 9090, 9090)), final="1x128", with_12="undecided", llm_q=6)
    queue = lambda **k: {**flat, **{("one", 6): 200, ("one", 12): 150}, **{(a[:-len(str(q))], q): v for a, v in k.items() for q in [int(re.search(r"\d+$", a)[0])]}}
    pick = lambda **k: dict(zip(("way", "q", "single"), resnet_queue(queue(**k))))
    expect("ResNet-50：一列要 Q = 24，多列沒有更快", pick(), way="one", q=24)
    expect("ResNet-50：Q = 12 剛好慢 5%", pick(one12=105), way="one", q=12)
    expect("ResNet-50：多列剛好快 5%，仍選一列", pick(one24=105, one0=105, many6=100), way="one", q=24)
    expect("ResNet-50：多列快 5% 以上，選多列、Q = 6", pick(one24=106, one0=106, many6=100), way="many", q=6)
    expect("ResNet-50：多列不限 Q 又快 5% 以上，Q 沒有找到", pick(one24=120, one0=120, many6=106, many0=100), way="many", q=None)
    expect("ResNet-50：Q = 24 仍不夠", pick(one24=106), way="one", q=None)
    expect("硬體的 Q 取兩者較大的", run(same, same, res={**res, "start": queue()}), hardware_q=24, llm_q=6)
    expect("ResNet-50 的 Q 用規則二選出的容量", run(same, same, res={**res, "large": queue()}), hardware_q=6, cap1="start")
    expect("Q 沒有找到時留空", run(same, same, res={**res, "start": queue(one24=106)}), hardware_q=None)


def report_text():
    """report 用編造的 wide.csv 走一遍。4 個 64x64 的數字是 sweep.csv、followup.csv 真正的。"""
    was, group = {r["point"]: r for r in read(HERE / "sweep.csv") + read(HERE / "followup.csv")}, "判斷程式"

    def printed(scale, topics={}, waits=0):
        """每一點都照條件相同的 4 個 64x64、2 MiB／1 MiB（C2、C4；2 個 stack 是 F15、F16，context 640 是 F24）乘上 scale。topics：{用途: 另外的倍數}；waits：Q = 12 的等待占幾 %。"""
        fake = []
        for n, x in points().items():
            decode, k = "decode" in x["workload"], topics.get(x["topic"], scale)
            like = {"two_stacks": ("F15", "F16"), "context": ("F24", "F24")}.get(x["topic"], ("C2", "C4"))[decode]
            one = int(was[like]["cycles"]); whole = 32 * one + int(was["C4" if decode else "C2"]["output_layer_cycles"])
            fake.append(dict(point=n, model_cycles=round(whole * k), cycles=round(one * k), limit_wait_cycles=waits * round(one * k) * x["p"]["arrays"] // 100 if x["p"]["q"] == 12 else 0))
        text = io.StringIO()
        with redirect_stdout(text): ok = report(fake)
        return ok, text.getvalue().splitlines()
    last = lambda lines: next((x for x in lines if x.startswith("和規則二不同的對照：")), "沒有這一行")
    for what, scale, want in (("慢 10 倍", 10, FINAL["4x64"]), ("快 10 倍", 0.1, FINAL["1x128"]), ("和 4 個 64x64 選出的容量一樣快", 1, FINAL["undecided"])):
        got = [x for x in printed(scale)[1] if x.startswith("結論：")]
        record(group, f"report 用編造的資料（1 個 128x128 {what}）", [] if got == [f"結論：{want}"] else got or ["沒有結論"])
    names = ("2 個 stack、DMA 512，只算 32 層，2 MiB／1 MiB", "decode 的 context 改成 640，2 MiB／1 MiB")
    _, base = printed(1)
    record(group, "report：對照和規則二同一類時，不列為不同", [n for n in names if n in last(base)])
    _, lines = printed(1, dict(two_stacks=3, context=3))
    record(group, "report：2 個 stack 與 context 640 的對照和規則二不同，要列出來", [n for n in names if n not in last(lines) or not any(n in x and x.endswith("和規則二不同") for x in lines)])
    record(group, "report：對照不同時，結論不變", [] if f"結論：{FINAL['undecided']}" in lines else ["結論變了"])
    record(group, "report：速度不能決定時，寫明建議不是規則得出的", [] if any("不是規則得出的" in x for x in base) else ["沒有寫"])
    narrow = next(x for x in printed(1, dict(one_row=1.5))[1] if "只能寫一列" in x)
    record(group, "report：每 cycle 只能寫一列時的對照，用同樣的規則另外得到結論", [] if narrow.endswith(FINAL["4x64"]) else [narrow])
    record(group, "report：大容量離 10% 門檻不到 3% 時註明", [] if any("可能受切塊影響" in x for x in printed(1.06)[1]) and not any("可能受切塊影響" in x for x in base) else ["沒有註明，或不該註明時註明"])
    ok, lines = printed(1, waits=2)
    record(group, "report：Q = 12 的等待是 2%，不下結論", [x for x in lines if x.startswith("結論：")] + ([] if ok is False else ["回傳不是 False"]))
    record(group, "report：Q = 12 的等待剛好 1%，照常下結論", [] if any(x.startswith("結論：") for x in printed(1, waits=1)[1]) or still_waiting(points(), *({n: v for n in points()} for v in (4, 400))) else ["沒有結論"])


# ---------- 凍結 ----------
def frozen():
    """核對程式抓不抓得到檔案或規則改過、還沒有公開。"""
    import wide
    good, real, plan, group = fingerprint(), wide.FROZEN, wide.PLAN, "negative test"

    def refused():
        try: unchanged()
        except SystemExit as e: return [str(e)]
        return []
    with tempfile.TemporaryDirectory(dir=TOP) as top:
        top = Path(top); wide.FROZEN = top / "x.sha256"
        record(group, "還沒有凍結就想跑正式點", refused(), True)
        wide.FROZEN.write_text(good); record(group, "凍結的檔案都沒有改過", refused())
        wide.FROZEN.write_text(("0" if good[0] != "0" else "1") + good[1:]); record(group, "凍結後有一個檔案改過", refused(), True)
        wide.FROZEN.write_text(good); wide.PLAN = top / "plan.md"
        wide.PLAN.write_text(plan.read_text().replace("## 1. 目標", "## 1. 目標（改過）", 1)); record(group, "只改 §3.5 以外的文字，不影響", refused())
        wide.PLAN.write_text(plan.read_text().replace("剛好等於門檻算在門檻以內。T(N)", "剛好等於門檻算在門檻以外。T(N)", 1)); record(group, "凍結後改了 §3.5 的規則", refused(), True)
        wide.FROZEN, wide.PLAN = real, plan
        # 用一個臨時的 repo 測「都已經 commit 並 push」
        repo, far = top / "repo", top / "far.git"
        git = lambda *a: subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "-C", repo, *a], check=True, capture_output=True)
        subprocess.run(["git", "init", "-q", "--bare", far], check=True); subprocess.run(["git", "init", "-q", "-b", "main", repo], check=True)
        (repo / "rules.md").write_text("1\n"); git("add", "."); git("commit", "-qm", "1")
        record(group, "沒有對應的遠端分支", unpublished(["rules.md"], repo), True)
        git("remote", "add", "origin", str(far)); git("push", "-qu", "origin", "main")
        record(group, "檔案都已經 commit 並 push", unpublished(["rules.md"], repo))
        (repo / "new.py").write_text("1\n"); record(group, "有檔案還沒有 commit", unpublished(["rules.md", "new.py"], repo), True)
        git("add", "."); git("commit", "-qm", "2"); record(group, "已經 commit，還沒有 push", unpublished(["rules.md", "new.py"], repo), True)
        git("push", "-q"); (repo / "rules.md").write_text("2\n"); record(group, "push 之後改過", unpublished(["rules.md", "new.py"], repo), True)


def main():
    lib.stage()
    for c in MATMUL: lib.write_model(*c)
    for n in (*VARIANTS, *BROKEN): simulator(n)
    print("== 公式"); formulas(); decisions(); report_text()
    with ThreadPoolExecutor(4) as pool:
        print("== W = 2，每個運算指令"); every_instruction(pool)
        print("== negative test"); injected(pool)
        print("== 端到端的小案例"); end_to_end(pool)
        print("== W 不寫、W = 1 時不變"); regression(M0, "W 不寫", pool); regression(M1, "寫 W = 1", pool)
    frozen()
    write_csv(HERE / "wide_tests.csv", rows, ["group", "injected", "expected", "checker", "as_expected", "reason"])
    bad = [r for r in rows if r["as_expected"] != "yes"]
    print(f"{len(rows) - len(bad)}/{len(rows)} 符合預期" + ("" if bad else "，寫入 wide_frozen.sha256"))
    if bad: FROZEN.unlink(missing_ok=True)
    else: FROZEN.write_text(fingerprint())
    return not bad
