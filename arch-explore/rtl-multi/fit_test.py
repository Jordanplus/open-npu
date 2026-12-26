"""fit.py 的測試，由 fit.py selftest 執行。log 放 .work/p5b/step0/selftest/，跑過而且 Simulator、設定、模型都沒變的會沿用，但每次都重新檢查。

都不是正式的點：公式、已經公開過的試跑（D18 的 X4～X7，README.md「量測前已經看過的數字」(10)）、縮小的矩陣乘法、很小的 LLM。小案例不列出 cycle 數；negative test 的錯誤訊息裡會看到幾個，沒有意義。
"""
import io, shutil
from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from fit import *  # noqa: F403
from fit import MODELS

LOGS = STEP0 / "selftest"
FAILED = []
SMALL = {PRE: ("fit-small-prefill", (96, 0, 1)), DEC: ("fit-small-decode", (1, 703, 4))}          # 名稱 → （token 數, 已有的 context, batch）
llm.WORKLOADS.update(SMALL.values())


def record(what, errors, need=None):
    """need：negative test，錯誤裡必須有這個字樣，才算是由該抓的檢查抓到的；不寫表示必須 PASS。"""
    ok = any(need in e for e in errors) if need else not errors
    if not ok: FAILED.append(what)
    print(("OK    " if ok else "不符  ") + ("（negative test）" if need else "") + what + " -> " + ("；".join(errors[:3])[:300] or "PASS"), flush=True)


def one(x, name, tiles=None, expect=None, sim=None):
    """跑一個並檢查，回傳（log, 錯誤, 那一列）。expect：檢查時期望的切塊，和實際送進去的不同時才寫。"""
    log = LOGS / f"{name}.log"
    simulate(x, log, tiles or tiles_of(x), sim)
    row, ops, e = evaluate(name, x, log, expect or tiles)
    return log, e, row


def small(array, rule, workload): return item(array, rule, "decide", SMALL[workload][0])
def matmul(array, rule, M, K, N): return item(array, rule, "decide", "matmul", (M, K, N))


# ---------- 公式 ----------
def formulas():
    # §3.6「切塊的兩個限制」的表：（scratchpad, accumulator）。表裡的 attention 只列第一段；第二段是 33／2 與 48／8，沒有比較嚴
    table = {("fc1", (32, 512, 448)): (64, 7), ("fc2", (32, 896, 256)): (70, 4), ("Attention", (1, 704)): (24, 11), ("fc1", (128, 640, 256)): (60, 8), ("Attention", (57, 512)): (24, 32)}
    got = {k: tuple(blocks(*stages(*k)[0], 64)[b] for b in ("spad_blocks", "acc_blocks")) for k in table}
    record("§3.6 的表，5 種切塊佔的方塊數", [f"{k}：{got[k]}，§3.6 是 {v}" for k, v in table.items() if got[k] != v])
    fails = {"capacity": [False, True, True, False, True], "capacity_bank": [True] * 5}
    record("§3.6 的表，放不放得下", [f"{r} {k}" for r, want in fails.items() for k, bad in zip(table, want) if bool(over_limit(*k, 64, r)) != bad])
    record("§3.6 選的 B、C 切塊與每塊 context 512 符合兩個限制", [m for t in (("fc", (32, 256, 448)), ("fc", (128, 512, 256)), ("Attention", (1, 512))) for m in over_limit(*t, 64, "capacity_bank")])
    e = []
    for n, x in points().items():
        p, D = x["p"], x["p"]["dim"]          # 上限由容量重算：LoopMatmul 同時保留兩塊，一塊只能用一半；一個 bank 是 scratchpad 的 1/4
        size = p["spad"] * 1024 // 2 // D ** 2, p["acc"] * 1024 // 2 // (4 * D ** 2), p["spad"] * 1024 // 4 // D ** 2
        if size != (64, 8, 32): e.append(f"{n} 的上限應為 {size}")
        for op, (_, tile) in by_op(x, tiles_of(x)).items():          # 不用 blocks()、stages()，另外算一次
            c = lambda v: (v + D - 1) // D
            a, b, h = tile
            parts = [(c(4 * a), 128 // D, c(h)), (c(4 * a), c(h), 128 // D)] if "Attention" in op else [(c(a), c(b), c(h))]
            for m, k, q in parts:
                if m * k + k * q > size[0] or m * q > size[1] or x["tile_rule"] == "capacity_bank" and max(m * k, k * q) > size[2]: e.append(f"{n} {op} {tile} 放不下")
    record("正式的點搜尋到的切塊都符合規則（另外寫的算式）；上限等於由容量算的", e)
    # 手算 attention 16 query x 512 context，M = 64：第一段 A 1 x 2、weight 2 x 8、輸出 1 x 8；第二段 A 1 x 8、weight 8 x 2、輸出 1 x 2
    got = [tuple(blocks(*s, 64)[b] for b in ("spad_blocks", "acc_blocks", "act_blocks", "weight_blocks")) for s in stages("attn.Attention", (16, 512))]
    record("attention 16x512 的兩段各佔幾個方塊", [] if got == [(18, 8, 2, 16), (24, 2, 8, 16)] else [str(got)])
    e = []
    for n, x in points().items():
        for op, (full, tile) in by_op(x, tiles_of(x)).items():
            if "Attention" not in op and tile != (best := min(candidates(x["m"], x["tile_rule"], *full, x["p"]["dim"], x["p"]["arrays"]))[3]): e.append(f"{n} {op} 用 {tile}，估計最快的是 {best}")
    record("正式的點，每個矩陣乘法都用估計最快的切塊", e)
    # 手算只有一塊的矩陣乘法，都是 DMA 最慢：（K x (M + N) + M x N）÷ DMA。1 個 128x128 的 56 塊 weight 每塊載入 64 cycles，運算共 3,584；如果當成每 cycle 一列，會變成 7,168
    for a, r, s, want in (("1x128w2", "capacity", (32, 896, 1024), 3824), ("4x64", "capacity_bank", (32, 256, 512), 2432)):
        got = {c[3]: c[0] for c in candidates(MODELS[a, r], r, *s, ARRAYS[a][1]["dim"], ARRAYS[a][1].get("arrays", 1))}[s]
        record(f"估計時間手算，{a} 一塊 {'x'.join(map(str, s))}：{want:,}", [] if got == want else [f"得到 {got}"])
    same = [(w.p4d, "4x64"), (w.M2, "1x128w2")]
    record("沒有規則時，切塊和 D18 的搜尋完全相同", [f"{a} {x}" for m, a in same for x in (PRE, DEC) if MODELS[a, None].tiles_of(x, (p := item(a, None, "", x)["p"]), "searched_packed") != m.tiles_of(x, p, "searched_packed")])
    record("D18 在 4 個 64x64 用的切塊，放不進去", [m for x in (PRE, DEC) for i in [item("4x64", None, "", x)] for op, (_, t) in by_op(i, tiles_of(i)).items() for m in over_limit(op, pair(op, t), 64, "capacity")], "上限")
    # §3.6 的點另外寫一份
    ws64, ws128 = "ws64_c4_hbm2x2_dma64_sp512_acc256_q6_merge", "ws128_c1_hbm2x2_dma256_sp2048_acc1024_q6_merge_w2"
    loads = [PRE, DEC, "lm_head-b1", "lm_head-b32"]
    want = [(ws64, x, "capacity_bank", "decide") for x in loads] + [(ws128, x, "capacity", "decide") for x in loads] + [(ws64, x, "capacity", "listed") for x in loads[:2]]
    record("點的清單和 §3.6 的表相同", [] if sorted(want) == sorted((x["m"].name_of(x["p"]), x["workload"], x["tile_rule"], x["role"]) for x in points().values()) else ["不同"])


def decisions():
    cycles = lambda a, b, c, d: dict(prefill=a, decode=b, output1=c, output32=d)
    base = cycles(1000, 1000, 0, 0)          # T(256) = 32 x 1000 + 256 x 1000 = 288,000
    record("T(256) 手算：32 x 7 + 3 + 256 x (32 x 5 + 64) ÷ 32", [] if total(cycles(7, 5, 3, 64)) == 224 + 3 + 1792 else [f"{total(cycles(7, 5, 3, 64))}"])
    record("比值剛好 1.10 通過，多 1 cycle 就停", [] if judge(cycles(1100, 1100, 0, 0), base) == (LIMIT, False) and judge(cycles(1100, 1100, 1, 0), base)[1] else ["判定不符"])
    d18 = cycles(7330152, 1573208, 0, 0), cycles(7356367, 1554370, 0, 0)          # 已公開的 X4～X7
    record("用 D18 的試跑算，只算 32 層是 1.006", [] if f"{float(total(d18[0], output=False) / total(d18[1], output=False)):.3f}" == "1.006" else ["不同"])
    for what, slow, word in (("沒有超過", 1000, "→ 通過"), ("超過", 1200, "→ 超過")):          # 編造的 cycle 數，只確認印得出來、判定的字對
        text = io.StringIO()
        with redirect_stdout(text): report({n: slow if n.startswith("4x64") else 1000 for n in points()})
        record(f"report，編造的數字，{what} 1.10", [] if word in text.getvalue() else [text.getvalue()])


# ---------- 模擬 ----------
def known(pool):
    """已經公開過的試跑。D18 的 4 點用原本的切塊與搜尋，所以同時確認借用的 Simulator、設定、模型都沒有不同。"""
    old = {("4x64", PRE): 7330152, ("4x64", DEC): 1573208, ("1x128w2", PRE): 7356367, ("1x128w2", DEC): 1554370}
    jobs = [(f"D18 的 {a} {x}", item(a, None, "", x), None, c) for (a, x), c in old.items()]
    jobs += [("README (10) 的 B，32x4096x1792、切塊 32x256x448", matmul("4x64", "capacity_bank", 32, 4096, 1792), (32, 256, 448), 33567),
             ("README (10) 的 C，128x2560x2048、切塊 128x512x256", matmul("4x64", "capacity_bank", 128, 2560, 2048), (128, 512, 256), 42394)]
    for (what, *_, want), (_, e, row) in zip(jobs, pool.map(lambda j: one(j[1], f"known-{jobs.index(j)}", j[2]), jobs)):
        record(f"重現 {what}：{want:,} cycles", e or ([] if row["cycles"] == want else [f"得到 {row['cycles']}"]))


def search(pool):
    """縮小的矩陣乘法：公式選的切塊，和公式前 4 名裡模擬最快的相差 3% 以內。3% 是看過 .work/p5b/step0/ 的試算（最多 1.8%）之後定的。"""
    jobs = [(a, r, s, i, c) for a, r in (("4x64", "capacity_bank"), ("4x64", "capacity"), ("1x128w2", "capacity")) for s in ((32, 4096, 7168), (1, 4096, 16384), (256, 4096, 2048))
            for x in [matmul(a, r, *s)] for i, c in enumerate(candidates(x["m"], r, *s, x["p"]["dim"], x["p"]["arrays"])[:4])]
    name = lambda a, r, s, i, c: f"search-{a}-{r}-{'x'.join(map(str, s))}-{'x'.join(map(str, c[3]))}"
    got = list(pool.map(lambda j: one(matmul(*j[:2], *j[2]), name(*j), j[4][3]), jobs))
    for n in range(0, len(jobs), 4):
        cycles, e = [g[2].get("cycles", 0) for g in got[n:n + 4]], [m for g in got[n:n + 4] for m in g[1]]
        slow = cycles[0] / min(cycles) - 1 if not e else 0
        off = max(abs(j[4][0] / c - 1) for j, c in zip(jobs[n:n + 4], cycles)) if not e else 0
        record(f"搜尋，{jobs[n][0]}（{jobs[n][1]}）{'x'.join(map(str, jobs[n][2]))}：選的比最快的慢 {slow:.1%}，公式的誤差最多 {off:.1%}", e or ([f"慢 {slow:.1%}"] if slow > 0.03 else []))


def end_to_end():
    """小案例走完 run、check，再改 CSV。輸出層的字彙數縮成 8192。"""
    out, vocab = LOGS / "small", llm.L["vocab"]
    out.mkdir(parents=True, exist_ok=True)
    llm.L["vocab"] = 8192
    try:
        table = {n: {**x, "workload": SMALL[x["workload"]][0]} if x["kind"] == "layer" else x for n, x in points().items()}
        ok = run(table, out, out, 4, show=False)
        record("小案例：run", [] if ok else ["有點沒通過"])
        record("小案例：check", check(table, out, out))
        files = {f: (out / f).read_text() for f in ("fit.csv", "fit_ops.csv")}

        def changed(what, file, edit):
            text = edit(files[file]); assert text != files[file], what
            (out / file).write_text(text); record(what, check(table, out, out), file); (out / file).write_text(files[file])

        def cell(row, column, new):
            def edit(text):
                lines = [x.split(",") for x in text.splitlines()]
                i = lines[0].index(column); lines[row][i] = new(lines[row][i])
                return "\n".join(map(",".join, lines)) + "\n"
            return edit
        more, drop = lambda v: str(int(v) + 1), lambda i: lambda text: "\n".join(x for n, x in enumerate(text.splitlines()) if n != i) + "\n"
        changed("fit.csv 的 cycle 數多 1", "fit.csv", cell(1, "cycles", more)); changed("fit_ops.csv 的 cycle 數多 1", "fit_ops.csv", cell(3, "cycles", more))
        changed("fit_ops.csv 的 weight 方塊數多 1", "fit_ops.csv", cell(1, "weight_blocks", more)); changed("fit_ops.csv 的切塊被改", "fit_ops.csv", cell(1, "tile", lambda v: "64x64x64"))
        changed("fit_ops.csv 少一個 op", "fit_ops.csv", drop(4)); changed("fit.csv 少一點", "fit.csv", drop(2))
        x, name = table["4x64-decode"], "4x64-decode"

        def edited(what, edit, need):
            for s in (".key", ".config.json", ".models.json"): shutil.copy2(out / f"{name}{s}", LOGS / f"edited{s}")
            text = (out / f"{name}.log").read_text(); new = edit(text); assert new != text, what
            (LOGS / "edited.log").write_text(new); record(what, evaluate(name, x, LOGS / "edited.log")[2], need)
        ident = lib.re.search(r"LAYER id (\d+) name layer0.ffn.fc2", (out / f"{name}.log").read_text())[1]
        edited("log 少一個 op（ffn.fc2）", lambda t: "".join(q for q in t.splitlines(True) if not lib.re.search(rf"\] (LAYER|OP core \d+) id {ident} ", q)), "op 清單不符")
        for what, f in (("變成一半", lambda n: n // 2), ("變成兩倍", lambda n: 2 * n)): edited(f"log 的總 cycle 數{what}", lambda t: lib.re.sub(r"(Finished at )(\d+)", lambda m: m[1] + str(f(int(m[2]))), t), "總時間")
        edited("log 裡 ffn.fc2 的結束時間早 1000 cycles", lambda t: lib.re.sub(r"(name layer0.ffn.fc2 .*finish )(\d+)", lambda m: m[1] + str(int(m[2]) - 1000), t), "結束")
    finally: llm.L["vocab"] = vocab


def negative(pool):
    bank, wide = lambda *s: matmul("4x64", "capacity_bank", *s), lambda *s: matmul("1x128w2", "capacity", *s)
    B, small_mm = (32, 4096, 1792), (32, 2048, 2048)
    dec, pre = small("4x64", "capacity_bank", DEC), small("4x64", "capacity_bank", PRE)
    attn = lambda x, t: {**tiles_of(x), "attn": t}
    one_stack = bank(*small_mm); one_stack["p"] = one_stack["m"].point(dim=64, arrays=4, spad=2048, acc=1024, dma=DMA, stacks=1, q=6, merge=1)
    jobs = [("切塊檔放 32x896x256", bank(*B), dict(tiles=(32, 896, 256)), "spad_blocks 是 70，上限 64"),
            ("切塊檔放 32x512x448（A 與 weight 會落在同一個 bank）", bank(*B), dict(tiles=(32, 512, 448)), "weight_blocks 是 56，上限 32"),
            ("同一個 32x512x448，只有容量規則", matmul("4x64", "capacity", *B), dict(tiles=(32, 512, 448)), None),
            ("切塊檔放 attention 每塊 context 704", dec, dict(tiles=attn(dec, (1, 704))), "acc_blocks 是 11，上限 8"),
            ("attention 每塊 16 個 query、context 拆成 2 塊", pre, dict(tiles=attn(pre, (16, 64))), None),
            ("實際用 32x256x448，期望 32x512x448（讀寫量與指令數相同，只有 K 不同）", matmul("4x64", "capacity", *B), dict(tiles=(32, 256, 448), expect=(32, 512, 448)), "切成 [64] 塊"),
            ("實際用 attention 每塊 context 256，期望 448", dec, dict(tiles=attn(dec, (1, 256)), expect=attn(dec, (1, 448))), "切塊檔是"),
            ("Simulator 不讀語言模型的切塊檔，退回內建切塊", dec, dict(sim=w.simulator("wide-base")), "切塊和工作負載不符"),
            ("1 個 128x128 用正確的 Simulator", wide(*small_mm), {}, None),
            ("1 個 128x128 用每 cycle 只載入一列的 Simulator（P4d 的）", wide(*small_mm), dict(sim=w.p4d.simulator("packed")), "生效的 W"),
            ("同上，log 印出兩列，但時間沒有用到", wide(*small_mm), dict(sim=w.simulator("wide-ignored")), "Simulator")]
    results = pool.map(lambda j: one(j[1][1], f"negative-{j[0]}", **j[1][2]), enumerate(jobs))
    for (what, _, _, need), (_, e, _) in zip(jobs, results): record(what, e, need)
    log, _, _ = one(one_stack, "negative-stack"); record("只有 1 個 HBM2 stack", evaluate("", bank(*small_mm), log)[2], "DRAM 尖峰")
    x = bank(*small_mm); log, e, _ = one(x, "negative-config"); record("設定檔沒有改", e)
    for s in (".log", ".key", ".models.json"): shutil.copy2(log.with_suffix(s), LOGS / f"edited-config{s}")
    cfg = json.loads(log.with_suffix(".config.json").read_text()); cfg["core_config"]["core_3"]["tag_queue_entries"] = 12
    (LOGS / "edited-config.config.json").write_text(json.dumps(cfg)); record("設定檔裡只有一個陣列的 Q 改成 12", evaluate("", x, LOGS / "edited-config.log")[2], "設定檔和這一點的硬體不同")


def main():
    lib.stage(); LOGS.mkdir(parents=True, exist_ok=True)
    print("== 公式與判定"); formulas(); decisions()
    with ThreadPoolExecutor(4) as pool:
        print("== 重現已公開的試跑"); known(pool)
        print("== 搜尋切塊"); search(pool)
        print("== negative test"); negative(pool)
    print("== 小案例走完整個流程"); end_to_end()
    print(f"FAIL：{len(FAILED)} 項不符預期：{FAILED}" if FAILED else "PASS：全部符合預期")
    return not FAILED
