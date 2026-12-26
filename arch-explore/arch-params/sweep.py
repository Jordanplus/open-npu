#!/usr/bin/env python3
"""P4d 的 HBM2 端到端掃描，點的清單與理由見 project-plan.md §3.4，欄位見 docs/data-structures.md §7.3。

用法（都用 .work/p4d/onnxim/venv/bin/python）：
  sweep.py build                    編譯 S1～S8 用的兩個 Simulator（不同序列的 attention 不重疊）。已是最新的不重編
  sweep.py list                     列出全部的點，不模擬
  sweep.py run [-j N] [--optional]  掃描（含補點 C1～C8），同時最多 N 個模擬（預設、上限都是 4），寫 sweep.csv、sweep_ops.csv。--optional：其他點跑完後再跑 O1～O4
                                    第二次檢驗沒有 PASS 就停止。中斷後再執行同一個指令會接著跑
  sweep.py small [-j N]             用很小的工作負載走完同樣的流程，包含 check.py；只寫到 .work/p4d/sweep-small/
跑完的 log 只有在 Simulator、設定、模型都沒變時才沿用（llm.py 的 cached() 比對 SHA-256），而且每次都重新檢查。設定相同的點共用一個 log，所以只會模擬一次。
結束碼 0：要跑的點全部 PASS。接著執行 check.py。
"""
import io, sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
sys.dont_write_bytecode = True
from p4d import *  # noqa: E402, F403  必須最先 import
sys.path.insert(0, str(HERE))              # ../bandwidth/ 也有 check.py，要用這個目錄的
import check, calibrate, holdout  # noqa: E401, E402

ONE = str(HERE / "patches/negative/attention-one-sequence.patch")
ONE_SEQUENCE = {"builtin": ("attention-one-sequence", [ONE]),                      # S1～S8：切塊方式 → Simulator 與它的 patch
                "searched_packed": ("attention-one-sequence-packed", [llm.TILING_PATCH, llm.PACKED_PATCH, ONE])}
FIELDS = ["point", "question", "config", "workload", "attention_overlap", "arrays", "array_dim", "tag_queue_entries", "merge_rows", "tiling", "spad_kib_total", "acc_kib_total", "dma_bytes_per_cycle_total", "stacks",
          "cycles", "model_cycles", "output_layer_cycles", "output_layer_source", "read_bytes", "write_bytes", "max_in_flight", "limit_wait_cycles", "worst_imbalance", "worst_imbalance_op", "checker", "log"]
OP_FIELDS = ["point", "op", "call", "tile", "cycles", "array_min_cycles", "read_bytes", "write_bytes", "macs", "max_array_macs", "min_array_macs", "max_rows_per_command"]
A, B = "builtin", "searched_packed"


def simulator_of(x):
    if x["overlap"] != "no": return simulator("tiles" if x["kind"] == "resnet" else KINDS[x["tiling"]])
    name, patches = ONE_SEQUENCE[x["tiling"]]
    return fresh(name, patches) or sys.exit(f"{name} 和目前的 patch 不符，先執行 sweep.py build")


# ---------- 點的清單 ----------
def points(w):
    """§3.4 的表。w：工作負載的名稱（check.py 的 FULL，或小案例的）。"""
    out, start, batch = {}, dict(spad=1024, acc=512), llm.WORKLOADS[w["decode"]][2]
    middle, big_acc = dict(spad=2048, acc=1024), dict(spad=1024, acc=4096)          # 補點 (b)；補點 (a)：每個陣列 accumulator 1 MiB
    question = {**dict.fromkeys(("R2", "R3", "R4", "R5", "L1"), "1"), **dict.fromkeys(("R6", "R7"), "2"), **dict.fromkeys(("L2", "L3"), "2;3"), "R8": "4", "R9": "4", "R10": "3", "R11": "3", "R1": "基準"}
    for name, (p, alloc, rule) in resnet_points().items():
        out[name] = dict(kind="resnet", p=p, workload=f"resnet50-{alloc}", alloc=alloc, rule=rule, tiling="searched", overlap="", question=question.get(name, "3;4"))

    def layer(name, p, workload, tiling, overlap="yes", q="3"): out[name] = dict(kind="layer", p=p, workload=workload, tiling=tiling, overlap=overlap, question=question.get(name, q))

    def output(name, p, b): out[name] = dict(kind="output", p=p, workload=f"lm_head-b{b}", batch=b, tiling=B, overlap="", question="換算")
    one, four = lambda **m: point(128, q=6, merge=1, **m), lambda **m: point(64, 4, q=6, merge=1, **m)
    layer("L1", point(128, q=6), w["decode"], A)
    for i, p, load in ((2, one(), "decode"), (4, one(), "prefill"), (6, four(), "decode"), (8, four(), "prefill"), (12, one(**start), "decode"), (14, one(**start), "prefill"), (16, four(**start), "decode"), (18, four(**start), "prefill")):
        for j, tiling in enumerate((A, B)): layer(f"L{i + j}", p, w[load], tiling, q="3;4" if i >= 12 else "3")
    for i, m in ((10, {}), (20, start)):
        for j, b in enumerate((1, batch)): output(f"L{i + j}", point(64, 4, q=6, **m), b)
    layer("U1", point(128, q=1000), w["decode"], A, q="對照"); layer("U2", point(128, q=1000, merge=1), w["prefill"], A, q="對照")
    layer("U3", point(64, q=1000, merge=1), w["decode"], A, q="對照"); layer("U4", point(64, q=1000, merge=1), w["prefill"], A, q="對照")
    for i, like in enumerate(("L2", "L3", "L6", "L7", "L12", "L13", "L16", "L17"), 1): out[f"S{i}"] = {**out[like], "overlap": "no", "question": "對照"}
    for i, m, load in ((1, middle, "prefill"), (3, middle, "decode"), (7, big_acc, "prefill")):
        for j, tiling in enumerate((A, B)): layer(f"C{i + j}", four(**m), w[load], tiling, q="4" if m is middle else "3")
    for j, b in enumerate((1, batch)): output(f"C{5 + j}", point(64, 4, q=6, **middle), b)
    layer("O1", one(), w["decode1"], B, q="只列出"); layer("O2", four(), w["decode1"], B, q="只列出")
    layer("O3", one(), w["prefill2048"], B, q="只列出"); layer("O4", four(), w["prefill2048"], B, q="只列出")
    return dict(sorted(out.items(), key=lambda k: ("RLUSCO".index(k[0][0]), int(k[0][1:]))))


def output_source(x, table, results):
    """換算整個模型用的輸出層：4 個陣列用這次掃描的點，1 個陣列沿用 P4b 的 results.csv。回傳來源；沒有就停止。C7、C8 只比較一層，沒有跑輸出層，回傳空字串。"""
    batch, p = llm.WORKLOADS[x["workload"]][2], x["p"]
    if (p["spad"], p["acc"]) == (256, 1024): return ""
    if p["arrays"] > 1: return next(n for n, y in table.items() if y["kind"] == "output" and y["batch"] == batch and (y["p"]["spad"], y["p"]["acc"]) == (p["spad"], p["acc"]))
    key = name_of({**p, "q": 0, "merge": 0}), x["workload"]
    return f"onnxim/results.csv:{','.join(key)}" if key in results else sys.exit(f"results.csv 沒有 {key} 的輸出層")


# ---------- 執行一點 ----------
def one_sequence(errors, ops):
    """S1～S8：其他檢查相同，只有重疊的檢查反過來，任何兩個序列的 attention 都不可以重疊。"""
    a = sorted((o for n, o in ops.items() if "Attention" in n), key=lambda o: o["start"])
    return [e for e in errors if e != "不同序列的 attention 沒有重疊"] + (["不同序列的 attention 重疊了"] if any(y["start"] < x["finish"] for x, y in zip(a, a[1:])) else [])


def log_of(x, logs):
    return logs / x["workload"] / f"{name_of(x['p'])}_{x['tiling']}{'_shared-tiles' if x.get('rule') else ''}{'_one-sequence' if x['overlap'] == 'no' else ''}.log"


def simulate(x, logs):
    """回傳（錯誤清單, parse 的結果, 每個 op 的期望值, 切塊, log）。"""
    p, sim, cfg, log = x["p"], simulator_of(x), config(x["p"]), log_of(x, logs)
    if x["kind"] == "resnet":
        tiles = tiles_of_resnet(p, x["alloc"], x["rule"])
        text, err = resnet.run_model(cfg, write_resnet(x["alloc"], tiles), log, sim)
        e, r, want = check_resnet(text, err, cfg, p, x["alloc"], tiles)
    elif x["kind"] == "layer":
        tiles = tiles_of(x["workload"], p, x["tiling"])
        text, err = llm.run_layers(cfg, x["workload"], log, simulator=sim, edit=llm.write_tiles(x["workload"], tiles) if tiles["search"] else None)
        e, r, want = check_layer(text, err, cfg, p, x["workload"], tiles)
        if want and x["overlap"] == "no": e = one_sequence(e, r["ops"])
    else:
        name, tiles, shape = output_model(x)
        text, err = llm.cached(log, cfg, name, sim, lambda: lib.run_sim(cfg, name, log, simulator=sim))          # 名稱含矩陣形狀與切塊
        e, r = check_matmul(text, err, cfg, p, *shape, tiles), parse(text)
        rd, wr = lib.expected_bytes(*shape, tiles, p["dim"])
        want = {"matmul": with_loads(dict(reads={"讀": rd}, write=wr, macs=shape[0] * shape[1] * shape[2]), gemm_loads(*shape, tiles, p), p)}
    return e, r, want, tiles, log


def output_model(x, write=False):
    """輸出層：batch x 4096 x 字彙數的矩陣乘法。模型在開始模擬之前就寫好（write），同時跑的模擬才不會讀到寫一半的檔案。"""
    shape = x["batch"], llm.H, llm.L["vocab"]
    tile = lm_head_tile(x["batch"], x["p"], x["tiling"])
    if write: lib.write_model(*shape, tile, "_t" + "x".join(map(str, tile)))
    return f"matmul_{'x'.join(map(str, shape))}_t{'x'.join(map(str, tile))}", tile, shape


def tile_text(x, op, tiles):
    if x["kind"] == "output": t = tiles
    elif x["kind"] == "resnet": t = tiles[op] if op == "fc" else [tiles[op][k] for k in "CMPQSR"]
    else: t = tiles["fc"][op] if op in llm.FC else tiles["attn"] if op == "attn.Attention" else [tiles["act" if op == "ffn.act" else "ln"]]
    return "x".join(map(str, t))


def op_rows(name, x, r, want, tiles):
    """sweep_ops.csv 的幾列。各序列的 attention 合成一列：時間由第一個開始到最後一個結束，其他欄位相加（陣列最少需要的 cycles 也是）。"""
    out, n = [], x["p"]["arrays"]
    groups = {}
    for o in want:
        if o not in resnet.SKIPPED and not o.endswith("cat"): groups.setdefault("attn.Attention" if "Attention" in o else o, []).append(o)
    for op, members in groups.items():
        full = [f"layer0.{o}" if x["kind"] == "layer" else o for o in members]
        g, cores = [r["ops"][o] for o in full], [r["op_cores"][o] for o in full]
        macs = [sum(c.get(i, {}).get("macs", 0) for c in cores) for i in range(n)]
        out.append(dict(point=name, op="lm_head" if x["kind"] == "output" else op, call=calls(x["alloc"]).get(op, "matmul") if x["kind"] == "resnet" else "", tile=tile_text(x, op, tiles),
                        cycles=max(o["finish"] for o in g) - min(o["start"] for o in g), array_min_cycles=sum(want[o]["array_cycles"] for o in members),
                        read_bytes=sum(o.get(f"bytes{k}", 0) for o in g for k in (100, 101, 102, 103)), write_bytes=sum(o.get("bytes200", 0) for o in g), macs=sum(macs), max_array_macs=max(macs), min_array_macs=min(macs),
                        max_rows_per_command=max(y["max_rows"] for c in cores for y in c.values())))
    return out


def run_point(name, x, logs):
    """回傳（sweep.csv 的一列，還沒有換算整個模型；sweep_ops.csv 的幾列）。"""
    e, r, want, tiles, log = simulate(x, logs)
    row = {**blank_row(name, x), "log": lib.rel(log)}
    ops = op_rows(name, x, r, want, tiles) if not e else []
    if late := [o["op"] for o in ops if o["cycles"] < o["array_min_cycles"]]: e, ops = [f"{'、'.join(late)} 的時間小於陣列最少需要的 cycles"], []
    row["checker"] = "PASS" if not e else "FAIL: " + "；".join(e[:4])
    if ops:
        busy = [(o["max_array_macs"] * x["p"]["arrays"] / o["macs"], o["op"]) for o in ops if o["macs"]]
        worst = max(busy, key=lambda b: b[0])
        row.update(cycles=r["sim_cycles"], read_bytes=r["dram"]["read_bytes"], write_bytes=r["dram"]["write_bytes"], max_in_flight=max(c["max_in_flight"] for c in r["limits"]), limit_wait_cycles=sum(c["limit_wait"] for c in r["limits"]),
                   worst_imbalance=f"{worst[0]:.4f}", worst_imbalance_op=worst[1])
    return row, ops


def blank_row(name, x):
    p = x["p"]; n = p["arrays"]
    return dict(point=name, question=x["question"], config=name_of(p), workload=x["workload"], attention_overlap=x["overlap"], arrays=n, array_dim=p["dim"], tag_queue_entries=p["q"], merge_rows=p["merge"], tiling=x["tiling"],
                spad_kib_total=p["spad"] * n, acc_kib_total=p["acc"] * n, dma_bytes_per_cycle_total=p["dma"] * n, stacks=p["stacks"], checker="INCOMPLETE")


# ---------- 整個掃描 ----------
def save(done, table, sources, results, out):
    """寫兩個 CSV，每跑完一點寫一次；先寫暫存檔再換名，中斷時不會留下寫一半的檔案。輸出層還沒跑完的點，model_cycles 先留空。"""
    rows = []
    for name, x in table.items():
        row = dict(done[name][0]) if name in done else blank_row(name, x)
        if row.get("cycles") and x["kind"] == "resnet": row["model_cycles"] = row["cycles"]
        if row.get("cycles") and x["kind"] == "layer" and sources[name]:
            source = sources[name]
            head = done[source][0].get("cycles") if source in done else results.get(tuple(source.partition(":")[2].split(",")))
            if head: row.update(model_cycles=llm.L["layers"] * row["cycles"] + head, output_layer_cycles=head, output_layer_source=source)
        rows.append(row)
    for f, data, fields in ((out / "sweep.csv", rows, FIELDS), (out / "sweep_ops.csv", [o for n in table if n in done for o in done[n][1]], OP_FIELDS)):
        tmp = f.with_suffix(".tmp"); write_csv(tmp, data, fields); os.replace(tmp, f)
    return rows


def sweep(w, out, logs, results_file, jobs=4, optional=False):
    """w：工作負載；out：CSV 放哪裡；results_file：1 個陣列的輸出層由這裡讀。回傳要跑的點是不是都 PASS。"""
    if not 1 <= jobs <= 4: sys.exit("同時最多 4 個模擬")
    if extra := extra_runs(own_tiles_gain()): sys.exit(f"{extra} 用自己的切塊會差超過 1%，§3.4 要求多跑一次，但清單裡沒有")
    table = points(w)
    results = {(r["config"], r["workload"]): int(r["output_layer_cycles"]) for r in calibrate.read(results_file) if r["checker"] == "PASS"}
    sources = {n: output_source(x, table, results) for n, x in table.items() if x["kind"] == "layer"}
    todo = [n for n in table if optional or n[0] != "O"]                          # O1～O4 排在最後
    lib.stage(); out.mkdir(parents=True, exist_ok=True)
    for n in todo:
        simulator_of(table[n])
        if table[n]["kind"] == "output": output_model(table[n], write=True)
    done, lock = {}, threading.Lock()
    save(done, table, sources, results, out)

    def one(name):
        got = run_point(name, table[name], logs)
        with lock: done[name] = got; save(done, table, sources, results, out)
        print(f"{name:4}{got[0]['config']} {got[0]['workload']} {got[0]['tiling']}: {got[0].get('cycles', '-')} cycles {got[0]['checker']}", flush=True)
    with ThreadPoolExecutor(jobs) as pool: list(pool.map(one, todo))
    bad = [n for n in todo if done[n][0]["checker"] != "PASS"]
    print(f"{len(todo) - len(bad)}/{len(todo)} 點 PASS" + (f"，沒有通過：{bad}" if bad else "")); return not bad


def allowed(measurements=holdout.ROUNDS[2][3]):
    """可以掃描的條件：校正都 PASS；第二次檢驗的預測沒有改過、已經 commit、和目前的 patch 相同；24 點都量了，而且全部 PASS。不符合就停止。"""
    cases, _, predictions, _ = holdout.ROUNDS[2]
    if e := holdout.calibrated(): sys.exit("FAIL：不可以掃描：" + "；".join(e))
    pred = holdout.predictions(predictions); holdout.committed(predictions)
    if [(r["case"], int(r["array_dim"])) for r in pred] != [(c.name, d) for c in cases for d in holdout.DIMS]: sys.exit("FAIL：不可以掃描：第二次檢驗的預測不是 §3.4 的 24 點")
    if not measurements.exists(): sys.exit("FAIL：不可以掃描：第二次檢驗還沒有量完")
    if not holdout.report(holdout.compare(pred, holdout.read(measurements))): sys.exit("FAIL：不可以掃描：第二次檢驗沒有通過")


# ---------- 小案例 ----------
SMALL_DIR = WORK / "sweep-small"
SMALL = dict(decode="sweep-small-decode-b4", prefill="sweep-small-prefill-p96", decode1="sweep-small-decode-b1", prefill2048="sweep-small-prefill-p130")


@contextmanager
def small_case():
    """硬體設定和正式的點相同，工作負載換成很小的：context 96 的 decode、96 與 130 個 token 的 prefill、字彙數 8192 的輸出層、6 層的卷積網路。"""
    sys.path.insert(0, str(HERE)); import run_negative          # 其他模組改過搜尋路徑，../onnxim/ 也有同名的檔案
    vocab = llm.L["vocab"]
    llm.WORKLOADS.update(dict(zip(SMALL.values(), ((1, 96, 4), (96, 0, 1), (1, 96, 1), (130, 0, 1)))))
    llm.L["vocab"] = 8192
    try:
        with run_negative.small_resnet(): yield
    finally:
        llm.L["vocab"] = vocab
        for w in SMALL.values(): llm.WORKLOADS.pop(w)


def small_results():
    """1 個陣列的輸出層在正式掃描沿用 P4b；小案例沒有 P4b 的結果，用編造的數字，只測換算的流程。"""
    f = SMALL_DIR / "results.csv"; f.parent.mkdir(parents=True, exist_ok=True)
    names = [name_of(p) for p in (point(128), point(128, spad=1024, acc=512), point(64))]
    write_csv(f, [dict(config=c, workload=w, output_layer_cycles=100000 + i, checker="PASS") for i, (c, w) in enumerate((c, w) for c in names for w in SMALL.values())], ["config", "workload", "output_layer_cycles", "checker"])
    return f


def small(jobs):
    """小案例的判斷結果沒有意義（工作負載很小、部分輸出層是編造的），所以只印 check.py 有沒有走完，不印結論。"""
    text = io.StringIO()
    with small_case():
        if not sweep(SMALL, SMALL_DIR, lib.LOGS / "p4d-sweep-small", small_results(), jobs, optional=True): return False
        with redirect_stdout(text): ok = check.main(SMALL_DIR, SMALL_DIR / "results.csv", SMALL) and check.main(SMALL_DIR, SMALL_DIR / "results.csv", SMALL, write=False)
    print(text.getvalue().splitlines()[0] + "；四個 CSV 都寫出，結論不列出" if ok else text.getvalue()); return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    jobs = int(a.pop(a.index("-j") + 1)) if "-j" in a else 4
    a = [x for x in a if x != "-j"]
    if a == ["build"]: build(dict(ONE_SEQUENCE.values())); ok = all(fresh(*v) for v in ONE_SEQUENCE.values())
    elif a == ["list"]:
        for n, x in points(check.FULL).items(): print(f"{n:4}{x['question']:5} {name_of(x['p']):58} {x['workload']:26} {x['tiling']:16} {x['overlap']}")
        ok = True
    elif a in (["run"], ["run", "--optional"]): allowed(); ok = sweep(check.FULL, HERE, lib.LOGS / "p4d-sweep", HERE.parent / "onnxim/results.csv", jobs, len(a) == 2)
    elif a == ["small"]: ok = small(jobs)
    else: sys.exit(__doc__)
    sys.exit(not ok)
