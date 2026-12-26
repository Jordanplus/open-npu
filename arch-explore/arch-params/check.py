#!/usr/bin/env python3
"""檢查 sweep.csv、sweep_ops.csv，再依 project-plan.md §3.4「怎麼下結論」逐條判斷，寫 array_choice.csv 與 arch_spec.csv。

用法（python3 即可，不需要 venv）：
  check.py           檢查並寫兩個檔案。有一點沒通過就不下結論，也不寫檔
  check.py --check   不寫檔，確認兩個檔案和重算的相同
有 followup.csv（事後對照，followup.py 寫）時，另外把第 1、2 題的規則用在 4 個 64x64；答案和正式的不同，規格的 Q 與多列就留空，由使用者決定。
檢查分兩部分，都不使用 sweep.py 的程式或解析結果：
  1. 由每一點的 log 與旁邊的設定檔重算兩個 CSV 的每一欄。點的清單（EXPECT）另外照 §3.4 的表寫一份
  2. 讀寫量、MAC 數、指令數、各陣列的分工、時間下限，由矩陣形狀與切塊的公式（p4d.py）重算，必須和 log 相同
log 本身的 cycle 數只能核對上下限與先後順序，無法重算；要確認就重跑模擬。結束碼 0 是 PASS。
"""
import json, re, sys
from fractions import Fraction
sys.dont_write_bytecode = True
from p4d import *  # noqa: E402, F403  必須最先 import
from calibrate import read  # noqa: E402

FULL = dict(decode="llama3-8b-decode-b32", prefill="llama3-8b-prefill-p512-b1", decode1="llama3-8b-decode-b1", prefill2048="llama3-8b-prefill-b1")
HARDWARE = {"128大": "ws128_c1_hbm2x1_dma256_sp8192_acc1024", "128起": "ws128_c1_hbm2x1_dma256_sp1024_acc512", "4x64大": "ws64_c4_hbm2x1_dma64_sp2048_acc256",
            "4x64起": "ws64_c4_hbm2x1_dma64_sp256_acc128", "64大": "ws64_c1_hbm2x1_dma256_sp8192_acc1024",
            "4x64中": "ws64_c4_hbm2x1_dma64_sp512_acc256", "4x64起，累加器大": "ws64_c4_hbm2x1_dma64_sp256_acc1024"}      # 只有補點 C1～C8 用
# 編號、硬體、工作負載、切塊；最後是「-」的欄位表示沒有
EXPECT = """
R1 128大 _q6 resnet50-upstream searched -        R2 128大 _q6 resnet50-fastest searched -         R3 128大 _q12 resnet50-fastest searched -
R4 128大 _q24 resnet50-fastest searched -        R5 128大 - resnet50-fastest searched -           R6 128大 _q6_merge resnet50-fastest searched -
R7 128大 _merge resnet50-fastest searched -      R8 64大 _q6 resnet50-upstream searched -         R9 64大 _q6_merge resnet50-fastest searched -
R10 4x64大 _q6 resnet50-upstream searched -      R11 4x64大 _q6_merge resnet50-fastest searched -
R12 128起 _q6_merge resnet50-fastest searched -  R13 4x64起 _q6_merge resnet50-fastest searched -
L1 128大 _q6 decode builtin yes
L2 128大 _q6_merge decode builtin yes            L3 128大 _q6_merge decode searched_packed yes
L4 128大 _q6_merge prefill builtin yes           L5 128大 _q6_merge prefill searched_packed yes
L6 4x64大 _q6_merge decode builtin yes           L7 4x64大 _q6_merge decode searched_packed yes
L8 4x64大 _q6_merge prefill builtin yes          L9 4x64大 _q6_merge prefill searched_packed yes
L10 4x64大 _q6 output1 searched_packed -         L11 4x64大 _q6 output32 searched_packed -
L12 128起 _q6_merge decode builtin yes           L13 128起 _q6_merge decode searched_packed yes
L14 128起 _q6_merge prefill builtin yes          L15 128起 _q6_merge prefill searched_packed yes
L16 4x64起 _q6_merge decode builtin yes          L17 4x64起 _q6_merge decode searched_packed yes
L18 4x64起 _q6_merge prefill builtin yes         L19 4x64起 _q6_merge prefill searched_packed yes
L20 4x64起 _q6 output1 searched_packed -         L21 4x64起 _q6 output32 searched_packed -
U1 128大 _q1000 decode builtin yes               U2 128大 _q1000_merge prefill builtin yes
U3 64大 _q1000_merge decode builtin yes          U4 64大 _q1000_merge prefill builtin yes
S1 128大 _q6_merge decode builtin no             S2 128大 _q6_merge decode searched_packed no
S3 4x64大 _q6_merge decode builtin no            S4 4x64大 _q6_merge decode searched_packed no
S5 128起 _q6_merge decode builtin no             S6 128起 _q6_merge decode searched_packed no
S7 4x64起 _q6_merge decode builtin no            S8 4x64起 _q6_merge decode searched_packed no
C1 4x64中 _q6_merge prefill builtin yes          C2 4x64中 _q6_merge prefill searched_packed yes
C3 4x64中 _q6_merge decode builtin yes           C4 4x64中 _q6_merge decode searched_packed yes
C5 4x64中 _q6 output1 searched_packed -          C6 4x64中 _q6 output32 searched_packed -
C7 4x64起，累加器大 _q6_merge prefill builtin yes  C8 4x64起，累加器大 _q6_merge prefill searched_packed yes
O1 128大 _q6_merge decode1 searched_packed yes   O2 4x64大 _q6_merge decode1 searched_packed yes
O3 128大 _q6_merge prefill2048 searched_packed yes   O4 4x64大 _q6_merge prefill2048 searched_packed yes
"""
OUTPUT_POINT = {("4x64大", 1): "L10", ("4x64大", 32): "L11", ("4x64起", 1): "L20", ("4x64起", 32): "L21", ("4x64中", 1): "C5", ("4x64中", 32): "C6"}      # 32 代表 decode 的 batch
RESULTS = ["cycles", "model_cycles", "output_layer_cycles", "output_layer_source", "read_bytes", "write_bytes", "max_in_flight", "limit_wait_cycles", "worst_imbalance", "worst_imbalance_op"]
SHARED_TILES = {f"R{i}" for i in range(2, 8)}


# ---------- 點的清單 ----------
def expected(w):
    out, cells = {}, EXPECT.split()
    for name, hw, suffix, load, tiling, overlap in zip(*[iter(cells)] * 6):
        config = HARDWARE[hw] + suffix.strip("-")
        d, n, stacks, dma, spad, acc, q, merge = re.fullmatch(r"ws(\d+)_c(\d+)_hbm2x(\d+)_dma(\d+)_sp(\d+)_acc(\d+)(?:_q(\d+))?(_merge)?", config).groups()
        p = dict(dim=int(d), stacks=int(stacks), dma=int(dma), spad=int(spad), acc=int(acc), arrays=int(n), q=int(q or 0), merge=int(bool(merge)), vector=128 // int(n) if int(n) > 1 else int(d))
        batch = {"output1": 1, "output32": llm.WORKLOADS[w["decode"]][2]}.get(load)
        out[name] = dict(hw=hw, config=config, p=p, load=load, batch=batch, workload=f"lm_head-b{batch}" if batch else w.get(load, load), tiling=tiling, overlap=overlap.strip("-"),
                         kind="output" if batch else "layer" if load in w else "resnet")
    return out


# ---------- 由 log 重算 ----------
def read_log(path):
    """只用空白分開的欄位讀 [OPENNPU] 的行。"""
    text, tail = path.read_text(), "[OPENNPU] "
    numbers = lambda words: dict(zip(words[::2], map(int, words[1::2])))
    r = dict(layers={}, cores={}, limits={}, dram={}, text=text)
    for line in text.splitlines():
        if tail not in line: continue
        what, *x = line.split(tail, 1)[1].split()
        if what == "LAYER": r["layers"][x[1]] = (x[3], numbers(x[4:]))
        elif what == "OP": r["cores"].setdefault(x[3], {})[int(x[1])] = numbers(x[4:])
        elif what == "LIMIT": r["limits"][int(x[1])] = numbers(x[2:])
        elif what == "DRAM": r["dram"] = numbers(x)
    done = [line.split("Simulation Finished at")[1].split()[0] for line in text.splitlines() if "Simulation Finished at" in line]
    r["cycles"] = int(done[0]) if len(done) == 1 else None
    return r


def group(op):
    """log 的 op 名稱 → sweep_ops.csv 的 op；沒有模擬的節點是 None。"""
    op = op.removeprefix("layer0.")
    return None if op.endswith("cat") or op in ("pool", "avg", "flat") else "attn.Attention" if op.startswith("attn.Attention") else "lm_head" if op == "matmul" else op


def from_log(x, r):
    """回傳（sweep.csv 的結果欄位, {op: sweep_ops.csv 的欄位}, {op: 運算指令數}, [各序列 attention 的（開始, 結束）]）。"""
    n, members, ops, gemm = x["p"]["arrays"], {}, {}, {}
    for i, (name, t) in r["layers"].items():
        if group(name): members.setdefault(group(name), []).append((t, r["cores"].get(i, {})))
    for op, m in members.items():
        every = [c for _, cores in m for c in cores.values()]
        macs = [sum(cores.get(i, {}).get("macs", 0) for _, cores in m) for i in range(n)]
        ops[op] = dict(cycles=max(t["finish"] for t, _ in m) - min(t["start"] for t, _ in m), read_bytes=sum(v for c in every for k, v in c.items() if k in ("bytes100", "bytes101", "bytes102", "bytes103")),
                       write_bytes=sum(c.get("bytes200", 0) for c in every), macs=sum(macs), max_array_macs=max(macs), min_array_macs=min(macs), max_rows_per_command=max(c["max_rows"] for c in every))
        gemm[op] = sum(c["gemm"] for c in every)
    worst = max(((Fraction(o["max_array_macs"] * n, o["macs"]), op) for op, o in ops.items() if o["macs"]), key=lambda a: a[0])
    row = dict(cycles=r["cycles"], read_bytes=r["dram"]["read_bytes"], write_bytes=r["dram"]["write_bytes"], max_in_flight=max(c["max_in_flight"] for c in r["limits"].values()),
               limit_wait_cycles=sum(c["limit_wait"] for c in r["limits"].values()), worst_imbalance=f"{float(worst[0]):.4f}", worst_imbalance_op=worst[1])
    return row, ops, gemm, sorted((t["start"], t["finish"]) for t, _ in members.get("attn.Attention", []))


# ---------- 由公式重算 ----------
def formula(name, x):
    """{op: (sweep_ops.csv 中可以手算的欄位, 運算指令數)}。"""
    p = x["p"]
    if x["kind"] == "resnet":
        alloc = x["load"].removeprefix("resnet50-")
        tiles = tiles_of_resnet(p, alloc, SHARED if name in SHARED_TILES else None); how = calls(alloc)
        want = {o: (w, [tiles[o][k] for k in "CMPQSR"] if o in how else tiles[o], how.get(o, "matmul")) for o, w in expected_resnet(p, alloc, tiles).items() if group(o)}
    elif x["kind"] == "layer":
        tiles = tiles_of(x["workload"], p, x["tiling"])
        want = {o: (w, tiles["fc"].get(o) or (tiles["attn"] if "Attention" in o else [tiles["act" if o == "ffn.act" else "ln"]]), "") for o, w in expected_llm(x["workload"], p, tiles).items() if group(o)}
    else:
        shape, tile = (x["batch"], llm.H, llm.L["vocab"]), lm_head_tile(x["batch"], p, x["tiling"])
        rd, wr = lib.expected_bytes(*shape, tile, p["dim"])
        want = {"matmul": (with_loads(dict(reads={"讀": rd}, write=wr, macs=x["batch"] * llm.H * llm.L["vocab"]), gemm_loads(*shape, tile, p), p), tile, "")}
    out = {}
    for o, (w, tile, call) in want.items():
        o, loads = group(o), [l.macs for l in w["loads"]]
        f, n = out.setdefault(o, (dict(call=call, tile="x".join(map(str, tile)), read_bytes=0, write_bytes=0, macs=0, array_min_cycles=0, max_array_macs=0, min_array_macs=0), 0))
        for k, v in dict(read_bytes=sum(w["reads"].values()), write_bytes=w["write"], macs=w["macs"], array_min_cycles=w["array_cycles"], max_array_macs=max(loads), min_array_macs=min(loads)).items(): f[k] += v
        out[o] = f, n + sum(l.gemm for l in w["loads"])
    return out


# ---------- 檢查 ----------
def check_config(cfg, p):
    """實際送進 ONNXim 的設定。主要欄位照 §3.4 逐項核對；其他欄位（HBM2 設定檔的路徑、各種運算的延遲等）要和 p4d.py 產生的完全相同。"""
    core = dict(core_width=p["dim"], core_height=p["dim"], spad_size=p["spad"], accum_spad_size=p["acc"], vector_process_bit=32 * p["vector"], tag_queue_entries=p["q"], merge_rows=p["merge"])
    top = dict(num_cores=p["arrays"], core_freq=1000, dram_freq=1000, dram_channels=8 * p["stacks"], icnt_freq=1000, icnt_injection_ports_per_core=p["dma"] // 32)
    e = [f"設定檔的 {k} 是 {cfg.get(k)}，應為 {v}" for k, v in top.items() if cfg.get(k) != v] + ([] if len(cfg["core_config"]) == p["arrays"] else ["設定檔的陣列數不符"])
    e += [f"設定檔 {c} 的 {k} 是 {got.get(k, 0)}，應為 {v}" for c, got in cfg["core_config"].items() for k, v in core.items() if got.get(k, 0) != v]
    want = config(p)
    return e + ([f"設定檔和 p4d.py 產生的不同：{'、'.join(k for k in sorted(cfg.keys() | want.keys()) if cfg.get(k) != want.get(k))}"] if cfg != want else [])


def check_order(r):
    """總時間不可早於最後一層結束；Simulator 要等前一個 op 完成才開始下一個，所以各 op 不可重疊（各序列的 attention 合成一個 op）。"""
    spans = {}
    for name, t in r["layers"].values():
        if op := group(name): spans.setdefault(op, []).append((t["start"], t["finish"]))
    spans = sorted((min(s for s, _ in x), max(f for _, f in x), op) for op, x in spans.items())
    e = [f"{b[2]} 在 {a[2]} 結束之前就開始" for a, b in zip(spans, spans[1:]) if b[0] < a[1]]
    return e + (["總時間早於最後一層結束"] if r["cycles"] < max(t["finish"] for _, t in r["layers"].values()) else [])


def model_fits(model, x, hand):
    """log 旁邊記的模型名稱，和工作負載、分配或切塊相符。"""
    if x["kind"] == "layer": return model.startswith(x["workload"] + "_single") and ("_tiles_" in model) == (x["tiling"] == "searched_packed")
    if x["kind"] == "resnet": return model.startswith(x["workload"].replace("-", "_") + "_")
    return model == f"matmul_{x['batch']}x{llm.H}x{llm.L['vocab']}_t{hand['lm_head'][0]['tile']}"


def check_point(name, x, row, ops, hand):
    """一點。row、ops 是 CSV 的內容，hand 是 formula() 的結果。回傳錯誤清單。"""
    p, log = x["p"], ROOT / row["log"]
    setup = dict(config=x["config"], workload=x["workload"], attention_overlap=x["overlap"], tiling=x["tiling"], arrays=p["arrays"], array_dim=p["dim"], tag_queue_entries=p["q"], merge_rows=p["merge"], stacks=p["stacks"],
                 spad_kib_total=p["spad"] * p["arrays"], acc_kib_total=p["acc"] * p["arrays"], dma_bytes_per_cycle_total=p["dma"] * p["arrays"])
    e = [f"{k} 是 {row[k]}，§3.4 是 {v}" for k, v in setup.items() if row[k] != str(v)]
    if row["checker"] != "PASS":
        if any(row[k] for k in RESULTS) or ops: e.append("checker 不是 PASS，卻留有結果")
        return e + ([] if name[0] in "CO" and row["checker"] == "INCOMPLETE" else [f"沒有結果：{row['checker']}"])
    stem = f"{x['config']}_{x['tiling']}{'_shared-tiles' if name in SHARED_TILES else ''}{'_one-sequence' if x['overlap'] == 'no' else ''}"
    if (log.parent.name, log.name) != (x["workload"], stem + ".log") or not log.exists(): return e + [f"log 不存在，或檔名和工作負載、設定不符：{row['log']}"]
    r = read_log(log)
    model = json.loads(log.with_suffix(".models.json").read_text())["models"][0]["name"]
    if not model_fits(model, x, hand): e.append(f"模型 {model} 和工作負載、分配或切塊不符")
    e += check_config(json.loads(log.with_suffix(".config.json").read_text()), p)
    if r["cycles"] is None or "[error]" in r["text"] or "dummy operator" in r["text"]: return e + ["log 沒有正常結束"]
    if {i: (c["tag_queue_entries"], c["merge_rows"]) for i, c in r["limits"].items()} != {i: (p["q"], p["merge"]) for i in range(p["arrays"])}: e.append("log 印出的 Q 或 merge_rows 不符")
    e += check_order(r)
    got, by_op, gemm, attention = from_log(x, r)
    e += [f"{k} 是 {row[k]}，由 log 重算是 {v}" for k, v in got.items() if row[k] != str(v)]
    if sorted(o["op"] for o in ops) != sorted(by_op) or set(by_op) != set(hand): return e + ["sweep_ops.csv 的 op 清單和 log 或公式不符"]
    for o in ops:
        op, (f, count) = o["op"], hand[o["op"]]
        e += [f"{op} 的 {k} 是 {o[k]}，由 log 重算是 {v}" for k, v in by_op[op].items() if o[k] != str(v)]
        e += [f"{op} 的 {k} 是 {o[k]}，公式是 {v}" for k, v in f.items() if o[k] != str(v)]
        if gemm[op] != count: e.append(f"{op} 有 {gemm[op]} 個運算指令，公式是 {count}")
        if by_op[op]["cycles"] < f["array_min_cycles"]: e.append(f"{op} 的時間小於陣列最少需要的 cycles")
        if p["q"] and by_op[op]["max_rows_per_command"] > p["dim"]: e.append(f"{op} 有運算指令超過 {p['dim']} 列")
    if (sum(o["read_bytes"] for o in by_op.values()), sum(o["write_bytes"] for o in by_op.values())) != (got["read_bytes"], got["write_bytes"]): e.append("各 op 的讀寫量合計不等於總量")
    if p["q"] and got["max_in_flight"] > p["q"] - 1: e.append(f"同時進行 {got['max_in_flight']} 個運算指令，上限是 {p['q'] - 1}")
    late = [b[0] >= a[1] for a, b in zip(attention, attention[1:])]
    if late and (any(late) if x["overlap"] == "yes" else not all(late)): e.append("不同序列的 attention " + ("沒有重疊" if x["overlap"] == "yes" else "重疊了"))
    return e + check_bounds(got["cycles"], sum(o["macs"] for o in by_op.values()), got["read_bytes"] + got["write_bytes"], p)


def check_model(x, row, rows, results):
    """換算整個模型：ResNet-50 就是這次模擬；LLM 是 32 層加輸出層。"""
    if row["checker"] != "PASS": return []
    want = dict(model_cycles="", output_layer_cycles="", output_layer_source="")
    if x["kind"] == "resnet": want["model_cycles"] = row["cycles"]
    elif x["kind"] == "layer" and x["hw"] != "4x64起，累加器大":          # C7、C8 只比較一層，沒有輸出層
        if x["p"]["arrays"] > 1:
            source = OUTPUT_POINT[x["hw"], 1 if llm.WORKLOADS[x["workload"]][2] == 1 else 32]; head = rows[source]["cycles"]
        else:
            source = f"onnxim/results.csv:{HARDWARE[x['hw']]},{x['workload']}"; head = results.get((HARDWARE[x["hw"]], x["workload"]))
        if not head: return [f"沒有輸出層的結果：{source}"]
        want = dict(model_cycles=str(32 * int(row["cycles"]) + int(head)), output_layer_cycles=str(head), output_layer_source=source)
    return [f"{k} 是 {row[k]}，應為 {v}" for k, v in want.items() if row[k] != v]


def check_totals(table):
    """兩種切法的合計資源要相同，差別才只來自怎麼切。"""
    total = lambda hw: next((p["dim"] ** 2 * p["arrays"], p["spad"] * p["arrays"], p["acc"] * p["arrays"], p["dma"] * p["arrays"], p["vector"] * p["arrays"], p["stacks"]) for x in table.values() if x["hw"] == hw for p in [x["p"]])
    middle = total("4x64大")[:1] + (2048, 1024) + total("4x64大")[3:]
    return [f"1 個 128x128 和 4 個 64x64 的合計資源不同（{c}）" for c in ("大", "起") if total("128" + c) != total("4x64" + c)] + (["補點 (b) 的合計資源不對"] if total("4x64中") != middle else [])


def verify(rows, ops, results, w, cache):
    """兩個 CSV 的全部檢查。cache：公式的結果，重複檢查時不必再算。回傳錯誤清單。"""
    table, by = expected(w), {}
    if [r["point"] for r in rows] != list(table): return ["sweep.csv 的點和 §3.4 不同"]
    for o in ops: by.setdefault(o["point"], []).append(o)
    e, at = check_totals(table) + [f"sweep_ops.csv 有多餘的點 {n}" for n in set(by) - set(table)], {r["point"]: r for r in rows}
    for name, x in table.items():
        if name not in cache and at[name]["checker"] == "PASS": cache[name] = formula(name, x)
        e += [f"{name}：{m}" for m in check_point(name, x, at[name], by.get(name, []), cache.get(name)) + check_model(x, at[name], at, results)]
    return e


# ---------- 怎麼下結論 ----------
CAPACITY = {"large": ("8 MiB／1 MiB", 8192, 1024), "start": ("1 MiB／512 KiB", 1024, 512)}
SIDES = {"1x128": dict(arrays=1, dim=128, large=dict(prefill=("L4", "L5"), yes=("L2", "L3"), no=("S1", "S2")), start=dict(prefill=("L14", "L15"), yes=("L12", "L13"), no=("S5", "S6"))),
         "4x64": dict(arrays=4, dim=64, large=dict(prefill=("L8", "L9"), yes=("L6", "L7"), no=("S3", "S4")), start=dict(prefill=("L18", "L19"), yes=("L16", "L17"), no=("S7", "S8")))}
MIDDLE = {"middle": ("2 MiB／1 MiB", 2048, 1024)}             # 補點 (b)，只有 4 個 64x64；C1～C4 是 prefill、decode 各兩種切塊
EXTRA_A, EXTRA_B = ("C7", "C8"), (("C1", "C2"), ("C3", "C4"))
QUEUE_POINTS = {"large": ("F1", "F2", "F3", "R11"), "middle": ("F4", "F5", "F6", "F10"), "start": ("F7", "F8", "F9", "R13")}      # 事後對照，4 個 64x64：Q = 6、12、24 一列，Q = 6 多列
TOKENS, CHOICE_N = (64, 256, 1024), 256                       # D15：用 256 選
LABEL = {"1x128": "1 個 128x128", "4x64": "4 個 64x64", None: "不選，由使用者決定"}
QUEUE = "Q = 24 與不限（R4、R5、R7）的結果，前提是運算指令佇列也由 16 筆加大；掃描沒有模擬這個佇列，也沒有驗證"
SAME, SAME_ARRAYS = 5, 10                                      # %，§3.4
slower = lambda a, b: float(100 * (Fraction(a) / b - 1))      # a 比 b 慢幾 %
CHOICE_FIELDS = ["capacity", "output_tokens", "attention_overlap", "cycles_1x128", "cycles_4x64", "ratio", "prefill_points", "decode_points", "breakeven_tokens", "used_for_choice"]
SPEC_FIELDS = ["field", "value", "unit", "basis", "evidence", "note"]


def over(a, b, limit):
    """a 比 b 慢超過 limit %，也就是 a ÷ b − 1 > limit %。剛好等於門檻算「以內」。「b 比 a 快 limit % 以上」用同一個算法，兩個方向才會一致。"""
    return 100 * Fraction(a) > (100 + limit) * Fraction(b)


def choose(times):
    """times：兩種容量的（1 個 128x128, 4 個 64x64）時間。回傳（選哪一種, 理由）；None 是不選，由使用者決定。"""
    win = ["4x64" if over(one, four, SAME_ARRAYS) else "1x128" if over(four, one, SAME_ARRAYS) else "" for one, four in times]
    if {"4x64", "1x128"} <= set(win): return None, "一處快 10% 以上，另一處慢 10% 以上"
    if any(win): return next(filter(None, win)), "至少一處快 10% 以上，另一處沒有慢 10% 以上"
    return "1x128", "兩處都相差 10% 以內，選控制與 DMA 只有一套的"


def queue_on_four(m):
    """第 1、2 題的規則用在 4 個 64x64，每種容量各一次。F3、F6、F9（Q = 24）沒有因上限而等待，等於不限。回傳 {容量: (多列或一列, Q, 多列比那個 Q 的一列快幾 %)}。"""
    out = {}
    for c, (*single, many) in QUEUE_POINTS.items():
        q, t = next((q, m[n]) for q, n in zip((6, 12, 24), single) if not over(m[n], m[single[-1]], SAME))
        better = over(t, m[many], SAME); out[c] = better, 6 if better else q, slower(t, m[many])
    return out


def conclude(m, batch=32, layer={}, after={}):
    """m：{點: 整個模型的 cycles}，C1～C4、O1～O4 可以沒有。batch：decode 的 batch。layer：{點: 一層的 cycles}，補點 (a) 用，可以沒有。
    after：{事後對照的點: cycles}，可以沒有；只用來判斷第 1、2 題的答案能不能用在 4 個 64x64。回傳 dict(choice, spec, triggers, notes, pick)。"""
    notes, triggers = [], []
    best = lambda names: min(names, key=lambda n: m[n])          # A、B 較快的一種；相同時取 A

    def faster(a, b, limit, what):
        """a 比 b 快 limit % 以上。§3.4 沒有寫百分比以哪一個為底，另一種算法（1 − a ÷ b）會得到不同答案時寫明。"""
        yes = over(b, a, limit)
        if yes and 100 * Fraction(a) >= (100 - limit) * Fraction(b): notes.append(f"注意：{what}剛好在 {limit}% 門檻附近；以較慢的一方為底計算時，不到 {limit}%")
        return yes

    # 第 1 題：Q
    q = next((n for n, x in ((6, "R2"), (12, "R3"), (24, "R4")) if not over(m[x], m["R5"], SAME)), None)
    single = m[{6: "R2", 12: "R3", 24: "R4", None: "R5"}[q]]
    notes.append("1. 一個指令一列時，" + (f"Q = {q} 是和不限（R5）相差 5% 以內的最小值" if q else "Q = 24 仍比不限（R5）慢 5% 以上，沒有找到夠用的 Q") + "；R2、R3、R4 比 R5 慢 " + "、".join(f"{slower(m[x], m['R5']):.1f}%" for x in ("R2", "R3", "R4")))
    notes.append(f"   {QUEUE}")
    notes.append(f"   只改軟體分配（R1 換成 R2），時間變成 {m['R2'] / m['R1']:.3f} 倍")
    # 第 2 題：多列
    many = faster(m["R6"], single, SAME, "多列（R6）對候選 Q 的一列")
    both = many and faster(m["R7"], m["R6"], SAME, "多列加大 Q（R7）對多列（R6）")
    entries = None if both else 6 if many else q
    notes.append(f"2. 多列、Q = 6（R6）的時間是候選 Q 一列的 {m['R6'] / single:.3f} 倍，不限 Q 的多列（R7）是 R6 的 {m['R7'] / m['R6']:.3f} 倍：" +
                 ("選多列，而且同時加大 Q；多列只跑過 Q = 6 與不限，Q 要多少由使用者決定" if both else "選多列，Q 維持 6" if many else "只加大 Q" if q != 6 else "都不必改：Q 維持 6，一個指令一列"))
    merge = faster(m["L2"], m["L1"], SAME, "合併 query head（L2）對不合併（L1）")
    notes.append(f"   合併 query head（L2）的時間是不合併（L1）的 {m['L2'] / m['L1']:.3f} 倍：" + ("列為對軟體的要求" if merge else "相差 5% 以內或較慢，不列為要求") + f"。對照：L1 比沒有上限（U1）慢 {slower(m['L1'], m['U1']):.1f}%，L4 比沒有上限（U2）慢 {slower(m['L4'], m['U2']):.1f}%")
    # 第 3 題：陣列切法
    choice, picks = [], {}
    total = lambda prefill, decode, n: Fraction(prefill) + Fraction(n * decode, batch)
    used = {(s, c, o): (best(SIDES[s][c]["prefill"]), best(SIDES[s][c][o])) for s in SIDES for c in CAPACITY for o in ("yes", "no")}
    T = lambda s, c, n, o="yes": total(*(m[x] for x in used[s, c, o]), n)
    for o in ("yes", "no"):
        for n in TOKENS:
            picks[o, n] = choose([(T("1x128", c, n, o), T("4x64", c, n, o)) for c in CAPACITY])
            for c in CAPACITY:
                (p1, d1), (p4, d4) = used["1x128", c, o], used["4x64", c, o]
                gain = Fraction(m[d1] - m[d4], batch); even = Fraction(m[p4] - m[p1]) / gain if gain else 0
                choice.append(dict(capacity=c, output_tokens=n, attention_overlap=o, cycles_1x128=round(T("1x128", c, n, o)), cycles_4x64=round(T("4x64", c, n, o)), ratio=f"{float(T('4x64', c, n, o) / T('1x128', c, n, o)):.4f}",
                                   prefill_points=f"{p1};{p4}", decode_points=f"{d1};{d4}", breakeven_tokens=f"{float(even):.1f}" if even > 0 else "", used_for_choice="yes" if (o, n) == ("yes", CHOICE_N) else "no"))
    pick, why = picks["yes", CHOICE_N]
    for c in CAPACITY:                                         # 只用來加註：以較慢的一方為底時會不會不同
        a, b = T("1x128", c, CHOICE_N), T("4x64", c, CHOICE_N); faster(min(a, b), max(a, b), SAME_ARRAYS, f"陣列切法在 {CAPACITY[c][0]} 的 T({CHOICE_N}) ")
    row = lambda o, n: "、".join(f"{CAPACITY[r['capacity']][0]} {r['ratio']}" for r in choice if (r["attention_overlap"], r["output_tokens"]) == (o, n))
    for o, label in (("yes", "不同序列的 attention 可以重疊"), ("no", "不重疊（只列出）")):
        for n in TOKENS: notes.append(f"3. {label}，N = {n}：4 個 64x64 ÷ 1 個 128x128 的時間是 {row(o, n)}；{LABEL[picks[o, n][0]]}（{picks[o, n][1]}）")
        notes.append("   兩種硬體時間相等的 N：" + "、".join(f"{CAPACITY[r['capacity']][0]} {r['breakeven_tokens'] or '沒有'}" for r in choice if (r["attention_overlap"], r["output_tokens"]) == (o, CHOICE_N)))
    notes.append(f"   結論（N = {CHOICE_N}，可以重疊）：{LABEL[pick]}，{why}")
    if len({picks["yes", n][0] for n in TOKENS}) > 1: notes.append("   選擇取決於回答長度")
    if picks["no", CHOICE_N][0] != pick: notes.append("   選擇取決於軟體能不能讓不同序列的 attention 重疊")
    ideal, one = total(m["U4"], m["U3"], CHOICE_N) / 4, T("1x128", "large", CHOICE_N)
    notes.append(f"   4 個 64x64 的理想值（U3、U4 ÷ 4）是 1 個 128x128 的 {float(ideal / one):.4f} 倍，實際是理想值的 {float(T('4x64', 'large', CHOICE_N) / ideal):.4f} 倍")
    if pick == "1x128" and ideal < one: notes.append("   4 個 64x64 沒有選上，但理想值比 1 個 128x128 快：原因是資料重複讀取，共用 scratchpad 或廣播 weight 可能翻轉結論，本階段沒有模擬")
    for what, a, b in (("ResNet-50，現況", "R1", "R10"), ("ResNet-50，多列", "R6", "R11"), ("ResNet-50，多列、起點容量", "R12", "R13"), ("decode batch 1", "O1", "O2"), ("prefill 2048", "O3", "O4")):
        if a not in m or b not in m: notes.append(f"   只列出：{what}，沒有跑"); continue
        win = "4x64" if over(m[a], m[b], SAME_ARRAYS) else "1x128" if over(m[b], m[a], SAME_ARRAYS) else None
        notes.append(f"   只列出：{what}，{b} ÷ {a} = {m[b] / m[a]:.4f}" + ("，和選擇相反" if pick and win and win != pick else ""))
    # 第 4 題：容量
    ratio = {s: over(T(s, "start", CHOICE_N), T(s, "large", CHOICE_N), SAME) for s in SIDES}
    for s in SIDES: notes.append(f"4. {LABEL[s]}：起點的 T({CHOICE_N}) 是大容量的 {float(T(s, 'start', CHOICE_N) / T(s, 'large', CHOICE_N)):.4f} 倍")
    notes.append(f"   128x128 是 64x64 的幾倍快（ResNet-50）：現況 {m['R8'] / m['R1']:.2f}，改進後 {m['R9'] / m['R6']:.2f}；起點比大容量慢：128x128 {slower(m['R12'], m['R6']):.1f}%，4 個 64x64 {slower(m['R13'], m['R11']):.1f}%（只列出）")
    for c in CAPACITY:
        a, b = (m[used[s, c, "yes"][0]] for s in SIDES)
        if not over(b, a, SAME_ARRAYS): continue
        ran = c == "start" and set(EXTRA_A) <= set(layer)
        triggers.append(f"(a) {CAPACITY[c][0]}：prefill 512 在 4 個 64x64 慢 {slower(b, a):.1f}%，要補跑每個陣列 accumulator 1 MiB" + ("（已跑，C7、C8）" if ran else ""))
        if ran: notes.append(bigger_accumulator(layer))
    ran = all(set(names) <= set(m) for names in EXTRA_B)
    for s in SIDES:
        if ratio[s] and pick in (s, None): triggers.append(f"(b) {LABEL[s]}：起點比大容量慢 5% 以上，要補跑 scratchpad 2 MiB、accumulator 1 MiB" + ("（已跑，C1～C6）" if ran and s == "4x64" else ""))
    size, why = None if any(ratio.values()) else "start", ""
    if pick: size = None if ratio[pick] else "start"
    if pick == "4x64" and ratio[pick] and ran:                 # 補點 (b)：和大容量相差 5% 以內就用它，仍超過就用大容量
        used[pick, "middle", "yes"] = tuple(map(best, EXTRA_B))
        size = "large" if over(T(pick, "middle", CHOICE_N), T(pick, "large", CHOICE_N), SAME) else "middle"
        late = {n: slower(T(pick, "middle", n), T(pick, "large", n)) for n in TOKENS}
        notes.append(f"   補點 (b)：{LABEL[pick]}，合計 2 MiB／1 MiB 的 T(N) 比大容量慢 " + "、".join(f"{v:.1f}%（N = {n}）" for n, v in late.items()) + f"；只用 N = {CHOICE_N} 決定")
        why = "沒有找到最小值：合計 1 MiB／512 KiB 與 2 MiB／1 MiB 都比 8 MiB／1 MiB 慢 5% 以上" if size == "large" else f"T({CHOICE_N}) 比 8 MiB／1 MiB 慢 {late[CHOICE_N]:.1f}%，1 MiB／512 KiB 慢 {slower(T(pick, 'start', CHOICE_N), T(pick, 'large', CHOICE_N)):.1f}%；中間的容量沒有跑"
        against = lambda n: "、".join(f"{float(T(pick, 'middle', n) / T('1x128', c, n)):.4f}" for c in CAPACITY)
        notes.append("   4 個 64x64 用 2 MiB／1 MiB ÷ 1 個 128x128 用大容量、起點：" + "；".join(f"N = {n} 是 {against(n)}" for n in TOKENS))
    notes.append("   容量：" + {"start": "維持 1 MiB、512 KiB", "middle": f"改用 2 MiB、1 MiB。{why}", "large": f"用 8 MiB、1 MiB。{why}", None: "還不能決定，先跑補點 (b)"}[size])
    unsettled = ""                                             # 不是空字串：Q 與多列在規格留空
    if pick == "4x64" and after:
        four = queue_on_four({**m, **after}); name = lambda many, q: f"{'多列' if many else '一列'}、Q = {q}"
        notes.append("事後對照（F1～F10，不是正式點）：第 1、2 題的規則用在 4 個 64x64，" + "；".join(f"{({**CAPACITY, **MIDDLE})[c][0]} 是{name(a, n)}（多列快 {gain:.1f}%）" for c, (a, n, gain) in four.items()))
        if any((a, n) != (many, entries) for a, n, _ in four.values()):
            a, n, gain = four[size or "large"]
            unsettled = f"由使用者決定：{name(many, entries)}（正式規則，但 R2～R7 只掃 1 個 128x128），或{name(a, n)}（同一條規則用在 4 個 64x64，事後對照 F1～F10；多列比它快 {gain:.1f}%，不到 5%）"
            notes.append("   和正式的答案不同，所以 arch_spec.csv 的 Q、同時進行的指令數與多列留空，由使用者決定")
    return dict(choice=choice, spec=spec(m, pick, q, many, entries, merge, size, why, used, unsettled), triggers=triggers, notes=notes, pick=pick)


def bigger_accumulator(layer):
    """補點 (a)：起點的 scratchpad 不變，每個陣列的 accumulator 由 128 KiB 加到 1 MiB，prefill 512 的差距還在不在。只比較一層，因為沒有跑這個容量的輸出層。
    §3.4 只說要看差距是不是容量造成的，沒有寫門檻；這裡沿用陣列切法的 10% 與容量的 5%，在跑 C7、C8 之前定好。"""
    one, four, big = (min(layer[n] for n in names) for names in (SIDES["1x128"]["start"]["prefill"], SIDES["4x64"]["start"]["prefill"], EXTRA_A))
    why = "加大 accumulator 就能消除差距" if not over(big, one, SAME_ARRAYS) else "加大 accumulator 只能消除一部分差距" if over(four, big, SAME) else "加大 accumulator 不能消除差距"
    return f"   補點 (a)：prefill 512 的一層，起點的 4 個 64x64 比 1 個 128x128 慢 {slower(four, one):.1f}%，每個陣列 accumulator 加到 1 MiB 後慢 {slower(big, one):.1f}%：{why}。合計 4 MiB，和 1 個 128x128 的資源不同，只用來找原因，不是候選的容量。這不代表 accumulator 是唯一原因：activation 的存放方式也有影響，見 README.md"


def spec(m, pick, q, many, entries, merge, size, why, used, unsettled):
    """arch_spec.csv。規則說由使用者決定，或還要補跑的欄位，value 留空。size：選的容量，None 是還不能決定；why：補點 (b) 的理由；unsettled：Q 與多列為什麼留給使用者。"""
    n, d = (SIDES[pick]["arrays"], SIDES[pick]["dim"]) if pick else (None, None)
    undecided, wait = "" if pick else "兩種容量的結果相反，由使用者決定", why if size else "起點比大容量慢 5% 以上，先跑補點 (b)"
    each = lambda total: total // n if n else ""
    kib = lambda k: {**CAPACITY, **MIDDLE}[size][k] if size else ""
    queue = ("" if entries is None else 32 if entries > 14 else 16)
    unknown = "Q 還沒有決定，原因見 tag_queue_entries" if entries is None else ""
    only128 = "只在 1 個 128x128 掃過" if pick != "1x128" else ""
    note = lambda *x: "；".join(filter(None, x))
    four = pick == "4x64"
    one_stack = "前提是 1 個 HBM2 stack，而且 activation 一列一列存放；2 個 stack 時 1 MiB／512 KiB 就夠（事後對照 F13～F20）" if four else ""
    points = used[pick, size or "large", "yes"] if pick else None
    tiling = lambda i: "" if not pick else "builtin" if points[i] in ("L2", "L4", "L6", "L8", "L12", "L14", "L16", "L18", "C1", "C3") else "searched_packed"
    rows = [("arrays", n or "", "", "model", "L2～L21、array_choice.csv", note(undecided, "前提是不同序列的 attention 可以重疊", "每個陣列每 cycle 只載入一列 weight（Gemmini 的做法），4 個合計是 1 個 128x128 的兩倍，優勢主要來自這裡；沒有比較把 1 個 128x128 的載入加寬" if four else "")), ("array_dim", d or "", "PE", "model", "同上", undecided),
            ("dataflow", "WS", "", "rtl", "rtl-scale/", "P4d 只用 WS"),
            ("tag_queue_entries", "" if entries is None or unsettled else entries, "", "rtl" if entries == 6 and not unsettled else "model", "R2～R7", unsettled or note(only128, "多列時只跑過 Q = 6 與不限，由使用者決定" if many and entries is None else "Q = 24 仍不夠，由使用者決定" if entries is None else "")),
            ("max_in_flight_commands", "" if entries is None or unsettled else entries - 1, "", "rtl" if entries == 6 and not unsettled else "model", "Q − 1", "同 tag_queue_entries" if unsettled else unknown),
            ("max_rows_per_command", d or "", "列", "rtl", "陣列邊長", undecided), ("command_spans_output_rows", "" if unsettled else "yes" if many else "no", "", "model" if many else "rtl", "R6 對 R2～R5", note("同 tag_queue_entries" if unsettled else only128, "要改 LoopConv 的位址產生邏輯，沒有 RTL 驗證" if many else "")),
            ("reservation_station_ex_entries", queue, "", "rtl" if queue == 16 else "assumed", "project-plan.md §3.4", note(unknown, "Q 大於 14 時要由 16 加到 32，沒有模擬也沒有驗證" if queue != 16 else "")),
            ("spad_kib_per_array", each(kib(1)) if size else "", "KiB", "model", "C1～C6、array_choice.csv" if why else "array_choice.csv", note(undecided, wait, one_stack)), ("spad_kib_total", kib(1), "KiB", "model", "同上", note(wait, one_stack)),
            ("acc_kib_per_array", each(kib(2)) if size else "", "KiB", "model", "同上", note(undecided, wait, one_stack)), ("acc_kib_total", kib(2), "KiB", "model", "同上", note(wait, one_stack)),
            ("dma_bytes_per_cycle_per_array", each(256), "bytes/cycle", "model", "onnxim/results.csv", undecided), ("dma_bytes_per_cycle_total", 256, "bytes/cycle", "model", "onnxim/results.csv", note("P4b 的 decode batch 32 用 128 會慢 14%，這次沒有再掃", "14% 是 1 個 128x128 的結果；4 個 64x64 的 decode 需要更多頻寬，見 README.md" if four else "")),
            ("hbm2_stacks", 1, "", "assumed", "project-plan.md §3.4", note("這次沒有掃其他值；P4b 掃過 1 個陣列的", "decode batch 32 的 weight 加 KV 是 11.8 GB，放不進一個 8 GB 的 stack", "「一個 stack 就夠」只適用於 1 個 128x128，4 個 64x64 加第二個會明顯變快（事後對照 F13～F20）" if four else "")), ("pe_accumulator_bits", (d * 2 ** 14).bit_length() + 1 if d else "", "bits", "formula", "D 個 INT8 x INT8 相加，含正負號", undecided),
            ("vector_elements_per_array", each(128), "元素/cycle", "assumed", "project-plan.md §3.4", note(undecided, "每個元素 4 bytes")), ("vector_elements_total", 128, "元素/cycle", "assumed", "同上", ""),
            ("clock_ghz", 1, "GHz", "assumed", "project-plan.md §3.4", "陣列大小不同時，實際時脈可能不同"),
            ("sw_conv1x1_stride1", "matmul", "", "rtl", "rtl-scale/conv_wide_rows.csv", "當成一長列的矩陣乘法"), ("sw_downsample_layer2_layer3", "loopconv" if m["R2"] <= m["R1"] else "matmul_per_row", "", "model", "R1 對 R2", ""),
            ("sw_merge_query_heads", "yes" if merge else "no", "", "model", "L1 對 L2", "" if merge else "快不到 5%，不列為要求"),
            ("sw_tiling_prefill", tiling(0), "", "model", points[0] if points else "", undecided), ("sw_tiling_decode", tiling(1), "", "model", points[1] if points else "", undecided),
            ("sw_overlap_sequences", "yes", "", "assumed", "S1～S8", "不同序列的 attention 不在中間等待；不重疊的結果見 array_choice.csv")]
    return [dict(zip(SPEC_FIELDS, r)) for r in rows]


# ---------- 主程式 ----------
def main(folder=HERE, results_file=HERE.parent / "onnxim/results.csv", w=FULL, write=True):
    files = [folder / f for f in ("sweep.csv", "sweep_ops.csv")]
    if missing := [f.name for f in files if not f.exists()]: print(f"FAIL：還沒有 {'、'.join(missing)}"); return False
    rows, ops = map(read, files)
    e = verify(rows, ops, {(r["config"], r["workload"]): r["output_layer_cycles"] for r in read(results_file) if r["checker"] == "PASS"}, w, {})
    if e: print("\n".join(e[:30])); print(f"FAIL：{len(e)} 項不符，不下結論"); return False
    print(f"PASS：{sum(r['checker'] == 'PASS' for r in rows)} 點由 log 與公式重算都相同，{sum(r['checker'] == 'INCOMPLETE' for r in rows)} 點補點或選跑的沒有跑")
    f = folder / "followup.csv"
    if f.exists() and any(r["checker"] != "PASS" for r in read(f)): print("FAIL：followup.csv 有沒通過的點"); return False
    follow = {r["point"]: int(r["cycles"]) for r in read(f)} if f.exists() else {}
    c = conclude({r["point"]: int(r["model_cycles"]) for r in rows if r["model_cycles"]}, llm.WORKLOADS[w["decode"]][2], {r["point"]: int(r["cycles"]) for r in rows if r["cycles"]}, follow)
    print("\n".join(c["notes"]))
    if uneven := [f"{r['point']} 的 {r['worst_imbalance_op']} {r['worst_imbalance']} 倍" for r in rows if r["worst_imbalance"] and float(r["worst_imbalance"]) > 1.15]: print("分工不平均（最忙的陣列超過平均的 1.15 倍）：" + "、".join(uneven))
    print("只在需要時補的點：" + ("；".join(c["triggers"]) or "都沒有觸發"))
    ok = True
    for name, data, fields in (("array_choice.csv", c["choice"], CHOICE_FIELDS), ("arch_spec.csv", c["spec"], SPEC_FIELDS)):
        f, want = folder / name, [{k: str(r[k]) for k in fields} for r in data]
        if write: write_csv(f, want, fields)
        elif not f.exists() or read(f) != want: print(f"FAIL：{name} 和重算的不同"); ok = False
    return ok


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check"]): sys.exit(__doc__)
    sys.exit(not main(write=not sys.argv[1:]))
