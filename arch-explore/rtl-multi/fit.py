#!/usr/bin/env python3
"""P5b 步驟 0：用 LoopMatmul 放得下、A 與 weight 不在同一個 bank 的切塊，用 ONNXim 重跑 D18 的比較。不需要 RTL。
要跑的點、切塊的規則與 1.10 的條件見 project-plan.md §3.6，欄位見 docs/data-structures.md §8.5。

用法（都用 .work/p4d/onnxim/venv/bin/python）：
  fit.py list          列出要跑的點、搜尋到的切塊、一塊佔幾個方塊。只算公式，不模擬
  fit.py selftest      公式、重現已知的 cycle 數、小案例、negative test。不跑正式的點，小案例的 cycle 數不印出來
  fit.py run [-j N]    跑正式的點，同時最多 N 個模擬（預設、上限都是 4），寫 fit.csv、fit_ops.csv。中斷後再執行會接著跑
  fit.py check         不模擬，由 log 與公式重算，確認兩個 CSV 相同
  fit.py report        先 check，再印 T(256)、比值與 1.10 的判定
產物（模型、切塊檔、log）放 .work/p5b/step0/。設了環境變數 P5B_STEP0_DIR 時，產物與兩個 CSV 都改放那裡，給複查者重跑用。

切塊怎麼選：用公式估時間，取最短的；不用模擬結果挑選。兩種硬體用同一段程式、同樣的範圍，只差 D、陣列數與每 cycle 載入幾列 weight，所以不會對某一邊多試幾次。
  矩陣乘法（candidates()）：M、N 試每一種方塊數，K 取放得下的最大值，或平均分成同樣塊數。時間是下面三個的最大值，相同時選塊數較少的、再選搬運量較少的：
    最忙的陣列的運算、最忙的陣列的搬運量 ÷ 它自己的 DMA 寬度、整顆晶片的搬運量 ÷ 共用的 HBM2 實際頻寬（A 每列只連續讀 K bytes，K 較小時打折）。
    P4d 的 search_gemm() 把打折算在 DMA 上。1 個 stack 時 HBM2 比 DMA 慢，影響不大；步驟 0 是 2 個 stack，限制在 DMA，它會高估 K 較小的切塊，最多 25%。
    加上 bank 規則後，4 個 64x64 只剩 K 較小的切塊，用它會選到慢 10% 以上的，所以改成分開算。改之前只看過已公開的試跑與縮小的矩陣乘法，沒有跑正式的點。
  attention：沿用 P4d 的 search_attention()，只多加方塊數的上限（HOOK）。context 試每一種方塊數，query 數取放得下的最大值，或平均分成同樣塊數。
  公式不算 bank 衝突（ONNXim 也不算），也不算位址排列對 HBM2 的影響（同樣的切塊會差幾 %），所以選到的不保證是模擬起來最快的。
  selftest 會用縮小的矩陣乘法，確認兩種硬體選到的切塊都和前幾名裡最快的差不多。
"""
import json, os, sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STEP0 = Path(os.environ.get("P5B_STEP0_DIR", ROOT / ".work/p5b/step0")).resolve()
OUT = STEP0 if "P5B_STEP0_DIR" in os.environ else HERE
os.environ["AE_ONNXIM_WORK"] = str(ROOT / ".work/p4d/onnxim")      # 只借用這裡編好的 Simulator，不寫入
sys.path[:0] = [str(HERE.parent / "onnxim"), str(HERE.parent / "arch-params")]
import lib  # noqa: E402
lib.HOME = STEP0 / "home"                                         # 要在 llm.py 等模組 import lib 之前改，模型與切塊檔才不會寫進 .work/p4d/
import wide as w  # noqa: E402
lib.LOGS = STEP0 / "logs"                                         # wide.py 會改成它自己的，所以在它之後設
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from threading import Lock  # noqa: E402
from p4d import llm, up, write_csv  # noqa: E402
from check import read  # noqa: E402

# ---------- 切塊的兩個限制（§3.6） ----------
# 方塊是 D x D 個元素：scratchpad 是 INT8，一個 D x D bytes；accumulator 是 int32，一個 4 x D x D bytes。兩種硬體剛好都是下面的個數，selftest 會由容量重算
LIMITS = {"capacity": dict(spad_blocks=64, acc_blocks=8), "capacity_bank": dict(spad_blocks=64, acc_blocks=8, act_blocks=32, weight_blocks=32)}


def blocks(M, K, N, dim):
    """一塊矩陣乘法 (M x K) x (K x N) 佔幾個方塊。"""
    m, k, n = up(M, dim), up(K, dim), up(N, dim)
    return dict(spad_blocks=m * k + k * n, acc_blocks=m * n, act_blocks=m * k, weight_blocks=k * n)


def stages(op, tile):
    """一塊切塊對應的矩陣乘法 [(M, K, N)]。全連接層與輸出層就是切塊本身。
    attention 的切塊是（q 個 query, s 個 context），一個 KV head 給 4 個 query head 用，Gemmini 上是兩次矩陣乘法，M 都是 4 個 query head 接起來的 4q 列：
      第一段 S = Q x K 轉置：A 是 Q（4q x 128），weight 是 K 轉置（128 x s），所以 K = 128、N = s；輸出 S 是 4q x s
      第二段 S x V：A 是 S（4q x s），weight 是 V（s x 128），所以 K = s、N = 128；輸出是 4q x 128
    context 拆成幾塊時，每塊各做兩段：S 與 K、V 都只切 context 這一邊，第一段切的是 N，第二段切的是 K（各塊的輸出相加）。
    normalization 與 SiLU 不是矩陣乘法，沒有這個限制。"""
    if "Attention" in op: q, s = tile; return [(4 * q, llm.DK, s), (4 * q, s, llm.DK)]
    return [tuple(tile)] if len(tile) == 3 else []


def over_limit(op, tile, dim, rule):
    return [f"{op} 的切塊 {'x'.join(map(str, tile))}{f'（第 {i} 段）' if 'Attention' in op else ''}：{k} 是 {b[k]}，上限 {most}"
            for i, s in enumerate(stages(op, tile), 1) for b in [blocks(*s, dim)] for k, most in LIMITS[rule].items() if b[k] > most] if rule else []


# p4d.py 的 search_attention() 裡算「最多放幾個 query」的式子，加一個上限。用 wide.py 的 FORMULAS 換掉；p4d.py 改過、找不到剛好一處時會停止
HOOK = ("most = min(T, acc_room // ((s + 8) * heads), (room - 2 * s * dk) // (heads * dk))", "most = min(T, acc_room // ((s + 8) * heads), (room - 2 * s * dk) // (heads * dk), most_queries(s, dim))")
STACKS, DMA = 2, 256                                              # 整顆晶片


def candidates(m, rule, M, K, N, dim, arrays):
    """一個矩陣乘法放得下的切塊，由估計最快的開始：[(cycles, 每個陣列幾塊, 搬運的 cycles, 切塊)]。m.load(dim)：載入一塊 weight 要幾 cycles。"""
    out, hbm, most = {}, w.p4d.tiling.HBM * STACKS, LIMITS[rule]
    for tm in {min(i * dim, M) for i in range(1, up(M, dim) + 1)}:
        for tn in {min(j * dim, N) for j in range(1, min(up(N, dim), most["acc_blocks"]) + 1)}:
            k = max((k for k in range(1, most["spad_blocks"]) if not over_limit("matmul", (tm, k * dim, tn), dim, rule)), default=0)
            k = min(k, up(K, dim))
            for tk in {min(c * dim, K) for c in (k, up(up(K, dim), up(up(K, dim), k)))} if k else ():
                groups, parts = [(a, b) for a in m.cuts(M, tm) for b in m.cuts(N, tn)], m.cuts(K, tk)          # 一組的各段 K 都在同一個陣列
                compute = m.busiest([sum(max(x, 4, m.load(dim)) for x in m.cuts(a, dim)) * up(b, dim) for a, b in groups], arrays) * sum(up(x, dim) for x in parts)
                move = m.busiest([K * (a + b) + a * b for a, b in groups], arrays) / (DMA // arrays)
                shared = (M * K * up(N, tn) / min(1, tk / w.p4d.tiling.RUN) + K * N * up(M, tm) + M * N) / hbm
                out[tm, tk, tn] = max(compute, move, shared), up(len(groups), arrays) * len(parts), move, (tm, tk, tn)
    return sorted(out.values())


def model(rows, rule):
    """p4d.py 的一份副本：每 cycle 載入 rows 列 weight，切塊符合 rule。rule=None：P4d 原本的搜尋，用來重現 D18。"""
    old = w.FORMULAS
    w.FORMULAS = old + [HOOK]
    try: m = w.model(rows, written=rows > 1)
    finally: w.FORMULAS = old
    m.most_queries = lambda s, dim: max((q for q in range(1, 2 * dim + 1) if not over_limit("Attention", (q, s), dim, rule)), default=0) if rule else 1 << 30      # 8 個 accumulator 方塊最多 8D 列，也就是 2D 個 query
    if rule: m.search_gemm = lru_cache(None)(lambda M, K, N, dim, spad, acc, bw, arrays, packed: candidates(m, rule, M, K, N, dim, arrays)[0][3])          # tiles_of()、lm_head_tile() 會用到
    m.checker = w.bind("check", m)                                # check.py 用另一套程式讀 log、算公式；check 子命令用
    return m


ARRAYS = {"4x64": (1, dict(dim=64, arrays=4)), "1x128w2": (2, dict(dim=128))}          # 每 cycle 載入幾列 weight；陣列
MODELS = {(a, r): model(ARRAYS[a][0], r) for a, r in (("4x64", "capacity_bank"), ("4x64", "capacity"), ("1x128w2", "capacity"), ("4x64", None), ("1x128w2", None))}
PRE, DEC = "llama3-8b-prefill-p512-b1", "llama3-8b-decode-b32"


def item(array, rule, role, workload, shape=None):
    """一個模擬。shape：輸出層的 (M, K, N)；不寫就是一層 LLM。兩種硬體的合計資源相同：2 個 stack、DMA 256、scratchpad 2 MiB、accumulator 1 MiB。"""
    m = MODELS[array, rule]
    return dict(array=array, tile_rule=rule, role=role, workload=workload, shape=shape, m=m, kind="output" if shape else "layer", tiling="searched_packed", batch=shape and shape[0],
                p=m.point(**ARRAYS[array][1], spad=2048, acc=1024, dma=DMA, stacks=STACKS, q=6, merge=1))


def points():
    """§3.6「步驟 0 要跑的點」。"""
    out = {}
    for array, rule, role in (("4x64", "capacity_bank", "decide"), ("1x128w2", "capacity", "decide"), ("4x64", "capacity", "listed")):
        name = array + ("-capacity" if role == "listed" else "")
        out[f"{name}-prefill"], out[f"{name}-decode"] = (item(array, rule, role, x) for x in (PRE, DEC))
        if role == "decide":
            for b in (1, 32): out[f"{name}-output{b}"] = item(array, rule, role, f"lm_head-b{b}", (b, llm.H, llm.L["vocab"]))
    return out


def tiles_of(x):
    return x["m"].search_gemm(*x["shape"], *(x["p"][k] for k in ("dim", "spad", "acc")), x["m"].bandwidth(x["p"]), x["p"]["arrays"], True) if x["shape"] else x["m"].tiles_of(x["workload"], x["p"], "searched_packed")


def by_op(x, tiles):
    """{op: （整個的形狀, 一塊的形狀）}，只列矩陣乘法與 attention。attention 是（query 數, 每個 head 的寬度, context）。"""
    if x["shape"]: return {"matmul": (x["shape"], tuple(tiles))}
    T1, C, b = llm.WORKLOADS[x["workload"]]
    return {**{n: ((T1 * b, *llm.FC[n][:2]), tuple(t)) for n, t in tiles["fc"].items()}, "attn.Attention": ((T1, llm.DK, C + T1), (tiles["attn"][0], llm.DK, tiles["attn"][1]))}


pair = lambda op, tile: (tile[0], tile[2]) if "Attention" in op else tile          # by_op() 的三個數字 → stages() 用的切塊


# ---------- 執行一點 ----------
def simulate(x, log, tiles, sim=None):
    """跑一點，或沿用 Simulator、設定、模型、切塊檔都相同的 log（llm.py 的 cached()）。sim：negative test 用來換 Simulator。"""
    m, p = x["m"], x["p"]
    cfg, sim = m.config(p), sim or m.simulator("packed")
    if x["shape"]:
        name = lib.write_model(*x["shape"], tiles, "_t" + "x".join(map(str, tiles)))
        llm.cached(log, cfg, name, sim, lambda: lib.run_sim(cfg, name, log, simulator=sim))
    else: llm.run_layers(cfg, x["workload"], log, simulator=sim, edit=llm.write_tiles(x["workload"], tiles))


def tile_file(x, name):
    """這次模擬讀的切塊檔的內容：{整個的形狀: 一塊的形狀}。檔名由 log 旁邊的 .models.json 記的模型名稱找到，不是由期望值算。"""
    f = lib.HOME / (f"models/{name}/{name}.mapping" if x["shape"] else f"models/language_models/{name}.json")
    if not x["shape"]: f = Path(json.loads(f.read_text()).get("mapping_file", "沒有切塊檔"))
    n = [int(v) for v in lib.re.findall(r"[NCM](\d+)", f.read_text())] if f.exists() else []          # 每行是整個、塊數、一塊，各有 N C M，也就是本專案的 M K N
    return {tuple(n[i:i + 3]): tuple(n[i + 6:i + 9]) for i in range(0, len(n), 9)}


def run_key(x, log, name):
    """重算 llm.py 的 cached() 記在 .key 的雜湊：Simulator、設定、模型與切塊檔。用來確認 log 是這個硬體該用的 Simulator 跑的。"""
    what = name
    if not x["shape"]:
        read_home = lambda f: (lib.HOME / f).read_text()
        what = [read_home(f"models/language_models/{name}.json"), read_home(f"traces/{name}.csv"), json.loads(log.with_suffix(".models.json").read_text())["models"][0], "info"]
    cfg = x["m"].config(x["p"])
    return llm.hashlib.sha256(Path(x["m"].simulator("packed")).read_bytes() + json.dumps([cfg, what], sort_keys=True).encode() + (lib.HOME / "configs" / cfg["dram_config_path"]).read_bytes()).hexdigest()


def used_tiles(x, r, want):
    """ONNXim 不印切塊檔裡全連接層的切塊。讀寫量看得出 M、N 切幾份，看不出 K，所以另外核對 log 印的塊數。"""
    out = []
    for op, (full, tile) in want.items():
        n = up(full[0], tile[0]) * up(full[1], tile[1]) * up(full[2], tile[2]) * (llm.KVH if "Attention" in op else 1)
        got = {o["tiles"] for k, o in r["ops"].items() if k.removeprefix("layer0.").startswith(op)}
        if got != {n}: out.append(f"{op} 切成 {sorted(got)} 塊，切塊 {'x'.join(map(str, tile))} 應為 {n}")
    return out


def timeline(r):
    """各 op 一個接一個，中間沒有空檔（各序列的 attention 會重疊，合成一個）。總時間比最後一個 op 晚的部分是寫回記憶體，不會比那個 op 還長。"""
    spans = {}
    for n, o in r["ops"].items(): spans.setdefault("attention" if "Attention" in n else n, []).append((o["start"], o["finish"]))
    s = sorted((min(a for a, _ in v), max(b for _, b in v), n) for n, v in spans.items())
    e = [f"{b[2]} 由 {b[0]} 開始，前一個 {a[2]} 在 {a[1]} 結束" for a, b in zip(s, s[1:]) if a[1] != b[0]] + (["第一個 op 不是由 0 開始"] if s[0][0] else [])
    return e + ([] if 0 <= r["sim_cycles"] - s[-1][1] <= s[-1][1] - s[-1][0] else [f"總時間 {r['sim_cycles']} 和最後一個 op 的 {s[-1][:2]} 不符"])


def evaluate(name, x, log, tiles=None):
    """由 log 檢查一點，不模擬。回傳（fit.csv 的一列, fit_ops.csv 的幾列, 錯誤清單）。tiles：negative test 用來指定期望的切塊。"""
    m, p, tiles = x["m"], x["p"], tiles or tiles_of(x)
    row = dict(point=name, **{k: x[k] for k in ("array", "workload", "tile_rule", "role")}, log=lib.rel(log))
    fail = lambda e: ({**row, "checker": "FAIL: " + "；".join(e[:4])}, [], e)
    if missing := [s for s in (".log", ".key", ".config.json", ".models.json") if not log.with_suffix(s).exists()]: return fail([f"沒有 {'、'.join(missing)}，沒有跑完"])
    text, cfg = log.read_text(), json.loads(log.with_suffix(".config.json").read_text())
    if err := lib.log_errors(text): return fail(err)
    if x["shape"]:
        e, r = m.check_matmul(text, [], cfg, p, *x["shape"], tiles), m.parse(text)
        rd, wr = lib.expected_bytes(*x["shape"], tiles, p["dim"])
        want = {"matmul": m.with_loads(dict(reads={"讀": rd}, write=wr, macs=x["shape"][0] * x["shape"][1] * x["shape"][2]), m.gemm_loads(*x["shape"], tiles, p), p)}
    else: e, r, want = m.check_layer(text, [], cfg, p, x["workload"], tiles)
    ops, model_file = by_op(x, tiles), json.loads(log.with_suffix(".models.json").read_text())["models"][0]["name"]
    actual = tile_file(x, model_file)
    if cfg != m.config(p): e.append("設定檔和這一點的硬體不同")
    if run_key(x, log, model_file) != log.with_suffix(".key").read_text(): e.append("log 不是這個硬體該用的 Simulator、設定與模型跑的")
    if actual != dict(ops.values()): e.append(f"切塊檔是 {actual}，應為 {dict(ops.values())}")
    for op, (full, _) in ops.items(): e += over_limit(op, pair(op, actual[full]), p["dim"], x["tile_rule"]) if full in actual else [f"切塊檔沒有 {op}"]          # 檢查真正用到的切塊，不是期望的
    e += used_tiles(x, r, ops)
    if set(r["ops"]) != ({"matmul"} if x["shape"] else {f"layer0.{o}" for o in want}): return fail(e + ["op 清單不符"])
    e += timeline(r)
    if e: return fail(e)
    out = []
    for o in w.sweep.op_rows(name, x, r, want, tiles):          # 各序列的 attention 合成一列
        b = [blocks(*s, p["dim"]) for s in stages(o["op"], [int(v) for v in o["tile"].split("x")])]
        out.append({**{k: o[k] for k in OP_FIELDS if k in o}, **{k: ";".join(str(v[k]) for v in b) for k in BLOCKS}})          # attention 是「第一段;第二段」
    return {**row, "cycles": r["sim_cycles"], "checker": "PASS"}, out, []


# ---------- 執行全部 ----------
FIELDS = ["point", "array", "workload", "tile_rule", "role", "cycles", "checker", "log"]
BLOCKS = ["spad_blocks", "acc_blocks", "act_blocks", "weight_blocks"]
OP_FIELDS = ["point", "op", "cycles", "tile", *BLOCKS, "read_bytes", "write_bytes"]


def run(table, out, logs, jobs, show=True):
    """每跑完一點就重寫兩個 CSV；先寫暫存檔再換名。沒跑的點 checker 是 INCOMPLETE。回傳是不是都 PASS。"""
    if not 1 <= jobs <= 4: sys.exit("同時最多 4 個模擬")
    lib.stage()
    done, lock, tiles = {}, Lock(), {n: tiles_of(x) for n, x in table.items()}          # 先搜尋完，之後各執行緒只跑模擬

    def save():
        rows = [done[n][0] if n in done else dict(point=n, **{k: x[k] for k in ("array", "workload", "tile_rule", "role")}, checker="INCOMPLETE") for n, x in table.items()]
        for f, data, fields in ((out / "fit.csv", rows, FIELDS), (out / "fit_ops.csv", [o for n in table if n in done for o in done[n][1]], OP_FIELDS)):
            write_csv(f.with_suffix(".tmp"), data, fields); os.replace(f.with_suffix(".tmp"), f)

    def one(n):
        simulate(table[n], logs / f"{n}.log", tiles[n])
        got = evaluate(n, table[n], logs / f"{n}.log")
        with lock: done[n] = got; save()
        print(f"{n:24}{got[0].get('cycles', '-') if show else ''} {got[0]['checker']}", flush=True)
    save()
    with ThreadPoolExecutor(jobs) as pool: list(pool.map(one, table))
    return all(done[n][0]["checker"] == "PASS" for n in table)


def check(table, out, logs):
    """兩個 CSV 和重算的完全相同。重算兩次：evaluate()，以及 P4d 的 check.py（另一套讀 log 與算公式的程式，切塊也重新搜尋）。"""
    text = lambda rows, fields: [{k: str(r.get(k, "")) for k in fields} for r in rows]
    if missing := [f for f in ("fit.csv", "fit_ops.csv") if not (out / f).exists()]: return [f"還沒有 {'、'.join(missing)}"]
    got, rows, ops = (read(out / "fit.csv"), read(out / "fit_ops.csv")), [], []
    e = []
    for n, x in table.items():
        row, o, bad = evaluate(n, x, logs / f"{n}.log")
        rows.append(row); ops += o; e += [f"{n}：{b}" for b in bad]
        if bad: continue
        c, log = x["m"].checker, x["m"].checker.read_log(logs / f"{n}.log")
        first, by, gemm, _ = c.from_log(x, log)
        if first["cycles"] != row["cycles"]: e.append(f"{n}：check.py 由 log 讀到 {first['cycles']} cycles")
        hand = c.formula(n, {**x, "load": x["workload"]})
        if set(hand) != {a["op"] for a in o}: e.append(f"{n}：op 清單和公式不符"); continue
        for a in o:
            f, count = hand[a["op"]]
            if any(a[k] != v[k] for v in (f, by[a["op"]]) for k in ("tile", "cycles", "read_bytes", "write_bytes") if k in v) or gemm[a["op"]] != count: e.append(f"{n} {a['op']}：和 check.py 重算的不同")
    for f, a, b, fields in (("fit.csv", got[0], rows, FIELDS), ("fit_ops.csv", got[1], ops, OP_FIELDS)):
        b = text(b, fields)
        if len(a) != len(b): e.append(f"{f} 有 {len(a)} 列，應為 {len(b)}")
        e += [f"{f} 的 {q['point']} {q.get('op', '')}：{k} 是 {p.get(k)}，重算是 {q[k]}" for p, q in zip(a, b) for k in fields if p.get(k) != q[k]]
    return e


# ---------- 判斷 ----------
LIMIT = Fraction(11, 10)                                          # §3.6 步驟 0：不超過 1.10


def total(c, n=256, output=True):
    """§3.4 的 T(N) = prefill 512 的整個模型 + N x decode batch 32 一步的整個模型 ÷ 32。c：dict(prefill, decode, output1, output32) 的 cycles。output=False：只算 32 層。"""
    return 32 * c["prefill"] + (c["output1"] if output else 0) + Fraction(n * (32 * c["decode"] + (c["output32"] if output else 0)), 32)


def judge(four, one):
    """回傳（T(256) 的比值, 要不要停下來）。剛好 1.10 算通過。"""
    r = total(four) / total(one)
    return r, r > LIMIT


def report(cycles):
    """cycles：{點: cycles}。"""
    side = lambda name: {k: cycles[f"{name}-{k}"] for k in ("prefill", "decode", "output1", "output32") if f"{name}-{k}" in cycles}
    four, one, loose = side("4x64"), side("1x128w2"), side("4x64-capacity")
    r, stop = judge(four, one)
    ratios = lambda a, b, **k: "、".join(f"{float(total(a, n, **k) / total(b, n, **k)):.4f}" for n in (64, 256, 1024))
    print(f"T(256)，cycles：4 個 64x64 是 {float(total(four)):,.0f}，1 個 128x128（每 cycle 兩列）是 {float(total(one)):,.0f}")
    print(f"判斷用的比值（4 個 64x64 ÷ 1 個 128x128，含輸出層）：{float(r):.4f}，條件是不超過 1.10 → {'超過，停下來由使用者決定' if stop else '通過'}")
    print(f"N = 64、256、1024：含輸出層 {ratios(four, one)}；只算 32 層 {ratios(four, one, output=False)}（D18 的 1.006 是只算 32 層、N = 256）")
    print(f"只列出：4 個 64x64 加上 bank 規則 ÷ 只有容量，只算 32 層：{ratios(four, loose, output=False)}")
    return True


def show(table):
    for n, x in table.items():
        print(f"{n}：{x['m'].name_of(x['p'])}，{x['workload']}，{x['tile_rule']}，{x['role']}")
        for op, (_, tile) in by_op(x, tiles_of(x)).items():
            b = [blocks(*s, x["p"]["dim"]) for s in stages(op, pair(op, tile))]
            print(f"    {op:16}{'x'.join(map(str, pair(op, tile))):16}" + "；".join("scratchpad {spad_blocks}（A {act_blocks}、weight {weight_blocks}）、accumulator {acc_blocks}".format(**y) for y in b) + ("  不符：" + "；".join(z) if (z := over_limit(op, pair(op, tile), x["p"]["dim"], x["tile_rule"])) else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["list"]: show(points()); ok = True
    elif a == ["selftest"]:
        sys.modules["fit"] = sys.modules["__main__"]              # 測試寫在 fit_test.py，共用這一份，不要再載入一次
        import fit_test; ok = fit_test.main()
    elif a[:1] == ["run"] and (len(a) == 1 or len(a) == 3 and a[1] == "-j"): ok = run(points(), OUT, lib.LOGS, int(a[2]) if a[1:] else 4)
    elif a in (["check"], ["report"]):
        e = check(points(), OUT, lib.LOGS); ok = not e
        print("\n".join(e[:30] + [f"FAIL：{len(e)} 項不符"]) if e else f"PASS：{len(points())} 點由 log 與公式重算都相同")
        if ok and a == ["report"]: report({r["point"]: int(r["cycles"]) for r in read(OUT / "fit.csv")})
    else: sys.exit(__doc__)
    sys.exit(not ok)
