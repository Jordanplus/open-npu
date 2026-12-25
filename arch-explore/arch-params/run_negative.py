#!/usr/bin/env python3
"""negative test：故意弄錯，確認校正與檢查抓得到。清單見 project-plan.md §3.4。

用法：.work/p4d/onnxim/venv/bin/python run_negative.py；寫 negative_tests.csv（欄位同 onnxim/negative_tests.csv）。先跑過 calibrate.py。
植入錯誤的項目必須被判 FAIL，對照組必須 PASS；結束碼 0 = 全部符合預期。第一次約 11 分鐘（編譯八個植入錯誤的 Simulator），之後約 10 秒。
正式掃描還沒有跑，所以多陣列、attention 與 ResNet-50 的項目用小案例；「結果 CSV 被改過」用 calibration.csv 與 unchanged.csv。sweep.csv 的同類測試要等掃描後由 check.py 做。
"""
import csv, json, re, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
sys.dont_write_bytecode = True
from p4d import *  # noqa: E402, F403  必須最先 import
import calibrate, holdout  # noqa: E401, E402
from conv_cases import CASES  # noqa: E402

N = lambda x: str(HERE / f"patches/negative/{x}.patch")
BROKEN = {x: [N(x)] for x in ("limit-ignored", "kernel-not-merged", "row-missing", "reload-rows-ignored", "shared-tag-queue", "attention-self-wait", "attention-last-tile-first", "attention-one-sequence")}
rows = []


def record(what, errors, inject=True):
    ok = bool(errors) == inject
    rows.append(dict(injected=what if inject else f"（對照組）{what}", expected="FAIL" if inject else "PASS", checker="FAIL" if errors else "PASS", as_expected="yes" if ok else "NO", reason="；".join(errors[:4])))
    print(("OK    " if ok else "漏抓  " if inject else "誤判  ") + rows[-1]["injected"] + " -> " + (rows[-1]["reason"] or "PASS")[:300], flush=True)


# ---------- 和 RTL 比對：P5a 的 44 點，加上第一次新案例檢驗的 12 點 ----------
def against_rtl(pool, sim=None, tag="", **kw):
    """用弄錯的模型跑 56 點，只看和 RTL 的誤差與加速比（§3.4 的 5%），不看其他檢查。"""
    keys = [(c, d) for c in CASES for d in calibrate.DIMS] + [(c, d) for c in holdout.CASES for d in holdout.DIMS]
    rtl = {(r["case"], int(r["array_dim"])): int(r["T1_cycles"]) for r in calibrate.read(calibrate.RTL / "conv_measurements.csv")}
    rtl |= {(r["case"], int(r["array_dim"])): int(r["t1_cycles"]) for r in calibrate.read(holdout.MEASUREMENTS)}
    got = pool.map(lambda k: conv_cycles(*k, sim=sim, tag=tag, **kw), keys)
    out = judge([calibrate.row("conv", c.name, d, {**r, "errors": []}, rtl[c.name, d], speedup=d == 128) for (c, d), r in zip(keys, got)])
    bad = [r for r in out if r["checker"] != "PASS"]
    worst = max(out, key=lambda r: abs(float(r["error_pct"])))
    return [f"{len(out)} 點中 {len(bad)} 點不符，最大誤差是 {worst['case']} 在 {worst['array_dim']}：{worst['error_pct']}%"] if bad else []


def first_model(pool, sim):
    """修正前的模型要能重現當時固定的 12 個預測。回傳不同的點。"""
    pred = holdout.predictions(current=False)
    got = pool.map(lambda r: conv_cycles(holdout.BY_NAME[r["case"]], int(r["array_dim"]), sim=sim, tag="_reload")["cycles"], pred)
    return [f"{r['case']} 在 {r['array_dim']}：{n}，當時的預測是 {r['cycles']}" for r, n in zip(pred, got) if n != int(r["cycles"])]


def own_checks(dim, sim, name="syn_7x7", **kw):
    """弄錯的 Simulator 有沒有被單次模擬的檢查抓到（指令數、MAC、手算的 cycles、同時進行的指令數）。"""
    return conv_cycles(next(c for c in CASES if c.name == name), dim, sim=sim, tag="_broken", **kw)["errors"]


# ---------- 小案例 ----------
SMALL = {"p4d-tiny": (2, 30, 1), "p4d-short": (100, 60, 2)}      # token 數、KV cache 裡已有的 token、batch。100 個 query 超過 64，一個 head 要切成兩個指令
MATMUL = (512, 1024, 512)


def mini():
    """小的卷積網路：保留 conv1、pool、fc 才能沿用 P4b 產生模型的函式。涵蓋四種執行方式、stride 2 與殘差相加。"""
    l = lambda name, H, k, s, C, M, a, skip=None: dict(name=name, H=H, k=k, s=s, C=C, M=M, a=a, skip=skip)
    return [l("conv1", 224, 7, 2, 3, 64, "in"), l("layer2.0.downsample", 56, 1, 2, 64, 128, "pool"), l("a.conv1", 28, 1, 1, 128, 64, "layer2.0.downsample"),
            l("a.conv2", 28, 3, 1, 64, 64, "a.conv1"), l("a.conv3", 28, 1, 1, 64, 128, "a.conv2", "layer2.0.downsample"), l("b", 28, 1, 2, 128, 2048, "a.conv3")]


@contextmanager
def small_resnet():
    old, resnet.LAYERS = resnet.LAYERS, mini()
    try: yield
    finally: resnet.LAYERS = old


def matmul(p, tag="", cfg=None):
    """512x1024x512 的矩陣乘法加 HBM2。回傳 (log, cfg, 切塊, 執行錯誤)。cfg：送進和 p 不同的設定。"""
    tile, cfg = gemm(*MATMUL, p["dim"], p["spad"], p["acc"], p["arrays"]), cfg or config(p)
    name = "matmul_" + "x".join(map(str, MATMUL))
    log = lib.LOGS / f"p4d/negative/{name}_{name_of(p)}{tag}.log"
    text, err = llm.cached(log, cfg, name, simulator("base"), lambda: lib.run_sim(cfg, name, log, simulator=simulator("base")))
    return text, cfg, tile, err


def matmul_errors(p, run): return check_matmul(run[0], run[3], run[1], p, *MATMUL, run[2])


def design_logs():
    """設計時（還沒有新 patch）的試跑 log。沒有這些 log 時（例如重新 clone）不測，由下面新跑的小案例涵蓋。"""
    read = lambda f: (f.read_text(), json.loads(f.with_suffix(".config.json").read_text()))
    feas, runs = WORK / "feas/logs", WORK / "final/run/logs"
    if not (feas / "tiny_4x64.log").exists(): print("      沒有設計時的試跑 log，略過"); return
    p = {**point(64, 4), "vector": 64}                         # 這兩次試跑的向量單元還沒有調成總寬度相同
    (text, cfg), (text2, cfg2) = read(feas / "mm_4x64.log"), read(feas / "tiny_4x64.log")
    record("設計時的試跑 log，4 個 64x64，矩陣乘法 512x1024x512", check_matmul(text, lib.log_errors(text), cfg, p, *MATMUL, gemm(*MATMUL, 64, 2048, 256, 4), limits=False), inject=False)
    tiny = lambda q: check_layer(text2, lib.log_errors(text2), cfg2, q, "p4d-tiny", tiles_of("p4d-tiny", q, "builtin"), limits=False)[0]
    record("設計時的試跑 log，4 個 64x64，LLM 一層（2 個 token、context 30）", tiny(p), inject=False)
    record("同一個 LLM 的 log，檢查程式的陣列數填成 1", tiny({**p, "arrays": 1}))
    e, n = [], 0
    for f in sorted(runs.glob("*_64_*.log")):
        shape, tile = (tuple(map(int, x.split("x"))) for x in json.loads(f.with_suffix(".models.json").read_text())["models"][0]["name"].split("_")[1:])
        text, cfg = read(f); spad = cfg["core_config"]["core_0"]["spad_size"] * 4
        e += check_matmul(text, lib.log_errors(text), cfg, point(64, 4, spad, 1024 if spad == 8192 else 512), *shape, tile, limits=False); n += 1
    record(f"設計時的試跑 log，4 個 64x64，{n} 個矩陣乘法（兩種容量、內建與搜尋的切塊、兩種 weight 存放方式）", e if n else ["沒有 log"], inject=False)


def small_jobs(pool):
    """正確設定的小案例，全部要 PASS；回傳給後面改錯用。"""
    four, one = point(64, 4, q=6), point(64, spad=2048, acc=256, dma=64, q=6)
    merged = {**four, "merge": 1}
    jobs = {"mm4": lambda: matmul(four), "mm1": lambda: matmul(one), "tiny": lambda: run_layer(four, "p4d-tiny", "builtin"), "split": lambda: run_layer(point(64, q=6), "p4d-short", "builtin"),
            "short4": lambda: run_layer(merged, "p4d-short", "searched_packed"), "start4": lambda: run_layer(point(64, 4, 1024, 512, q=6, merge=1), "p4d-short", "searched_packed"),
            "up4": lambda: run_resnet(four, "upstream"), "fast4": lambda: run_resnet(merged, "fastest"), "fast1": lambda: run_resnet(point(128, q=6, merge=1), "fastest")}
    done = dict(zip(jobs, pool.map(lambda f: f(), jobs.values())))
    record("4 個 64x64、Q = 6，矩陣乘法", matmul_errors(four, done["mm4"]), inject=False)
    record("1 個 64x64、Q = 6，矩陣乘法", matmul_errors(one, done["mm1"]), inject=False)
    for k, what in (("tiny", "4 個 64x64、Q = 6，LLM 一層，內建切塊"), ("split", "1 個 64x64、Q = 6，LLM 一層，100 個 query 切成 64 + 36 列"), ("short4", "4 個 64x64、Q = 6、合併 head，LLM 一層，搜尋的切塊、weight 連續存放"),
                    ("start4", "同上，容量是起點（共 1 MiB／512 KiB）"), ("up4", "4 個 64x64、Q = 6，小的卷積網路，照上游分配"), ("fast4", "4 個 64x64、Q = 6、多列，小的卷積網路，最快分配"), ("fast1", "1 個 128x128、Q = 6、多列，小的卷積網路，最快分配")):
        record(what, done[k][0], inject=False)
    return four, one, done


def changed(path, fields, rows_, edit):
    """改掉一格之後，calibrate.py --check 的比對要抓得到。"""
    table = calibrate.read(path)
    edit(table)
    with tempfile.TemporaryDirectory(dir=WORK) as top:
        f = Path(top) / path.name; write_csv(f, table, fields)
        return [] if calibrate.same(f, rows_, fields) else [f"{path.name} 和由 log 重算的結果不同"]


if __name__ == "__main__":
    lib.stage(); build(BROKEN); lib.write_model(*MATMUL); llm.WORKLOADS.update(SMALL)
    sim = {x: fresh(x, BROKEN[x]) for x in BROKEN}
    with ThreadPoolExecutor(4) as pool:
        print("== 模型弄錯，和 RTL 的 56 點比對")
        record("正確的模型", against_rtl(pool), inject=False)
        record("Q 設成 5", against_rtl(pool, q=5))
        record("Q 設成 7", against_rtl(pool, q=7))
        record("Q 沒有生效（設定是 6，Simulator 算出要等但沒有等）", against_rtl(pool, sim["limit-ignored"], "_ignored"))
        record("RTL 是一列，模型用多列", against_rtl(pool, merge=1))
        record("LoopConv 不合併 kernel 像素", against_rtl(pool, sim["kernel-not-merged"], "_not_merged"))
        record("換 weight 的指令只算自己的像素數（2026-12-26 修正前的模型）", against_rtl(pool, sim["reload-rows-ignored"], "_reload"))
        record("修正前的模型重現第一次檢驗時固定的 12 個預測", first_model(pool, sim["reload-rows-ignored"]), inject=False)
        print("== 單次模擬的檢查")
        c = next(c for c in CASES if c.name == "r50_l4_3x3")
        record("Q 沒有生效：同時進行的指令數", own_checks(128, sim["limit-ignored"], c.name))
        record("LoopConv 不合併 kernel 像素：指令數與 cycles", own_checks(128, sim["kernel-not-merged"]))
        record("少算一列輸出：MAC 數與指令數", own_checks(128, sim["row-missing"], c.name))
        record("運算指令超過 D 列（ONNXim 原本的卷積算法，一個指令最多 D x D 個像素）", conv_cycles(c, 32, mode=None, tag="_native")["errors"])
        p = point(128, spad=65536, acc=32768, dma=1024, stacks=4, q=6)
        text = conv_cycles(c, 128, q=5)["log"].read_text()
        record("Q 應為 6，設成 5：log 印出的 Q", check_limits(parse(text), p))
        print("== 多陣列、attention 與 ResNet-50 的檢查（小案例）")
        c = next(c for c in CASES if c.name == "r50_l3_3x3s2")
        record("4 個 64x64 各算一個卷積，每個陣列的 cycles", conv_cycles(c, 64, arrays=4)["errors"], inject=False)
        record("4 個 64x64 各算一個卷積，一個指令多列，每個陣列的 cycles", conv_cycles(c, 64, merge=1, arrays=4)["errors"], inject=False)
        record("4 個陣列共用一個 tag queue（算得太慢）", conv_cycles(c, 64, sim=sim["shared-tag-queue"], tag="_shared", arrays=4)["errors"])
        for dim, merge in ((64, 0), (64, 1), (128, 0), (128, 1)):
            what = f"attention，{dim}x{dim}，{'合併 head' if merge else '每個 head 一個指令'}：softmax 乘 V 的時間等於公式"
            record(what, attention_gaps(dim, merge), inject=False)
            record(what + "（植入：每塊 weight 都等前一塊算完，也就是 ONNXim 原本的寫法）", attention_gaps(dim, merge, sim["attention-self-wait"], "_self_wait"))
        record("attention：不同序列依序算，前一個算完才開始下一個（ONNXim 原本的排程）", run_layer(point(64, 4, q=6, merge=1), "p4d-short", "builtin", "_one_sequence", sim=sim["attention-one-sequence"])[0])
        x = calibrate.l4(sim["attention-last-tile-first"], "_last_tile_first")["checker"]
        record("attention：兩塊都能送出指令時，繼續選上次那一塊（ONNXim 原本的順序），L4 和 P4b 比較", [] if x == "PASS" else [x])
        design_logs()
        with small_resnet(): four, one, done = small_jobs(pool)
        record("檢查程式的陣列數填錯：4 填成 1", matmul_errors({**four, "arrays": 1}, done["mm4"]))
        record("檢查程式的陣列數填錯：1 填成 4", matmul_errors({**one, "arrays": 4}, done["mm1"]))
        cfg = config(four)
        for i in (1, 2, 3): del cfg["core_config"][f"core_{i}"]["tag_queue_entries"]
        record("4 個陣列只有一個設了 Q", matmul_errors(four, matmul(four, "_one_q", cfg)))
        record("4 個 64x64 的 scratchpad 每個都給整顆晶片的容量（合計 4 倍）", matmul_errors(four, matmul(four, "_spad4x", config({**four, "spad": 8192}))))
        record("4 個 64x64 的 accumulator 合計 4 倍", matmul_errors(four, matmul(four, "_acc4x", config({**four, "acc": 1024}))))
        record("4 個 64x64 的 DMA 寬度合計 4 倍", matmul_errors(four, matmul(four, "_dma4x", config({**four, "dma": 256}))))
        record("4 個 64x64 的向量單元合計 2 倍（ONNXim 預設每個陣列 D 個元素）", run_layer(four, "p4d-tiny", "builtin", "_vector2x", config({**four, "vector": 64}))[0])
        # 改 log：一個陣列的工作搬到另一個，總數不變
        text, cfg, tile, _ = done["mm4"]
        macs = [int(x) for x in re.findall(r"OP core \d+ id \d+ macs (\d+)", text)]
        moved = re.sub(r"(OP core 0 id \d+ macs )\d+", rf"\g<1>{macs[0] // 2}", re.sub(r"(OP core 1 id \d+ macs )\d+", rf"\g<1>{macs[1] + macs[0] - macs[0] // 2}", text))
        record("log：一半的 MAC 由陣列 0 移到陣列 1，總數不變", check_matmul(moved, [], cfg, four, *MATMUL, tile))
        record("log：同時進行的指令數改成 6", check_matmul(re.sub(r"(LIMIT core 3 .*max_in_flight )\d+", r"\g<1>6", text), [], cfg, four, *MATMUL, tile))
        fin = lambda n: re.sub(r"Simulation Finished at \d+ cycle", f"Simulation Finished at {n} cycle", text)
        r = parse(text)["dram"]; least = (r["read_bytes"] + r["write_bytes"]) // 256
        record("log：4 個 64x64 的總時間改成比搬運下限少 1 cycle", check_matmul(fin(least - 1), [], cfg, four, *MATMUL, tile))
        # 期望的切法和實際不同
        split = lambda q: check_layer(done["split"][3].read_text(), [], config(q), q, "p4d-short", tiles_of("p4d-short", q, "builtin"))[0]
        record("attention：實際是每個 head 各自切，期望是合併 head", split(point(64, q=6, merge=1)))
        with small_resnet():
            for alloc, k, what in (("fastest", "up4", "照上游分配的 log，當成最快分配來檢查"), ("upstream", "fast4", "最快分配、多列的 log，當成上游、一列來檢查")):
                record(f"卷積網路：{what}", check_resnet(done[k][3].read_text(), [], config(four), four, alloc, tiles_of_resnet(four, alloc))[0])
    print("== 結果與預測的檔案被改過")
    old, cal = calibrate.collect()
    U, C = (HERE / "unchanged.csv", calibrate.UNCHANGED, old), (HERE / "calibration.csv", calibrate.FIELDS, cal)
    record("calibration.csv、unchanged.csv 沒有改過", changed(*C, lambda t: None) + changed(*U, lambda t: None), inject=False)
    record("calibration.csv：一點的 cycle 數加 1", changed(*C, lambda t: t[0].update(cycles=int(t[0]["cycles"]) + 1)))
    record("calibration.csv：一點的 Q 改成 12", changed(*C, lambda t: t[0].update(tag_queue_entries=12)))
    record("unchanged.csv：設定名稱由 ws128 改成 ws64", changed(*U, lambda t: t[-1].update(key=t[-1]["key"].replace("ws128", "ws64"))))
    with tempfile.TemporaryDirectory(dir=WORK) as top:
        f = Path(top) / "predictions.csv"; holdout.predict([CASES[5]], f)

        def reading():
            try: holdout.predictions(f)
            except SystemExit as e: return [str(e)]
            return []
        record("預測檔沒有改過（用 P5a 量過的案例，不是新案例）", reading(), inject=False)
        f.write_text(f.read_text().replace(",6,", ",7,", 1))
        record("預測檔的 SHA-256 不符", reading())
    write_csv(HERE / "negative_tests.csv", rows, list(rows[0]))
    bad = [r for r in rows if r["as_expected"] != "yes"]
    print(f"{len(rows) - len(bad)}/{len(rows)} 符合預期"); sys.exit(bool(bad))
