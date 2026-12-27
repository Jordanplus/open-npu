#!/usr/bin/env python3
"""P5b 的 negative test：project-plan.md §3.6、§3.7、§3.9 列的每一種錯誤，checker 都要判 FAIL，而且原因要是預期的那一條。結果寫 negative_tests.csv。

用法（.work/p4d/onnxim/venv/bin/python）：
  negative.py [-j N] [--where mac|modal]    需要 quad16_dp 的模擬器。跑 6 個植入錯誤的 RTL 模擬與 3 個對照，其餘不需要模擬器
  negative.py --quick                       只做不需要模擬器的，印出來，不寫 CSV
  negative.py --quad16 <cha|chb>            第三版 §3.9 步驟 1：4 個 16x16、N = 256，新的 B，只有功能測試。5 個植入錯誤的 RTL 模擬與 2 個對照（B4、AIW）
  negative.py --one64 --where modal         第三版：1 個 64x64，新的 B1，只有功能測試，輸出不含 cycle 數。4 個植入錯誤與 1 個對照。§3.9 沒有要求，需要時才跑
  negative.py --quad64 --where modal        第三版 §3.9 步驟 4：4 個 64x64、雙 port，新的 B4，同樣只有功能測試。5 個植入錯誤與 2 個對照（B4、AS）；步驟 3 通過才准執行（run.py gate）
這三種只換 CSV 裡自己的列，前兩版的列都保留。**要保留第一版的列，就不要執行不加參數的 negative.py**，只想確認時用 --quick。
錯誤分四種來源：程式植入（真的 RTL 模擬，sw/p5b.c 的 inject）、把真的模擬輸出改壞、由 Verilog 改壞（check_rtl.py selftest）、編造的 log 或數字（check_test.py 的產生器）。
產物在 .work/p5b/negative/；第三版的在 quad16-v3-<候選>/、one64-v3/、quad64-v3/；前兩版的 one64/、one64-v2/、quad64-v2/ 與它們在 CSV 的列（「1 個 64x64：」與有「第二版」的）保留，不再產生。M2 自己的 negative test（少推進一次、延遲少算等）在 memory/，不在這裡。
"""
import argparse, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
import cases, check as c, check_test as fake, run

OUT = c.W / "negative"
DP = "quad16_dp"
OLD = ("1 個 64x64：", "1 個 64x64，第二版：", "4 個 64x64，第二版：")        # 前兩版的列都以它開頭，只保留
O64, Q64 = c.NEGATIVE["one64"], c.NEGATIVE["quad64"]
FIELDS = ["injected", "expected", "checker", "as_expected", "reason"]
ROWS = []


def row(what, errors, want=None):
    """want：預期的原因裡要有的字；None 是對照組，要 PASS。"""
    text = "；".join(errors); good = not errors if want is None else want in text
    short = next((e for e in errors if want and want in e), text[:120])      # 只列預期的那一條
    ROWS.append(dict(injected=("（對照組）" if want is None else "") + what, expected="PASS" if want is None else "FAIL", checker="FAIL" if errors else "PASS", as_expected="yes" if good else "NO", reason=short.replace(",", "，")))
    print(("符合預期" if good else "不符預期"), what, "→", ("FAIL：" + short) if errors else "PASS", flush=True)


# ---------- 真的 RTL 模擬 ----------
INJECT = {1: ("漏發一塊", "手算是"), 2: ("陣列 1 用到陣列 0 的 A", "位址和案例清單不同"), 3: ("最後一個陣列沒有工作", "手算是"), 4: ("拿掉 barrier，4 個陣列先後執行", "不是同時工作"),
          5: ("DMA 用 L2 的位址，沒有走別名", "不在 L2 別名"), 6: ("最後一塊輸出由 CPU 寫、留在快取，DRAM 是舊的", "DRAM 的輸出區不對")}
BASE = [(DP, case, "m1_l50", 1) for case in ("B4", "AI4", "D2")]


def simulate(o):
    opts = lambda **k: argparse.Namespace(**{**dict(runs=None, where=o.where, inject=0, mem_inject=0, trace=False, force=False, j=o.j), **k})
    run.run_all(BASE, "measure", opts(runs=OUT / "base"))
    with ThreadPoolExecutor(o.j if o.where == "mac" else len(INJECT)) as pool: list(pool.map(lambda i: run.run_all(BASE[:1], "measure", opts(runs=OUT / f"inject{i}", inject=i)), INJECT))


def real():
    base = {x[1]: OUT / "base/measure" / c.stem(*x) for x in BASE}
    for case, p in base.items(): row(f"{case}，沒有植入錯誤", c.check_run(p)["errors"])
    for i, (what, want) in INJECT.items(): row(f"程式植入：{what}", c.check_run(OUT / f"inject{i}/measure" / c.stem(*BASE[0]), inject=i)["errors"], want)

    def tampered(case, change, name=None, stage="measure"):
        """複製一份真的輸出再改壞。"""
        d = OUT / "tampered" / stage; d.mkdir(parents=True, exist_ok=True); q = d / (name or base[case].name)
        for x in (".log", *run.simulate.EXT):
            Path(f"{q}{x}").unlink(missing_ok=True)
            if Path(f"{base[case]}{x}").exists(): shutil.copy(f"{base[case]}{x}", f"{q}{x}")
        change(q); return c.check_run(q)["errors"]
    keep = c.files_of
    with tempfile.TemporaryDirectory() as d:                             # 期望值改 1 bit
        g = bytearray(keep(DP, "B")["out"].read_bytes()); g[1] ^= 1; (Path(d) / "out").write_bytes(g)
        c.files_of = lambda *a: {**keep(*a), "out": Path(d) / "out"}
        try: row("期望值改 1 bit", c.check_run(base["B4"])["errors"], "值不對")
        finally: c.files_of = keep
    row("搬運量少一個 beat", tampered("B4", lambda q: fake.drop_line(q, ".rd", 1000)), "手算是")
    def latency(q):
        fake.sub(q, ".log", "MEM model=m1 latency=50", "MEM model=m1 latency=100"); fake.sub(q, ".log", "memory=m1_l50", "memory=m1_l100"); fake.sub(q, ".log", "mem_latency=50", "mem_latency=100")
    row("記憶體延遲沒有生效：紀錄都寫 100，實際是 50", tampered("B4", latency, c.stem(DP, "B4", "m1_l100", 1)), "延遲可能沒有生效")
    row("設定名稱被改過：雙 port 的結果改名成單 port", tampered("B4", lambda q: fake.sub(q, ".log", "config=quad16_dp", "config=quad16_sp"), c.stem("quad16_sp", "B4", "m1_l50", 1)) if (c.W / "rtl/quad16_sp.sha256").exists() else ["還沒有 quad16_sp 的 RTL 清單，沒有測"], "rtl 的 SHA-256")
    def leak(q): fake.sub(q, ".log", "stage=measure", "stage=func"); fake.sub(q, ".log", "measure=1", "measure=0")
    row("功能測試的輸出裡有 cycle 數", tampered("B4", leak, stage="func"), "不准出現的行")
    rs = [c.check_run(base["B4"])]; rows, sup = c.measure_rows(rs, {}, OUT / "base")
    with tempfile.TemporaryDirectory() as d:
        t = {"measurements.csv": (rows, c.MEAS)}; f = Path(d) / "measurements.csv"; c.write_csv(f, rows, c.MEAS); row("結果表和 log 相同", c.compare_tables(t, Path(d)))
        c.write_csv(f, [{**rows[0], "cycles": int(rows[0].get("cycles") or 0) - 1}], c.MEAS); row("結果表的 cycle 數被改過", c.compare_tables(t, Path(d)), "的 cycles 是")


# ---------- 不需要模擬器 ----------
def rtl():
    """N、port、通道數、TLToAXI4 的修正由 Verilog 核對，用 check_rtl.py 自己的 negative test。"""
    p = subprocess.run([sys.executable, str(c.HERE / "check_rtl.py"), "selftest"], capture_output=True, text=True); out = p.stdout
    for name in ("N 設成 16，名稱寫 128", "單 port 的 RTL，名稱寫雙 port", "只有一半的記憶體通道", "只有一個 TLToAXI4 沒有修"):
        m = re.search(rf"^PASS {re.escape(name)}：判為 (FAIL.*)$", out, re.M); row(f"RTL：{name}", [m[1]] if m else [], "不符的是")
    row("RTL：沒有改的 quad16_dp", [] if re.search(r"^PASS 沒有改：全部符合$", out, re.M) else [f"check_rtl.py selftest 沒有正常執行：{p.stderr[-200:]}"])


def tiles():
    def bad(t, dim):
        try: cases.check_tile(t, dim); return []
        except ValueError as e: return [str(e)]
    row("切塊 32x256x448，64x64", bad((32, 256, 448), 64)); row("切塊違反 bank 規則：32x512x448，64x64", bad((32, 512, 448), 64), "weight"); row("切塊放不下：32x896x256，64x64", bad((32, 896, 256), 64), "spad")


def frozen():
    """先固定預測、commit、push 才能量，1 個 64x64 還要功能測試全部 PASS，4 個 64x64 還要步驟 3 已通過。用假的 repo 與遠端。"""
    ONE, DP4, keep = c.NAMES[3]["one"], c.NAMES[3]["dp"], (c.RUNS, c.func_errors, c.choice_errors, c.CANDIDATE)
    def ask(a, conf=ONE):
        try: run.gate(conf, "measure", a); return []
        except run.Refused as e: return [f"拒絕執行：{e}"]
    with tempfile.TemporaryDirectory() as d:
        c.RUNS, c.choice_errors, c.CANDIDATE = Path(d) / "runs", lambda root: [], c.CANDIDATE or "cha"      # 選候選另外測（check_test.py）
        try:
            a, git = fake.repo(Path(d)); fake.freeze(a); git("add", "-A"); git("commit", "-qm", "1"); git("push", "-q", "origin", "main"); row("功能測試還沒有做就想量 1 個 64x64", ask(a), "功能測試還沒有全部 PASS")
            row("步驟 3 還沒有結果就想量 4 個 64x64", ask(a, DP4), "步驟 3 還沒有通過")
            c.func_errors = lambda conf: []                              # 下面都當成功能測試已經通過
            row("預測已經 commit 並 push", ask(a)); row("第一版已經結束，還想量", ask(a, "one64_dp"), "第一版的設定，已經結束"); row("第二版已經結束，還想量", ask(a, "quad64_dp_n256"), "第二版的設定，已經結束")
            p = a / c.PREDICTIONS[3]; o = p.read_text(); p.write_text(o + "x"); row("預測檔的 SHA-256 不符", ask(a), "SHA-256 和固定時不同"); p.write_text(o)
            fake.write_predictions(a, 1001); fake.freeze(a); git("commit", "-qam", "2"); row("預測還沒有 push 就想量", ask(a), "還沒有 push")
            def pushed(what, want): git("commit", "-qam", what); git("push", "-q", "origin", "main"); row(what, ask(a), want)
            for what, n in (("固定的清單沒有 RTL", f".work/p5b/rtl/{c.rtl_of(ONE)}.sha256"), ("固定的清單沒有模擬器", c.sim_name(ONE)), ("固定的清單沒有 checker 的程式", c.RTL_MULTI + "check.py"), ("固定的清單沒有測試程式的 ELF", ".work/p5b/elf/o64_pad/C.elf"), ("固定的清單沒有第一版的預測", c.PREDICTIONS[1]), ("固定的清單沒有第二版的預測", c.PREDICTIONS[2]), ("固定的清單沒有第二版的雜湊檔", c.FROZEN[2])):
                fake.freeze(a, skip=n); pushed(what, f"沒有 {n}")
            fake.write_predictions(a, B4=2000); fake.freeze(a); pushed("B4 的比較對象換成新位址的 ONNXim（D23）", "比較對象不對")
            p.write_text(o.splitlines()[0] + "\n"); fake.freeze(a); pushed("預測檔只有標題列", "少了")
            fake.write_predictions(a, skip=(ONE, "B1", "m2")); fake.freeze(a); pushed("預測檔少了要量的 B1", f"{ONE} B1 m2")
            row("現在就想量 64x64", ask(Path(d) / "空的", DP4), "還沒有固定預測")      # 還沒有固定預測的 repo；不看現在的狀態，預測公開之後這一項才不會變
            c.CANDIDATE = None; row("還沒有選候選就想量", ask(a), "還沒有選候選")
        finally: c.RUNS, c.func_errors, c.choice_errors, c.CANDIDATE = keep


def numbers():
    """門檻的判斷：編造的 4 個 16x16 輸出與 64x64 的數字。"""
    keep = c.W, c.RUNS
    with tempfile.TemporaryDirectory() as d:
        c.W, c.RUNS = Path(d), Path(d) / "runs"
        try:
            fake.files(DP, "AI")
            def supply(**k):
                r = c.check_run(fake.fake(DP, "AI4", **k)); s = r["supply"]; v = [x["bytes_per_cycle"] for x in s]
                return r["errors"] or [f"陣列 {x['array']} 只有 {x['bytes_per_cycle']} bytes/cycle（4 個平均 {sum(v) / 4:.1f}）" for x in s if not c.supply_ok(x)]
            row("4 個陣列都是 64 bytes/cycle（編造的 log）", supply())
            row("只有一個陣列不到 57.6，平均仍有過（編造的 log）", supply(slow={2: 1.2}), "陣列 2 只有")
            row("4 個陣列先後開始，共同區間太短（編造的 log）", supply(late=1000), "至少要 12000")
        finally: c.W, c.RUNS = keep
    d2 = lambda x: [] if c.cond5_d2(x, 37298, 41198) else [f"{x} 超過 10% 或中點 40,272"]
    row("D2 等於重疊的模型值加 1,024", d2(38322)); row("D2 等於不重疊的模型值", d2(41198), "中點")


# ---------- 第三版：4 個 16x16 與 64x64 的功能測試 ----------
def big(o, config, name, head, cases_, injects):
    """name：產物放 negative/ 下的哪個目錄。第一個案例沒有植入錯誤與植入錯誤各跑一次，其餘案例只當對照；再把每個案例的期望值各改 1 bit。功能測試沒有 cycle 數，所以不含「拿掉 barrier」（4）。回傳輸出的位置。"""
    base, bad, top = [(config, case, "m1_l50", 1) for case in cases_], {i: INJECT[i] for i in injects}, OUT / name
    opts = lambda name, **k: argparse.Namespace(**{**dict(runs=top / name, where=o.where, inject=0, mem_inject=0, trace=False, force=False, j=o.j), **k})
    run.gate(config, "func")                                             # 先問一次，免得同時問 6 次
    with ThreadPoolExecutor(o.j if o.where == "mac" else 8) as pool:
        list(pool.map(lambda f: f(), [lambda: run.run_all(base, "func", opts("base"))] + [lambda i=i: run.run_all(base[:1], "func", opts(f"inject{i}", inject=i)) for i in bad]))
    at = lambda name, x: top / name / "func" / c.stem(*x)
    for x in base: row(f"{head}{x[1]}，沒有植入錯誤", c.check_run(at("base", x))["errors"])
    for i, (what, want) in bad.items(): row(f"{head}程式植入：{what}", c.check_run(at(f"inject{i}", base[0]), inject=i)["errors"], want)
    keep = c.files_of
    for x in base:
        with tempfile.TemporaryDirectory() as d:
            g = bytearray(keep(config, c.split_case(x[1])[0])["out"].read_bytes()); g[1] ^= 1; (Path(d) / "out").write_bytes(g)
            c.files_of = lambda *a: {**keep(*a), "out": Path(d) / "out"}
            try: row(f"{head}{x[1]} 的期望值改 1 bit", c.check_run(at("base", x))["errors"], "值不對")
            finally: c.files_of = keep
    return at, base


def one64(o):
    at, base = big(o, c.NAMES[3]["one"], "one64-v3", O64, ("B1",), (1, 3, 5, 6))      # 2、4 要有 4 個陣列
    # 把一份真的輸出加上編造的 cycle 數，再走一次存檔的流程：要整份刪掉
    src, p = at("base", base[0]), at("leak", base[0]); lines = Path(f"{src}.log").read_text().splitlines()
    with tempfile.TemporaryDirectory() as d:
        f = {x: Path(d) / f"o{x}" for x in (".rd", ".wr", ".dram")}
        for x, y in f.items(): shutil.copy(f"{src}{x}", y)
        run.store(p, lines[0], dict(files=f, lines=[l.replace("start=-", "start=1") for l in lines[1:-1]], rc=0), "func")
    left = sorted(x.name for x in p.parent.iterdir()); gone = left == [f"{p.name}.log"] and Path(f"{p}.log").read_text().splitlines() == [lines[0], "P5B-END rc=97"]
    row(f"{O64}功能測試的輸出裡有 cycle 數（編造的），整份刪掉", c.check_run(p)["errors"] if gone else [f"沒有刪掉：{left}"], "結束碼是 97")


def quad64(o): big(o, c.NAMES[3]["dp"], "quad64-v3", Q64, ("B4", "AS"), (1, 2, 3, 5, 6))
def quad16(o): big(o, f"quad16_dp_n256_{o.quad16}", f"quad16-v3-{o.quad16}", c.NEGATIVE[o.quad16], ("B4", "AIW"), (1, 2, 3, 5, 6))


def save(part):
    """這次跑的列換掉舊的，其他部分的列照舊，順序不變；新的部分接在最後。part：列的開頭，或空字串（4 個 16x16 與不需要模擬器的）。"""
    f = c.HERE / "negative_tests.csv"; old = c.read_csv(f) if f.exists() else []
    parts = ("", *OLD, *c.NEGATIVE.values())
    of = lambda r: next((p for p in parts[1:] if r["injected"].removeprefix("（對照組）").startswith(p)), "")
    c.write_csv(f, [r for p in parts for r in (ROWS if p == part else old) if of(r) == p], FIELDS)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--one64", action="store_true"); ap.add_argument("--quad64", action="store_true"); ap.add_argument("--quad16", choices=c.CANDIDATES); ap.add_argument("-j", type=int, default=4, choices=range(1, 5)); ap.add_argument("--where", choices=["mac", "modal"], default="mac"); ap.add_argument("--quick", action="store_true"); o = ap.parse_args()
    if o.one64 or o.quad64 or o.quad16:
        try: (one64 if o.one64 else quad64 if o.quad64 else quad16)(o)
        except run.Refused as e: sys.exit(f"拒絕：{e}")
    else:
        if not o.quick: simulate(o); real()
        for f in (rtl, tiles, frozen, numbers): f()
    if not o.quick: save(O64 if o.one64 else Q64 if o.quad64 else c.NEGATIVE[o.quad16] if o.quad16 else "")
    bad = sum(r["as_expected"] != "yes" for r in ROWS); print(f"{'PASS' if not bad else 'FAIL'}：{len(ROWS)} 項，{bad} 項不符預期"); return bad


if __name__ == "__main__": sys.exit(bool(main()))
