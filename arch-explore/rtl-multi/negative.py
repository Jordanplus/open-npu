#!/usr/bin/env python3
"""P5b 的 negative test：project-plan.md §3.6 列的每一種錯誤，checker 都要判 FAIL，而且原因要是預期的那一條。結果寫 negative_tests.csv。

用法（.work/p4d/onnxim/venv/bin/python）：
  negative.py [-j N] [--where mac|modal]    需要 quad16_dp 的模擬器。跑 6 個植入錯誤的 RTL 模擬與 3 個對照，其餘不需要模擬器
  negative.py --quick                       只做不需要模擬器的，印出來，不寫 CSV
錯誤分四種來源：程式植入（真的 RTL 模擬，sw/p5b.c 的 inject）、把真的模擬輸出改壞、由 Verilog 改壞（check_rtl.py selftest）、編造的 log 或數字（check_test.py 的產生器）。
產物在 .work/p5b/negative/。M2 自己的 negative test（少推進一次、延遲少算等）在 memory/，不在這裡。
"""
import argparse, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
import cases, check as c, check_test as fake, run

OUT = c.W / "negative"
DP = "quad16_dp"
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
    """N、port、通道數由 Verilog 核對，用 check_rtl.py 自己的 negative test。"""
    p = subprocess.run([sys.executable, str(c.HERE / "check_rtl.py"), "selftest"], capture_output=True, text=True); out = p.stdout
    for name in ("N 設成 16，名稱寫 128", "單 port 的 RTL，名稱寫雙 port", "只有一半的記憶體通道"):
        m = re.search(rf"^PASS {re.escape(name)}：判為 (FAIL.*)$", out, re.M); row(f"RTL：{name}", [m[1]] if m else [], "不符的是")
    row("RTL：沒有改的 quad16_dp", [] if re.search(r"^PASS 沒有改：全部符合$", out, re.M) else [f"check_rtl.py selftest 沒有正常執行：{p.stderr[-200:]}"])


def tiles():
    def bad(t, dim):
        try: cases.check_tile(t, dim); return []
        except ValueError as e: return [str(e)]
    row("切塊 32x256x448，64x64", bad((32, 256, 448), 64)); row("切塊違反 bank 規則：32x512x448，64x64", bad((32, 512, 448), 64), "weight"); row("切塊放不下：32x896x256，64x64", bad((32, 896, 256), 64), "spad")


def frozen():
    """先固定預測、commit、push 才能量。用假的 repo 與遠端，把 64x64 的限制當成已經開放。"""
    def ask(a):
        try: run.gate("quad64_dp", "measure", a, open64=True); return []
        except run.Refused as e: return [f"拒絕執行：{e}"]
    with tempfile.TemporaryDirectory() as d:
        a, git = fake.repo(Path(d)); fake.freeze(a); git("add", "-A"); git("commit", "-qm", "1"); git("push", "-q", "origin", "main"); row("預測已經 commit 並 push", ask(a))
        p = a / c.PREDICTIONS; o = p.read_text(); p.write_text(o + "x"); row("預測檔的 SHA-256 不符", ask(a), "SHA-256 和固定時不同"); p.write_text(o)
        p.write_text(o + "y"); fake.freeze(a); git("commit", "-qam", "2"); row("預測還沒有 push 就想量", ask(a), "還沒有 push")
    try: run.gate("quad64_dp", "measure"); e = []
    except run.Refused as x: e = [f"拒絕執行：{x}"]
    row("現在就想量 64x64", e, "拒絕執行")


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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("-j", type=int, default=4, choices=range(1, 5)); ap.add_argument("--where", choices=["mac", "modal"], default="mac"); ap.add_argument("--quick", action="store_true"); o = ap.parse_args()
    if not o.quick: simulate(o); real()
    for f in (rtl, tiles, frozen, numbers): f()
    if not o.quick: c.write_csv(c.HERE / "negative_tests.csv", ROWS, FIELDS)
    bad = sum(r["as_expected"] != "yes" for r in ROWS); print(f"{'PASS' if not bad else 'FAIL'}：{len(ROWS)} 項，{bad} 項不符預期"); return bad


if __name__ == "__main__": sys.exit(bool(main()))
