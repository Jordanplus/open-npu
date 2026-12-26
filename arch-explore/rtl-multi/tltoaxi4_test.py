#!/usr/bin/env python3
"""TLToAXI4 寫入回覆修正（patches/tltoaxi4-b-delay.patch，project-plan.md D20）的單元測試。只含一個由 Chipyard 產生的 TLToAXI4，不含其他 RTL。
  tltoaxi4_test.py     用 .work/p4d/onnxim/venv/bin/python 執行，先有 quad16_dp 的 Verilog（build_rtl.sh quad16_dp verilog）。約 2 分鐘，產物放 .work/p5b/tltoaxi4/
1. 窮舉仲裁的全部狀態，條件是匯流排每 P 個 cycles 至少收一次回覆：修正前，寫入回覆可以永遠輪不到；修正後，最多等幾個 cycles。
2. 模擬真的 Verilog（tltoaxi4_test.cc），修正前後用相同的輸入：修正後每次等待都不超過 1. 算出來的上限；資料、讀取的 beat 連續、每筆剛好回覆一次都要對。
negative test：修正前的版本、插進一筆讀取中間的版本、計數停在 6 的版本，各要因為指定的原因 FAIL。"""
import re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
import check_rtl as k

HERE = Path(__file__).resolve().parent
OUT = k.ROOT / ".work/p5b/tltoaxi4"
PERIODS, CYCLES = (1, 2, 4, 8, 16), 20000
FIXED, OLD = (1, 2, 3, 4, 5, 6, 7, 7), (1, 2, 3, 4, 5, 6, 7, 0)
ROWS = []


def row(what, ok, note=""): ROWS.append(ok); print("PASS" if ok else "FAIL", f" {what}{'：' if note else ''}{note}", flush=True)


def longest_wait(after, period):
    """寫入回覆由有效到送出，最多有幾個 cycles 沒有被收走；None 是可以無限久。after[i]：b_delay 是 i 又沒送出時的下一個值。
    狀態：(b_delay, 是否在一筆讀取的中間, 已經幾個 cycles 沒有收)。每個 cycle 由對方任選：有沒有讀取回覆、是不是最後一個 beat、收不收。"""
    done, path = {}, set()
    def go(s):
        if s in done: return done[s]
        if s in path: return None                                  # 繞回走過的狀態：可以永遠重複
        path.add(s); d, mid, idle = s; worst = 0
        for ready in ((True,) if idle == period - 1 else (False, True)):
            for r_valid in ((True,) if mid else (False, True)):    # 一筆讀取的 2 個 beat 之間沒有空檔
                r_wins = r_valid and d != 7 or mid
                if ready and not r_wins: continue                  # 送出了，這個 cycle 不算等待
                for last in ((True, False) if ready and not mid else (True,)):
                    w = go((after[d], (not last) if ready else mid, 0 if ready else idle + 1))
                    if w is None: path.discard(s); return None
                    worst = max(worst, w + 1)
        path.discard(s); done[s] = worst; return worst
    v = [go((0, mid, idle)) for mid in (False, True) for idle in range(period)]
    return None if None in v else max(v)


def build(name, text):
    """name：版本；text：TLToAXI4.sv 的內容。其餘模組用 quad16_dp 產生的。"""
    d = OUT / name; (d / "obj").mkdir(parents=True, exist_ok=True); (d / "TLToAXI4.sv").write_text(text); gen = k.generated("quad16_dp") / "gen-collateral"
    cmd = ["verilator", "--cc", "--exe", "--build", "-j", "2", "-O3", "--assert", "-Wno-fatal", "-Wno-lint", "--timescale", "1ns/1ps", "+define+RANDOMIZE_REG_INIT", "+define+RANDOMIZE_MEM_INIT", "+define+VERILATOR", "--x-assign", "unique", "--x-initial", "unique",
           "--output-split", "10000", "--top-module", "TLToAXI4", "--prefix", "Vdut", "-CFLAGS", "-O1 -std=c++17 -DVTOP=Vdut -DVTOP_H='\"Vdut.h\"'", "-y", str(d), "-y", str(gen), "+libext+.sv+.v", "-Mdir", str(d / "obj"), "-o", str(d / "sim"), str(d / "TLToAXI4.sv"), str(HERE / "tltoaxi4_test.cc")]
    with (d / "build.log").open("w") as f:
        if subprocess.run(cmd, stdout=f, stderr=f).returncode: sys.exit(f"編譯失敗，見 {d / 'build.log'}")
    return d / "sim"


def simulate(name, sim, seed, **p):
    p = {"cycles": CYCLES, "seed": seed, "phase": -1, "writes": 40, "gap": 0, "busy": 0} | p; tag = "_".join(f"{a}{b}" for a, b in p.items())
    r = subprocess.run([str(sim), f"+verilator+seed+{seed}", *(f"+{a}={b}" for a, b in p.items())], capture_output=True, text=True, timeout=900)
    (sim.parent / f"{tag}.log").write_text(r.stdout + r.stderr)
    v = {a: int(b) for a, b in re.findall(r"(\w+)=(\d+)", "".join(re.findall(r"^TB reads=.*", r.stdout, re.M)))}
    e = re.findall(r"TB Error: .*|.*Assertion failed.*", r.stdout + r.stderr)
    return p, v, e or ([] if r.returncode == 0 and v else [f"結束碼 {r.returncode}"])


def main():
    now = (k.generated("quad16_dp") / "gen-collateral/TLToAXI4.sv").read_text(); clean = lambda t: re.sub(r"\s+", " ", re.sub(r"[ \t]*//.*", "", t)).replace("~(&b_delay)", "b_delay != 3'h7")
    expr = re.search(r"(b_delay <= auto_out_b_valid & ~nodeOut_b_ready \? )(.*?)( : 3'h0;)", now)
    def variant(new, old=expr[0]): assert now.count(old) == 1, old; return now.replace(old, new)
    texts = {"fixed": now, "before": variant(f"{expr[1]}b_delay + 3'h1{expr[3]}"), "hold6": variant(f"{expr[1]}(b_delay == 3'h6 ? 3'h6 : b_delay + 3'h1){expr[3]}"),
             "split": variant("wire                r_wins = auto_out_r_valid & ~(&b_delay);", re.search(r"wire\s+r_wins = .*?;", now)[0])}
    row("產生的 Verilog：等不到時計數停在 7", tuple(k.b_delay_next(clean(now))) == FIXED)
    f = k.BEFORE / "quad16_dp/gen-collateral/TLToAXI4.sv"
    if f.exists(): row("這裡用的「修正前」和當時產生的 Verilog 相同（不比註解）", clean(f.read_text()) == clean(texts["before"]))
    # 1. 窮舉
    bound = {p: longest_wait(FIXED, p) for p in PERIODS}
    row("窮舉：修正後，寫入回覆的等待有上限", None not in bound.values(), "，".join(f"每 {p} 個 cycles 收一次時最多 {b} 個" for p, b in bound.items()))
    old = {p: longest_wait(OLD, p) for p in PERIODS}
    row("窮舉：修正前可以永遠輪不到，就算匯流排每個 cycle 都收也一樣", not any(old.values()), "，".join(f"P={p}：{'沒有上限' if w is None else w}" for p, w in old.items()))
    row("窮舉：計數停在 6 時沒有上限", longest_wait((1, 2, 3, 4, 5, 6, 6, 0), 1) is None)
    # 2. 模擬
    with ThreadPoolExecutor(2) as pool: sims = dict(zip(texts, pool.map(lambda x: build(*x), texts.items())))
    steady = [dict(seed=1, busy=1, writes=20, period=p, phase=q) for p in PERIODS for q in range(p) if p < 16 or q % 4 == 0]                 # 一直有讀取在等，固定的節奏
    mixed = [dict(seed=s, period=p, gap=g) for s in (1, 2, 3) for p in PERIODS for g in (0, 5)] + [dict(seed=s, busy=1, period=p) for s in (4, 5) for p in PERIODS]
    with ThreadPoolExecutor(4) as pool: res = {n: list(pool.map(lambda x: simulate(n, sims[n], **x), steady + mixed)) for n in sims}
    over = lambda rs: [(p, v) for p, v, _ in rs if v and not p["gap"] and v["max_b_wait"] > bound[p["period"]]]                                 # gap 不在窮舉的假設內，只看資料
    wrong = lambda rs: [x for *_, e in rs for x in e]
    total = lambda rs, x: sum(v.get(x, 0) for _, v, _ in rs)
    r = res["fixed"]
    row(f"模擬：修正後 {len(r)} 組，資料、beat 連續、每筆剛好回覆一次", not wrong(r), f"讀取 {total(r, 'reads'):,} 筆、寫入 {total(r, 'writes'):,} 筆" + "；".join(wrong(r)[:3]))
    row("模擬：修正後，每次等待都不超過窮舉的上限", not over(r) and all(v for _, v, _ in r), "，".join(f"P={q}：最久 {max(v['max_b_wait'] for p, v, _ in r if p['period'] == q and not p['gap'])}，上限 {bound[q]}" for q in PERIODS))
    b, n = res["before"], len(steady); stuck = [p for p, v, _ in b[:n] if v and v["b_during_traffic"] == 0 and v["max_b_wait"] > CYCLES * 0.9]
    row("模擬：修正前，資料也都正確（只是慢）", not wrong(b), "；".join(wrong(b)[:3]))
    row(f"negative test：修正前要超過上限，而且有固定節奏在 {CYCLES:,} cycles 裡一筆寫入回覆都沒送出", over(b) and stuck, f"{len(over(b))} 組超過，{len(stuck)} 組一筆都沒送出，例如每 {stuck[0]['period'] if stuck else '-'} 個 cycles 收一次")
    row("同樣的節奏，修正後每一組都有送出", all(v and v["b_during_traffic"] > 0 for _, v, _ in r[:n]), f"最少的一組送出 {min(v.get('b_during_traffic', 0) for _, v, _ in r[:n]):,} 筆")
    row("negative test：寫入回覆插進一筆讀取中間", any("中間插入" in x for x in wrong(res["split"])), next(iter(wrong(res["split"])), "沒有抓到"))
    row("negative test：計數停在 6，要超過上限", bool(over(res["hold6"])), f"{len(over(res['hold6']))} 組超過")
    print(f"{'PASS' if all(ROWS) else 'FAIL'}：{len(ROWS)} 項，{ROWS.count(False)} 項不符預期"); return all(ROWS)


if __name__ == "__main__":
    if len(sys.argv) > 1: sys.exit(__doc__)
    sys.exit(not main())
