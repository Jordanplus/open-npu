#!/usr/bin/env python3
"""P5b 的預測：物理下限與資料供應用公式，B、C、D2、D1 用 ONNXim（通道對應、位址與讀取先後都和 RTL 相同，見 onnxim_rtl.py），T 用 P5a 的 RTL 量測值。欄位見 docs/data-structures.md §8.3。

用法（.work/p4d/onnxim/venv/bin/python）：
  predict.py selftest   公式的測試，不模擬
  predict.py small      4 個 16x16 縮小版 → .work/p5b/predict/predictions_q16.csv。只用來找問題，不固定；D0 沒有模型值。已經有這個檔就拒絕：公開的 measurements.csv 用的是步驟 1 當時的模型值，步驟 3 改過模型的讀取先後，重跑會不同
  predict.py make       步驟 3：64x64 的正式預測 → predictions.csv，log 在 .work/p5b/predict/formal/，約 1 分鐘。已經有這個檔就拒絕
  predict.py check      不模擬，由 formal/ 的 log 重算，和 predictions.csv 逐 byte 相同
  predict.py rerun      整支重跑一遍，寫到 .work/p5b/predict/rerun/；CSV 要逐 byte 相同，log 除了時間以外要逐行相同
  predict.py compare    不模擬：和 §3.6 寫的試跑值比，並用預測檢查 §3.6 的條件之間有沒有矛盾。只列出，不改條件
  predict.py freeze     步驟 3：把預測與它的 log、程式、ONNXim 的 patch 與 Simulator、ELF、RTL 清單、RTL 模擬器、兩節條件文字的 SHA-256 寫進 frozen.sha256。之後要 commit 並 push 才能量
"""
import json, sys, tempfile
from fractions import Fraction
from pathlib import Path
sys.dont_write_bytecode = True
import cases, check as c, run

FIELDS = c.KEY + ["array_min_cycles", "dma_min_cycles", "model_cycles", "model", "model_cycles_hash", "supply_bytes_per_cycle", "read_bytes", "write_bytes", "tile", "tile_ok"]
EXTRA = 34                                         # 一筆讀取在記憶體模型以外的延遲。取自試建（README「量測前已經看過的數字」(6)），量到之後只列出實際值，不回頭改預測
HBM2_LATENCY = 25                                  # M2：4 個陣列連續讀取時 HBM2 模型自己的延遲（§3.6「記憶體模型分兩層」）
SMALL = c.W / "predict/predictions_q16.csv"
FORMAL = c.HERE / "predictions.csv"
LOGS, RERUN = c.W / "predict/formal", c.W / "predict/rerun"
POINTS = {"quad16_dp": [(a, m) for a in ("A1", "A4", "AI1", "AI4") for m in ("m1_l50", "m1_l100", "m1_l200", "m2")] + [(a, "m2") for a in ("B1", "B4", "C1", "C4", "D2", "D1", "D0")] + [(t, "m1_l50") for t in c.STEP1_T],
          **c.POINTS_64}


def supply(memory, row_bytes):
    """64 × min(1, N ÷ L)，再受 scratchpad 或 accumulator 每 cycle 只能寫一列的限制。"""
    return min(Fraction(row_bytes), 64 * min(Fraction(1), Fraction(c.N_READS, (c.MEMORIES[memory] or HBM2_LATENCY) + EXTRA)))


def layout_of(config, base): return json.loads(c.files_of(config, base)["layout"].read_text())


def tile_fields(L):
    if not L["tiles"]: return {}
    try: ok = all(cases.check_tile(tuple(t), L["dim"]) for t in L["tiles"])
    except ValueError: ok = False
    return dict(tile=";".join("x".join(map(str, t)) for t in L["tiles"]), tile_ok="yes" if ok else "no")


def bounds(config, case, memory):
    """不需要模擬的欄位。"""
    base, active = c.split_case(case); L = layout_of(config, base); dim = L["dim"]
    r = dict(config=config, case=case, memory=memory, active_arrays=active, array_min_cycles=L["array_min_cycles"], dma_min_cycles=L["dma_min_cycles"], **tile_fields(L))
    if base.startswith("T_"): return {**r, "model_cycles": c.p5a_reference(dim)[case], "model": "p5a_rtl"}
    r.update({k: max(a[k] for a in L["arrays"][:active]) for k in ("read_bytes", "write_bytes")})
    if base in c.SUPPLY: r.update(supply_bytes_per_cycle=f"{float(supply(memory, dim * (4 if base == 'AI' else 1))):.2f}", model="formula")
    return r


def with_model(r, logs=None, reuse=False):
    """logs：log 放哪裡，不給時是 onnxim_rtl.py 平常的目錄。reuse：不模擬，由 logs 裡的 log 重算。
    B、C、D2、D1 加上 ONNXim 的 cycle 數：和 RTL 相同的通道，以及原本的雜湊。D 是模型原本的值，不含 S 寫回再讀的 1,024 cycles；§3.6 只在算條件 5 的中點時加，由 check.py 加。"""
    if r["case"][0] not in "BC" and r["case"] not in ("D2", "D1"): return r
    import onnxim_rtl as o
    L, got, keep = layout_of(r["config"], c.split_case(r["case"])[0]), {}, (o.lib.LOGS, o.REUSE)
    for v in ("rtl", "hash"):
        o.lib.LOGS, o.REUSE = logs or keep[0], reuse
        try: got[v], _, e = o.simulate(L, r["active_arrays"], v, tag="_predict")
        finally: o.lib.LOGS, o.REUSE = keep
        if e: raise run.Refused(f"{r['config']} {r['case']} {v}：{'；'.join(e)}")
    least = max(r["array_min_cycles"], r["dma_min_cycles"])
    if min(got.values()) < least: raise run.Refused(f"{r['config']} {r['case']}：模型 {got} 小於下限 {least}")
    return {**r, "model_cycles": got["rtl"], "model": "onnxim", "model_cycles_hash": got["hash"]}


def write(path, configs, logs=None, reuse=False, quiet=False):
    rows = [with_model(bounds(conf, *p), logs, reuse) for conf in configs for p in POINTS[conf]]
    path.parent.mkdir(parents=True, exist_ok=True); c.write_csv(path, rows, FIELDS)
    if quiet: return True
    for r in rows: print(f"{r['config']} {r['case']:12} {r['memory']:8} 下限 陣列 {r['array_min_cycles']}、DMA {r['dma_min_cycles']}  模型 {r.get('model_cycles', '-')}（原本的雜湊 {r.get('model_cycles_hash', '-')}）  資料供應 {r.get('supply_bytes_per_cycle', '-')}")
    print(f"{c.rel(path)}：{len(rows)} 列。D0 沒有模型值"); return True


def small(path=SMALL):
    if path.exists(): raise run.Refused(f"{path.name} 已經存在，不可以覆蓋：公開的 measurements.csv 用的是它的模型值")
    return write(path, ["quad16_dp"])


def make(path=FORMAL, logs=LOGS):
    if path.exists(): raise run.Refused(f"{path.name} 已經存在，不可以覆蓋；要重新固定時另存 predictions2.csv（§8.3）")
    write(path, list(c.POINTS_64), logs)
    if e := c.missing_predictions(path): sys.exit("；".join(e))
    return True


def check(path=FORMAL, logs=LOGS):
    """由 log 與案例的 layout 重算每一格。log 旁邊存的設定、位址、Simulator 也要和現在的相同。"""
    with tempfile.TemporaryDirectory() as d:
        new = Path(d) / "p.csv"; write(new, list(c.POINTS_64), logs, reuse=True, quiet=True); same = new.read_bytes() == path.read_bytes()
    print(f"{'PASS' if same else 'FAIL'}：{c.rel(path)} 和由 {c.rel(logs)} 的 log 重算的{'逐 byte 相同' if same else '不同'}"); return same


def logs_of(d): return sorted(d.glob("*.log"))


def rerun():
    import onnxim_rtl as o
    write(RERUN / "predictions.csv", list(c.POINTS_64), RERUN, quiet=True); names = [[f.name for f in logs_of(d)] for d in (LOGS, RERUN)]
    same = (RERUN / "predictions.csv").read_bytes() == FORMAL.read_bytes(); print("PASS" if same else "FAIL", "重跑的 predictions.csv 逐 byte 相同" if same else "重跑的 predictions.csv 不同")
    diff = [n for n in names[0] if n not in names[1] or o.clean((LOGS / n).read_text()) != o.clean((RERUN / n).read_text())]
    good = names[0] == names[1] and not diff; print("PASS" if good else "FAIL", f"{len(names[0])} 份 log 除了時間以外{'逐行相同' if good else '有不同：' + '、'.join(diff)}"); return same and good


TRIAL = {"B1": 31153, "B4": 33567, "C1": 42305, "C4": 42394, "D2": 37298, "D1": 41198}      # §3.6 工作負載表的 ONNXim 試跑值（原本的雜湊）


def compare(path=FORMAL):
    """只列出，一律回傳 True。「注意」：模型值自己就過不了那一條，或兩條不能同時剛好在門檻上。"""
    p = {k[1]: v for k, v in c.predictions(path).items() if k[2] == "m2"}; m, low = {k: int(p[k]["model_cycles"]) for k in TRIAL}, {k: max(int(p[k][x]) for x in ("array_min_cycles", "dma_min_cycles")) for k in TRIAL}
    print("案例  試跑值  原本的雜湊  和 RTL 相同的通道  判斷用的值 ÷ 試跑值  物理下限  判斷用的值 ÷ 下限")
    for k, t in TRIAL.items(): print(f"{k:4} {t:7} {p[k]['model_cycles_hash']:>8} {m[k]:10} {(m[k] / t - 1) * 100:+13.1f}% {low[k]:12} {m[k] / low[k]:12.3f}")
    S, mid = 1024, (m["D2"] + m["D1"]) / 2 + 1024; top = {k: 1.1 * m[k] for k in TRIAL}
    def row(what, good): print("成立" if good else "注意", what)
    for k in TRIAL: row(f"{k} 的模型值不超過物理下限的 1.10 倍（§3.6 只在步驟 1 的 B、C 用這個倍數，64x64 沒有這一條）：{m[k]}，1.10 倍是 {1.1 * low[k]:.0f}", 10 * m[k] <= 11 * low[k])
    for k in ("B1", "C1", "B4", "C4", "D2"): row(f"條件 3、5：{k} 的上限 {top[k]:.0f} 是物理下限的 {top[k] / low[k]:.3f} 倍；下限那一側 {0.9 * m[k]:.0f} 比物理下限{'低，不可能因為太快而沒過' if .9 * m[k] < low[k] else '高'}", top[k] >= low[k])
    row(f"條件 5 的 D2：中點 {mid:.1f}，10% 的上限 {top['D2']:.1f}，{'中點' if mid < top['D2'] else '10%'} 比較嚴；重疊的模型值加 S 是 {m['D2'] + S}，通過", c.cond5_d2(m["D2"] + S, m["D2"], m["D1"]))
    row(f"條件 5 的 D2：等於不重疊的模型值 {m['D1']}（加 S 是 {m['D1'] + S}）時要沒過", not c.cond5_d2(m["D1"], m["D2"], m["D1"]) and not c.cond5_d2(m["D1"] + S, m["D2"], m["D1"]))
    for x in "BC": row(f"條件 6 的 {x}：模型的 4÷1 是 {m[x + '4'] / m[x + '1']:.4f}，4 個和 1 個都等於模型時通過", c.cond6(m[x + "4"], m[x + "1"], m[x + "4"], m[x + "1"]))
    row(f"條件 7：模型的 D1 ÷ D2 是 {m['D1'] / m['D2']:.4f}（各加 S 是 {(m['D1'] + S) / (m['D2'] + S):.4f}），至少要 {1 + (m['D1'] / m['D2'] - 1) / 2:.4f}", c.cond7(m["D1"], m["D2"], m["D2"], m["D1"]) and c.cond7(m["D1"] + S, m["D2"] + S, m["D2"], m["D1"]))
    for k, v in c.predictions(path).items():
        if v["supply_bytes_per_cycle"] and c.condition_of(*k): row(f"條件 2、4：{k[1]} {k[2]} 預測 {v['supply_bytes_per_cycle']}，至少要 57.6", float(v["supply_bytes_per_cycle"]) >= 57.6)
    # 資料供應剛好 57.6 時，搬運最少要的時間仍要在 B、D 的上限以內，否則條件 2、4 剛好通過就一定過不了條件 3、5
    for k in ("B1", "B4", "D2"): n = int(p[k]["dma_min_cycles"]) / .9; row(f"條件 2、4 對 3、5：每 cycle 57.6 bytes 時 {k} 讀加寫最少 {n:.0f} cycles，上限 {min(top[k], mid) if k == 'D2' else top[k]:.0f}", n <= (min(top[k], mid) if k == "D2" else top[k]))
    fit, ops = (c.read_csv(c.HERE / f) for f in ("fit.csv", "fit_ops.csv")); total = lambda b, x, d, g: c.overall("dp", *((round(m[k] * r), m[k]) for k, r in (("B4", b), ("C4", x), ("D2", d))), g, fit, ops)
    for what, a in (("都等於模型，D2 加 S", (1, 1, 1 + S / m["D2"], 0)), ("B、C 都慢 10%，D2 在中點", (1.1, 1.1, mid / m["D2"], 0))):
        r = total(*a); print(f"只列出  步驟 6：{what}，不計換一次運算的代價，比值 {r['ratio_after']}（{r['result']}）；分母用 D18 的是 {r['ratio_after_d18']}")
    g = next(g for g in range(0, 10**6, 100) if total(1.1, 1.1, mid / m["D2"], g)["result"] == "ask_user"); print(f"只列出  步驟 6：同上，換一次運算的代價到約 {g} cycles 時比值超過 1.10")
    return True


def outside():
    """rtl-multi/ 以外、會影響預測或條件 1 的檔案：ONNXim 的 patch 與設定、共用的程式、P5a 的量測值、正式用的四種 Simulator，以及預測的 log。"""
    import onnxim_rtl as o
    ae = c.HERE.parent; p4b = ae / "onnxim"
    files = [*(f for v in o.VARIANTS.values() for f in v if c.HERE not in f.parents), *(p4b / "patches").glob("*.patch"), o.YAML, p4b / "lib.py", p4b / "tiling.py", p4b / "setup.sh", ae / "rtl-scale/matmul_measurements.csv", *(o.BIN / v / "Simulator" for v in o.VARIANTS), *logs_of(LOGS)]
    return sorted({c.rel(f) for f in files})


def freeze(path=FORMAL, out=None):
    real = out is None; out = out or c.ROOT / c.FROZEN
    if out.exists(): raise run.Refused(f"{out.name} 已經存在，不可以覆蓋")
    want = {(conf, *p) for conf, points in c.POINTS_64.items() for p in points}
    if e := c.missing_predictions(path): raise run.Refused("；".join(e))
    if set(c.predictions(path)) != want: raise run.Refused("predictions.csv 有不該有的點")
    if not check(path): raise run.Refused("predictions.csv 和由 log 重算的不同")
    code = sorted(c.rel(f) for f in c.HERE.rglob("*") if f.suffix in (".py", ".sh", ".sv", ".v", ".scala", ".c", ".cc", ".S", ".ld", ".patch", ".txt"))
    rtl = [f".work/p5b/rtl/{x}.sha256" for x in ("one64_dp", "quad64_dp", "quad64_sp")]
    sims = sorted(c.rel(f) for f in (c.W / "sim").glob("*/sim.json"))        # 模擬器的 SHA-256 記在 sim.json
    need = [n for n in c.must_freeze() if n not in c.SECTIONS]
    names = [*need, *(n for n in (*code, *outside(), *rtl, *sims) if n not in need), *c.SECTIONS]
    out.write_text("".join(f"{c.frozen_hash(c.ROOT, n)}  {n}\n" for n in names)); print(f"{c.rel(out)}：{len(names)} 項。{'commit 並 push 之後才能量' if real else '這是試寫，不是正式的'}"); return True


def selftest():
    ok = []
    def same(what, got, want): ok.append(got == want); print("PASS" if ok[-1] else "FAIL", f"{what}：{got}" + ("" if ok[-1] else f"，應為 {want}"))
    same("資料供應，L_mem = 50、100、200", [round(float(supply(m, 64)), 2) for m in ("m1_l50", "m1_l100", "m1_l200")], [64.0, round(64 * 128 / 134, 2), round(64 * 128 / 234, 2)])
    same("16x16 的 int8 每 cycle 只能寫一列", float(supply("m1_l50", 16)), 16.0); same("M2", float(supply("m2", 64)), 64.0)
    # §3.6 工作負載表的物理下限與搬運量
    for config, case, want in (("one64_dp", "B1", (28672, 30944, 1966080, 14336)), ("one64_dp", "C1", (40960, 31744)), ("quad64_dp", "D2", (32768, 33984)), ("quad64_dp", "A4", (0, 16384))):
        b = bounds(config, case, "m2"); same(f"{config} {case} 的下限與搬運量", tuple(b[k] for k in ("array_min_cycles", "dma_min_cycles", "read_bytes", "write_bytes"))[:len(want)], want)
    same("D2 一個陣列讀加寫", sum(bounds("quad64_dp", "D2", "m2")[k] for k in ("read_bytes", "write_bytes")), 271872 * 8)
    same("64x64 的切塊都符合規則", [bounds("quad64_dp", x, "m2")["tile_ok"] for x in ("B4", "C4", "D2")], ["yes"] * 3)
    same("T 用 P5a 的值", [bounds("one64_dp", t, "m1_l50")["model_cycles"] for t in c.STEP4_T], [273, 728, 2262])
    same("每一個要判斷的 64x64 點都有預測", {x for x in ((conf, case, m) for conf in ("one64_dp", "quad64_dp") for case, m in POINTS[conf]) if c.condition_of(*x)},
         {("one64_dp", t, "m1_l50") for t in c.STEP4_T} | {(conf, a, m) for conf, a in (("one64_dp", "A1"), ("quad64_dp", "A4")) for m in ("m1_l50", "m2")} | {("one64_dp", a, "m2") for a in ("B1", "C1")} | {("quad64_dp", a, "m2") for a in ("B4", "C4", "D2", "D1")})
    # 模型值要取「和 RTL 相同的通道」那一種，原本雜湊的只列出
    import onnxim_rtl as o
    keep = o.simulate; o.simulate = lambda L, n, v, tag: ({"rtl": 20000, "hash": 30000}[v], {}, [])
    try: got = {x: with_model(bounds("quad16_dp", x, "m2")) for x in ("B4", "D2", "D1", "D0")}
    finally: o.simulate = keep
    same("模型值是 rtl，原本的雜湊另外一欄；D0 沒有", [(r.get("model_cycles"), r.get("model_cycles_hash")) for r in got.values()], [(20000, 30000)] * 3 + [(None, None)])
    if SMALL.exists():
        for case in ("B1", "B4", "C1", "C4"):
            r = c.predictions(SMALL)["quad16_dp", case, "m2"]; same(f"{case} 的 CSV 等於 ONNXim 的 log", [int(r[k]) for k in ("model_cycles", "model_cycles_hash")], [o.lib.parse((o.lib.LOGS / f"{case}_16_{v}_predict.log").read_text())["sim_cycles"] for v in ("rtl", "hash")])
    if FORMAL.exists():
        import shutil
        ok.append(check())
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "logs"
            def broken(what, name, old, new):
                shutil.rmtree(t, ignore_errors=True); shutil.copytree(LOGS, t); f = t / name; s = f.read_text(); f.write_text(s.replace(old, new, 1))
                try: bad = old in s and not check(FORMAL, t)
                except run.Refused as e: bad = True; print("  ", e)
                ok.append(bad); print("PASS" if bad else "FAIL", f"{what}，check 要抓到")
            m = c.predictions(FORMAL)["quad64_dp", "B4", "m2"]["model_cycles"]
            broken("log 的 cycle 數被改過", "B4_64_rtl_predict.log", f"Finished at {m} cycle", f"Finished at {int(m) + 1} cycle"); broken("log 沒有跑完", "C1_64_hash_predict.log", "Simulation Finished", "Simulation")
            broken("設定和現在的不同", "D2_64_rtl_predict.config.json", '"tag_queue_entries": 6', '"tag_queue_entries": 12'); broken("位址和現在的不同", "B1_64_rtl_predict.layout.json", '"off": ', '"off": 1'); broken("不是現在的 Simulator", "D1_64_rtl_predict.simulator.json", '"sha256": "', '"sha256": "0')
            f = Path(d) / "frozen.sha256"; freeze(out=f); rows = dict(reversed(l.split("  ", 1)) for l in f.read_text().splitlines())
            same("試寫的固定清單：少了的項目", [n for n in (*c.must_freeze(), *outside()) if n not in rows], []); same("試寫的固定清單：雜湊不對的項目", [n for n, h in rows.items() if c.frozen_hash(c.ROOT, n) != h], [])
            same("試寫的固定清單有 12 份預測的 log、4 種 ONNXim 的 Simulator", [sum(n.startswith(c.rel(LOGS)) for n in rows), sum(n.endswith("/Simulator") for n in rows)], [12, 4])
    # 都給一定會被拒絕的檔，才不會真的產生預測或固定
    for f, path in ((small, c.HERE / "fit.csv"), (make, c.HERE / "fit.csv"), (freeze, SMALL)):
        try: f(path); ok.append(False); print("FAIL", f.__name__, "沒有拒絕")
        except run.Refused as e: ok.append(True); print("PASS", f"{f.__name__} 拒絕：{e}")
    return all(ok)


if __name__ == "__main__":
    try: f = {"selftest": selftest, "small": small, "make": make, "check": check, "rerun": rerun, "compare": compare, "freeze": freeze}[sys.argv[1]] if len(sys.argv) == 2 else sys.exit(__doc__)
    except KeyError: sys.exit(__doc__)
    try: sys.exit(not f())
    except run.Refused as e: sys.exit(f"拒絕：{e}")
