#!/usr/bin/env python3
"""P5b 的預測：物理下限與資料供應用公式，B、C 用 ONNXim（通道對應與位址都和 RTL 相同，見 onnxim_rtl.py），T 用 P5a 的 RTL 量測值。欄位見 docs/data-structures.md §8.3。

用法（.work/p4d/onnxim/venv/bin/python）：
  predict.py selftest   公式的測試，不模擬
  predict.py small      4 個 16x16 縮小版 → .work/p5b/predict/predictions_q16.csv。只用來找問題，不固定；D 沒有模型值
  predict.py make       步驟 3：64x64 的正式預測 → predictions.csv。步驟 1 沒有開放（run.py 的 OPEN_64），而且 D 的模型值還沒寫，現在一律拒絕
  predict.py freeze     步驟 3：把預測、程式、RTL 清單、模擬器與兩節條件文字的 SHA-256 寫進 frozen.sha256。之後要 commit 並 push 才能量
"""
import json, sys
from fractions import Fraction
from pathlib import Path
sys.dont_write_bytecode = True
import cases, check as c, run

FIELDS = c.KEY + ["array_min_cycles", "dma_min_cycles", "model_cycles", "model", "model_cycles_hash", "supply_bytes_per_cycle", "read_bytes", "write_bytes", "tile", "tile_ok"]
EXTRA = 34                                         # 一筆讀取在記憶體模型以外的延遲。取自試建（README「量測前已經看過的數字」(6)），量到之後只列出實際值，不回頭改預測
HBM2_LATENCY = 25                                  # M2：4 個陣列連續讀取時 HBM2 模型自己的延遲（§3.6「記憶體模型分兩層」）
SMALL = c.W / "predict/predictions_q16.csv"
POINTS = {"quad16_dp": [(a, m) for a in ("A1", "A4", "AI1", "AI4") for m in ("m1_l50", "m1_l100", "m1_l200", "m2")] + [(a, "m2") for a in ("B1", "B4", "C1", "C4", "D2", "D1", "D0")] + [(t, "m1_l50") for t in c.STEP1_T],
          "one64_dp": [(t, "m1_l50") for t in c.STEP4_T] + [("A1", m) for m in c.MEMORIES] + [("B1", "m2"), ("C1", "m2")],
          "quad64_dp": [("A4", m) for m in ("m1_l50", "m1_l100", "m2")] + [(a, "m2") for a in ("B4", "C4", "D2", "D1", "D0")]}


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


def with_model(r):
    """B、C 加上 ONNXim 的 cycle 數：和 RTL 相同的通道，以及原本的雜湊。"""
    if r["case"][0] not in "BC": return r
    import onnxim_rtl as o
    L, got = layout_of(r["config"], r["case"][0]), {}
    for v in ("rtl", "hash"):
        got[v], _, e = o.simulate(L, r["active_arrays"], v, tag="_predict")
        if e: sys.exit(f"{r['config']} {r['case']} {v}：{'；'.join(e)}")
    least = max(r["array_min_cycles"], r["dma_min_cycles"])
    if min(got.values()) < least: sys.exit(f"{r['config']} {r['case']}：模型 {got} 小於下限 {least}")
    return {**r, "model_cycles": got["rtl"], "model": "onnxim", "model_cycles_hash": got["hash"]}


def small():
    rows = [with_model(bounds("quad16_dp", *p)) for p in POINTS["quad16_dp"]]
    SMALL.parent.mkdir(parents=True, exist_ok=True); c.write_csv(SMALL, rows, FIELDS)
    for r in rows: print(f"{r['case']:12} {r['memory']:8} 下限 陣列 {r['array_min_cycles']}、DMA {r['dma_min_cycles']}  模型 {r.get('model_cycles', '-')}（原本的雜湊 {r.get('model_cycles_hash', '-')}）  資料供應 {r.get('supply_bytes_per_cycle', '-')}")
    print(f"{c.rel(SMALL)}：{len(rows)} 列。D2、D1、D0 沒有模型值"); return True


def make():
    if not run.OPEN_64: raise run.Refused("步驟 1 還沒有全部通過，不產生 64x64 的正式預測")
    if (c.HERE / "predictions.csv").exists(): raise run.Refused("predictions.csv 已經固定，不可以覆蓋；要重新固定時另存 predictions2.csv（§8.3）")
    raise run.Refused("D2、D1 的模型值還沒寫：要用語言模型模式、向量單元不花時間、和 RTL 相同的通道與位址，重疊與不重疊各一種 Simulator。寫好才可以固定")


def freeze():
    if not run.OPEN_64: raise run.Refused("步驟 1 還沒有全部通過，不固定預測")
    if (c.ROOT / c.FROZEN).exists(): raise run.Refused("frozen.sha256 已經存在，不可以覆蓋")
    want = {(conf, *p) for conf in ("one64_dp", "quad64_dp") for p in POINTS[conf]}; rows = c.predictions(c.HERE / "predictions.csv")
    if set(rows) != want or any(not r["model_cycles"] for r in rows.values() if r["case"][0] in "BCDT" and r["case"] != "D0"): raise run.Refused("predictions.csv 不完整")
    code = sorted(c.rel(f) for f in c.HERE.rglob("*") if f.suffix in (".py", ".sh", ".sv", ".v", ".scala", ".c", ".cc", ".S", ".ld", ".patch", ".txt"))
    rtl = [f".work/p5b/rtl/{x}.sha256" for x in ("one64_dp", "quad64_dp", "quad64_sp")]
    sims = sorted(c.rel(f) for f in (c.W / "sim").glob("*/sim.json"))        # 模擬器的 SHA-256 記在 sim.json
    names = [c.PREDICTIONS, "arch-explore/rtl-multi/fit.csv", "arch-explore/rtl-multi/fit_ops.csv", *code, *rtl, *sims, *c.SECTIONS]
    (c.ROOT / c.FROZEN).write_text("".join(f"{c.frozen_hash(c.ROOT, n)}  {n}\n" for n in names)); print(f"{c.FROZEN}：{len(names)} 項。commit 並 push 之後才能量"); return True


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
    try: r = with_model(bounds("quad16_dp", "B4", "m2"))
    finally: o.simulate = keep
    same("模型值是 rtl，原本的雜湊另外一欄", (r["model_cycles"], r["model_cycles_hash"]), (20000, 30000))
    if SMALL.exists():
        for case in ("B1", "B4", "C1", "C4"):
            r = c.predictions(SMALL)["quad16_dp", case, "m2"]; same(f"{case} 的 CSV 等於 ONNXim 的 log", [int(r[k]) for k in ("model_cycles", "model_cycles_hash")], [o.lib.parse((o.lib.LOGS / f"{case}_16_{v}_predict.log").read_text())["sim_cycles"] for v in ("rtl", "hash")])
    for f in (make, freeze):
        try: f(); ok.append(False); print("FAIL", f.__name__, "沒有拒絕")
        except run.Refused as e: ok.append(True); print("PASS", f"{f.__name__} 現在會拒絕：{e}")
    return all(ok)


if __name__ == "__main__":
    try: f = {"selftest": selftest, "small": small, "make": make, "freeze": freeze}[sys.argv[1]] if len(sys.argv) == 2 else sys.exit(__doc__)
    except KeyError: sys.exit(__doc__)
    try: sys.exit(not f())
    except run.Refused as e: sys.exit(f"拒絕：{e}")
