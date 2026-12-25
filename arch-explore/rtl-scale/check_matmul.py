#!/usr/bin/env python3
"""用 project-plan.md §3.2 的條件，對照 MatMul 的預測與 RTL 量測。只用標準函式庫，不需要模擬器。

用法：check_matmul.py                 讀 matmul_*.csv，寫 matmul_comparison.csv，逐條印 PASS／FAIL；全部通過結束碼才是 0
      check_matmul.py --negative-test 先用假的「剛好符合預測」的量測確認檢查會 PASS，再逐一改錯，每一個都必須被對應的檢查抓到。不讀正式量測

門檻寫在 §3.2，在量測之前就固定，這裡只是照抄。每一條都分「16x16、32x32」與「64x64、128x128」列出：
P3 已經量過前者（../gemmini/measurements.csv），後者是 P4 沒有 RTL 可對照的部分。
"""
import argparse, copy, csv, hashlib, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
LIMIT_FORMULA, LIMIT_ONNXIM, LIMIT_SPEEDUP, LIMIT_LOAD = 5.0, 10.0, 5.0, 2     # %、%、%、cycles
IN_SCOPE = 64 ** 3                                                            # ONNXim 的 10% 只套用在運算量達到這個大小的案例
KNOWN = ("16x16", "32x32")
ARRAYS = ("16x16", "32x32", "64x64", "128x128")
MON = [("16", "16", "16"), ("32", "32", "32"), ("64", "64", "64"), ("1", "256", "256")]
key = lambda r: (r["array"], r["M"], r["K"], r["N"])
pct = lambda a, b: 100 * (a / b - 1)


def load():
    rd = lambda p: list(csv.DictReader((HERE / p).open()))
    return dict(pred=rd("matmul_predictions.csv"), meas=rd("matmul_measurements.csv"), first=rd("matmul_first_load.csv"), neg=rd("matmul_negative.csv"),
                p3=[r for r in rd("../gemmini/measurements.csv") if r["dataflow"] == "WS"],
                frozen=hashlib.sha256((HERE / "matmul_predictions.csv").read_bytes()).hexdigest() in (HERE / "README.md").read_text())


def evaluate(d):
    """回傳 (檢查結果 [(代號, 範圍, 說明, 錯誤清單)], 對照表)。缺少的量測算錯誤，不會略過。"""
    pred, meas = {key(r): r for r in d["pred"]}, {key(r): r for r in d["meas"]}
    t1 = {k: int(r["t1_cycles"]) for k, r in meas.items() if r["checker"] == "PASS" and r["t1_cycles"]}
    cases = list(dict.fromkeys(k[1:] for k in pred))
    p3 = {(r["array"], *r["case"].split("x")): int(r["T1"]) for r in d["p3"]}
    out, table = [], []
    out.append(("frozen", "全部", "預測的 SHA-256 和 README.md 相同，共 36 個", [] if d["frozen"] and len(pred) == 36 else ["不同，或預測的數量不對"]))
    for scope, arrays in (("16x16、32x32", KNOWN), ("64x64、128x128", ARRAYS[2:])):
        ks = [(a, *c) for a in arrays for c in cases]
        lack = [f"{'x'.join(k[1:])}@{k[0]} 沒有通過結果比對的量測" for k in ks if k not in t1]
        ok = [k for k in ks if k in t1]
        out.append(("function", scope, "每個案例都通過逐元素比對", lack))
        bad = []
        for k in ok:
            if abs(e := pct(int(pred[k]["formula_t1_cycles"]), t1[k])) > LIMIT_FORMULA: bad.append(f"{'x'.join(k[1:])}@{k[0]} {e:+.1f}%")
        out.append(("formula", scope, f"公式的 T1 誤差 {LIMIT_FORMULA:g}% 以內", bad + lack))
        bad = []
        for k in ok:
            if int(k[1]) * int(k[2]) * int(k[3]) >= IN_SCOPE and abs(e := pct(int(pred[k]["onnxim_cycles"]), t1[k])) > LIMIT_ONNXIM: bad.append(f"{'x'.join(k[1:])}@{k[0]} {e:+.1f}%")
        out.append(("onnxim", scope, f"ONNXim 誤差 {LIMIT_ONNXIM:g}% 以內（64x64x64 以上）", bad + lack))
        fl, bad = {key(r): r for r in d["first"]}, []
        for k in [(a, *c) for a in arrays for c in MON]:
            r = fl.get(k)
            if not r or r["checker"] != "PASS": bad.append(f"{'x'.join(k[1:])}@{k[0]} 沒有量測")
            elif abs(x := int(r["first_load_cycles"]) - int(pred[k]["first_load_cycles"])) > LIMIT_LOAD: bad.append(f"{'x'.join(k[1:])}@{k[0]} 差 {x:+d}")
        out.append(("first_load", scope, f"第一次載入 weight 和 D + 15 相差 {LIMIT_LOAD} cycles 以內", bad))
        out.append(("repeat", scope, "兩遍的 cycle 數完全相同", lack + [f"{'x'.join(k[1:])}@{k[0]}" for k in ok if meas[k]["runs_identical"] != "yes"]))
        nt = [r for r in d["neg"] if r["array"] in arrays]
        out.append(("negative", scope, "negative test 都抓得到", [f"{r['array']} {r['injected']}" for r in nt if r["checker"] != "PASS"] + ([] if len(nt) == 4 else [f"應有 4 個，只有 {len(nt)} 個"])))
    for a, b in zip(ARRAYS, ARRAYS[1:]):
        bad = []
        for c in cases:
            x, y = (a, *c), (b, *c)
            if x not in t1 or y not in t1: bad.append(f"{'x'.join(c)} 缺少量測"); continue
            e = pct(int(pred[x]["onnxim_cycles"]) / int(pred[y]["onnxim_cycles"]), t1[x] / t1[y])
            if abs(e) > LIMIT_SPEEDUP: bad.append(f"{'x'.join(c)} {e:+.1f}%")
        out.append(("speedup", f"{a} 換成 {b}", f"ONNXim 的加速比誤差 {LIMIT_SPEEDUP:g}% 以內，9 個案例", bad))
    ks = [(a, *c) for a in KNOWN for c in cases]
    out.append(("capacity", "16x16、32x32", "加大容量後 T1 和 P3 完全相同", [f"{'x'.join(k[1:])}@{k[0]} P3 {p3.get(k)}，現在 {t1.get(k)}" for k in ks if t1.get(k) is None or t1[k] != p3.get(k)]))
    for k, r in pred.items():
        T = t1.get(k); prev = (ARRAYS[ARRAYS.index(k[0]) - 1], *k[1:]) if k[0] != "16x16" else None
        f, o = int(r["formula_t1_cycles"]), int(r["onnxim_cycles"]); row = dict(array=k[0], M=k[1], K=k[2], N=k[3], rtl_t1_cycles=T or "", formula_t1_cycles=f, onnxim_cycles=o)
        row.update(formula_diff_cycles=f - T if T else "", formula_error_pct=f"{pct(f, T):.2f}" if T else "", onnxim_error_pct=f"{pct(o, T):.2f}" if T else "")
        both = T and prev in t1
        row.update(rtl_speedup=f"{t1[prev] / T:.3f}" if both else "", onnxim_speedup=f"{int(pred[prev]['onnxim_cycles']) / o:.3f}" if prev else "",
                   speedup_error_pct=f"{pct(int(pred[prev]['onnxim_cycles']) / o, t1[prev] / T):.2f}" if both else "")
        table.append(row)
    return out, table


def failed(d): return {(c, s) for c, s, _, bad in evaluate(d)[0] if bad}


def negative_test():
    """假量測：T1 = 公式，P3 的 T1 也換成同樣的值。"""
    pred = list(csv.DictReader((HERE / "matmul_predictions.csv").open()))
    d = dict(pred=pred, frozen=True,
             meas=[dict(array=r["array"], M=r["M"], K=r["K"], N=r["N"], t1_cycles=r["formula_t1_cycles"], runs_identical="yes", checker="PASS") for r in pred],
             first=[dict(array=r["array"], M=r["M"], K=r["K"], N=r["N"], first_load_cycles=r["first_load_cycles"], checker="PASS") for r in pred if key(r)[1:] in MON],
             neg=[dict(array=a, injected=i, checker="PASS") for a in ARRAYS for i in "12"],
             p3=[dict(array=r["array"], case=f"{r['M']}x{r['K']}x{r['N']}", T1=r["formula_t1_cycles"]) for r in pred if r["array"] in KNOWN])
    big, small = "64x64、128x128", "16x16、32x32"
    # 假量測等於公式時，ONNXim 固定少 12 cycles，最小的案例加速比本來就會差超過 5%，所以加速比的對照組改用「量測 = ONNXim」
    d2 = copy.deepcopy(d)
    for r, p in zip(d2["meas"], pred): r["t1_cycles"] = p["onnxim_cycles"]
    base, base2 = failed(d), failed(d2)
    ok = not {x for x in base if x[0] != "speedup"} and not {x for x in base2 if x[0] in ("speedup", "onnxim")}
    print(f"{'PASS' if ok else 'FAIL'}  對照組：沒有改錯時檢查會通過")

    def scale(rows, k, f):
        r = next(r for r in rows if key(r) == k); r["t1_cycles"] = str(round(int(r["t1_cycles"]) * f))
    big_case = ("128x128", "128", "1024", "64")
    tests = [
        ("128x128 一個案例的 T1 多 6%", d, lambda x: scale(x["meas"], big_case, 1.06), ("formula", big)),
        ("128x128 一個案例的 T1 少 6%", d, lambda x: scale(x["meas"], big_case, 0.94), ("formula", big)),
        ("16x16 一個案例的 T1 多 6%", d, lambda x: scale(x["meas"], ("16x16", *big_case[1:]), 1.06), ("formula", small)),
        ("64x64 一個大案例的 T1 多 12%", d2, lambda x: scale(x["meas"], ("64x64", *big_case[1:]), 1.12), ("onnxim", big)),
        ("64x64 一個案例的 T1 多 6%", d2, lambda x: scale(x["meas"], ("64x64", *big_case[1:]), 1.06), ("speedup", "32x32 換成 64x64")),
        ("同上，下一級的加速比", d2, lambda x: scale(x["meas"], ("64x64", *big_case[1:]), 1.06), ("speedup", "64x64 換成 128x128")),
        ("第一次載入 weight 多 3 cycles", d, lambda x: x["first"][-1].update(first_load_cycles=str(int(x["first"][-1]["first_load_cycles"]) + 3)), ("first_load", big)),
        ("缺一個 monitor 量測", d, lambda x: x["first"].pop(), ("first_load", big)),
        ("一個案例的結果比對沒過", d, lambda x: x["meas"][-1].update(checker="FAIL", t1_cycles=""), ("function", big)),
        ("缺一個案例", d, lambda x: x["meas"].pop(), ("function", big)),
        ("兩遍的 cycle 數不同", d, lambda x: x["meas"][-1].update(runs_identical="NO"), ("repeat", big)),
        ("一個 negative test 沒抓到錯誤", d, lambda x: x["neg"][-1].update(checker="FAIL"), ("negative", big)),
        ("32x32 的 T1 和 P3 差 1 cycle", d, lambda x: x["p3"][-1].update(T1=str(int(x["p3"][-1]["T1"]) + 1)), ("capacity", small)),
        ("預測在量測後被改過", d, lambda x: x.update(frozen=False), ("frozen", "全部")),
    ]
    for what, src, edit, want in tests:
        x = copy.deepcopy(src); edit(x); got = want in failed(x) and want not in failed(src); ok &= got
        print(f"{'PASS' if got else 'FAIL'}  {what}：{want[0]} 檢查{'有' if got else '沒有'}抓到")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--negative-test", action="store_true")
    if ap.parse_args().negative_test: sys.exit(not negative_test())
    res, table = evaluate(load())
    with (HERE / "matmul_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, table[0], lineterminator="\n"); w.writeheader(); w.writerows(table)
    for _, scope, what, bad in res:
        print(f"{'FAIL' if bad else 'PASS'}  [{scope}] {what}{'：' + '；'.join(bad) if bad else ''}")
    sys.exit(any(bad for *_, bad in res))
