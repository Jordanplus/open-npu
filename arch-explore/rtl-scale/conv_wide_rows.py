#!/usr/bin/env python3
"""確認卷積變慢的原因：同樣的 1x1 卷積，只改變一個運算指令算幾個像素，其他都不變。需要 numpy：用 .work/onnxim/venv/bin/python。

用法：conv_wide_rows.py [-j 平行數，預設 2]   量測並寫 conv_wide_rows.csv；跑過而且 PASS 的 log 會沿用
      conv_wide_rows.py --check              只由現有的 log 重算，確認和 CSV 相同

1x1 卷積的每個像素互不相關，所以 14x14 的影像改成 1x196 給 LoopConv，MAC 數、weight 塊數、佔用的容量都一樣，算出的東西也一樣；
差別只有 LoopConv 一個指令算一列中的最多 D 個像素：原本 14 個，改成最多 128 個。RTL 與量測程式都沒有修改。
如果變慢是因為 tag queue 的筆數有限，時間要降到接近 gemmini_estimate()，而且 tag queue 不會滿；如果是別的原因，時間不會這樣變。
預測用 conv_cases.py 的 tag_limited()，和正式案例相同，沒有調整。
"""
import csv, io, sys
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
import conv_run as cv  # noqa: E402
from conv_cases import BY_NAME, Case, layer_estimate, startup, tag_limited  # noqa: E402

PAIRS = [(BY_NAME[o], Case(n, c, m, 1, 1, 0, 1, w, note)) for o, n, c, m, w, note in (
    ("r50_l3_1x1", "wide_l3_1x1", 1024, 256, 196, "r50_l3_1x1 的 14x14 改成 1x196"),
    ("r50_l4_1x1", "wide_l4_1x1", 2048, 384, 49, "r50_l4_1x1 的 7x7 改成 1x49"))]
DIMS = (64, 128)
OUT = cv.HERE / "conv_wide_rows.csv"


def measure(jobs):
    from conv_data import generate
    for d in DIMS: cv.build_monitor("scale", d)
    for _, c in PAIRS: generate(c, cv.WORK / "data")

    def one(a):
        c, d, t = a
        log = cv.WORK / "logs" / t / f"scale{d}_{c.name}_host.log"
        if not (log.exists() and cv.verdict(old := log.read_text(errors="replace"), c, d) == "PASS" and cv.current(old, c.name, d)): cv.run(c.name, d, t)
        print(cv.verdict(log.read_text(errors="replace"), c, d), c.name, d, t, flush=True)
    with ThreadPoolExecutor(jobs) as ex: list(ex.map(one, [(c, d, t) for d in DIMS for _, c in PAIRS for t in cv.RUNS]))


def rows():
    out = []
    for pair in PAIRS:
        for d in DIMS:
            for c in pair:
                r = cv.read_point(c, d); t = r["T1_cycles"]; p = tag_limited(c, d)
                out.append(dict(case=c.name, array_dim=d, out_rows=c.R, out_cols=c.W, macs=c.macs, T1_cycles=t, tagq_full_cycles=r["tagq_full_cycles"], checker=r["checker"],
                                estimate_with_startup_cycles=layer_estimate(d, c.R, c.W, c.k, c.C, c.M) + startup(d, c.W), tag_queue_limited_cycles=p,
                                limited_error_pct=f"{100 * (p / t - 1):.2f}" if t else "", log=r["log"]))
    return out


if __name__ == "__main__":
    for o, c in PAIRS:
        BY_NAME[c.name] = c
        assert (o.macs, o.C, o.M) == (c.macs, c.C, c.M)
        for d in DIMS: assert not c.problems(d) and c.rows(d) == o.rows(d), (c.name, d)
    if "--check" not in sys.argv: measure(int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 2)
    res = rows()
    f = io.StringIO(); w = csv.DictWriter(f, res[0], lineterminator="\n"); w.writeheader(); w.writerows(res)
    ok = all(r["checker"] == "PASS" for r in res)
    if "--check" in sys.argv: ok &= OUT.read_text() == f.getvalue()
    else: OUT.write_text(f.getvalue())
    print("PASS" if ok else "FAIL", f"{sum(r['checker'] == 'PASS' for r in res)}/{len(res)} 列通過比對與重跑")
    sys.exit(not ok)
