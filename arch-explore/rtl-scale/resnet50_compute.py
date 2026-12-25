#!/usr/bin/env python3
"""用量測前就固定的受限公式（conv_cases.py 的 tag_limited()）重算整個 ResNet-50 只算運算的時間，並更新 README.md 標記之間的表格。只用標準函式庫。

用法：resnet50_compute.py           寫 resnet50_compute.csv 與 README.md 的表格
      resnet50_compute.py --check   只檢查兩者和程式、量測結果一致，不一致結束碼 1
整個模型有兩種算法：53 個卷積層全部交給 LoopConv，以及照上游 ResNet-50 程式的分配（見 upstream()）。
「只算運算」：不含等資料，不算切塊，也不算每一層的啟動時間（另列一欄）。這和 onnxim/resnet.py 的 gemmini_estimate()、onnxim/resnet50_ops.csv 的 array_min_cycles 相同。

每次執行都先檢查：
  1. 把受限改成不受限（同時進行的指令數不設上限），53 個卷積層逐層都等於 conv_cases.py 的單層公式，加上 fc 等於已 commit 的 gemmini_estimate()；
     仍然受限時必須不相等，證明這項檢查分得出兩者
  2. 44 個案例的受限公式等於 conv_predictions.csv 量測前寫下的欄位（SHA-256 也要相同）
  3. 44 個案例的 RTL 都不比受限公式快
  4. 照上游的分配：33 層用矩陣乘法、2 層逐列用矩陣乘法、18 層用 LoopConv；用矩陣乘法的 35 層不受上限影響
"""
import csv, io, re, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "onnxim"))
import conv_run  # noqa: E402
from conv_cases import BY_NAME, CASES, DIMS, Case, layer_estimate, startup, tag_limited, up  # noqa: E402
from resnet import FC_IN, FC_OUT, LAYERS, gemmini_estimate, out_of  # noqa: E402

OUT, NO_LIMIT = HERE / "resnet50_compute.csv", 10 ** 9
BASE = "ws{}_c1_hbm2x1_dma256_sp8192_acc1024"                     # ONNXim 的基準設定；陣列最少需要的 cycles 和記憶體設定無關
rd = lambda p: list(csv.DictReader((HERE / p).open()))
case_of = lambda l: Case(l["name"], l["C"], l["M"], l["k"], l["s"], l["k"] // 2, l["H"], l["H"])
fc = lambda d: up(FC_IN, d) * up(FC_OUT, d) * d                   # 1x2048x1000 的矩陣乘法，每塊 weight 至少 D cycles，不受限
limited = lambda c, d, n=5: tag_limited(c, d, n) - startup(d, c.W)       # 不含啟動時間

PER_ROW = ("layer2.0.downsample", "layer3.0.downsample")              # resnet50.c 的 conv_15、conv_28


def upstream(l, d, n=5):
    """上游 ResNet-50 程式（gemmini-rocc-tests 7c540b3 的 imagenet/resnet50.c，預設的 conv = true）怎麼執行這一層，回傳（做法, cycles）。
    stride 1 的 1x1 呼叫 tiled_matmul_nn_auto：LoopMatmul.scala 最內層的迴圈是 i，同一塊 weight 連續算完全部像素，一個指令最多 D 個，等於把影像排成一長列。
    conv_15、conv_28 呼叫 tiled_conv_downsample：每列輸出各呼叫一次 tiled_matmul_auto，每列都重新載入 weight。其餘呼叫 tiled_conv_auto，也就是 LoopConv。"""
    c = case_of(l)
    row = lambda pixels: limited(Case(c.name, c.C, c.M, 1, 1, 0, 1, pixels), d, n)
    if c.k == c.s == 1: return "matmul", row(c.R * c.W)
    if c.name in PER_ROW: return "matmul_per_row", c.R * row(c.W)
    return "loopconv", limited(c, d, n)


def basis(c):
    """這一層有沒有 RTL：運算指令只由 kernel、輸入與輸出 channel、輸出的列數與寬度決定。"""
    same = lambda *k: next((x.name for x in CASES if all(getattr(x, a) == getattr(c, a) for a in k)), None)
    if n := same("k", "C", "M", "R", "W"): return "full", n
    if n := same("k", "C", "W"): return "cropped", n
    return "formula_only", ""


def checks():
    pred, meas = conv_run.predictions(), {(r["case"], int(r["array_dim"])): r for r in rd("conv_measurements.csv")}
    for d in DIMS:
        for l in LAYERS:
            c = case_of(l)
            assert c.R == c.W == out_of(l), l["name"]
            assert limited(c, d, NO_LIMIT) == layer_estimate(d, c.R, c.W, c.k, c.C, c.M), (l["name"], d)
        assert sum(limited(case_of(l), d, NO_LIMIT) for l in LAYERS) + fc(d) == gemmini_estimate(d), d
        assert sum(limited(case_of(l), d) for l in LAYERS) + fc(d) > gemmini_estimate(d), d
    for d in DIMS:
        how = [upstream(l, d)[0] for l in LAYERS]
        assert [how.count(k) for k in ("matmul", "matmul_per_row", "loopconv")] == [33, 2, 18]
        assert all(upstream(l, d) == upstream(l, d, NO_LIMIT) for l, h in zip(LAYERS, how) if h != "loopconv"), d
    for c in CASES:
        for d in DIMS:
            assert tag_limited(c, d) == int(pred[c.name, d]["tag_queue_limited_cycles"]), (c.name, d)
            assert meas[c.name, d]["checker"] == "PASS" and int(meas[c.name, d]["T1_cycles"]) >= tag_limited(c, d), (c.name, d)
    return pred, meas


def rows():
    ops = {(r["workload"], r["config"], r["op"]): int(r["array_min_cycles"]) for r in rd("../onnxim/resnet50_ops.csv")}
    out = []
    for d in DIMS:
        nx = lambda op: {f"onnxim_{k}_cycles": ops[w, BASE.format(d), op] for k, w in (("native", "resnet50"), ("flat", "resnet50-flat"))}
        for l in LAYERS:
            c = case_of(l); b, n = basis(c); how, up_ = upstream(l, d)
            out.append(dict(op=l["name"], array_dim=d, kernel=c.k, C=c.C, M=c.M, out_rows=c.R, out_cols=c.W, gemmini_estimate_cycles=limited(c, d, NO_LIMIT), tag_queue_limited_cycles=limited(c, d), upstream_call=how, upstream_cycles=up_,
                            startup_cycles=startup(d, c.W), **nx(l["name"]), rtl_basis=b, rtl_case=n))
        out.append(dict(op="fc", array_dim=d, kernel="", C=FC_IN, M=FC_OUT, out_rows=1, out_cols=1, gemmini_estimate_cycles=fc(d), tag_queue_limited_cycles=fc(d), upstream_call="matmul", upstream_cycles=fc(d), startup_cycles=4 + 2 * d + 25,
                        **nx("fc"), rtl_basis="matmul_formula", rtl_case=""))
    return out


# ---------- README 的表格 ----------
T = {}
k_ = lambda x: f"{x / 1e3:,.0f}"
err = lambda a, b: f"{100 * (a / b - 1):+.1f}%"


def table(name, head, body):
    T[name] = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, b)) + " |" for b in body])


def tables(pred, meas, res):
    arr = [f"{d}x{d}" for d in DIMS]
    cmp = {(r["array"], r["M"], r["K"], r["N"]): r for r in rd("matmul_comparison.csv")}
    body = []
    for k in dict.fromkeys(k[1:] for k in cmp):
        q = [cmp[a, *k] for a in arr]
        body.append(["x".join(k)] + [f"{r['rtl_t1_cycles']}（{float(r['formula_error_pct']):+.1f}%）" for r in q] + [f"{float(q[i]['rtl_speedup']):.2f}／{float(q[i]['onnxim_speedup']):.2f}" for i in (1, 2, 3)])
    table("matmul", ["案例 MxKxN"] + arr + ["16 換 32", "32 換 64", "64 換 128"], body)

    T1 = lambda c, d: int(meas[c.name, d]["T1_cycles"])
    p = lambda c, d, k: int(pred[c.name, d][k])
    body = []
    for c in CASES:
        for d in DIMS:
            t, m = T1(c, d), meas[c.name, d]
            body.append([c.name, f"{c.R}x{c.W}", f"{d}x{d}", f"{t:,}", err(p(c, d, "gemmini_estimate_cycles"), t), m["estimate_check"], err(tag_limited(c, d), t), f"{100 * int(m['tagq_full_cycles']) / t:.0f}%", m["split_requests"]])
    table("conv", ["案例", "輸出", "陣列", "RTL T1", "gemmini_estimate 誤差", "10% 以內", "受限公式誤差", "tag queue 滿的時間", "指令來不及送到的次數"], body)

    sp = lambda f, c: f"{f(c, 64) / f(c, 128):.2f}"
    table("convspeed", ["案例", "輸出寬度", "RTL", "受限公式", "gemmini_estimate", "ONNXim，逐一載入 kernel 位置", "ONNXim，攤平 kernel"],
          [[c.name, c.W, sp(T1, c), sp(tag_limited, c)] + [sp(lambda c, d: p(c, d, k), c) for k in ("gemmini_estimate_cycles", "onnxim_native_cycles", "onnxim_flat_cycles")] for c in CASES])

    e = {(c.name, d): 100 * (tag_limited(c, d) / T1(c, d) - 1) for c in CASES for d in DIMS}
    full = {k: int(meas[k]["tagq_full_cycles"]) for k in e}
    est0 = {(c.name, d): 100 * (p(c, d, "estimate_with_startup_cycles") / T1(c, d) - 1) for c in CASES for d in DIMS}
    fails = [k for k in e if meas[k]["estimate_check"] == "FAIL"]
    worst = lambda n: max(abs(100 * (tag_limited(c, d, n) / T1(c, d) - 1)) for c in CASES for d in DIMS)
    T["convcause"] = "\n".join([
        f"- 受限公式對 44 個點的誤差是 {min(e.values()):.1f}%～{max(e.values()):.1f}%，全部是公式偏短。公式假設同時進行 5 個指令；改成 4 個或 6 個，最大誤差變成 {worst(4):.0f}% 與 {worst(6):.0f}%，和 RTL 相符的只有 5 個。",
        f"- 沒有通過 10% 條件的 {len(fails)} 個點，tag queue 滿的時間都佔 {min(100 * full[k] / int(meas[k]['T1_cycles']) for k in fails):.0f}% 以上。",
        f"- 反例：tag queue 從來沒滿的 {sum(v == 0 for v in full.values())} 個點，`gemmini_estimate()` 只要補上啟動時間，誤差就在 {max(abs(est0[k]) for k in full if full[k] == 0):.1f}% 以內。",
        f"- tag queue 滿不代表一定變慢：`r50_l3_down` 在 32x32 有 {100 * full['r50_l3_down', 32] / int(meas['r50_l3_down', 32]['T1_cycles']):.0f}% 的時間是滿的，補上啟動時間後只差 {abs(est0['r50_l3_down', 32]):.1f}%。要看的是陣列有沒有因此空著。"])

    wide = rd("conv_wide_rows.csv")
    assert all(r["checker"] == "PASS" for r in wide)
    body = []
    for a, b in zip(wide[::2], wide[1::2]):          # (原本, 改成一長列)
        assert a["macs"] == b["macs"] and a["array_dim"] == b["array_dim"]
        x, y = int(a["T1_cycles"]), int(b["T1_cycles"])
        body.append([a["case"], f"{a['array_dim']}x{a['array_dim']}", f"{a['out_rows']}x{a['out_cols']}：{x:,}（{100 * int(a['tagq_full_cycles']) / x:.0f}%）", f"{b['out_rows']}x{b['out_cols']}：{y:,}（{100 * int(b['tagq_full_cycles']) / y:.0f}%）",
                     f"{x / y:.2f}", f"{int(b['tag_queue_limited_cycles']):,}（{float(b['limited_error_pct']):+.1f}%）"])
    table("wide", ["案例", "陣列", "原本的 T1（tag queue 滿的時間）", "改成一長列", "快幾倍", "受限公式對改後的預測"], body)

    s = lambda d, k, f=lambda r: True: sum(r[k] for r in res if r["array_dim"] == d and f(r))
    # 1x1 的層全部改成一長列，包含 stride 2 的 3 層
    flat1 = {d: sum(limited(Case(c.name, c.C, c.M, 1, 1, 0, 1, c.R * c.W), d) if c.k == 1 else limited(c, d) for c in map(case_of, LAYERS)) + fc(d) for d in DIMS}
    up_free = {d: sum(upstream(l, d, NO_LIMIT)[1] for l in LAYERS) + fc(d) for d in DIMS}
    ways = [("**照上游 ResNet-50 程式的做法**", lambda d: s(d, "upstream_cycles")), ("同上，假設沒有同時進行的指令數上限", lambda d: up_free[d]), ("`gemmini_estimate()`，P4b 用的：卷積全部用 LoopConv，沒有上限", lambda d: s(d, "gemmini_estimate_cycles")), ("卷積全部用 LoopConv，有上限（受限公式）", lambda d: s(d, "tag_queue_limited_cycles")),
            ("同上，加上每層的啟動時間", lambda d: s(d, "tag_queue_limited_cycles") + s(d, "startup_cycles")), ("受限公式，1x1 的層全部改成一長列（含 stride 2）", lambda d: flat1[d]),
            ("ONNXim，逐一載入 kernel 位置", lambda d: s(d, "onnxim_native_cycles")), ("ONNXim，攤平 kernel", lambda d: s(d, "onnxim_flat_cycles"))]
    table("resnet", ["整個 ResNet-50，只算運算（千 cycles）"] + arr + ["64 換 128 快幾倍"], [[n] + [k_(f(d)) for d in DIMS] + [f"{f(64) / f(128):.2f}"] for n, f in ways])
    name = {"full": "RTL 量過完整的一層", "cropped": "RTL 量過 kernel、輸入 channel、寬度相同，但列數或輸出 channel 不同的一層", "formula_only": "只有公式", "matmul_formula": "fc：矩陣乘法的公式"}
    table("resbasis", ["依據", "層數", "佔 64x64 的時間", "佔 128x128 的時間", "128x128：受限 ÷ `gemmini_estimate()`"],
          [[n, sum(r["rtl_basis"] == b for r in res if r["array_dim"] == 128)] + [f"{100 * s(d, 'tag_queue_limited_cycles', lambda r: r['rtl_basis'] == b) / s(d, 'tag_queue_limited_cycles'):.0f}%" for d in (64, 128)]
           + [f"{s(128, 'tag_queue_limited_cycles', lambda r: r['rtl_basis'] == b) / s(128, 'gemmini_estimate_cycles', lambda r: r['rtl_basis'] == b):.2f}"] for b, n in name.items()])

    # 照上游的做法，時間花在哪些層
    kinds = [("7x7 與 3x3", "LoopConv", lambda r: r["kernel"] in (3, 7)), ("1x1，stride 2（layer4 的 downsample）", "LoopConv", lambda r: r["kernel"] == 1 and r["upstream_call"] == "loopconv"),
             ("1x1，stride 2（layer2、layer3 的 downsample）", "每列輸出一次矩陣乘法", lambda r: r["upstream_call"] == "matmul_per_row"), ("1x1，stride 1", "矩陣乘法", lambda r: r["kernel"] == 1 and r["upstream_call"] == "matmul"),
             ("fc", "矩陣乘法", lambda r: r["op"] == "fc")]
    assert sum(sum(map(f, res)) for _, _, f in kinds) == len(res)
    assert all(r["rtl_basis"] in ("full", "cropped") for r in res if r["kernel"] in (3, 7))
    free = {(l["name"], d): upstream(l, d, NO_LIMIT)[1] for l in LAYERS for d in DIMS} | {("fc", d): fc(d) for d in DIMS}
    table("resupstream", ["層", "上游的做法", "層數", "64x64（千 cycles）", "128x128（千 cycles）", "佔 128x128 的時間", "128x128，假設沒有上限（千 cycles）"],
          [[n, h, sum(f(r) for r in res if r["array_dim"] == 128), k_(s(64, "upstream_cycles", f)), k_(s(128, "upstream_cycles", f)), f"{100 * s(128, 'upstream_cycles', f) / s(128, 'upstream_cycles'):.0f}%",
            k_(sum(free[r["op"], 128] for r in res if r["array_dim"] == 128 and f(r)))] for n, h, f in kinds])


if __name__ == "__main__":
    pred, meas = checks()
    print("PASS  不受限時逐層與合計都等於 gemmini_estimate()；44 個案例等於量測前固定的欄位；RTL 都不比受限公式快")
    res = rows(); tables(pred, meas, res)
    f = io.StringIO(); w = csv.DictWriter(f, res[0], lineterminator="\n"); w.writeheader(); w.writerows(res)
    path = HERE / "README.md"; old = path.read_text()
    new = re.sub(r"(<!-- table:(\w+) -->\n).*?(<!-- /table:\2 -->)", lambda m: m[1] + T.pop(m[2]) + "\n" + m[3], old, flags=re.S)
    if "--print" in sys.argv: print("\n\n".join(f"{k}\n{v}" for k, v in T.items())); sys.exit()
    if T: sys.exit(f"README.md 缺少標記：{sorted(T)}")
    if "--check" in sys.argv:
        ok = new == old and OUT.exists() and OUT.read_text() == f.getvalue()
        print("PASS  resnet50_compute.csv 與 README.md 的表格都和程式一致" if ok else "FAIL  resnet50_compute.csv 或 README.md 的表格過期"); sys.exit(not ok)
    OUT.write_text(f.getvalue()); path.write_text(new)
