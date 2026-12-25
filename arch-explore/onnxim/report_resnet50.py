"""README.md 中 ResNet-50 部分與「LLM 和 ResNet-50 的比較」的表格，由 results.csv、resnet50_*.csv 產生。report.py 會呼叫；只用標準函式庫。"""
import results
from lib import HERE
from llm import name_of, pt
from report_llm import st as llm_st
from report_llm import D1, D32, DIMS, P512, P2048, at, cyc, kib, more, ms, pct, sp, versus, x_
from resnet import FLAT, LAYERS, MACS, NATIVE, N_LAYERS, RESNETS

rd = lambda n: results.load(HERE / n)
R = {(r["workload"], r["config"]): r for r in results.load() if r["workload"].startswith("resnet50")}
O = {}
for r in rd("resnet50_ops.csv"):
    O.setdefault((r["workload"], r["config"]), {})[r["op"]] = r
T = {}
TITLE = {NATIVE: "逐一載入 kernel 位置", FLAT: "攤平 kernel"}
ra = lambda w, **k: R[w, name_of(pt(**k))]
rc = lambda w, **k: int(ra(w, **k)["model_cycles"])
ms2 = lambda c: f"{int(c) / 1e6:,.2f}"
mb = lambda b: f"{int(b) / 1e6:.1f}"


def table(name, head, body):
    T[name] = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, b)) + " |" for b in body])


def where(r):
    """P4a 的下限假設矩陣乘法的切法，卷積可以比它少，所以比下限快不是檢查錯誤。"""
    if r["position"] == "below_lower":
        return f"**比下限快 {100 * (1 - int(r['model_cycles']) / int(r['p4a_lower_cycles'])):.1f}%**"
    return versus(r)


body = []
for w in RESNETS:
    prev = None
    for d in DIMS:
        r = ra(w, dim=d); c = int(r["model_cycles"])
        body.append([TITLE[w], f"{d}x{d}", ms2(c), f"{1e9 / c:,.0f}", x_(prev, c) if prev else "—", f"{ms2(r['p4a_lower_cycles'])}～{ms2(r['p4a_upper_cycles'])}", x_(c, int(r["p4a_lower_cycles"])),
                     where(r), pct(r["dram_utilization"]), pct(r["array_utilization"]), pct(r["no_compute_fraction"])])
        prev = c
table("resbase", ["卷積的算法", "陣列", "時間（ms）", "每秒張數", "比前一個陣列快幾倍", "P4a 的下限～上限（ms）", "模擬 ÷ P4a 下限", "和 P4a 相比", "用到的 HBM2 尖峰頻寬", "PE 利用率", "運算單元全部閒置的時間"], body)

body = []
for w in RESNETS:
    for d in DIMS:
        best = rc(w, dim=d)
        body.append([TITLE[w], f"{d}x{d}"] + [f"{ms2(rc(w, dim=d, dma=b))}（{rc(w, dim=d, dma=b) / best:.2f}）" for b in (16, 64, 128, 256)]
                    + [f"{int(ra(w, dim=d, dma=16)['p4a_lower_cycles']) / int(ra(w, dim=d)['p4a_lower_cycles']):.2f}"])
table("resdma", ["卷積的算法", "陣列", "DMA 16", "DMA 64", "DMA 128", "DMA 256", "P4a 預測：DMA 16 的下限是 256 的幾倍"], body)

table("resstack", ["128x128", "accumulator", "1 個 stack，DMA 256", "2 個，DMA 256", "4 個，DMA 256", "2 個，DMA 512", "4 個，DMA 1024", "2 個 stack、DMA 512 比 1 個快"],
      [[TITLE[w], "1 MiB"] + [ms2(rc(w, **k)) for k in ({}, dict(stacks=2), dict(stacks=4), dict(stacks=2, dma=512), dict(stacks=4, dma=1024))]
       + [f"{100 * (rc(w) / rc(w, stacks=2, dma=512) - 1):.1f}%"] for w in RESNETS]
      + [[TITLE[w], kib(a), ms2(rc(w, acc=a)), "—", "—", ms2(rc(w, stacks=2, dma=512, acc=a)), "—", f"{100 * (rc(w, acc=a) / rc(w, stacks=2, dma=512, acc=a) - 1):.1f}%"] for a in (512, 256) for w in RESNETS])

body = []
for w in RESNETS:
    for k, v in [("spad", s) for s in (256, 1024, 4096, 8192, 32768)] + [("acc", a) for a in (256, 512, 4096)] + [("spad", (1024, 512))]:
        k = dict(spad=v[0], acc=v[1]) if isinstance(v, tuple) else {k: v}
        r = ra(w, **k); p = dict(spad=8192, acc=1024) | k
        amin = sum(int(o["array_min_cycles"]) for o in O[w, r["config"]].values())
        body.append([TITLE[w], kib(p["spad"]), kib(p["acc"]), ms2(r["model_cycles"]), x_(int(r["model_cycles"]), rc(w)), ms2(amin), mb(r["dram_bytes"]), mb(r["p4a_transfer_bytes"]), where(r)])
table("resspad", ["128x128", "scratchpad", "accumulator", "時間（ms）", "是基準的幾倍", "陣列最少需要（ms）", "搬運量（MB）", "P4a 的搬運量（MB）", "和 P4a 相比"], body)

# 卷積的算法。Gemmini 的三列由 ../rtl-scale/resnet50_compute.py 逐層算好（P5a）
P5 = rd("../rtl-scale/resnet50_compute.csv")
gemmini = lambda k: lambda d: sum(int(r[k]) for r in P5 if int(r["array_dim"]) == d)
estimate, limited, upstream = gemmini("gemmini_estimate_cycles"), gemmini("tag_queue_limited_cycles"), gemmini("upstream_cycles")
tot = lambda w, d, k: sum(int(o[k]) for o in O[w, name_of(pt(d))].values())
ways = {"ONNXim，逐一載入 kernel 位置": lambda d: tot(NATIVE, d, "array_min_cycles"), "Gemmini，照上游 ResNet-50 程式的做法（P5a 用 RTL 校正過的公式）": upstream, "Gemmini，卷積全部用 LoopConv（同樣校正過）": limited, "同上，沒有算同時進行的指令數上限（原本的推估，**已由 RTL 推翻**）": estimate,
        "ONNXim，攤平 kernel": lambda d: tot(FLAT, d, "array_min_cycles"), "P4a 的公式": lambda d: int(ra(NATIVE, dim=d)["p4a_compute_cycles"])}
table("resways", ["運算 cycles（千），不含等資料"] + [f"{d}x{d}" for d in DIMS] + ["64x64 到 128x128 快幾倍"], [[n] + [f"{f(d) / 1e3:,.0f}" for d in DIMS] + [f"{f(64) / f(128):.2f}"] for n, f in ways.items()])

# 依層的種類合計
kind = lambda o: "conv1（7x7）" if o == "conv1" else "fc" if o == "fc" else "3x3（conv2）" if o.endswith("conv2") else "1x1，有殘差相加（conv3）" if o.endswith("conv3") else "1x1，其他"
body = []
for w, d in ((NATIVE, 128), (FLAT, 128), (FLAT, 64)):
    q, g = O[w, name_of(pt(d))], {}
    for o, v in q.items():
        x = g.setdefault(kind(o), dict.fromkeys(("n", "cycles", "array_min_cycles", "p4a_compute_cycles", "no_compute", "b", "p4a_bytes"), 0))
        x["n"] += 1; x["b"] += sum(int(v[k]) for k in ("act_read_bytes", "weight_read_bytes", "skip_read_bytes", "write_bytes"))
        for k in ("cycles", "array_min_cycles", "p4a_compute_cycles", "no_compute", "p4a_bytes"): x[k] += int(v[k])
    s = sum(x["cycles"] for x in g.values())
    for n, x in g.items():
        body.append([TITLE[w], f"{d}x{d}", n, x["n"], pct(x["cycles"] / s)] + [f"{x[k] / 1e3:,.0f}" for k in ("cycles", "array_min_cycles", "p4a_compute_cycles", "no_compute")] + [mb(x["b"]), mb(x["p4a_bytes"])])
table("resops", ["卷積的算法", "陣列", "層", "層數", "佔總時間", "時間（千 cycles）", "陣列最少需要", "P4a 的運算", "運算單元全部閒置", "搬運 MB", "P4a 的搬運 MB"], body)

body = []
for d in DIMS:
    r = ra(NATIVE, dim=d)
    body.append([f"{d}x{d}"] + [mb(tot(NATIVE, d, k)) for k in ("weight_read_bytes", "act_read_bytes", "skip_read_bytes", "write_bytes")] + [mb(r["dram_bytes"]), mb(r["p4a_transfer_bytes"])])
table("resbytes", ["陣列（基準設定）", "讀 weight（MB）", "讀輸入 activation", "讀殘差相加的另一個輸入", "寫輸出", "合計", "P4a 的合計"], body)

q, q2 = O[FLAT, name_of(pt())], O[FLAT, name_of(pt(128, 2, 512))]
total = lambda x, k, f=lambda o: True: sum(int(v[k]) for o, v in x.items() if f(o))
stage = lambda n: pct(total(q, "macs", lambda o: o.startswith(f"layer{n}")) / total(q, "cycles", lambda o: o.startswith(f"layer{n}")) / 128 ** 2)
saved = total(q, "cycles") - total(q2, "cycles")
c3 = lambda x: total(x, "cycles", lambda o: o.endswith("conv3"))
T["resstage"] = (f"攤平 kernel、128x128 時，四個階段的 PE 利用率是 {stage(1)}、{stage(2)}、{stage(3)}、{stage(4)}。第 1 階段低，是因為很多層的輸入或輸出 channel 只有 64；"
                 f"第 4 階段低，是因為輸出只有 7x7 = 49 個像素，算完還要等下一塊 weight 載完（128 cycles）。P4a 也有算到這兩點。")
cycles3 = sorted(int(v["array_min_cycles"]) for o, v in q.items() if o.endswith("conv3"))
T["resconv3"] = f"攤平 kernel、128x128 時，這 16 層每層的運算只要 {cycles3[0]:,}～{cycles3[-1]:,} cycles（只有 1x1，兩種算法相同），卻要先讀完輸入、weight 與殘差相加的另一個輸入，再寫出同樣大的輸出。2 個 stack、DMA 512 省下的時間，有 {pct((c3(q) - c3(q2)) / saved)} 在這 16 層。"
M = rd("resnet50_model.csv")
sm = lambda k: sum(int(r[k]) for r in M)
T["resmodel"] = (f"共 {len(M)} 層（{len(M) - 1} 個卷積加 fc），MAC {sm('mac_ops'):,}，weight {sm('weight_bytes'):,} bytes；加上 BatchNorm 53,120 與 fc bias 1,000 是 {sm('weight_bytes') + 54120:,} 個參數。"
                 f"所有層的輸出合計 {sm('output_bytes') / 1e6:.1f} MB，殘差相加多讀 {sm('residual_bytes') / 1e6:.1f} MB。")

S = {(r["workload"], r["config"], r["variant"]): r for r in rd("resnet50_sensitivity.csv")}
g = lambda w, c, v: f"{float(S[w, c, v]['difference_pct']):+.2f}%" if (w, c, v) in S else "—"
table("ressens", ["卷積的算法", "設定", "正式結果（ms）", "第一次載入 weight 改回 2D - 1", "每個運算指令只算一列輸出", "記憶體與 DMA 不受限"],
      [[TITLE[w], f"`{c}`", ms2(R[w, c]["model_cycles"]), g(w, c, "load_2d-1"), g(w, c, "row_commands"), g(w, c, "no_mem_limit")] for w, c in dict.fromkeys(k[:2] for k in S if k[2] != "searched_tiling")])
# 換切塊：st() 是用搜尋的切塊的 cycles
st = lambda w, **k: int(S[w, name_of(pt(**k)), "searched_tiling"]["model_cycles"])
body = []
for w in RESNETS:
    for k in (dict(), dict(spad=512), dict(spad=256), dict(acc=256)):
        p, r = dict(spad=8192, acc=1024) | k, R.get((w, name_of(pt(**k))))
        body.append([TITLE[w], kib(p["spad"]), kib(p["acc"]), ms2(r["model_cycles"]) if r else "跑不完（assert）", x_(int(r["model_cycles"]), rc(w)) if r else "—", ms2(st(w, **k)), x_(st(w, **k), rc(w)), x_(st(w, **k), st(w))])
table("restiling", ["卷積的算法（128x128）", "scratchpad", "accumulator", "內建切塊（ms）", "÷ 基準", "搜尋的切塊（ms）", "÷ 基準", "÷ 基準也用搜尋的切塊"], body)
N = rd("resnet50_negative.csv")
table("resneg", ["植入的錯誤", "預期", "檢查結果", "檢查回報的原因"], [[r["injected"], r["expected"], r["checker"], r["reason"].replace("|", "、") or "—"] for r in N])

rows = list(R.values())
cnt = lambda w, p: sum(r["position"] == p for r in rows if r["workload"] == w)
T["rescount"] = ("\n".join(f"- {TITLE[w]}：{sum(r['workload'] == w for r in rows)} 點，{cnt(w, 'inside')} 點在 P4a 的上下限內，{cnt(w, 'above_upper')} 點比上限慢，{cnt(w, 'below_lower')} 點比下限快。" for w in RESNETS)
                 if all(r["checker"] == "PASS" for r in rows) else f"**有 {sum(r['checker'] != 'PASS' for r in rows)} 點沒有通過檢查**")

# LLM 和 ResNet-50 的比較：都是 128x128，除了第一欄
lines = [("LLM decode，batch 1", lambda **k: cyc(D1, **k), at(D1)), ("LLM decode，batch 32", lambda **k: cyc(D32, **k), at(D32)), ("LLM prefill，512 tokens", lambda **k: cyc(P512, **k), at(P512))]
lines += [(f"ResNet-50，{TITLE[w]}", lambda w=w, **k: rc(w, **k), ra(w)) for w in RESNETS]
best256 = dict(zip([n for n, _, _ in lines], [sp(w, spad=256) for w in (D1, D32, P512)] + [st(w, spad=256) for w in RESNETS]))      # ResNet-50 的 weight 本來就依切塊連續存放（onnxim-0003）
rel_ = lambda f, **k: f"{f(**k) / f():.2f}"
table("compare", ["工作負載", "64x64 換成 128x128 快幾倍", "PE 利用率", "用到的 HBM2 尖峰頻寬", "DMA 128", "DMA 64", "DMA 16", "2 個 stack、DMA 512", "scratchpad 1 MiB", "scratchpad 256 KiB", "同左，換切塊且 weight 連續存放", "accumulator 512 KiB", "accumulator 256 KiB"],
      [[n, x_(f(dim=64), f()), pct(r["array_utilization"]), pct(r["dram_utilization"]), rel_(f, dma=128), rel_(f, dma=64), rel_(f, dma=16), rel_(f, stacks=2, dma=512), rel_(f, spad=1024), rel_(f, spad=256), x_(best256[n], f()), rel_(f, acc=512), rel_(f, acc=256)]
       for n, f, r in lines])

# 結論裡的數字
u = lambda w, a, b: f"{rc(w, dim=a) / rc(w, dim=b):.2f}"
row_ = {(w, d): int(S[w, name_of(pt(d)), "row_commands"]["model_cycles"]) for w in RESNETS for d in DIMS}
c1 = O[NATIVE, name_of(pt())]["conv1"]
load = lambda w: max(float(r["difference_pct"]) for r in S.values() if r["variant"] == "load_2d-1" and r["workload"] == w)
rowmax = [float(r["difference_pct"]) for r in S.values() if r["variant"] == "row_commands"]
b = ra(FLAT)
way = lambda w: f"{tot(w, 64, 'array_min_cycles') / tot(w, 128, 'array_min_cycles'):.2f}"
T["resconclusion"] = "\n".join([
    f"1. **128x128 對 ResNet-50 有沒有用，取決於硬體怎麼算卷積。** kernel 的每個位置各載入一次 weight 時，64x64 換成 128x128 只快 {u(NATIVE, 64, 128)} 倍，因為第一層（7x7、只有 3 個輸入 channel）就佔 {pct(int(c1['cycles']) / rc(NATIVE))} 的時間，而且 64x64 以上不再變快。"
    f"能把 kernel 攤平填滿陣列時是 {u(FLAT, 64, 128)} 倍，一張 {ms2(rc(FLAT))} ms，不攤平要 {ms2(rc(NATIVE))} ms。**這兩個時間都假設陣列能同時進行足夠多的運算指令，Gemmini 目前不行**：照上游 ResNet-50 程式的做法（stride 1 的 1x1 用矩陣乘法，3x3 與 7x7 用 LoopConv），只算運算在 128x128 約 {upstream(128) / 1e6:.2f} ms，在兩種算法（{tot(NATIVE, 128, 'array_min_cycles') / 1e6:.2f}、{tot(FLAT, 128, 'array_min_cycles') / 1e6:.2f} ms）之間；64x64 約 {upstream(64) / 1e6:.2f} ms，比兩種（{tot(NATIVE, 64, 'array_min_cycles') / 1e6:.2f}、{tot(FLAT, 64, 'array_min_cycles') / 1e6:.2f} ms）都慢。64x64 換成 128x128 約快 {upstream(64) / upstream(128):.2f} 倍，不攤平與攤平是 {way(NATIVE)}、{way(FLAT)} 倍；卷積全部交給 LoopConv 時是 {limited(128) / 1e6:.2f} ms、{limited(64) / limited(128):.2f} 倍。Gemmini 的數字都是用 RTL 校正過的公式，沒有用 RTL 跑過整個模型。"
    f"這裡原本低估了 Gemmini 在 128x128 的運算時間（{estimate(128) / 1e6:.2f} ms），所以高估了加速比（{estimate(64) / estimate(128):.2f} 倍），由 P5a 的 RTL 更正（`../rtl-scale/README.md`）。"
    f"16x16 與 32x32 時兩種算法只差 {100 * (rc(NATIVE, dim=16) / rc(FLAT, dim=16) - 1):.0f}% 與 {100 * (rc(NATIVE, dim=32) / rc(FLAT, dim=32) - 1):.0f}%。",
    f"2. **P4a 說 64x64 換成 128x128 只快 2.7 倍（上限算 2.39 倍）：攤平 kernel 時大致正確**，模擬是 {u(FLAT, 64, 128)} 倍；不攤平時高估，只有 {u(NATIVE, 64, 128)} 倍。",
    f"3. **一個 HBM2 stack 夠一個 128x128：對，但 ResNet-50 比 LLM 更能利用多的頻寬。** 攤平 kernel 時平均只用尖峰的 {pct(b['dram_utilization'])}，加到 2 個 stack、DMA 512 仍快 {100 * (rc(FLAT) / rc(FLAT, stacks=2, dma=512) - 1):.0f}%（不攤平是 {100 * (rc(NATIVE) / rc(NATIVE, stacks=2, dma=512) - 1):.0f}%），"
    f"因為有 {N_LAYERS} 層，每層開頭都要等資料，等待時間佔 {pct(b['no_compute_fraction'])}。",
    f"4. **P4a 說 128x128 只要 DMA 64：在 ONNXim 每層都把 activation 寫回 DRAM 的做法下不夠。** 攤平 kernel 時 DMA 64 慢 {more(rc(FLAT, dma=64), rc(FLAT))}、DMA 128 慢 {more(rc(FLAT, dma=128), rc(FLAT))}。原因是 P4a 假設 activation 留在 scratchpad，只搬 {mb(b['p4a_transfer_bytes'])} MB；"
    f"ONNXim 每層都寫回 DRAM 再讀回來，搬 {mb(b['dram_bytes'])} MB。P4a 的 64 也寫明是沒有餘裕的最低需求。軟體把 activation 留在晶片內時可以接近 P4a，這裡沒有模擬。",
    f"5. **scratchpad 256 KiB 變慢多少，取決於怎麼切塊，不是容量放不下。** 用 ONNXim 內建的規則，時間是基準的 {x_(rc(FLAT, spad=256), rc(FLAT))} 倍（攤平）與 {x_(rc(NATIVE, spad=256), rc(NATIVE))} 倍（不攤平）；"
    f"容量不變、只換成搜尋出來的切塊，是 {x_(st(FLAT, spad=256), rc(FLAT))} 與 {x_(st(NATIVE, spad=256), rc(NATIVE))} 倍（基準也換切塊時是 {x_(st(FLAT, spad=256), st(FLAT))} 與 {x_(st(NATIVE, spad=256), st(NATIVE))} 倍）。"
    f"所以 P4a 說 256 KiB 的下限不受影響，**這裡沒有推翻它**。4 MiB 以上再加大沒有好處，這點也和 P4a 相同，但 ONNXim 看不到把 activation 留在 scratchpad 的好處。",
    f"6. **P4a 的「下限」對卷積不是真正的下限**：攤平 kernel 時有 {cnt(FLAT, 'below_lower')} 點比它快，最多快 {max(100 * (1 - int(r['model_cycles']) / int(r['p4a_lower_cycles'])) for r in rows if r['position'] == 'below_lower'):.1f}%。P4a 把輸出像素數補成陣列邊長的倍數，ONNXim 的卷積沒有補。所有點都通過物理下限的檢查。",
    f"7. **絕對時間的可信度比 LLM 低。** 兩種卷積算法都沒有對應的 RTL；P5a 量的是 Gemmini 的 LoopConv，算法不同（第 1 點）。在 ONNXim 裡改成每個運算指令只算一列輸出，會慢 {min(rowmax):.0f}%～{max(rowmax):.0f}%，64x64 到 128x128 的加速比變成 {row_[FLAT, 64] / row_[FLAT, 128]:.2f}（攤平）與 {row_[NATIVE, 64] / row_[NATIVE, 128]:.2f}（不攤平），但**這個實驗沒有算同時進行的指令數上限**，所以不能代表 Gemmini。"
    f"第一次載入 weight 改回 2D - 1 最多差 {max(load(w) for w in RESNETS):.1f}%，比 LLM 大，因為層數多、常重新開始。",
])

x = lambda f, **k: f(**k) / f()
d1, d32, pf, fl = (lambda **k: cyc(D1, **k)), (lambda **k: cyc(D32, **k)), (lambda **k: cyc(P512, **k)), (lambda **k: rc(FLAT, **k))
fs = [f for _, f, _ in lines] + [lambda **k: cyc(P2048, **k)]
combo = [x(f, spad=1024, acc=512) for f in fs[:5]]
old256, new256 = [x(f, spad=256) for f in fs[:5]], [best256[n] / f() for n, f, _ in lines]
T["crossconclusion"] = "\n".join([
    f"- **陣列大小：差很多。** 64x64 換成 128x128，prefill 快 {x(pf, dim=64):.1f} 倍，ResNet-50 快 {u(NATIVE, 64, 128)}～{u(FLAT, 64, 128)} 倍，decode 快約 {x(d1, dim=64):.1f} 倍；PE 增加 4 倍，只有 prefill 接近用滿。"
    f"原因不同：decode 卡在陣列每個 cycle 只能收一列 weight，ResNet-50 卡在有些層的矩陣比陣列小，以及卷積的算法。LLM 的倍數來自矩陣乘法，P5a 的 RTL 已確認它的運算時間；ResNet-50 的倍數不適用於現有的 Gemmini（只算運算約 {upstream(64) / upstream(128):.2f} 倍，P5a）。",
    f"- **DMA：結論相同。** 128x128 用 DMA 64 時，LLM 慢約 {100 * (x(pf, dma=64) - 1):.0f}%，ResNet-50 慢 {100 * (rc(NATIVE, dma=64) / rc(NATIVE) - 1):.0f}%～{100 * (x(fl, dma=64) - 1):.0f}%。DMA 128 時 decode batch 32 慢 {100 * (x(d32, dma=128) - 1):.0f}%、ResNet-50（攤平）慢 {100 * (x(fl, dma=128) - 1):.0f}%，所以 128x128 建議 256。",
    f"- **scratchpad：1 MiB 用 ONNXim 內建的做法就夠；256 KiB 要靠軟體。** 256 KiB 用內建的切塊，時間是基準的 {min(old256):.1f}～{max(old256):.1f} 倍；容量不變，換切塊並把 weight 依切塊連續存放，是 {min(new256):.2f}～{max(new256):.2f} 倍。所以這裡**不能證明硬體至少需要 1 MiB**。"
    f"2048 tokens 的 prefill 也一樣：1 MiB 用內建的切塊是 {x_(cyc(P2048, spad=1024), cyc(P2048))} 倍，換切塊後是 {x_(llm_st(P2048, spad=1024), cyc(P2048))} 倍。"
    f"但 ONNXim 沒有模擬 scratchpad bank 衝突（同一個 bank 不能同時讀寫），所以**也不能證明 256 KiB 在真實硬體上夠用**。",
    f"- **accumulator：512 KiB 就夠。** 512 KiB 和 1 MiB 相差 {max(abs(100 * (x(f, acc=512) - 1)) for f in fs):.1f}% 以內；256 KiB 時 prefill 慢 {100 * (x(pf, acc=256) - 1):.0f}%，ResNet-50（攤平）慢 {100 * (x(fl, acc=256) - 1):.0f}%，decode 幾乎不變。換切塊後，prefill 是基準的 {llm_st(P512, acc=256) / pf():.2f} 倍，不再變慢；ResNet-50（攤平）仍慢 {100 * (st(FLAT, acc=256) / fl() - 1):.0f}%。",
    f"- **HBM2 stack：都是一個就夠。** 加到 2 個並加寬 DMA，LLM 快不到 {100 * (1 / min(x(f, stacks=2, dma=512) for f in (d1, d32, pf)) - 1):.0f}%，ResNet-50 快 {100 * (rc(NATIVE) / rc(NATIVE, stacks=2, dma=512) - 1):.0f}%～{100 * (1 / x(fl, stacks=2, dma=512) - 1):.0f}%，因為層多而短，每層開頭都在等資料。",
    f"- **如果硬體同時要跑兩者：** 只看這份模擬，128x128 配 DMA 256、scratchpad 1 MiB、accumulator 512 KiB、一個 HBM2 stack 是合理的起點：這個組合的時間是表中基準的 {min(combo):.2f}～{max(combo):.2f} 倍；2048 tokens 的 prefill 要換切塊，是 {x_(llm_st(P2048, spad=1024, acc=512), cyc(P2048))} 倍。**對 LLM 這個起點仍成立；對 ResNet-50 還不能確定**：卷積除了要能攤平 kernel，還要讓陣列同時進行足夠多的運算指令，或一個指令多算幾列，否則輸出寬 14 以下的 3x3 層在 128x128 大部分時間空著（P5a）。怎麼做由 P4d 比較。DMA、stack 與容量的建議不受影響，因為 Gemmini 的運算比攤平 kernel 時慢，所需頻寬不會更高（推論，沒有模擬）。這些數字沒有算 scratchpad bank 衝突，weight 要分散放在多個 bank（P4a 結論 6）。面積、功耗與時脈都沒有評估。",
])
