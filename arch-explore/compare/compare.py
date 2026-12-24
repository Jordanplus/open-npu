#!/usr/bin/env python3
"""合併 SCALE-Sim 預測與 RTL 量測，產生 comparison.csv，並更新 ../README.md 裡標記之間的表格。

用法：compare.py           寫 comparison.csv、更新 README 的表格
      compare.py --check   只檢查兩者是否與現有資料一致（不一致時結束碼 1）
只用 Python 標準函式庫。輸入：
  ../scalesim/predictions.csv、../gemmini/measurements.csv    主實驗
  extra_measurements.csv、extra_scalesim.csv、extra_predictions.csv、bank_measurements.csv、
  decode_bank_measurements.csv、scalesim_sensitivity.csv    找原因用的加測
"""
import csv, io, re, sys
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
top = here.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(top / "scalesim"))
from predict import own_estimate, scalesim_formula  # noqa: E402

rd = lambda p: list(csv.DictReader(p.open()))
I = lambda r, k: int(r[k])
dims = lambda c: tuple(map(int, c.split("x")))
up = lambda a, b: -(-a // b)
CONST = 19      # T1 修正模型的常數；由 preregister.py 從主實驗決定，並記在 extra_predictions.csv
ORDER = ["16x16x16", "32x32x32", "64x64x64", "128x128x128", "256x64x64", "64x256x64", "64x64x256", "1x256x256", "128x1024x64"]

P = {(f"{r['M']}x{r['K']}x{r['N']}", int(r["array"][:2]), r["dataflow"]): r for r in rd(top / "scalesim/predictions.csv")}
R = {(r["case"], int(r["array"][:2]), r["dataflow"]): r for r in rd(top / "gemmini/measurements.csv")}
X = {(r["case"], int(r["array"][:2]), r["dataflow"], r["config"]): r for r in rd(here / "extra_measurements.csv")}
XS = {(r["case"], int(r["array"][:2]), r["dataflow"]): r for r in rd(here / "extra_scalesim.csv")}
XP = {(r["case"], int(r["array"][:2]), r["dataflow"]): r for r in rd(here / "extra_predictions.csv")}
assert set(P) == set(R) and len(P) == 26, "兩邊的 case 不一致"
assert all(r["checker"] == "PASS" for r in [*R.values(), *X.values()]), "有沒通過結果比對的量測點"
assert all(I(r, "constant_c") == CONST for r in XP.values())
keys = [(c, df) for df in ("WS", "OS") for c in ORDER if (c, 16, df) in R]


def corrected_t1(case, d, df):
    return own_estimate(d, df.lower(), *dims(case))[1] + CONST


# ---------- 修正後的 T2 模型（只有 WS） ----------
# T2 = S + max(T1, 載入 A、B + 寫出 C)。三個參數都是另外量到的值，不是對 T2 做 fit：
#   S：Gemmini 沒有任何指令的 cycles（CPU 軟體時間）；載入與寫出的速率：單獨載入／寫出的量測。
BIG = [c for c in ORDER if dims(c)[0] * dims(c)[1] * dims(c)[2] >= 64 ** 3 or c == "1x256x256"]
S_SW = round(median(I(R[c, d, "WS"], "T2_gemmini_idle") for c in BIG for d in (16, 32)))
RATE_LD = {d: median(I(R[c, d, "WS"], "load_bytes") / I(R[c, d, "WS"], "load_from_DRAM") for c in BIG) for d in (16, 32)}
RATE_ST = median(4 * dims(c)[0] * dims(c)[2] / I(X[c, d, "WS", "base"], "store_int32") for c in BIG if c != "1x256x256" for d in (16, 32))


def mem_cycles(case, d):
    m, k, n = dims(case)
    return (m * k + k * n) / RATE_LD[d] + 4 * m * n / RATE_ST


def corrected_t2(case, d):
    return round(S_SW + max(corrected_t1(case, d, "WS"), mem_cycles(case, d)))


# ---------- comparison.csv ----------
rows = []
for c, df in keys:
    m, k, n = dims(c)
    for d in (16, 32):
        r, p = R[c, d, df], P[c, d, df]
        t1, t2, s1, s2 = I(r, "T1"), I(r, "T2"), I(p, "scalesim_compute_cycles"), I(p, "scalesim_total_cycles_bw8")
        u = lambda cyc: f"{m * k * n / (d * d * cyc):.4f}"
        rows.append(dict(
            case=c, array=f"{d}x{d}", dataflow=df,
            T1_rtl=t1, T1_scalesim=s1, T1_ratio=f"{s1 / t1:.3f}", T1_util_rtl=u(t1), T1_util_scalesim=u(s1),
            T1_corrected=corrected_t1(c, d, df), T1_corrected_ratio=f"{corrected_t1(c, d, df) / t1:.3f}",
            T2_rtl=t2, T2_scalesim_bw8=s2, T2_scalesim_bw4=I(p, "scalesim_total_cycles_bw4"), T2_scalesim_bw16=I(p, "scalesim_total_cycles_bw16"),
            T2_ratio=f"{s2 / t2:.3f}", T2_util_rtl=u(t2), T2_util_scalesim=u(s2),
            T2_corrected=corrected_t2(c, d) if df == "WS" else "",
            T2_corrected_ratio=f"{corrected_t2(c, d) / t2:.3f}" if df == "WS" else ""))
buf = io.StringIO()
w = csv.DictWriter(buf, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
csv_text = buf.getvalue()
C = {(r["case"], int(r["array"][:2]), r["dataflow"]): r for r in rows}

# ---------- README 的表格 ----------
T = {}
pct = lambda x: f"{100 * float(x):.1f}%"
err = lambda a, b: f"{100 * (a / b - 1):+.0f}%"


def table(name, head, body):
    T[name] = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, b)) + " |" for b in body])


for q in ("T1", "T2"):
    s = "T1_scalesim" if q == "T1" else "T2_scalesim_bw8"
    head = ["case（MxKxN）", "dataflow"]
    for d in (16, 32):
        head += [f"{d}x{d} RTL", "SCALE-Sim", "比值", "利用率 RTL／SS"]
    table(q, head, [[c, df] + [v for d in (16, 32) for v in (C[c, d, df][f"{q}_rtl"], C[c, d, df][s], f"{int(C[c, d, df][s]) / int(C[c, d, df][f'{q}_rtl']):.2f}",
                    pct(C[c, d, df][f"{q}_util_rtl"]) + "／" + pct(C[c, d, df][f"{q}_util_scalesim"]))] for c, df in keys])

sp = lambda c, df, col: int(C[c, 16, df][col]) / int(C[c, 32, df][col])
n_grow = sum(abs(float(C[c, 32, df]["T1_ratio"]) - 1) > abs(float(C[c, 16, df]["T1_ratio"]) - 1) for c, df in keys)
n_dir = {q: sum((sp(c, df, f"T2_scalesim_bw{q}") > 1) != (sp(c, df, "T2_rtl") > 1) for c, df in keys) for q in (4, 8, 16)}
e_sp = {q: [sp(c, df, f"T2_scalesim_bw{q}") / sp(c, df, "T2_rtl") - 1 for c, df in keys] for q in (4, 8, 16)}
T["counts"] = (f"- T1：從 16x16 到 32x32，SCALE-Sim 的誤差 |比值 - 1| 在 {len(keys)} 個 case 中有 {n_grow} 個變大、{len(keys) - n_grow} 個變小。\n"
               + "- T2 加速比的誤差範圍與方向錯誤的 case 數：" + "；".join(f"bw{q} 為 {min(v):+.0%}～{max(v):+.0%}、{n_dir[q]} 個" for q, v in e_sp.items()) + "。")
body = []
for c, df in keys:
    a, b, e = sp(c, df, "T1_rtl"), sp(c, df, "T1_scalesim"), sp(c, df, "T1_corrected")
    x, y = sp(c, df, "T2_rtl"), sp(c, df, "T2_scalesim_bw8")
    z = sp(c, df, "T2_corrected") if df == "WS" else None
    b4, b16 = (sp(c, df, f"T2_scalesim_bw{q}") for q in (4, 16))
    body.append([c, df, f"{a:.2f}", f"{b:.2f}", err(b, a), f"{e:.2f}（{err(e, a)}）", f"{x:.2f}", f"{y:.2f}（{b4:.2f}、{b16:.2f}）", err(y, x),
                 f"{z:.2f}（{err(z, x)}）" if z else "—"])
table("speedup", ["case", "dataflow", "T1 RTL", "T1 SCALE-Sim", "誤差", "T1 修正後（誤差）", "T2 RTL", "T2 SCALE-Sim bw8（bw4、bw16）", "誤差", "T2 修正後（誤差）"], body)

# T2：資料來自 DRAM 與來自 L2。主實驗的 case 用 measurements.csv，加測的 case 用 extra_measurements.csv
body = []
for c, df in keys + [(h, f) for (h, d, f) in XP if d == 16]:
    q = {d: R[c, d, df] if (c, d, df) in R else X[c, d, df, "base"] for d in (16, 32)}
    v = [c, df]
    for d in (16, 32):
        a, b = I(q[d], "T2"), I(q[d], "T2_ABC_in_L2")
        v += [a, b, err(b, a), pct(I(q[d], "T2_ex_active") / a)]
    body.append(v + [f"{I(q[16], k_) / I(q[32], k_):.2f}" for k_ in ("T2", "T2_ABC_in_L2")])
table("l2", ["case", "dataflow"] + [f"{a} {q}" for a in ("16x16", "32x32") for q in ("DRAM", "L2", "變化", "compute 狀態佔 T2（DRAM）")] + ["加速比 DRAM", "加速比 L2"], body)

# 兩邊可同時追蹤的 mvin／mvout 指令數相同時的加速比
body = []
for c, df in (("32x32x32", "WS"), ("32x32x32", "OS"), ("1x256x256", "WS")):
    f = lambda a, b: f"{I(X[c, 16, df, a], 'T2') / I(X[c, 32, df, b], 'T2'):.2f}"
    body.append([c, df, f"{sp(c, df, 'T2_scalesim_bw8'):.2f}", f"{sp(c, df, 'T2_rtl'):.2f}", f("base", "base"), f("base", "dma32"), f("dma15", "base")])
table("cmds", ["case", "dataflow", "SCALE-Sim", "RTL 主實驗（2 個對 1 個）", "RTL 加測（2 個對 1 個）", "RTL 都是 2 個", "RTL 都是 1 個"], body)

# 原因 1：關掉重疊
body = []
for c, df in keys:
    m, k, n = dims(c)
    for d in (16, 32):
        x = X[c, d, df, "base"]
        folds = up(k, d) * up(n, d) if df == "WS" else up(m, d) * up(n, d)
        ss = scalesim_formula(d, d, df.lower(), m, k, n)
        if folds < 4: continue
        body.append([c, df, f"{d}x{d}", folds, f"{ss / folds:.0f}", f"{I(x, 'T1_serial_ex_busy') / folds:.1f}", f"{I(x, 'T1_serial') / folds:.1f}", f"{I(x, 'T1') / folds:.1f}"])
table("serial", ["case", "dataflow", "陣列", "fold 數", "SCALE-Sim／fold", "RTL 關掉重疊／fold（execute 忙碌）", "RTL 關掉重疊／fold（含發指令與 fence）", "RTL 正常／fold"], body)

# 事前預測的加測點
body = []
for (c, d, df), r in XP.items():
    t = I(X[c, d, df, "base"], "T1"); q = I(r, "predicted_T1_corrected"); s = I(r, "scalesim_T1")
    body.append([c, df, f"{d}x{d}", t, q, f"{q - t:+d}", s, f"{s / t:.2f}"])
table("holdout", ["case", "dataflow", "陣列", "T1 RTL", "修正模型（事前寫下）", "差（cycles）", "SCALE-Sim", "SCALE-Sim／RTL"], body)

# T2 單一因素對照
body = []
for c in ORDER + ["64x256x256"]:
    if c in ORDER[:2]: continue
    for d in (16, 32):
        b = X[c, d, "WS", "base"]; t = I(b, "T2")
        df_ = lambda cfg, k="T2": err(I(X[c, d, "WS", cfg], k), I(b, k)) if (c, d, "WS", cfg) in X else "—"
        body.append([c, f"{d}x{d}", t, err(I(b, "T2_int8"), t), df_("magic"), df_("dma15" if d == 16 else "dma32"), "—" if d == 16 else df_("dma31"), I(b, "T2_gemmini_idle")])
table("ablation", ["case（WS）", "陣列", "T2 基準", "C 改 int8", "DRAM 無延遲", "可追蹤的 mvin／mvout：16x16 由 2 改 1；32x32 由 1 改 2", "對照組：32x32 只增加在途 request（31）", "CPU 軟體時間（cycles）"], body)

body = []
for c in ORDER + ["64x256x256"]:
    m, k, n = dims(c); by = m * k + k * n
    if by < 8192: continue
    f = lambda d, cfg: f"{by / I(X[c, d, 'WS', cfg], 'load_from_DRAM'):.1f}"
    body.append([c, by, f(16, "base"), f(16, "dma15"), f(32, "base"), f(32, "dma31"), f(32, "dma32"), f(16, "magic"), f(32, "magic")]
                + [f"{I(X[c, 16, 'WS', 'base'], k_) / I(X[c, 32, 'WS', q], k_):.2f}" for k_ in ("T2", "T2_int8") for q in ("base", "dma32")])
table("loadbw", ["case（WS）", "A+B bytes", "16x16 原本（2 個）", "16x16 改 1 個", "32x32 原本（1 個）", "32x32 對照（1 個）", "32x32 改 2 個", "16x16 DRAM 無延遲", "32x32 DRAM 無延遲",
                "T2 加速比 原本", "T2 加速比 32x32 改 2 個", "C 為 int8 的 T2 加速比 原本", "C 為 int8 的 T2 加速比 32x32 改 2 個"], body)

# SCALE-Sim T2 的組成
body = []
for c in ORDER:
    m, k, n = dims(c)
    for d in (16, 32):
        p = P[c, d, "WS"]; t8 = I(X[c, d, "WS", "base"], "T2_int8")
        s, g = I(p, "scalesim_total_cycles_bw8"), I(p, "scalesim_diag_bw8_no_ofmap_stall")
        body.append([c, f"{d}x{d}", s, g + up(m * n, 8), f"{I(p, 'scalesim_dram_words_written_C') / (m * n):.0f}", f"{I(p, 'scalesim_dram_words_read_A') / (m * k):.0f}", t8, f"{s / t8:.2f}", f"{(g + up(m * n, 8)) / t8:.2f}"])
table("psum", ["case（WS）", "陣列", "SCALE-Sim bw8", "同左，但 C 只在最後寫一次", "SCALE-Sim 寫 C 的次數", "SCALE-Sim 讀 A 的次數", "RTL T2（C 為 int8）", "bw8／RTL", "只寫一次／RTL"], body)

# SCALE-Sim 的讀取頻寬：bw8 的 A、B 各有 8 bytes/cycle，RTL 兩者共用 8 bytes/cycle（相當於 bw4）
body = []
for c, df in keys:
    v = [c, df]
    for d in (16, 32):
        v += [f"{int(C[c, d, df][f'T2_scalesim_bw{q}']) / int(C[c, d, df]['T2_rtl']):.2f}" for q in (8, 4)]
    r = sp(c, df, "T2_rtl")
    body.append(v + [f"{r:.2f}"] + [f"{sp(c, df, f'T2_scalesim_bw{q}'):.2f}（{err(sp(c, df, f'T2_scalesim_bw{q}'), r)}）" for q in (8, 4)])
table("bw", ["case", "dataflow", "16x16 bw8／RTL", "16x16 bw4／RTL", "32x32 bw8／RTL", "32x32 bw4／RTL", "加速比 RTL", "加速比 bw8（誤差）", "加速比 bw4（誤差）"], body)

# SCALE-Sim 的 SRAM 分法
SS = {(r["case"], int(r["array"][:2]), r["dataflow"], int(r["a_sram_kb"]), int(r["b_sram_kb"])): r for r in rd(here / "scalesim_sensitivity.csv")}
body = []
for a_, b_ in ((128, 128), (192, 64), (64, 192), (256, 128)):
    v = [f"{a_}／{b_}" + ("（主實驗）" if (a_, b_) == (128, 128) else "（超過實際容量）" if a_ + b_ > 256 else "")]
    t = {}
    for d in (16, 32):
        r = SS["128x1024x64", d, "WS", a_, b_]; t[d] = I(r, "total_cycles_bw8")
        v += [t[d], f"{float(r['dram_reads_A_per_element']):.1f}／{float(r['dram_reads_B_per_element']):.1f}", f"{t[d] / I(R['128x1024x64', d, 'WS'], 'T2'):.2f}"]
    body.append(v + [f"{t[16] / t[32]:.2f}"])
table("split", ["A／B 的 SRAM（KiB）"] + [f"{d}x{d} {q}" for d in (16, 32) for q in ("SCALE-Sim", "讀 A／B 的次數", "SCALE-Sim／RTL")] + ["加速比 SCALE-Sim"], body)

# scratchpad bank 衝突
B = {(r["array"], r["variant"]): r for r in rd(here / "bank_measurements.csv")}
WHAT = [("BNK0", "A、B 在不同 bank（T1 的配置）"), ("BNK1", "A、B 在同一個 bank"), ("BNK2", "計算時 DMA 寫入沒人用的 bank"), ("BNK3", "計算時 DMA 寫入 A 所在的 bank")]
table("bank", ["配置（128x128x128，WS）"] + [f"{a} {q}" for a in ("16x16", "32x32") for q in ("總 cycles", "execute 在 compute 狀態的 cycles", "比第一列多")],
      [[t] + [x for a in ("16x16", "32x32") for x in (B[a, v]["cycles"], B[a, v]["ex_active"], I(B[a, v], "ex_active") - I(B[a, "BNK0"], "ex_active"))] for v, t in WHAT])
body = []
for c in ORDER[2:]:
    v = [c]
    for d in (16, 32):
        x = X[c, d, "WS", "base"]; e = I(x, "T2_ex_active") - I(x, "T1_ex_active")
        v += [I(x, "T2"), I(x, "T1_ex_active"), I(x, "T2_ex_active"), e, pct(e / I(x, "T2"))]
    body.append(v)
table("exstall", ["case（WS）"] + [f"{a} {q}" for a in ("16x16", "32x32") for q in ("T2", "T1 時 compute 狀態", "T2 時 compute 狀態", "多花", "佔 T2")], body)

# 修正後的 T2
body = []
for c in ORDER + [h for (h, d, df) in XP if d == 16 and df == "WS"]:
    src = "主實驗" if c in ORDER else "加測"
    v = []
    for d in (16, 32):
        t = I(R[c, d, "WS"], "T2") if c in ORDER else I(X[c, d, "WS", "base"], "T2")
        q = corrected_t2(c, d); bound = "計算" if corrected_t1(c, d, "WS") > mem_cycles(c, d) else "記憶體"
        v += [t, q, err(q, t), bound]
    body.append([c, src] + v + [f"{v[0] / v[4]:.2f}", f"{v[1] / v[5]:.2f}"])
table("t2model", ["case（WS）", "來源", "16x16 RTL", "模型", "誤差", "模型認為較長的一方", "32x32 RTL", "模型", "誤差", "模型認為較長的一方", "加速比 RTL", "加速比 模型"], body)

# decode 與 prefill：固定 K=N=256，只改 M
body = []
for m in (1, 8, 16, 32, 64):
    c = f"{m}x256x256"; v = [m]
    for d in (16, 32):
        t = X[c, d, "WS", "base"]; s = I(XS[c, d, "WS"], "scalesim_compute_cycles") if m > 1 else I(P[c, d, "WS"], "scalesim_compute_cycles")
        v += [I(t, "T1"), pct(m * 65536 / (d * d * I(t, "T1"))), f"{s / I(t, 'T1'):.2f}", I(t, "T2"), I(t, "T2_ABC_in_L2")]
    a, b = X[c, 16, "WS", "base"], X[c, 32, "WS", "base"]
    ss = [scalesim_formula(d, d, "ws", m, 256, 256) for d in (16, 32)]
    body.append(v + [f"{I(a, 'T1') / I(b, 'T1'):.2f}", f"{ss[0] / ss[1]:.2f}", f"{I(a, 'T2') / I(b, 'T2'):.2f}", f"{I(a, 'T2_ABC_in_L2') / I(b, 'T2_ABC_in_L2'):.2f}"])
table("msweep", ["M"] + [f"{d}x{d} {q}" for d in (16, 32) for q in ("T1", "T1 利用率", "T1 SCALE-Sim／RTL", "T2 DRAM", "T2 L2")] + ["T1 加速比 RTL", "T1 加速比 SCALE-Sim", "T2 加速比 DRAM", "T2 加速比 L2"], body)

# decode：B 放在一個或多個 bank
DB = {(r["array"], r["config"], r["operands"], r["layout"]): r for r in rd(here / "decode_bank_measurements.csv")}
body = []
for src in ("DRAM", "L2"):
    for lay, t in (("ONE", "全部在一個 bank"), ("ROT2", "輪流放兩個 bank"), ("ROT3", "輪流放三個 bank")):
        g = [DB[a, q, src, lay] for a, q in (("16x16", "base"), ("32x32", "base"), ("32x32", "dma32"))]
        rng = lambda r: r["cycles"] + (f"（{r['min']}～{r['max']}）" if I(r, "max") > 1.05 * I(r, "min") else "")
        body.append([src, t, rng(g[0]), g[0]["ex_active"], rng(g[1]), g[1]["ex_active"], rng(g[2])] + [f"{I(g[0], 'cycles') / I(x, 'cycles'):.2f}" for x in g[1:]])
table("decbank", ["A、B 來自", "B 的位置", "16x16", "16x16 compute 狀態", "32x32", "32x32 compute 狀態", "32x32 可追蹤 2 個 mvin", "加速比", "加速比（都是 2 個）"], body)

# 外推（只有公式，沒有 RTL）
body = []
for c in ("128x128x128", "128x1024x64", "1x256x256", "512x512x512"):
    m, k, n = dims(c); s = {d: scalesim_formula(d, d, "ws", m, k, n) for d in (16, 32, 64, 128)}; q = {d: corrected_t1(c, d, "WS") for d in s}
    body.append([c] + [f"{s[d] / q[d]:.2f}" for d in s] + [f"{s[a] / s[2 * a]:.2f}／{q[a] / q[2 * a]:.2f}" for a in (16, 32, 64)])
table("extrapolate", ["case（WS）"] + [f"SCALE-Sim／修正模型 D={d}" for d in (16, 32, 64, 128)] + [f"T1 加速比 {a}→{2 * a}（SCALE-Sim／修正模型）" for a in (16, 32, 64)], body)
T["t2params"] = (f"本次數值：S = {S_SW} cycles；載入速率 16x16 = {RATE_LD[16]:.2f}、32x32 = {RATE_LD[32]:.2f} bytes/cycle；寫出速率 = {RATE_ST:.2f} bytes/cycle。")

readme = top / "README.md"
old = readme.read_text() if readme.exists() else ""
new, used = old, set()
for name, text in T.items():
    pat = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table:{name} -->)", re.S)
    if pat.search(new): used.add(name)
    new = pat.sub(lambda g: g[1] + text + "\n" + g[2], new)
out = here / "comparison.csv"
if "--check" in sys.argv:
    ok = new == old and out.exists() and out.read_text() == csv_text and used == set(T)
    print("PASS：comparison.csv 與 README 的表格都與資料一致" if ok else f"FAIL：需要重新產生（README 缺少的表格：{sorted(set(T) - used)}）")
    sys.exit(not ok)
out.write_text(csv_text)
if old: readme.write_text(new)
if "--print" in sys.argv:
    for n_, t in T.items(): print(f"\n### {n_}\n{t}")
print(f"comparison.csv：{len(rows)} 列；README 更新 {len(used)}/{len(T)} 張表")
