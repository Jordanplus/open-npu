#!/usr/bin/env python3
"""由 CSV 產生 README.md 中 <!-- table:名稱 --> 之間的表格。只用標準函式庫，不需要執行 ONNXim。

用法：report.py          更新 README.md
      report.py --check  檢查 README.md 與 CSV 是否一致，結束碼 0 是 PASS
"""
import csv, sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import HERE, re

rd = lambda n: list(csv.DictReader((HERE / n).open()))
C, X, B = rd("calibration.csv"), rd("calibration_detail.csv"), rd("bandwidth.csv")
T = {}


def table(name, head, body):
    T[name] = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, b)) + " |" for b in body])


R = {(r["array"], r["M"], r["K"], r["N"]): r for r in C}
body, sp = [], []
for _, M, K, N in [k for k in R if k[0] == "16x16"]:
    a, b = R["16x16", M, K, N], R["32x32", M, K, N]
    big = int(M) * int(K) * int(N) >= 64 ** 3
    s1, s2 = int(a["rtl_t1_cycles"]) / int(b["rtl_t1_cycles"]), int(a["onnxim_cycles"]) / int(b["onnxim_cycles"])
    e = 100 * (s2 / s1 - 1)
    sp.append((e, big))
    body.append([f"{M}x{K}x{N}", "是" if big else "否"] + [v for r in (a, b) for v in (r["rtl_t1_cycles"], r["onnxim_cycles"], f"{float(r['error_pct']):+.2f}%")]
                + [f"{s1:.3f}", f"{s2:.3f}", f"{e:+.1f}%", "PASS" if abs(e) <= 5 else "**FAIL**"])
table("t1", ["案例 MxKxN", "64x64x64 以上", "16x16 RTL", "ONNXim", "誤差", "32x32 RTL", "ONNXim", "誤差", "加速比 RTL", "ONNXim", "誤差", "加速比 5% 以內"], body)

big = [abs(float(r["error_pct"])) for r in C if int(r["M"]) * int(r["K"]) * int(r["N"]) >= 64 ** 3]
diff = lambda a: sorted(int(r["onnxim_cycles"]) - int(r["rtl_t1_cycles"]) for r in C if r["array"] == a)
sdiff = lambda a: sorted(int(r["onnxim_cycles"]) - int(r["rtl_same_def_cycles"]) for r in C if r["array"] == a)
N3 = lambda r: int(r["M"]) * int(r["K"]) * int(r["N"])
ok = lambda b: "PASS" if b else "**FAIL**"
nbig, ncase = sum(g for _, g in sp), len(sp)
fail = [e for e, _ in sp if abs(e) > 5]
base_bw = [r for r in B if r["variant"] == "base"]
NEG = rd("negative_tests.csv")
ALLNEG = NEG + rd("conv_negative.csv")
table("conditions", ["條件", "結果"], [
    ["只算運算，64x64x64 以上的案例 cycle 數誤差 10% 以內", ok(max(big) <= 10)],
    [f"加速比誤差 5% 以內，{ncase} 個案例全部", ok(not fail) + (f"（{len(fail)} 個案例超過）" if fail else "")],
    [f"同上，只看 64x64x64 以上的 {nbig} 個案例", ok(all(abs(e) <= 5 for e, g in sp if g))],
    ["HBM2 連續讀取不超過尖峰（1、2、4 個 stack）", ok(all(r["checker"] == "PASS" for r in base_bw))],
    [f"單層 Conv 的讀寫量、涵蓋範圍與 MAC 數（{len(rd('conv_bytes.csv'))} 個設定）", ok(all(r["checker"] == "PASS" for r in rd("conv_bytes.csv") + rd("conv_model.csv")))],
    [f"negative test：{sum(r['expected'] == 'FAIL' for r in ALLNEG)} 個植入的錯誤都抓得到，{sum(r['expected'] == 'PASS' for r in ALLNEG)} 個對照組都 PASS", ok(all(r["as_expected"] == "yes" for r in ALLNEG))]])

body = []
for _, M, K, N in [k for k in R if k[0] == "16x16"]:
    a, b = R["16x16", M, K, N], R["32x32", M, K, N]
    err = lambda c: 100 * ((int(a["onnxim_cycles"]) / int(b["onnxim_cycles"])) / (int(a[c]) / int(b[c])) - 1)
    body.append([f"{M}x{K}x{N}"] + [v for r in (a, b) for v in (r["rtl_t1_cycles"], r["rtl_same_def_cycles"], r["onnxim_cycles"], f"{int(r['onnxim_cycles']) - int(r['rtl_same_def_cycles']):+d}")]
                + [f"{err('rtl_t1_cycles'):+.1f}%", f"{err('rtl_same_def_cycles'):+.1f}%"])
table("samedef", ["案例 MxKxN", "16x16 RTL T1", "RTL 同定義", "ONNXim", "差（cycles）", "32x32 RTL T1", "RTL 同定義", "ONNXim", "差（cycles）", "加速比誤差（對 T1）", "加速比誤差（同定義）"], body)
MON = rd("rtl_monitor.csv")
T["monitor"] = f"RTL monitor 直接量了 {len(MON)} 個點（{'、'.join(dict.fromkeys(r['case'] for r in MON))}，兩種陣列），{sum(r['checker'] == 'PASS' for r in MON)} 個 PASS：結果比對正確，而且 T1 與 P3 完全相同。"

E = rd("exp_weight_load.csv")
table("expload", ["案例 MxKxN", "校正用的 9 個案例", "16x16 RTL T1", "修改前", "修改後", "32x32 RTL T1", "修改前", "修改後", "加速比誤差（修改前）", "加速比誤差（修改後）"],
      [[f"{a['M']}x{a['K']}x{a['N']}", "否" if a["held_out"] == "yes" else "是"] + [r[k] for r in (a, b) for k in ("rtl_t1_cycles", "original_cycles", "modified_cycles")]
       + [f"{float(a[k]):+.1f}%" for k in ("original_speedup_error_pct", "modified_speedup_error_pct")]
       for a, b in zip([r for r in E if r["array"] == "16x16"], [r for r in E if r["array"] == "32x32"])])
mx = lambda k, h: max(abs(float(r[k])) for r in E if r["held_out"] == h)
T["exploadsum"] = (f"修改後，校正用的 {len({(r['M'], r['K'], r['N']) for r in E if r['held_out'] == 'no'})} 個案例加速比誤差最大 {mx('modified_speedup_error_pct', 'no'):.1f}%、T1 誤差最大 {mx('modified_error_pct', 'no'):.1f}%；"
                   f"另外 {len({(r['M'], r['K'], r['N']) for r in E if r['held_out'] == 'yes'})} 個 P3 加測案例，加速比誤差最大由 {mx('original_speedup_error_pct', 'yes'):.1f}% 變成 {mx('modified_speedup_error_pct', 'yes'):.1f}%，本來就準。")
table("expbus", ["1 個 stack、連續讀", "實測 GB/s", "佔尖峰", "一個 channel 讀 16 MiB 的 cycles", "RD", "ACT", "PRE"],
      [[{"base": "原版：每個 cycle 一個命令", "row_column_bus": "修改：同一個 cycle 可再多發一個 row 命令"}[r["variant"]], r["measured_gbs"], f"{100 * float(r['fraction_of_peak']):.1f}%", r["cycles_16mib_one_channel"], r["RD"], r["ACT"], r["PRE"]] for r in rd("exp_command_bus.csv")])
groups = {}
for r in X:
    groups.setdefault((r["array"], r["M"], r["K"], r["N"]), set()).add(r["onnxim_cycles"])
same = sum(len(v) == 1 for v in groups.values())
T["summary"] = "\n".join([
    f"- 64x64x64 以上的 {len(big)} 個點，T1 誤差最大 {max(big):.2f}%；全部 {len(C)} 個點最大 {max(abs(float(r['error_pct'])) for r in C):.2f}%。",
    f"- 以 cycle 數看，ONNXim 減 RTL 在 16x16 是 {diff('16x16')[0]:+d}～{diff('16x16')[-1]:+d}，在 32x32 是 {diff('32x32')[0]:+d}～{diff('32x32')[-1]:+d}，不隨矩陣變大而增加。",
    f"- 加速比：64x64x64 以上最大誤差 {max(abs(e) for e, g in sp if g):.1f}%；全部 {len(sp)} 個案例中有 {sum(abs(e) > 5 for e, _ in sp)} 個超過 5%，最大 {max(abs(e) for e, _ in sp):.1f}%。",
    f"- 記憶體速度（2 種）與切塊方式（2 種）組合出的 {len(X)} 次模擬全部通過單次檢查：{'是' if all(r['checker'] == 'PASS' for r in X) else '否'}；"
    f"{len(groups)} 個點中有 {same} 個在 4 種組合下 cycle 數完全相同；運算中途等資料的 cycle 數最大為 {max(int(r['gap_cycles']) for r in X)}。",
    f"- 同一個定義下（見下表），ONNXim 減 RTL 在 16x16 是 {sdiff('16x16')[0]:+d}～{sdiff('16x16')[-1]:+d}，在 32x32 是 {sdiff('32x32')[0]:+d}～{sdiff('32x32')[-1]:+d}。",
    f"- 下面的公式與模擬結果相同的有 {sum(r['formula_cycles'] == r['onnxim_cycles'] for r in X)}/{len(X)}。"])

name = {"dram_only": "只測 DRAM 模型", "system": "經過 DMA 與 interconnect"}
pat = {"seq": "連續讀", "seq_write100": "連續寫", "rand": "隨機讀（32 bytes）", "weight_load_1024x8192": "載入 8 MiB weight"}
table("bw", ["量法", "stack 數", "DMA 寬度（bytes/cycle）", "存取方式", "尖峰 GB/s", "實測 GB/s", "佔尖峰", "不超過尖峰"],
      [[name[r["method"]], r["stacks"], r["dma_bytes_per_cycle"] or "—", pat[r["pattern"]], r["peak_gbs"], r["measured_gbs"], f"{100 * float(r['fraction_of_peak']):.1f}%", r["checker"]] for r in B if r["variant"] == "base"])
v = {"page1k": "一列改成 1 KB（`dq: 64`、`column: 128`）", "m2ndp": "位址對應改成 `M2NDP`"}
table("variant", ["改動（1 個 stack、連續讀）", "實測 GB/s", "佔尖峰"], [[v[r["variant"]], r["measured_gbs"], f"{100 * float(r['fraction_of_peak']):.1f}%"] for r in B if r["variant"] != "base"])
c = {r["command"]: int(r["count"]) for r in rd("dram_commands.csv")}
T["commands"] = (f"- 一個 channel 連續讀 16 MiB 共 {c['dram_cycles']} cycles，發出 {c['RD']} 個 RD、{c['ACT']} 個 ACT、{c['PRE']} 個 PRE，"
                 f"合計佔 {100 * (c['RD'] + c['ACT'] + c['PRE']) / c['dram_cycles']:.1f}% 的 cycle。這個模型每個 channel 每個 cycle 只能發一個命令，所以換列會佔掉讀取的時間。\n"
                 f"- 每個 ACT 只讀 {c['bytes_per_ACT']} bytes。\n"
                 f"- refresh 是 {c['REFab'] + c['REFsb']} 次；照 preset 的 `nREFI` 3900 cycles，應該有 {c['dram_cycles'] // 3900} 次。")
table("negative", ["植入的錯誤", "預期", "檢查結果", "檢查回報的原因"], [[r["injected"], r["expected"], r["checker"], r["reason"] or "—"] for r in NEG])
V, VM, VN = rd("conv_bytes.csv"), rd("conv_model.csv"), rd("conv_negative.csv")
A = [f"{d}x{d}" for d in (16, 32, 64, 128)]
hand = [r for r in V if r["group"] == "basic" and r["spad_kib"] == "8192"]
shape = lambda r: f"{r['H']}x{r['H']}，{r['k']}x{r['k']}，stride {r['stride']}，{r['C']} → {r['M']}"
table("convhand", ["輸入、kernel、channel", "手算的 weight bytes"] + [f"{a} 讀取" for a in A] + [f"{a} 上游原版" for a in A],
      [[k, next(r["weight_bytes"] for r in hand if shape(r) == k)] + [next(r[c] for r in hand if shape(r) == k and r["array"] == a) for c in ("weight_read", "upstream_weight_read") for a in A]
       for k in dict.fromkeys(map(shape, hand))])
tot = lambda a, c: sum(int(r[c]) for r in V if r["group"] == "resnet50" and r["array"] == a)
pct = lambda a, c, e: f"{100 * tot(a, c) / tot(a, e):.1f}%"
table("convr50", ["陣列", "weight 讀取", "activation 讀取", "輸出寫出"], [[a, pct(a, "upstream_weight_read", "weight_expected"), pct(a, "upstream_act_read", "act_expected"), pct(a, "upstream_out_written", "out_expected")] for a in A])
T["convsum"] = (f"單層卷積 {len(V)} 個設定，{sum(r['checker'] == 'PASS' for r in V)} 個 PASS：{len(hand) // 4} 種手算的卷積（四種陣列、兩種容量），"
                f"加上 ResNet-50 的 {sum(r['group'] == 'resnet50' for r in V) // 4} 種不重複的卷積層（四種陣列）。weight bytes 與 MAC 數另外和 P4a 的 `workloads.csv` 核對。\n"
                f"negative test：{sum(r['expected'] == 'FAIL' for r in VN)} 個植入的錯誤{'都' if all(r['as_expected'] == 'yes' for r in VN) else '**沒有全部**'}抓得到，{sum(r['expected'] == 'PASS' for r in VN)} 個對照組{'都' if all(r['as_expected'] == 'yes' for r in VN) else '**沒有全部**'} PASS。")
table("convneg", ["植入的錯誤", "預期", "檢查結果", "檢查回報的原因"], [[r["injected"], r["expected"], r["checker"], r["reason"] or "—"] for r in VN])
table("convmodel", ["陣列", "MAC 數", "模型的 weight bytes", "讀到的不重複 weight", "weight 總讀取量", "檢查", "ONNXim 的算法：運算 cycles", "P4a 預測的運算 cycles", "倍數"],
      [[r["array"], r["macs"], r["weight_bytes"], r["weight_unique"], r["weight_read"], r["checker"], r["compute_cycles_per_kernel_position"], r["p4a_compute_cycles"],
        f"{int(r['compute_cycles_per_kernel_position']) / int(r['p4a_compute_cycles']):.2f}"] for r in VM])

import report_llm  # noqa: E402
T.update(report_llm.T)
import report_resnet50  # noqa: E402
T.update(report_resnet50.T)

path = HERE / "README.md"
old = path.read_text()
new = re.sub(r"(<!-- table:(\w+) -->\n).*?(<!-- /table:\2 -->)", lambda m: m[1] + T.pop(m[2]) + "\n" + m[3], old, flags=re.S)
if T:
    sys.exit(f"README.md 缺少標記：{sorted(T)}")
if "--check" in sys.argv:
    print("PASS" if new == old else "FAIL：README.md 的表格與 CSV 不一致")
    sys.exit(new != old)
path.write_text(new)
