"""README.md 中 LLM 部分的表格與數字，由 results.csv、llm_*.csv 產生。report.py 會呼叫；只用標準函式庫。"""
import results
from lib import HERE
from llm import DECODE, L, P512, P2048, WORKLOADS, name_of, pt

rd = lambda n: results.load(HERE / n)
R = {(r["workload"], r["config"]): r for r in results.load() if r["workload"].startswith("llama3-")}
O = {}
for r in rd("llm_ops.csv"):
    O.setdefault((r["workload"], r["config"]), {})[r["op"]] = r
T = {}
DIMS = (16, 32, 64, 128)
TITLE = {"llama3-8b-decode-b1": "decode，batch 1", "llama3-8b-decode-b8": "decode，batch 8", "llama3-8b-decode-b32": "decode，batch 32",
         P512: "prefill，512 tokens", P2048: "prefill，2048 tokens"}
D1, D8, D32 = DECODE
kib = lambda s: f"{s} KiB" if s < 1024 else f"{s // 1024} MiB"
at = lambda w, **k: R.get((w, name_of(pt(**k))))
cyc = lambda w, **k: int(at(w, **k)["model_cycles"])
ms = lambda c: f"{int(c) / 1e6:,.1f}"
pct = lambda x: f"{100 * float(x):.0f}%"
x_ = lambda a, b: f"{a / b:.2f}"


def table(name, head, body):
    T[name] = "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, b)) + " |" for b in body])


def versus(r):
    """模擬值落在 P4a 上下限的哪裡。"""
    c = int(r["model_cycles"])
    return {"inside": "範圍內", "above_upper": f"**比上限慢 {100 * (c / int(r['p4a_upper_cycles']) - 1):.1f}%**", "below_lower": "**比下限快**"}[r["position"]]


arr = [f"{d}x{d}" for d in DIMS]
ALL = [D1, D8, D32, P512, P2048]

# 基準：四種陣列
body = []
for w in ALL:
    prev = None
    for d in DIMS:
        r = at(w, dim=d)
        if not r:
            continue
        c = int(r["model_cycles"])
        body.append([TITLE[w], f"{d}x{d}", ms(c), f"{float(r['tokens_per_s']):,.1f}" if r["tokens_per_s"] else "—", x_(prev, c) if prev else "—",
                     f"{ms(r['p4a_lower_cycles'])}～{ms(r['p4a_upper_cycles'])}", x_(c, int(r["p4a_lower_cycles"])), versus(r), pct(r["dram_utilization"]), pct(r["array_utilization"])])
        prev = c
table("llmbase", ["工作負載", "陣列", "時間（ms）", "每秒 token 數", "比前一個陣列快幾倍", "P4a 的下限～上限（ms）", "模擬 ÷ P4a 下限", "和 P4a 相比", "用到的 HBM2 尖峰頻寬", "PE 利用率"], body)

# DMA 寬度
body = []
for w in ALL[:4]:
    for d in DIMS:
        q = {b: at(w, dim=d, dma=b) for b in (16, 64, 128, 256)}
        best = int(q[256]["model_cycles"])
        body.append([TITLE[w], f"{d}x{d}"] + [f"{ms(q[b]['model_cycles'])}（{int(q[b]['model_cycles']) / best:.2f}）" if q[b] else "—" for b in q]
                    + [f"{int(q[16]['p4a_lower_cycles']) / int(q[256]['p4a_lower_cycles']):.2f}"])
table("llmdma", ["工作負載", "陣列", "DMA 16", "DMA 64", "DMA 128", "DMA 256", "P4a 預測：DMA 16 的下限是 256 的幾倍"], body)

# stack 數
body = []
for w in ALL[:4]:
    q = [at(w), at(w, stacks=2), at(w, stacks=4), at(w, stacks=2, dma=512), at(w, stacks=4, dma=1024)]
    body.append([TITLE[w]] + [ms(r["model_cycles"]) for r in q] + [f"{100 * (int(q[0]['model_cycles']) / int(q[4]['model_cycles']) - 1):.1f}%"])
q = [at(P2048), at(P2048, stacks=2, dma=512)]
body.append([TITLE[P2048], ms(q[0]["model_cycles"]), "—", "—", ms(q[1]["model_cycles"]), "—", f"{100 * (int(q[0]['model_cycles']) / int(q[1]['model_cycles']) - 1):.1f}%（2 個 stack）"])
table("llmstack", ["128x128", "1 個 stack，DMA 256", "2 個，DMA 256", "4 個，DMA 256", "2 個，DMA 512", "4 個，DMA 1024", "最快的一種比 1 個 stack 快"], body)

# scratchpad 與 accumulator
body = []
for w in (D1, D32, P512):
    for k, v in [("spad", s) for s in (256, 512, 1024, 4096, 8192, 32768)] + [("acc", a) for a in (256, 512, 4096)] + [("spad", (1024, 512))]:
        k = dict(spad=v[0], acc=v[1]) if isinstance(v, tuple) else {k: v}
        r = at(w, **k); p = dict(spad=8192, acc=1024) | k
        body.append([TITLE[w], kib(p["spad"]), kib(p["acc"]), ms(r["model_cycles"]), x_(int(r["model_cycles"]), cyc(w)), f"{int(r['dram_bytes']) / 1e9:.1f}", f"{int(r['p4a_transfer_bytes']) / 1e9:.1f}", versus(r)])
for s, a in ((1024, 1024), (8192, 1024), (8192, 512)):
    r = at(P2048, spad=s, acc=a)
    body.append([TITLE[P2048], kib(s), kib(a), ms(r["model_cycles"]), x_(int(r["model_cycles"]), cyc(P2048)), f"{int(r['dram_bytes']) / 1e9:.1f}", f"{int(r['p4a_transfer_bytes']) / 1e9:.1f}", versus(r)])
table("llmspad", ["128x128", "scratchpad", "accumulator", "時間（ms）", "是基準的幾倍", "搬運量（GB）", "P4a 的搬運量（GB）", "和 P4a 相比"], body)

# accumulator 512、256 KiB 時加 stack
body = [[f"{d}x{d}", kib(a), f"{s} 個，DMA {b}", ms(r["model_cycles"]), pct(r["dram_utilization"]), pct(r["no_compute_fraction"])]
        for a, d, s, b in ((512, 128, 1, 256), (512, 128, 2, 512), (256, 128, 1, 256), (256, 128, 2, 512), (256, 128, 4, 1024), (256, 64, 1, 256)) for r in [at(P512, dim=d, stacks=s, dma=b, acc=a)]]
table("llmacc", ["陣列", "accumulator", "stack", "時間（ms）", "用到的 HBM2 尖峰頻寬", "運算單元全部閒置的時間"], body)

# 逐 op
OPN = {"attn.QKVgen": "Q、K、V projection", "attn.Attention": "attention（含 softmax）", "attn.proj": "output projection", "ffn.fc1": "gate 與 up projection", "ffn.act": "activation 與 gate 相乘",
       "ffn.fc2": "down projection", "attn.ln": "殘差相加與 normalization（attention 後）", "ffn.ln": "殘差相加與 normalization（FFN 後）", "lm_head": "輸出層"}
body = []
for w, k in ((D1, {}), (D32, {}), (D32, dict(dim=16)), (P512, {}), (P2048, {}), (D1, dict(spad=256)), (P512, dict(spad=256))):
    q = O[w, name_of(pt(**k))]; n = lambda o: 1 if o == "lm_head" else L["layers"]
    tot = sum(n(o) * int(v["cycles"]) for o, v in q.items())
    for o in OPN:
        v = q.get(o)
        if not v or n(o) * int(v["cycles"]) < 0.005 * tot:
            continue
        mb = (int(v["read_bytes"]) + int(v["write_bytes"])) / 1e6
        body.append([TITLE[w], f"{k.get('dim', 128)}x{k.get('dim', 128)}" + ("，scratchpad 256 KiB" if "spad" in k else ""), OPN[o], pct(n(o) * int(v["cycles"]) / tot), f"{int(v['cycles']) / 1e3:,.0f}", f"{int(v['array_min_cycles']) / 1e3:,.0f}",
                     f"{int(v['p4a_compute_cycles']) / 1e3:,.0f}" if v["p4a_compute_cycles"] else "沒有算", f"{int(v['vector_only']) / 1e3:,.0f}", f"{int(v['no_compute']) / 1e3:,.0f}",
                     f"{mb:,.0f}", f"{int(v['p4a_bytes']) / 1e6:,.0f}" if v["p4a_bytes"] else "沒有算"])
table("llmops", ["工作負載", "陣列", "op", "佔整個模型的時間", "時間", "陣列最少需要", "P4a 的運算", "只有向量單元在工作", "運算單元全部閒置", "搬運 MB", "P4a 的搬運 MB"], body)

# 換算、敏感度、negative test
S = rd("llm_scaling.csv")
table("llmscaling", ["工作負載", "設定", "直接模擬幾層", "模擬的 cycles", "1 層的 cycles x 層數", "誤差"],
      [[TITLE[r["workload"]], f"`{r['config']}`", r["layers"], r["sim_cycles"], r["predicted_cycles"], f"{float(r['error_pct']):+.3f}%"] for r in S])
V = rd("llm_sensitivity.csv")
sens = {(r["workload"], r["config"], r["variant"]): r for r in V}
body = []
for w, c in dict.fromkeys((r["workload"], r["config"]) for r in V if r["variant"] not in ("searched_tiling", "searched_bytes", "packed_weights", "searched_packed", "kv_addresses")):
    g = lambda v: f"{float(sens[w, c, v]['difference_pct']):+.2f}%" if (w, c, v) in sens else "—"
    body.append([TITLE[w], f"`{c}`", ms(R[w, c]["model_cycles"]), g("load_2d-1"), g("vector_x4"), g("vector_x16"), g("no_mem_limit")])
table("llmsens", ["工作負載", "設定", "正式結果（ms）", "第一次載入 weight 改回 2D - 1", "向量單元加寬 4 倍", "加寬 16 倍", "記憶體與 DMA 不受限"], body)
# 換切塊：st() 是用搜尋的切塊的 cycles
st = lambda w, **k: int(sens[w, name_of(pt(**k)), "searched_tiling"]["model_cycles"])
body = []
for w, ks in ((D1, (dict(), dict(spad=512), dict(spad=256))), (D32, (dict(), dict(spad=512), dict(spad=256))),
              (P512, (dict(), dict(spad=512), dict(spad=256), dict(acc=256), dict(stacks=2, dma=512, acc=256), dict(dma=64))), (P2048, (dict(), dict(spad=1024), dict(spad=1024, acc=512)))):
    for k in ks:
        p = dict(stacks=1, dma=256, spad=8192, acc=1024) | k
        built = [ms(cyc(w, **k)), x_(cyc(w, **k), cyc(w))] if at(w, **k) else ["沒有跑", "—"]
        body.append([TITLE[w], f"{p['stacks']} 個，DMA {p['dma']}", kib(p["spad"]), kib(p["acc"]), *built, ms(st(w, **k)), x_(st(w, **k), cyc(w)), x_(st(w, **k), st(w))])
table("llmtiling", ["128x128", "stack", "scratchpad", "accumulator", "內建切塊（ms）", "÷ 基準", "搜尋的切塊（ms）", "÷ 基準", "÷ 基準也用搜尋的切塊"], body)
# 切塊與 weight 存放方式分開看，都除以正式的基準
sb = lambda w, s: int(sens[w, name_of(pt(spad=s)), "searched_bytes"]["model_cycles"])
sp = lambda w, **k: int(sens[w, name_of(pt(**k)), "searched_packed"]["model_cycles"])
body = []
for w in (D1, D32, P512):
    for s in (8192, 512, 256):
        g = lambda v: x_(int(sens[w, name_of(pt(spad=s)), v]["model_cycles"]), cyc(w)) if (w, name_of(pt(spad=s)), v) in sens else "—"
        body.append([TITLE[w], kib(s), x_(cyc(w, spad=s), cyc(w)), g("searched_bytes"), g("searched_tiling"), g("packed_weights"), g("searched_packed")])
table("llmpacked", ["128x128", "scratchpad", "內建切塊，一列一列存放（正式結果）", "第一版搜尋，一列一列存放", "搜尋的切塊，一列一列存放", "內建切塊，連續存放", "搜尋的切塊，連續存放"], body)
kv = [abs(int(r["model_cycles"]) / int(r["base_model_cycles"]) - 1) * 100 for r in V if r["variant"] == "kv_addresses"]
T["llmkv"] = f"  改成讀各自的位址後，{len(kv)} 個受影響的設定，時間最多差 {max(kv):.3f}%。"
N = rd("llm_negative.csv")
table("llmneg", ["植入的錯誤", "預期", "檢查結果", "檢查回報的原因"], [[r["injected"], r["expected"], r["checker"], r["reason"].replace("|", "、") or "—"] for r in N])

# 逐點比較的統計
rows = list(R.values())
cnt = lambda p: sum(r["position"] == p for r in rows)
ratio = lambda p: [int(r["model_cycles"]) / int(r["p4a_lower_cycles"]) for r in rows if p(r)]
T["llmcount"] = (f"{len(rows)} 點都通過檢查。和 P4a 的上下限比：{cnt('inside')} 點在範圍內，{cnt('above_upper')} 點比上限慢，{cnt('below_lower')} 點比下限快。"
                 if all(r["checker"] == "PASS" for r in rows) else f"**有 {sum(r['checker'] != 'PASS' for r in rows)} 點沒有通過檢查**")
body = [[TITLE[r["workload"]], f"{r['array_dim']}x{r['array_dim']}", r["stacks"], r["dma_bytes_per_cycle"], kib(int(r["spad_kib"])), kib(int(r["acc_kib"])),
         ms(r["model_cycles"]), f"{ms(r['p4a_lower_cycles'])}～{ms(r['p4a_upper_cycles'])}", x_(int(r["model_cycles"]), int(r["p4a_upper_cycles"]))]
        for r in rows if r["position"] != "inside"]
table("llmout", ["工作負載", "陣列", "stack", "DMA", "scratchpad", "accumulator", "模擬（ms）", "P4a 的下限～上限（ms）", "模擬 ÷ 上限"], sorted(body, key=lambda b: -float(b[-1])))

# 結論裡的數字
up_ = lambda w, a, b, **k: cyc(w, dim=a, **k) / cyc(w, dim=b, **k)
more = lambda a, b: f"{100 * (a / b - 1):.0f}%"
s2 = lambda w, **k: f"{100 * (cyc(w, **k) / cyc(w, stacks=2, dma=512, **k) - 1):.1f}%"
att = O[P2048, name_of(pt())]["attn.Attention"]
load = [abs(float(r["difference_pct"])) for r in V if r["variant"] == "load_2d-1"]
pc1 = lambda a, b: f"{100 * (a / b - 1):.1f}%"
near = lambda *ws, **k: f"{max(abs(100 * (cyc(w, **(k or dict(acc=512))) / cyc(w) - 1)) for w in ws):.1f}"      # 和基準最多差幾 %
sweep = lambda d: next(int(r["total_cycles_lower"]) for r in results.load(HERE.parent / "bandwidth/sweep.csv")
                       if (r["workload"], r["array_dim"], r["mem_bytes_per_cycle"], r["dma_bytes_per_cycle"], r["spad_kib"]) == (P2048, str(d), "256", "16", "8192"))
vs = lambda v: int(sens[P2048, name_of(pt()), v]["model_cycles"])
vec = lambda v: f"{100 * (cyc(P2048) / vs(v) - 1):.1f}"
x3 = lambda f, s: "、".join(x_(f(w, spad=s), cyc(w)) for w in (D1, D32, P512))
fc1 = O[D1, name_of(pt(spad=256))]["ffn.fc1"]
slow = (int(fc1["read_bytes"]) + int(fc1["write_bytes"])) / int(fc1["cycles"])          # 每列連續讀 256 bytes 時的速度
inside = lambda v: int(at(P2048)["p4a_lower_cycles"]) <= vs(v) <= int(at(P2048)["p4a_upper_cycles"])
T["llmconclusion"] = "\n".join([
    f"1. **decode 每加大一級陣列只快約 2 倍：預測正確。** batch 1 是 {up_(D1, 16, 32):.2f}、{up_(D1, 32, 64):.2f}、{up_(D1, 64, 128):.2f} 倍；"
    f"batch 32 是 {up_(D32, 16, 32):.2f}、{up_(D32, 32, 64):.2f}、{up_(D32, 64, 128):.2f} 倍，第一級較大是因為 32 列在 16x16 要分兩塊算，P4a 也預測到了。"
    f"128x128 在 batch 1、8、32 時每秒合計 {float(at(D1)['tokens_per_s']):.1f}、{float(at(D8)['tokens_per_s']):.0f}、{float(at(D32)['tokens_per_s']):.0f} 個 token。",
    f"2. **一個 HBM2 stack 夠一個 128x128 陣列使用：正確。** 加到 2 個 stack、DMA 同時加寬到 512，decode batch 1 快 {s2(D1)}，batch 32 快 {s2(D32)}，prefill（512 tokens）快 {s2(P512)}。"
    f"accumulator 由 1 MiB 縮到 512 KiB 也夠（prefill 512 tokens 與 decode 和 1 MiB 相差 {near(P512, D1, D32)}% 以內，2048 tokens 慢 {pc1(cyc(P2048, acc=512), cyc(P2048))}）。縮到 256 KiB 時，內建的切塊會讓 prefill 頻寬不夠用，慢 {more(cyc(P512, acc=256), cyc(P512))}，加到 2 個 stack 可快 {s2(P512, acc=256)}；"
    f"但不加 stack、只換切塊，時間就是基準的 {x_(st(P512, acc=256), cyc(P512))} 倍，所以這不是需要第二個 stack 的證據。P4a 說過 accumulator 只有 256 KiB 時搬運量會變多，但沒有預測到頻寬會不夠。",
    f"3. **DMA 16 bytes/cycle 時加大陣列沒有好處：decode 正確，prefill 要到 64x64 以上才成立。** decode batch 1 四種陣列都是每秒 {min(float(at(D1, dim=d, dma=16)['tokens_per_s']) for d in DIMS):.2f}～{max(float(at(D1, dim=d, dma=16)['tokens_per_s']) for d in DIMS):.2f} 個 token；batch 32 從 32x32 起不再變快。"
    f"prefill（512 tokens）由 16x16 到 32x32、64x64 仍快 {up_(P512, 16, 32, dma=16):.2f}、{up_(P512, 32, 64, dma=16):.2f} 倍，到 128x128 才停（{up_(P512, 64, 128, dma=16):.2f} 倍）。用 P4a 的公式在 512 tokens 重算，128x128 還能再快 "
    f"{int(at(P512, dim=64, dma=16)['p4a_lower_cycles']) / int(at(P512, dma=16)['p4a_lower_cycles']):.2f} 倍（事先寫下的預測只有 2048 tokens，是 {sweep(64) / sweep(128):.2f} 倍），**模擬沒有看到**，因為搬運量比 P4a 估的多（見第 5 點）。",
    f"4. **最先卡住的因素（128x128）：** decode 是陣列每個 cycle 只能收下一列 weight；DMA 比 128 窄時換成 DMA；都夠寬之後，加 stack 幾乎沒有用。"
    f"prefill 是 PE 數量；DMA 64 時慢 {more(cyc(P512, dma=64), cyc(P512))}。",
    f"5. **P4a 低估了 prefill 的搬運量。** 128x128、2048 tokens 時 ONNXim 搬 {int(at(P2048)['dram_bytes']) / 1e9:.0f} GB，P4a 是 {int(at(P2048)['p4a_transfer_bytes']) / 1e9:.0f} GB，因為 ONNXim 每一塊都重讀 activation 與 weight。"
    f"所以 128x128 的 prefill 需要約 128 bytes/cycle 的 DMA，不是 P4a 說的 32～64。**這和切塊方式有關，不是硬體的限制**：prefill（512 tokens）配 DMA 64，內建切塊比 DMA 256 慢 {more(cyc(P512, dma=64), cyc(P512))}，換成搜尋的切塊慢 {more(st(P512, dma=64), cyc(P512))}，有改善但還沒有接近 P4a。",
    f"6. **P4a 漏掉 softmax，影響多大取決於向量單元的寬度。** 128x128、2048 tokens 的 prefill，attention 佔 {pct(L['layers'] * int(att['cycles']) / cyc(P2048))}，其中 {pct(int(att['vector_only']) / int(att['cycles']))} 的時間只有向量單元在工作；整體比 P4a 的上限慢 {pc1(cyc(P2048), int(at(P2048)['p4a_upper_cycles']))}。"
    f"寬度是假設值，上游的 128x128 設定是 4 倍或 16 倍寬：加寬 4 倍快 {vec('vector_x4')}%，16 倍快 {vec('vector_x16')}%，{'兩種都落在 P4a 的上下限內' if inside('vector_x4') and inside('vector_x16') else '仍有設定超過 P4a 的上限'}。",
    f"7. **scratchpad 256 KiB 變慢，主因是怎麼切塊、weight 怎麼存放，不是容量放不下。** 用 ONNXim 內建的做法，decode batch 1、batch 32、prefill（512 tokens）的時間是基準的 {x3(cyc, 256)} 倍，512 KiB 是 {x3(cyc, 512)} 倍，1 MiB 以上和基準相差 {near(D1, D32, P512, spad=1024)}% 以內。"
    f"容量不變，把 weight 改成依切塊連續存放，並換成搜尋的切塊，256 KiB 是 {x3(sp, 256)} 倍。所以 P4a 說 scratchpad 對 decode 幾乎沒有影響，**這裡沒有推翻它**，但前提是軟體要這樣存放 weight。\n"
    f"   - **只換切塊不一定變快**：weight 維持 ONNXim 的一列一列存放時，第一版搜尋只求搬運量最少，decode 在 512 KiB 反而比內建規則慢 {pc1(sb(D1, 512), cyc(D1, spad=512))}（batch 1）與 {pc1(sb(D32, 512), cyc(D32, spad=512))}（batch 32），"
    f"因為每列只連續讀 256 bytes，DRAM 的讀取速度掉到約 {slow:.0f} bytes/cycle；同一組切塊只要把 weight 連續存放，就是基準的 {x_(sp(D1, spad=512), cyc(D1))} 與 {x_(sp(D32, spad=512), cyc(D32))} 倍。\n"
    f"   - 2048 tokens 的 prefill 在 1 MiB 要 {ms(cyc(P2048, spad=1024))} ms，因為一半的 scratchpad 放不下一個 head 的 KV 時，內建規則一次只算一個 query；只換切塊就是 {ms(st(P2048, spad=1024))} ms，和 8 MiB 的 {ms(cyc(P2048))} ms 幾乎相同。",
    f"8. **第一次載入 weight 的 D + 15 不影響結論，P5a 的 RTL 也證實它在 64x64、128x128 成立**：改回 2D - 1，64x64 與 128x128 的時間最多差 {max(load):.1f}%。",
])
