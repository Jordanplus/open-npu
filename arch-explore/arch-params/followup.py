#!/usr/bin/env python3
"""事後對照 F1～F31：獨立複查看過正式結果之後才提出的問題，用來看結論在什麼情況下會改變。不是 §3.4 的正式點，也不改它的門檻。

用法（都用 .work/p4d/onnxim/venv/bin/python）：
  followup.py build        編譯 F28～F31 用的 Simulator（activation 的讀取也依切塊連續存放）。已是最新的不重編
  followup.py run [-j N]   同時最多 N 個模擬（預設、上限都是 4），寫 followup.csv。跑過而且 Simulator、設定、模型都沒變的 log 會沿用，並重新檢查
  followup.py report       由 sweep.csv、sweep_ops.csv、followup.csv 算出 README.md 引用的比較，不模擬
每一點都通過 p4d.py 的檢查（讀寫量、MAC 數、指令數、時間下限等於手算），但沒有像正式點那樣由 check.py 獨立重算。
"""
import sweep  # noqa: E402  必須最先 import
import sys
from concurrent.futures import ThreadPoolExecutor
from p4d import *  # noqa: E402, F403
import check  # noqa: E402

PRE, DEC, DEC640 = "llama3-8b-prefill-p512-b1", "llama3-8b-decode-b32", "llama3-8b-decode-c640-b32"
llm.WORKLOADS[DEC640] = (1, 640, 32)                           # 512 + 256 ÷ 2：回答 256 tokens 時 context 的平均長度
CAP = dict(large={}, middle=dict(spad=2048, acc=1024), start=dict(spad=1024, acc=512))
ACT = ("followup-activation-packed", [llm.TILING_PATCH, llm.PACKED_PATCH, str(HERE / "followup-activation-packed.patch")])
FIELDS = ["point", "topic", "config", "workload", "change", "cycles", "read_bytes", "write_bytes", "limit_wait_cycles", "checker", "log"]
LOGS = lib.LOGS / "p4d-followup"


def points():
    """{編號: dict(topic, p, workload, change, 其他選項)}。沒有寫 change 的，做法和正式點的 B 切塊相同。"""
    out = []
    one = lambda cap, **k: point(128, q=6, merge=1, **CAP[cap], **k)
    four = lambda cap, q=6, merge=1, **k: point(64, 4, q=q, merge=merge, **CAP[cap], **k)
    add = lambda topic, p, workload, change="", **k: out.append(dict(topic=topic, p=p, workload=workload, change=change, **k))
    for cap in CAP:
        for q in (6, 12, 24): add("queue", four(cap, q, 0), "resnet50-fastest")
    add("queue", four("middle"), "resnet50-fastest")
    for w in (PRE, DEC): add("same_capacity", one("middle"), w)
    two = dict(stacks=2, dma=512)
    for p in (*(four(c, **two) for c in CAP), one("start", **two)):
        for w in (PRE, DEC): add("two_stacks", p, w, "2 個 stack，合計 DMA 512")
    for p in (one("large"), one("start"), *(four(c) for c in CAP)): add("context", p, DEC640, "context 640")
    add("no_overlap", four("large"), DEC, "不重疊；attention 每塊 1x448", overlap="no", attn=(1, 448))
    add("no_overlap", four("middle"), DEC, "不重疊", overlap="no")
    for cap, w in (("start", PRE), ("start", DEC), ("middle", PRE), ("large", PRE)): add("activation", four(cap), w, "activation 的讀取也連續存放", act=True)
    return {f"F{i}": x for i, x in enumerate(out, 1)}


def run_point(name, x):
    p, w, cfg, log = x["p"], x["workload"], config(x["p"]), LOGS / f"{name}.log"
    if x["topic"] == "queue":
        tiles = tiles_of_resnet(p, "fastest")
        text, err = resnet.run_model(cfg, write_resnet("fastest", tiles), log, simulator("tiles"))
        e, r, _ = check_resnet(text, err, cfg, p, "fastest", tiles)
    else:
        tiles = tiles_of(w, p, "searched_packed") | ({"attn": x["attn"]} if "attn" in x else {})
        sim = (fresh(*ACT) or sys.exit("先執行 followup.py build")) if x.get("act") else sweep.simulator_of(dict(kind="layer", tiling="searched_packed", overlap=x.get("overlap", "yes")))
        text, err = llm.run_layers(cfg, w, log, simulator=sim, edit=llm.write_tiles(w, tiles))
        e, r, want = check_layer(text, err, cfg, p, w, tiles)
        if want and x.get("overlap") == "no": e = sweep.one_sequence(e, r["ops"])
    row = dict(point=name, topic=x["topic"], config=name_of(p), workload=w, change=x["change"], checker="PASS" if not e else "FAIL: " + "；".join(e[:4]), log=lib.rel(log))
    if not e: row.update(cycles=r["sim_cycles"], read_bytes=r["dram"]["read_bytes"], write_bytes=r["dram"]["write_bytes"], limit_wait_cycles=sum(c["limit_wait"] for c in r["limits"]))
    print(name, row["config"], w, x["change"], row.get("cycles", "-"), row["checker"], flush=True)
    return row


def run(jobs):
    if not 1 <= jobs <= 4: sys.exit("同時最多 4 個模擬")
    lib.stage()
    with ThreadPoolExecutor(jobs) as pool: rows = list(pool.map(lambda a: run_point(*a), points().items()))
    write_csv(HERE / "followup.csv", rows, FIELDS)
    return all(r["checker"] == "PASS" for r in rows)


def report():
    rows, ops = check.read(HERE / "sweep.csv"), check.read(HERE / "sweep_ops.csv")
    follow = check.read(HERE / "followup.csv")
    if [r["point"] for r in follow] != list(points()) or any(r["checker"] != "PASS" for r in follow): sys.exit("FAIL：followup.csv 不完整，或有沒通過的點")
    at = {r["point"]: r for r in rows + follow}
    c, head = lambda n: int(at[n]["cycles"]), lambda n: int(at[n]["output_layer_cycles"])
    moved = lambda n: int(at[n]["read_bytes"]) + int(at[n]["write_bytes"])

    def T(pre, dec, n=256, heads=None):
        """T(N)。pre、dec 是點的編號；事後對照沒有輸出層，heads 寫借用哪兩點的，"" 是只算 32 層。"""
        a, b = (0, 0) if heads == "" else (head(x) for x in heads or (pre, dec))
        return 32 * c(pre) + a + n * (32 * c(dec) + b) / 32
    ns = lambda f: "、".join(f"{f(n):.3f}" for n in check.TOKENS)
    print("以下的 N 依序是", check.TOKENS)
    print("\n1. ResNet-50，4 個 64x64，Q = 6、12、24 一列與 Q = 6 多列")
    for cap, names in check.QUEUE_POINTS.items(): print(f"   {cap}:", *(c(n) for n in names), f"；多列比 Q = 12 快 {check.slower(c(names[1]), c(names[3])):.1f}%，Q = 12 比 Q = 24 慢 {check.slower(c(names[1]), c(names[2])):.1f}%")
    print("\n2. 選出的容量（C2、C4）÷ 1 個 128x128：大容量", ns(lambda n: T("C2", "C4", n) / T("L5", "L2", n)), "；起點", ns(lambda n: T("C2", "C4", n) / T("L15", "L13", n)),
          "；同樣 2 MiB／1 MiB（F11、F12，輸出層借用起點的）", ns(lambda n: T("C2", "C4", n) / T("F11", "F12", n, ("L15", "L13"))))
    print("\n3. 2 個 stack，只算 32 層。4 個 64x64 的中、起點 ÷ 大容量", *(ns(lambda n: T(*x, n, "") / T("F13", "F14", n, "")) for x in (("F15", "F16"), ("F17", "F18"))), "；起點比選出的容量慢", f"{check.slower(T('F17', 'F18', heads=''), T('F15', 'F16', heads='')):.1f}%")
    print("   4 個 64x64（中、起點）÷ 1 個 128x128（起點）", *(ns(lambda n: T(*x, n, "") / T("F19", "F20", n, "")) for x in (("F15", "F16"), ("F17", "F18"))))
    print("   加第二個 stack，decode 快", *(f"{a}→{b} {check.slower(c(a), c(b)):.1f}%" for a, b in (("L7", "F14"), ("C4", "F16"), ("L17", "F18"), ("L13", "F20"))), "；T(256) 快", *(f"{check.slower(T(*a, heads=''), T(*b, heads='')):.1f}%" for a, b in ((("C2", "C4"), ("F15", "F16")), (("L15", "L13"), ("F19", "F20")))))
    print("\n4. context 640：大容量", ns(lambda n: T("L9", "F23", n, ("L9", "L7")) / T("L5", "F21", n, ("L5", "L3"))), "；選出的容量 ÷ 128 大容量", ns(lambda n: T("C2", "F24", n, ("C2", "C4")) / T("L5", "F21", n, ("L5", "L3"))),
          "；起點", ns(lambda n: T("L19", "F25", n, ("L19", "L17")) / T("L15", "F22", n, ("L15", "L13"))), "；選出的容量比大容量慢", f"{check.slower(T('C2', 'F24', heads=('C2', 'C4')), T('L9', 'F23', heads=('L9', 'L7'))):.1f}%")
    print("\n5. 不重疊：大容量改用 1x448", ns(lambda n: T("L9", "F26", n, ("L9", "L7")) / T("L5", "S1", n)), "；選出的容量 ÷ 128 大容量", ns(lambda n: T("C2", "F27", n, ("C2", "C4")) / T("L5", "S1", n)))
    print("\n6. activation 的讀取也連續存放：prefill 一層", *(f"{a}→{b} {c(a)}→{c(b)}" for a, b in (("L19", "F28"), ("C2", "F30"), ("L9", "F31"))), "；起點比 128 慢", f"{check.slower(c('L19'), c('L15')):.1f}%→{check.slower(c('F28'), c('L15')):.1f}%")
    s, big = ("L19", "L17"), ("L9", "L7")
    each = lambda pre, dec, heads=None: T(pre, dec, 1, heads) - T(pre, dec, 0, heads)
    even = (T("F28", "F29", 0, s) - T("L15", "L13", 0)) / (each("L15", "L13") - each("F28", "F29", s))
    print("   起點 4 個 64x64 ÷ 1 個 128x128", ns(lambda n: T("F28", "F29", n, s) / T("L15", "L13", n)), f"，相等的 N {even:.1f}；起點比大容量慢 {check.slower(T('F28', 'F29', heads=s), T('F31', 'L7', heads=big)):.1f}%")
    print("\n7. 平均每 cycle 讀寫 bytes：", *(f"{n} {moved(n) / c(n):.0f}" for n in ("L3", "L7", "C4", "L17", "L19", "L9")), f"；合計 DMA 128 時 C4 至少變成 {moved('C4') / 128 / c('C4'):.2f} 倍")
    low = lambda n, scale=1: sum(int(o["array_min_cycles"]) for o in ops if o["point"] == n) // scale
    best = 32 * (low("L15") + head("L15") / 32) + 8 * 32 * (low("L3") + head("L13") / 32)
    print("\n8. 只用公式。1 個 128x128 換成陣列最少需要的 cycles：4 個 64x64（大容量、選出的容量、起點）÷ 它", *(f"{T(*x) / best:.3f}" for x in (big, ("C2", "C4"), s)))
    fast = moved("L3") / (moved("C4") / c("C4"))
    wide = lambda n: 32 * c("L5") + head("L5") + n * (32 * max(fast, low("L3", 2)) + head("L3")) / 32
    print(f"   1 個 128x128 每 cycle 收兩列 weight：decode 一層陣列最少 {low('L3', 2)}；照 C4 的實際頻寬，等資料要 {fast:.0f}。4 個 64x64 大容量 ÷ 它 {ns(lambda n: T(*big, n) / wide(n))}；選出的容量 {ns(lambda n: T('C2', 'C4', n) / wide(n))}")
    return True


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["build"]: build(dict([ACT])); ok = bool(fresh(*ACT))
    elif a[:1] == ["run"] and (len(a) == 1 or len(a) == 3 and a[1] == "-j"): ok = run(int(a[2]) if a[1:] else 4)
    elif a == ["report"]: ok = report()
    else: sys.exit(__doc__)
    sys.exit(not ok)
