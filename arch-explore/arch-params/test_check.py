#!/usr/bin/env python3
"""測試 check.py 的判斷規則與 sweep.py 的流程，不跑模擬。先執行一次 sweep.py small（產生小案例的 log 與 CSV）。

用法：.work/p4d/onnxim/venv/bin/python test_check.py         用小案例的結果
      .work/p4d/onnxim/venv/bin/python test_check.py sweep   「CSV 被改過」改用正式的 sweep.csv，掃描完成後執行
  規則   用編造的小表格走過 §3.4「怎麼下結論」的每個分支，門檻的兩側都測；另測事後對照和正式答案不同時，規格留空
  CSV    改掉一格、少一列、換成別的 log，check.py 都要抓到；沒有改的對照組要 PASS
  流程   第二次檢驗沒過時不可以掃描；沿用的 log 要核對 Simulator 與設定；S1～S8 的重疊檢查是反過來的
結束碼 0 = 全部符合預期。
"""
import contextlib, io, re, sys, tempfile
sys.dont_write_bytecode = True
import sweep  # noqa: E402  必須最先 import
from p4d import *  # noqa: E402, F403
import check, holdout  # noqa: E401, E402

results = []


def expect(what, good):
    results.append(bool(good)); print("PASS " if good else "FAIL ", what, flush=True)


# ---------- 規則 ----------
M = 1_000_000


def table(**change):
    """編造的「整個模型 cycles」：所有設定一樣快，4 個 64x64 的理想值也一樣。change：改掉的點。"""
    m = {f"R{i}": M for i in range(1, 14)} | {f"L{i}": M for i in range(1, 20) if i not in (10, 11)} | {f"S{i}": M for i in range(1, 9)} | {f"O{i}": M for i in range(1, 5)}
    return m | dict(U1=M, U2=M, U3=4 * M, U4=4 * M) | change


def arrays(large, start, decode_large=None, decode_start=None, **change):
    """4 個 64x64 的 prefill 是 1 個 128x128 的 large、start 倍，decode 是 decode_large、decode_start 倍（不寫時和 prefill 相同）。重疊與不重疊相同。"""
    dl, ds = decode_large or large, decode_start or start
    return table(**{**dict.fromkeys(("L8", "L9"), round(M * large)), **dict.fromkeys(("L18", "L19"), round(M * start)), **dict.fromkeys(("L6", "L7", "S3", "S4"), round(M * dl)), **dict.fromkeys(("L16", "L17", "S7", "S8"), round(M * ds)), **change})


def field(c, name): return next(r["value"] for r in c["spec"] if r["field"] == name)


def said(c, text): return any(text in n for n in c["notes"])


def rules():
    print("== 第 1、2 題")
    q = lambda **k: field(check.conclude(table(R1=9 * M, **k)), "tag_queue_entries")
    slow = 1_050_001
    expect("Q：一列時 Q = 6 剛好慢 5.0% → 6", q(R2=1_050_000, R6=1_050_000) == 6)
    expect("Q：Q = 6 多 1 cycle，Q = 12 剛好 5.0% → 12", q(R2=slow, R3=1_050_000, R6=1_050_000) == 12)
    expect("Q：Q = 12 也超過 → 24", q(R2=slow, R3=slow, R6=slow) == 24)
    c = check.conclude(table(R2=slow, R3=slow, R4=slow))
    expect("Q：Q = 24 仍超過 → 留空，寫明沒有找到", field(c, "tag_queue_entries") == "" and field(c, "reservation_station_ex_entries") == "" and said(c, "沒有找到夠用的 Q"))
    remark = lambda c, name: next(r["note"] for r in c["spec"] if r["field"] == name)
    c = [c, check.conclude(table(R2=2 * M, R3=2 * M, R4=2 * M, R5=2 * M, R6=1_050_001))]
    expect("Q 留空的兩種情況：指令佇列與同時進行的指令數也留空，note 寫明原因與「Q 大於 14 時加到 32」", all(field(x, n) == "" and "Q 還沒有決定" in remark(x, n) for x in c for n in ("reservation_station_ex_entries", "max_in_flight_commands")) and all("由 16 加到 32" in remark(x, "reservation_station_ex_entries") for x in c))
    expect("結論一定註明 Q = 24 與不限的前提是指令佇列也加大", all(said(x, "運算指令佇列也由 16 筆加大") for x in (*c, check.conclude(table()))))
    expect("運算指令佇列：Q = 12 是 16 筆，Q = 24 是 32 筆", [field(check.conclude(table(R2=slow, R3=x, R6=slow)), "reservation_station_ex_entries") for x in (M, slow)] == [16, 32])
    many = lambda **k: (lambda c: (field(c, "command_spans_output_rows"), field(c, "tag_queue_entries")))(check.conclude(table(R2=2 * M, **k)))
    expect("多列：候選 Q 的一列比 R6 慢剛好 5.0% → 只加大 Q", many(R3=1_050_000, R5=M) == ("no", 12))
    expect("多列：多 1 cycle → 選多列，Q 維持 6", many(R3=1_050_001, R5=1_040_000, R7=M) == ("yes", 6))
    expect("多列比較慢 → 只加大 Q", many(R6=2 * M) == ("no", 12))
    expect("多列：R6 比 R7 慢剛好 5.0% → Q 維持 6", many(R3=2 * M, R4=2 * M, R5=2 * M, R6=1_050_000) == ("yes", 6))
    c = check.conclude(table(R2=2 * M, R3=2 * M, R4=2 * M, R5=2 * M, R6=1_050_001))
    expect("多列：多 1 cycle → 同時加大 Q，但 Q 留給使用者決定", (field(c, "command_spans_output_rows"), field(c, "tag_queue_entries")) == ("yes", "") and said(c, "同時加大 Q"))
    c = check.conclude(table())
    expect("都一樣快 → 都不改", (field(c, "tag_queue_entries"), field(c, "command_spans_output_rows"), field(c, "reservation_station_ex_entries")) == (6, "no", 16) and said(c, "都不必改"))
    expect("合併 query head：L1 慢剛好 5.0% 不列為要求，多 1 cycle 列為要求", [field(check.conclude(table(L1=x)), "sw_merge_query_heads") for x in (1_050_000, 1_050_001)] == ["no", "yes"])
    expect("以較慢的一方為底會得到不同答案時要寫明（慢 5.1% 有、慢 6% 沒有）", [said(check.conclude(table(L1=x)), "門檻附近") for x in (1_051_000, 1_060_000)] == [True, False])

    print("== 第 3 題")
    pick = lambda *a, **k: check.conclude(arrays(*a, **k))["pick"]
    expect("兩處都相同 → 1 個 128x128", pick(1, 1) == "1x128")
    expect("4 個 64x64 兩處都快 20% → 4 個 64x64", pick(0.8, 0.8) == "4x64")
    expect("只有大容量快、起點相同 → 4 個 64x64；反過來也一樣", pick(0.8, 1) == pick(1, 0.8) == "4x64")
    expect("一處快、另一處慢剛好 10.0% → 仍選快的", pick(0.8, 1.1) == pick(1.1, 0.8) == "4x64")
    c = [check.conclude(arrays(*a)) for a in ((0.8, 1.100001), (1.100001, 0.8))]
    expect("一處快、另一處慢超過 10% → 不選，陣列的欄位留空", all(x["pick"] is None and field(x, "arrays") == field(x, "array_dim") == field(x, "spad_kib_per_array") == field(x, "pe_accumulator_bits") == "" for x in c))
    expect("4 個 64x64 一處慢 20%、另一處相同 → 1 個 128x128，理由不是「都在 10% 以內」", pick(1.2, 1) == "1x128" and said(check.conclude(arrays(1.2, 1)), "結論（N = 256，可以重疊）：1 個 128x128，至少一處快"))
    over = dict.fromkeys(("L4", "L5", "L2", "L3", "S1", "S2"), 1_100_000)
    expect("4 個 64x64 快剛好 10.0% → 1 個 128x128；多 1 cycle → 4 個 64x64", [check.conclude(table(**{**over, "L4": x, "L5": x}))["pick"] for x in (1_100_000, 1_100_001)] == ["1x128", "4x64"])
    c = check.conclude(arrays(0.905, 1))
    expect("4 個 64x64 的時間是 0.905 倍：選它，但寫明另一種算法不到 10%", c["pick"] == "4x64" and said(c, "陣列切法在 8 MiB／1 MiB 的 T(256) 剛好在 10% 門檻附近"))
    c = check.conclude(arrays(4, 4, 0.8, 0.8))          # T(N) = P + N D ÷ 32：N = 64 是 5.6 對 3，256 是 10.4 對 9，1024 是 29.6 對 33
    rows = {(r["capacity"], r["output_tokens"], r["attention_overlap"]): r for r in c["choice"]}
    expect("T(N)：prefill + N x decode ÷ 32，三個 N 都和手算相同", [(rows["large", n, "yes"]["cycles_1x128"], rows["large", n, "yes"]["cycles_4x64"]) for n in (64, 256, 1024)] == [(3 * M, 5_600_000), (9 * M, 10_400_000), (33 * M, 29_600_000)])
    expect("時間相等的 N：手算是 480", all(r["breakeven_tokens"] == "480.0" for r in c["choice"]))
    expect("三個 N 的選擇不同時寫明取決於回答長度；全部相同時不寫", said(c, "選擇取決於回答長度") and c["pick"] == "1x128" and not said(check.conclude(arrays(0.8, 0.8)), "選擇取決於回答長度"))
    expect("一種硬體兩邊都快 → 沒有相等的 N，留空", all(r["breakeven_tokens"] == "" for r in check.conclude(arrays(0.8, 0.9))["choice"]))
    expect("只有 N = 256、可以重疊的列是判斷用的", {k for k, r in rows.items() if r["used_for_choice"] == "yes"} == {("large", 256, "yes"), ("start", 256, "yes")} and len(rows) == 12)
    c = check.conclude(arrays(0.8, 0.8, **dict.fromkeys(("S3", "S4", "S7", "S8"), M)))
    expect("不重疊時選擇不同 → 寫明取決於軟體，正式選擇不變", c["pick"] == "4x64" and said(c, "選擇取決於軟體") and not said(check.conclude(arrays(0.8, 0.8)), "選擇取決於軟體"))
    c = check.conclude(arrays(1, 1, L8=2 * M, L9=900_000, L6=800_000))
    r = next(r for r in c["choice"] if r["used_for_choice"] == "yes")
    expect("A、B 取較快的：prefill 用 L9、decode 用 L6", (r["prefill_points"], r["decode_points"], r["cycles_4x64"]) == ("L4;L9", "L2;L6", 900_000 + 8 * 800_000))
    expect("理想值比較快但沒有選上 → 註明重複讀取；理想值沒有比較快、或已經選上時不寫", [said(check.conclude(x), "資料重複讀取") for x in (arrays(1, 1, U3=3 * M), arrays(1, 1), arrays(0.8, 0.8, U3=3 * M))] == [True, False, False])
    c = check.conclude(arrays(0.8, 0.8, R11=2 * M))
    expect("ResNet-50 和選擇相反時寫明，不改變選擇", c["pick"] == "4x64" and said(c, "ResNet-50，多列，R11 ÷ R6 = 2.0000，和選擇相反") and not said(check.conclude(arrays(0.8, 0.8)), "和選擇相反"))
    m = arrays(0.8, 0.8); [m.pop(f"O{i}") for i in range(1, 5)]
    expect("O1～O4 沒有跑也能下結論，並寫明沒有跑", said(check.conclude(m), "prefill 2048，沒有跑") and check.conclude(m)["pick"] == "4x64")

    print("== 第 4 題與補點")
    start = lambda x: check.conclude(table(**dict.fromkeys([f"L{i}" for i in range(12, 20)] + ["S5", "S6", "S7", "S8"], x)))
    a, b = start(1_050_000), start(1_050_001)
    expect("起點慢剛好 5.0% → 維持 1 MiB、512 KiB，沒有補點", (field(a, "spad_kib_total"), field(a, "acc_kib_total"), a["triggers"]) == (1024, 512, []))
    expect("多 1 cycle → 觸發補點 (b)，容量留空", field(b, "spad_kib_total") == field(b, "acc_kib_total") == "" and [t[:3] for t in b["triggers"]] == ["(b)"])
    both = dict.fromkeys(("L14", "L15", "L12", "L13"), 2 * M)
    expect("只有沒選上的硬體在起點變慢 → 不觸發 (b)", check.conclude(arrays(0.8, 0.8, **both))["triggers"] == [] and check.conclude(arrays(0.8, 0.8, **both))["pick"] == "4x64")
    expect("4 個 64x64 的 prefill 慢剛好 10.0% → 不觸發 (a)；多 1 cycle → 觸發，並寫明是哪個容量", [[t[:3] + t[3:9] for t in check.conclude(table(L8=x, L9=x))["triggers"]] for x in (1_100_000, 1_100_001)] == [[], ["(a) 8 MiB"]])
    expect("兩個容量都觸發 (a) 時各列一項", len(check.conclude(table(**dict.fromkeys(("L8", "L9", "L18", "L19"), 2 * M), **dict.fromkeys(("L6", "L7", "L16", "L17"), M // 2)))["triggers"]) == 2)
    size = lambda c: tuple(field(c, n) for n in ("spad_kib_total", "acc_kib_total", "spad_kib_per_array", "acc_kib_per_array"))
    slow4 = lambda x, start=2 * M, **k: check.conclude(arrays(1, 1, **dict.fromkeys(("L1", "L2", "L3", "L4", "L5", "L12", "L13", "L14", "L15", "S1", "S2", "S5", "S6"), 3 * M), **{**dict.fromkeys(("L16", "L17", "L18", "L19"), start), **dict.fromkeys(("C1", "C2", "C3", "C4"), x), **k}))
    a, b, c = slow4(M), slow4(1_050_000), slow4(1_050_001)
    expect("補點 (b)：4 個 64x64 的起點是 2 倍慢。2 MiB／1 MiB 和大容量相同、慢剛好 5.0% → 用 2 MiB／1 MiB", all(x["pick"] == "4x64" and size(x) == (2048, 1024, 512, 256) and said(x, "改用 2 MiB、1 MiB") for x in (a, b)))
    expect("補點 (b)：多 1 cycle → 用 8 MiB／1 MiB，結論與規格都註明沒有找到最小值", size(c) == (8192, 1024, 2048, 256) and said(c, "沒有找到最小值") and all("沒有找到最小值" in remark(c, n) for n in ("spad_kib_total", "acc_kib_total")) and not said(b, "沒有找到最小值"))
    expect("補點 (b)：觸發的項目寫明已跑；規格的切塊用選出的容量那一組", "已跑" in c["triggers"][-1] and [next(r["evidence"] for r in x["spec"] if r["field"] == "sw_tiling_decode") for x in (slow4(M, C4=M - 1), c)] == ["C4", "L6"] and [field(slow4(M, C3=y, C4=z), "sw_tiling_decode") for y, z in ((M - 1, M), (M, M - 1))] == ["builtin", "searched_packed"])
    x = slow4(M, C1=3 * M, C2=2 * M, C3=1_100_000, C4=M)          # T(256) = 2 + 8 = 10 對 9，慢 11.1%；T(64) 是 4 對 3；T(1024) 是 34 對 33
    expect("補點 (b)：prefill 與 decode 各取較快的，三個 N 都和手算相同，只用 N = 256 決定", said(x, "慢 33.3%（N = 64）、11.1%（N = 256）、3.0%（N = 1024）") and size(x)[0] == 8192)
    x = slow4(M, start=1_050_000)
    expect("補點 (b)：起點已經在 5% 以內 → 維持起點，不看補點", size(x) == (1024, 512, 256, 128) and x["triggers"] == [] and not said(x, "補點 (b)"))
    x = check.conclude(table(**both, C1=M, C2=M, C3=M, C4=M, **dict.fromkeys(("L16", "L17", "L18", "L19"), 2 * M)))
    expect("補點 (b)：選的是 1 個 128x128 時，4 個 64x64 的補點不能拿來決定容量", x["pick"] == "1x128" and size(x) == ("",) * 4 and "已跑" not in "".join(x["triggers"]))
    slow_prefill = arrays(1, 1, **dict.fromkeys(("L18", "L19"), 2 * M))
    acc = lambda x: check.conclude(slow_prefill, 32, dict(L14=9 * M, L15=M, L18=9 * M, L19=2 * M, C7=9 * M, C8=x))
    words = ("加大 accumulator 就能消除差距", "只能消除一部分差距", "加大 accumulator 不能消除差距")
    expect("補點 (a)：加大後慢剛好 10.0%／多 1 cycle／只快剛好 5.0%（2,000,000 對 1,904,762 是 5.0% 以內）→ 三種說法", [[said(acc(x), t) for t in words] for x in (1_100_000, 1_100_001, 1_904_761, 1_904_762)] == [[True, False, False], [False, True, False], [False, True, False], [False, False, True]])
    expect("補點 (a)：沒有跑時只列出觸發；跑了也不改變其他規格", not said(check.conclude(slow_prefill), "補點 (a)") and "已跑" not in check.conclude(slow_prefill)["triggers"][0] and "已跑" in acc(M)["triggers"][0] and acc(M)["spec"] == check.conclude(slow_prefill)["spec"])
    m, open_ = arrays(0.8, 0.8, R2=2 * M, R3=2 * M, R4=2 * M, R5=2 * M), ("tag_queue_entries", "max_in_flight_commands", "command_spans_output_rows")
    after = lambda one: check.conclude(m, after={f"F{i}": M for i in range(1, 11)} | {n: one for n in ("F2", "F3", "F5", "F6", "F8", "F9")} | {n: 2 * M for n in ("F1", "F4", "F7")})
    a, b, c = check.conclude(m), after(1_050_001), after(1_050_000)
    expect("事後對照：沒有跑時照正式規則；三種容量都要 Q = 12 或多列，多列快剛好 5.0% → 和正式的「多列、Q = 6」不同，三個欄位留空並列出兩個選項；多 1 cycle → 相同，照填",
           [[field(x, n) for n in open_] for x in (a, b, c)] == [[6, 5, "yes"], [6, 5, "yes"], ["", "", ""]] and "一列、Q = 12" in remark(c, "tag_queue_entries") and "多列、Q = 6" in remark(c, "tag_queue_entries"))
    only = check.conclude(m, after={f"F{i}": M for i in range(1, 11)} | {"F4": 2 * M, "F5": 2 * M, "F6": 2 * M} | {n: 2 * M for n in ("F1", "F2", "F3")})
    expect("事後對照：只有一種容量的答案不同，也留空；選 1 個 128x128 時不看事後對照", field(only, "tag_queue_entries") == "" and field(check.conclude(table(R2=2 * M, R3=2 * M, R4=2 * M, R5=2 * M), after={f"F{i}": M for i in range(1, 11)}), "tag_queue_entries") == 6)
    a, b = check.conclude(arrays(1, 1)), check.conclude(arrays(0.8, 0.8))
    names = ("arrays", "array_dim", "spad_kib_per_array", "acc_kib_per_array", "dma_bytes_per_cycle_per_array", "vector_elements_per_array", "pe_accumulator_bits")
    expect("規格：兩種切法各自的每個陣列的值", [[field(c, n) for n in names] for c in (a, b)] == [[1, 128, 1024, 512, 256, 128, 23], [4, 64, 256, 128, 64, 32, 22]])
    expect("規格：每個欄位都有依據，而且是四種之一", all(r["basis"] in ("rtl", "model", "formula", "assumed") and (r["evidence"] or r["value"] == "") for r in a["spec"] + b["spec"]))


# ---------- CSV 被改過 ----------
def tampered(folder, results_file, w):
    rows, ops = check.read(folder / "sweep.csv"), check.read(folder / "sweep_ops.csv")
    heads, cache = {(r["config"], r["workload"]): r["output_layer_cycles"] for r in check.read(results_file) if r["checker"] == "PASS"}, {}
    verify = lambda rows, ops: check.verify(rows, ops, heads, w, cache)
    at = lambda table, **key: next(i for i, r in enumerate(table) if all(r[k] == v for k, v in key.items()))
    edit = lambda table, i, **k: [{**r, **k} if j == i else r for j, r in enumerate(table)]
    e = verify(rows, ops); expect(f"對照組：沒有改過，{len(rows)} 點都 PASS{'：' + e[0] if e else ''}", not e)
    r = rows[at(rows, point="L7")]
    expect("cycle 數加 1", verify(edit(rows, at(rows, point="L7"), cycles=str(int(r["cycles"]) + 1)), ops))
    expect("cycle 數與換算的整個模型一起改", verify(edit(rows, at(rows, point="L7"), cycles=str(int(r["cycles"]) + 1), model_cycles=str(int(r["model_cycles"]) + 32)), ops))
    expect("Q 由 6 改成 12", verify(edit(rows, at(rows, point="R2"), tag_queue_entries="12"), ops))
    expect("設定名稱由 ws128 改成 ws64", verify(edit(rows, at(rows, point="R2"), config=rows[at(rows, point="R2")]["config"].replace("ws128", "ws64")), ops))
    wrong = lambda v: str(int(v) + 1) if v.isdigit() else v + "x"
    columns = [(t, p, k) for t, table, points in (("sweep.csv", rows, ("R11", "L7", "L10", "S4", "U3")), ("sweep_ops.csv", ops, ("R11", "L7", "L10"))) for p in points for k in table[0] if k not in ("question", "point")]
    missed = [c for c in columns for t, p, k in [c] for table in [rows if t == "sweep.csv" else ops] for i in [at(table, point=p)]
              if not verify(*((changed := edit(table, i, **{k: wrong(table[i][k])})), ops) if t == "sweep.csv" else (rows, edit(table, i, **{k: wrong(table[i][k])})))]
    expect(f"{len(columns)} 格各改一次，全部抓到{'：漏掉 ' + str(missed) if missed else ''}", not missed)
    expect("少一點、少一個 op、多一個 op", verify(rows[1:], ops) and verify(rows, ops[1:]) and verify(rows, ops + ops[:1]))
    swap = lambda a, b: verify(edit(rows, at(rows, point=a), log=rows[at(rows, point=b)]["log"]), ops)
    expect("log 換成別的點：重疊的換成不重疊的、內建切塊換成搜尋的切塊", swap("L7", "S4") and swap("L6", "L7"))
    expect("沒有通過的點還留著結果；必跑的點沒有跑", verify(edit(rows, at(rows, point="L7"), checker="FAIL: x"), ops) and verify(edit(rows, at(rows, point="L1"), checker="INCOMPLETE", **dict.fromkeys(check.RESULTS, "")), [o for o in ops if o["point"] != "L1"]))
    blank = lambda r: {**r, "checker": "INCOMPLETE", "log": "", **dict.fromkeys(check.RESULTS, "")} if r["point"][0] in "CO" else r
    expect("對照組：C1～C8、O1～O4 沒有跑，仍然 PASS", not verify(list(map(blank, rows)), [o for o in ops if o["point"][0] not in "CO"]))
    expect("補點：C7、C8 不可以有整個模型的 cycles；C2 的輸出層不可以用別的容量", verify(edit(rows, at(rows, point="C8"), model_cycles="1"), ops) and verify(edit(rows, at(rows, point="C2"), output_layer_source="L20"), ops))
    with tempfile.TemporaryDirectory(dir=WORK) as top:             # log 本身被改：複製一份，改總時間
        i = at(rows, point="L7"); log = ROOT / rows[i]["log"]; copy = Path(top) / log.parent.name / log.name; copy.parent.mkdir()
        for f in (log, log.with_suffix(".config.json"), log.with_suffix(".models.json")): (copy.parent / f.name).write_text(f.read_text())
        here = edit(rows, i, log=lib.rel(copy))
        expect("對照組：複製的 log 沒有改", not verify(here, ops))
        text = log.read_text(); finish = f"Simulation Finished at {rows[i]['cycles']}"
        copy.write_text(text.replace(finish, "Simulation Finished at 1000")); expect("log 的總時間改掉", verify(here, ops))
        copy.write_text(text.replace("tag_queue_entries 6", "tag_queue_entries 7")); expect("log 印出的 Q 是 7", verify(here, ops))
        copy.write_text(text); cfg = copy.with_suffix(".config.json"); cfg.write_text(cfg.read_text().replace('"spad_size": 2048', '"spad_size": 8192'))
        expect("設定檔的 scratchpad 每個陣列都給整顆晶片的容量", verify(here, ops))

    def altered(point, change, reason, sync=False):
        """複製一點的 log、設定檔、模型清單，用 change(副檔名, 內容) 改其中一個。sync：CSV 也改成和新的 log 相同。回傳有沒有因為 reason 被抓到；change 是 None 時回傳有沒有錯誤。"""
        with tempfile.TemporaryDirectory(dir=WORK) as top:
            i = at(rows, point=point); log = ROOT / rows[i]["log"]; copy = Path(top) / log.parent.name / log.name; copy.parent.mkdir(); changed = 0
            for ext in (".log", ".config.json", ".models.json"):
                old = log.with_suffix(ext).read_text(); new = change(ext, old) if change else old
                copy.with_suffix(ext).write_text(new); changed += new != old
            assert changed == bool(change), "只能改到一個檔案"
            r, o = edit(rows, i, log=lib.rel(copy)), ops
            if sync:
                x = check.expected(w)[point]; got, by_op, *_ = check.from_log(x, check.read_log(copy))
                got["model_cycles"] = 32 * got["cycles"] + int(rows[i]["output_layer_cycles"])
                r = edit(r, i, **{k: str(v) for k, v in got.items()})
                o = [{**y, **{k: str(v) for k, v in by_op[y["op"]].items()}} if y["point"] == point else y for y in ops]
            e = verify(r, o); return any(reason in m for m in e) if change else bool(e)
    on = lambda which, f: lambda ext, text: f(text) if ext == which else text
    last = max(t["finish"] for _, t in check.read_log(ROOT / rows[at(rows, point="L7")]["log"])["layers"].values())
    total = f"Simulation Finished at {rows[at(rows, point='L7')]['cycles']}"
    expect("對照組：沒有改的複製檔（L7、R11、L11）", not any(altered(p, None, "") for p in ("L7", "R11", "L11")))
    expect("對照組：總時間剛好等於最後一層結束，不算錯", not altered("L7", on(".log", lambda s: s.replace(total, f"Simulation Finished at {last}")), "總時間早於最後一層結束", True))
    expect("log 與 CSV 一起改：總時間比最後一層結束早 1 cycle", altered("L7", on(".log", lambda s: s.replace(total, f"Simulation Finished at {last - 1}")), "總時間早於最後一層結束", True))
    expect("log 與 CSV 一起改：fc1 在 attention 之前就開始", altered("L7", on(".log", lambda s: re.sub(r"(LAYER .* layer0\.ffn\.fc1 .* start )\d+", r"\g<1>1", s)), "結束之前就開始", True))
    expect("設定檔：HBM2 設定檔換成別的、一個陣列的運算延遲由 1 改成 100", altered("L7", on(".config.json", lambda s: s.replace("HBM2_2Gbps.yaml", "other.yaml")), "dram_config_path") and altered("L7", on(".config.json", lambda s: s.replace('"exp_latency": 1,', '"exp_latency": 100,', 1)), "core_config"))
    expect("模型清單：ResNet-50 換成另一種分配、輸出層換成別的切塊", altered("R11", on(".models.json", lambda s: s.replace("resnet50_fastest", "resnet50_upstream")), "和工作負載、分配或切塊不符") and altered("L11", on(".models.json", lambda s: re.sub(r"_t\d+x", "_t1x", s)), "和工作負載、分配或切塊不符"))


# ---------- sweep.py 的流程 ----------
def stops(f):
    try:
        with contextlib.redirect_stdout(io.StringIO()): f()
    except SystemExit as e: return "FAIL" in str(e)
    return False


def gate():
    pred = holdout.read(holdout.ROUNDS[2][2])
    with tempfile.TemporaryDirectory(dir=WORK) as top:
        f = Path(top) / "m.csv"
        def write(rows): write_csv(f, rows, holdout.MEASURED); return lambda: sweep.allowed(f)
        good = [dict(case=r["case"], array_dim=r["array_dim"], t1_cycles=r["cycles"], loop_to_lastacc_cycles=r["cycles"], runs_identical="yes", checker="PASS") for r in pred]      # 編造的量測，不是 RTL
        edit = lambda **k: [{**good[0], **k}, *good[1:]]
        expect("還沒有量測 → 不可以掃描", stops(lambda: sweep.allowed(f)))
        expect("對照組：編造的 24 點都和預測相同 → 可以掃描", not stops(write(good)))
        expect("一點差 6%、兩遍不同、比對沒過、少一點 → 都不可以掃描", all(stops(write(x)) for x in (edit(t1_cycles=round(int(good[0]["t1_cycles"]) * 1.06)), edit(runs_identical="no"), edit(checker="FAIL"), good[1:])))


class Simulated(Exception): pass


def flow():
    """用小案例的 log。任何要重新模擬的動作都會變成 Simulated。"""
    def forbidden(*a, **k): raise Simulated
    old = lib.run_sim, llm.run_sim, resnet.run_sim
    lib.run_sim = llm.run_sim = resnet.run_sim = forbidden
    logs = lib.LOGS / "p4d-sweep-small"
    with sweep.small_case(): t = sweep.points(sweep.SMALL)

    def reruns(x):
        try: sweep.run_point("x", x, logs)
        except Simulated: return True
        return False
    try:
        before = (sweep.SMALL_DIR / "sweep.csv").read_text()
        expect("全部跑完後再執行一次：沒有重新模擬，結果相同", quiet(lambda: sweep.small(4)) and (sweep.SMALL_DIR / "sweep.csv").read_text() == before)
        with sweep.small_case():
            key = sweep.log_of(t["L7"], logs).with_suffix(".key"); saved = key.read_text()
            try: key.write_text("0" * 64); expect("記下的識別碼和現在的 Simulator、設定不符 → 重新模擬", reruns(t["L7"]))
            finally: key.write_text(saved)
            expect("對照組：識別碼復原後不重新模擬", not reruns(t["L7"]))
            try: expect("log 的檔名相同，但設定改了一項（向量單元加寬）→ 重新模擬", reruns({**t["L7"], "p": {**t["L7"]["p"], "vector": 64}}))
            finally: key.write_text(saved)
    finally: lib.run_sim, llm.run_sim, resnet.run_sim = old
    ops = lambda n: parse(sweep.log_of(t[n], logs).read_text())["ops"]
    same = "不同序列的 attention 沒有重疊"
    expect("S1～S8 的檢查：不重疊的 log 是 PASS，重疊的 log 是 FAIL", all(not sweep.one_sequence([same], ops(s)) for s in ("S1", "S2", "S3", "S4")) and all(sweep.one_sequence([], ops(n)) for n in ("L2", "L3", "L6", "L7")))
    expect("S1～S8 的檢查不會蓋掉其他錯誤", sweep.one_sequence([same, "別的錯誤"], ops("S4")) == ["別的錯誤"])
    full = sweep.points(check.FULL)
    expect("正式的 58 點各有自己的 log，沒有兩點設定相同", len({sweep.log_of(x, logs) for x in full.values()}) == len(full) == 58)
    mine = check.expected(check.FULL)
    expect("sweep.py 與 check.py 各自寫的清單相同", list(full) == list(mine) and all((name_of(x["p"]), x["p"], x["workload"], x["tiling"], x["overlap"]) == (y["config"], y["p"], y["workload"], y["tiling"], y["overlap"]) for x, y in zip(full.values(), mine.values())))


def quiet(f):
    with contextlib.redirect_stdout(io.StringIO()): return f()


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["sweep"]): sys.exit(__doc__)
    rules()
    print("== CSV 被改過")
    if sys.argv[1:]: tampered(HERE, HERE.parent / "onnxim/results.csv", check.FULL)
    else:
        with sweep.small_case(): tampered(sweep.SMALL_DIR, sweep.SMALL_DIR / "results.csv", sweep.SMALL)
    print("== 流程"); gate()
    flow()
    print(f"{sum(results)}/{len(results)} 符合預期"); sys.exit(not all(results))
