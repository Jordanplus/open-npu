"""check.py 的測試：用編造的模擬輸出與數字，不需要模擬器。由 check.py selftest 執行，約 1 分鐘。

fake() 產生一份完全正確的輸出（.log、.rd、.wr、.stall、.dram），每個測試改壞一處，確認 checker 判 FAIL 而且原因是預期的那一條。
這裡的 cycle 數都是編的，和真的 RTL 無關。
"""
import contextlib, io, json, random, re, shutil, subprocess, tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np
import check as c

REPS, T0 = 3, 5000


def tensor(name, array, role, off, bytes_): return dict(name=name, array=array, role=role, off=off, bytes=bytes_, stride=0)


def layout(case, dim, harts):
    """小的假案例。位址不重疊、起點對齊 256 bytes。"""
    at, tensors, arrays = [0x100_0000], [], []
    def new(name, h, role, n): t = tensor(name, h, role, at[0], n); at[0] += (n // 256 + 1) * 256; tensors.append(t); return t
    size = {"AI": 1 << 20, "A": 1 << 18}.get(case, 16384)
    loads = [[new(f"{'IN' if case in c.SUPPLY else 'W'}{h}", h, "load" if case in c.SUPPLY else "weight", size)] for h in range(harts)]
    values = [new(f"V{h}", h, "weight", 4096) for h in range(harts)] if case == "D2" else []
    outs = [new(f"O{h}", h, "out", 1024) for h in range(harts)]
    ss = [new(f"S{h}", h, "s", 2048) for h in range(harts)] if case == "D2" else []
    for h in range(harts):
        whole = lambda t, **k: dict(off=t["off"], bytes=t["bytes"], **k)
        reads = [whole(t, times=1) for t in loads[h] + values[h:h + 1] + ss[h:h + 1]]
        writes = [whole(t, rows=8, stride=t["bytes"] // 8, after_end=case in c.SUPPLY) for t in ss[h:h + 1] + outs[h:h + 1]]
        arrays.append(dict(reads=reads, writes=writes, read_bytes=sum(r["bytes"] for r in reads), write_bytes=sum(w["bytes"] for w in writes)))
    end = tensors[-1]["off"] + tensors[-1]["bytes"]
    return dict(case=case, dim=dim, harts=harts, reps=REPS, out_off=outs[0]["off"], out_bytes=end - outs[0]["off"], sync_off=(end // 4096 + 1) * 4096, shape=None, tiles=None,
                array_min_cycles=100, dma_min_cycles=100, dma_min_cycles_rows=100, tensors=tensors, arrays=arrays, onnxim={})


def golden(L):
    g = np.full(L["out_bytes"], 0xA5, np.uint8); own = c.owners(L, L["harts"]); g[own >= 0] = np.random.default_rng(1).integers(0, 256, int((own >= 0).sum()))
    return g


def files(config, base):
    """假的 ELF、資料、RTL 清單、模擬器紀錄。"""
    cfg, f = c.CONFIGS[config], c.files_of(config, base)
    for x in (*f.values(), c.W / f"rtl/{config}.sha256", c.W / f"sim/{config}/sim.json"): x.parent.mkdir(parents=True, exist_ok=True)
    L = layout(base, cfg["dim"], cfg["harts"])
    f["elf"].write_text(base); f["data"].write_text(base); f["out"].write_bytes(golden(L).tobytes()); f["layout"].write_text(json.dumps(L))
    (c.W / f"rtl/{config}.sha256").write_text(config); (c.W / f"sim/{config}/sim.json").write_text(json.dumps(dict(sim_sha256="ab" * 32)))
    return L


def head(config, case, memory, run, stage):
    ids = c.expected_ids(config, c.split_case(case)[0]); lat = c.MEMORIES[memory] or "-"
    return (f"P5B-RUN config={config} case={case} memory={memory} run={run} stage={stage} inject=0 rtl={ids['rtl']} elf={ids['elf']} data={ids['data']} sim={ids['sim'][0]} "
            f"mem_model={memory[:2]} mem_latency={lat} predictions_commit=- frozen=- start_utc=2026-12-26T00:00:00+00:00\n",
            f"MEM model={memory[:2]} latency={lat} channels=16 beat=32 id_bits=6 config_sha256={c.sha(c.HBM2_YAML)[:12] if memory == 'm2' else '-'} inject=0\n")


def fake(config, case, memory="m1_l50", stage="measure", run=1, gap=1, slow=(), late=0, edit=None, rest=(400, 400, 400)):
    """寫一份正確的輸出，回傳前綴。gap：每幾 cycles 收一筆；slow：{陣列: gap}；late：陣列 h 晚 h × late cycles 開始；rest：每次重複之後隔幾 cycles；edit(ev)：在寫檔前改事件。"""
    base, active = c.split_case(case); L = json.loads(c.files_of(config, base)["layout"].read_text()); gold = np.frombuffer(c.files_of(config, base)["out"].read_bytes(), np.uint8)
    p = c.RUNS / stage / c.stem(config, case, memory, run); p.parent.mkdir(parents=True, exist_ok=True)
    lat, dma, slow = (c.MEMORIES[memory] or 12) + 34, c.ALIAS + c.MEM_BASE, dict(slow)
    ev = dict(rd=[], wr=[], reps={}, sync={h: 1000 + 3 * h for h in range(L["harts"])})
    for h in ev["sync"]: ev["rd"].append([h, 1015 + 3 * h, dma + L["sync_off"] + 64 * h, 1015 + 3 * h + lat])
    t = T0
    for k in range(1, REPS + 1):
        ends = []
        for h in range(active):
            A, s, g = L["arrays"][h], t + h * late, slow.get(h, gap); x = s + 40
            lines = [a for r in A["reads"] if not any(z["role"] == "s" and z["off"] == r["off"] for z in L["tensors"]) for o, n in c.span(r) for a in range(o, o + n, 64)]
            v = [a for a in lines if any(z["name"] == f"V{h}" and z["off"] <= a < z["off"] + z["bytes"] for z in L["tensors"])]
            def load(ls, x):
                for a in ls: ev["rd"].append([h, int(x), dma + a, int(x) + lat]); x += g
                return int(x) + lat
            def store(w, x):
                for o, n in c.span(w):
                    for a in range(o // 64 * 64, o + n, 64):
                        i = [b for b in range(64) if o <= a + b < o + n]; data = bytes(int(gold[a + b - L["out_off"]]) if b in i else 0 for b in range(64))
                        ev["wr"].append([h, x, dma + a, sum(1 << b for b in i), data, x + 30]); x += 1
                return x + 30
            x = load([a for a in lines if a not in set(v)], x) if v else load(lines, x)
            if base == "D2":
                x = store(A["writes"][0], x) + 20
                x = load(v + [a for o, n in c.span(A["reads"][-1]) for a in range(o, o + n, 64)], x); x = store(A["writes"][1], x)
            elif base not in c.SUPPLY: x = store(A["writes"][0], x)
            end = x + 5; ev["reps"][k, h] = dict(start=s, issued=s + 30, end=end, barrier=t - 50)
            if base in c.SUPPLY: end = store(A["writes"][0], end + 60) + 60
            ends.append(end)
        t = max(ends) + rest[k - 1]
    if edit: edit(ev, L)
    m, n = stage == "measure", (lambda v: str(v) if stage == "measure" else "-")
    with open(f"{p}.rd", "w") as f: f.writelines(f"{h} {n(a + 7)} {x:010x} 64 {n(b + 7)}\n" for h, a, x, b in sorted(ev["rd"], key=lambda r: r[3]))      # monitor 的時間比 CPU 多一個固定值
    lines = [(w[1], 1, f"{w[0]} {n(w[1] + 7)} {w[2]:010x} {w[3]:016x} {w[4][::-1].hex()}\n") for w in ev["wr"]] + [(w[5], 0, f"{w[0]} ack {n(w[5] + 7)}\n") for w in ev["wr"]]
    with open(f"{p}.wr", "w") as f: f.writelines(x[2] for x in sorted(lines, key=lambda x: x[:2]))
    if m:
        with open(f"{p}.stall", "w") as f: f.writelines(f"{h} {i} 1 0 0 2 5\n" for i in range(t // 256) for h in range(L["harts"]))
    dram = gold.copy(); dram[(own := c.owners(L, active)) < 0] = 0xA5; Path(f"{p}.dram").write_bytes(dram.tobytes())
    first, mem = head(config, case, memory, run, stage)
    ch = lambda a: (a - dma) >> 6 & 15
    r, w = [2 * sum(ch(x[2]) == i for x in ev["rd"]) + 5 for i in range(16)], [2 * sum(ch(x[2]) == i for x in ev["wr"]) + 5 for i in range(16)]
    Path(f"{p}.log").write_text(first + mem + f"P5B args measure={int(m)} active={active} inject=0 harts={L['harts']} dim={L['dim']} case={base}\n"
        + "".join(f"P5B sync hart={h} cpu={n(v)}\n" for h, v in ev["sync"].items())
        + "".join(f"P5B rep={k} hart={h} start={n(v['start'])} issued={n(v['issued'])} end={n(v['end'])} barrier={n(v['barrier'])}\n" for (k, h), v in ev["reps"].items()) + "P5B done\n"
        + "".join(f"MEM channel={i} reads={r[i]} writes={w[i]} order_wait={n(3)}\n" for i in range(16)) + "P5B-END rc=0\n")
    return p


def fake_t(config, case, stage="measure", cycles=(300, 200, 200, 200)):
    M, K, N = map(int, case[2:].split("x")); p = c.RUNS / stage / c.stem(config, case, "m1_l50", 1); p.parent.mkdir(parents=True, exist_ok=True); m = stage == "measure"
    n = lambda v: str(v) if m else "-"; first, mem = head(config, case, "m1_l50", 1, stage); d = c.config_of(config)
    p.with_name(p.name + ".log").write_text(first + mem + f"P5B args measure={int(m)} active=1 inject=0 harts={d['harts']} dim={d['dim']} case={case}\nAE case M={M} K={K} N={N} DIM={d['dim']} df=WS inject=0 poison_bad=0\n"
        + "".join(f"AE rec T1 rep={i} PASS cycles={n(v)} issue={n(9)} ex_busy={n(180)}\n" for i, v in enumerate(cycles)) + "AE result PASS\nP5B done\n"
        + "".join(f"MEM channel={i} reads=9 writes=9 order_wait={n(0)}\n" for i in range(16)) + "P5B-END rc=0\n")
    return p


ROWS = []


def expect(what, good):
    ROWS.append((what, bool(good)))
    if not good: print(f"不符預期：{what}")


def errors(p): return "；".join(c.check_run(p)["errors"])


def caught(what, p, why, **k):
    e = errors(p); ROWS.append((what, why in e))
    if why not in e: print(f"不符預期：{what}：應判 FAIL（{why}），實際是「{e or 'PASS'}」")


def sub(p, ext, a, b, count=1, regex=False):
    """改檔案裡的一處；找不到就是測試寫錯。"""
    f = Path(str(p) + ext); t = f.read_text(); n = re.sub(a, b, t, count=count, flags=re.M) if regex else t.replace(a, b, count)
    assert n != t, (ext, a); f.write_text(n)


def drop_line(p, ext, i):
    f = Path(str(p) + ext); t = f.read_text().splitlines(keepends=True); del t[i]; f.write_text("".join(t))


def test_runs():
    """單次模擬的檢查。"""
    q = "quad16_dp"
    for b in ("B", "AI", "A", "D2", "T_32x32x32"): files(q, b)
    p = lambda case="B4", **k: fake(q, case, **k)
    for case, mem, stage in (("B4", "m1_l50", "measure"), ("B1", "m2", "measure"), ("B4", "m2", "func"), ("D2", "m2", "measure"), ("D2", "m1_l50", "func"), ("B1", "m1_l200", "measure")):
        r = c.check_run(p(case, memory=mem, stage=stage)); expect(f"對照組 {case} {mem} {stage}：{r['errors']}", not r["errors"] and r["func"]["dram_match"] == "yes" and bool(r["meas"]) == (stage == "measure"))
    r = c.check_run(p())["meas"]
    # B4：start 都是 T0，讀 256 筆、每 cycle 1 筆，再寫 16 個 beat；手算 end − start = 40 + 256 + 84 + (16 + 30) + 5
    expect(f"cycles 等於手算 {r}", (r["cycles"], r["cycles_rep3"], r["read_bytes"], r["write_bytes"], r["issue_cycles"], r["barrier_cycles"]) == (431, 431, 16384, 1024, 30, 50))
    # 上一次最後一個回覆是 end − 6（回覆比 x 早 1 cycle），下一次 start 在 max(end) + 400，第一筆讀取再晚 40
    expect("換一次運算的代價等於手算", r["switch_cycles"] == 400 + 40 + 5 + 1)
    # 4 個陣列先後開始、快慢不同，三次之間的空檔也不同。陣列 h 晚 100h 開始，自己都花 431；陣列 0 每 2 cycles 收 1 筆，花 431 + 256
    # 全部：最早開始是陣列 0 的 0，最晚結束是陣列 3 的 300 + 431 = 731（陣列 0 是 687），所以不等於任何一個陣列自己的時間
    r = c.check_run(p(late=100, slow={0: 2}, rest=(400, 700, 400)))
    expect(f"cycles 由最早開始的陣列算到最晚結束的 {r['errors']} {r['meas']}", not r["errors"] and (r["meas"]["cycles"], r["meas"]["last_array"]) == (731, 3))
    expect("換一次運算的代價取兩個空檔裡大的", r["meas"]["switch_cycles"] == 700 + 40 + 5 + 1)
    x = p("B1"); y = Path(f"{x}.stall"); y.write_text(re.sub(r"^([123] \d+) .*$", r"\1 9 9 9 9 256", y.read_text(), flags=re.M)); r = c.check_run(x); y.write_text(re.sub(r"^([123] \d+) .*$", r"\1 0 0 0 0 0", y.read_text(), flags=re.M)); z = c.check_run(x)
    expect(f"沒有工作的陣列閒置再久，也不影響結果 {r['meas']}", not r["errors"] and r["meas"] == z["meas"] and (r["meas"]["idle_cycles"], r["meas"]["bank_stall_cycles"]) == (5, 3))
    # 輸出
    x = p(); sub(x, ".wr", r"^(1 \d+ \w+ f{16} \w+)(\w)$", lambda m: m[1] + ("0" if m[2] != "0" else "1"), regex=True); caught("寫出的值改 1 個", x, "值不對")
    x = p(); i = next(i for i, l in enumerate(Path(f"{x}.wr").read_text().splitlines()) if "ack" not in l); drop_line(x, ".wr", i); caught("少寫一個 beat", x, "沒寫到")
    x = p(); t = Path(f"{x}.wr"); l = next(l for l in t.read_text().splitlines(keepends=True) if "ack" not in l); t.write_text(t.read_text() + l + l.split()[0] + " ack 99999\n"); caught("多寫一次", x, "寫到範圍外")
    x = p(edit=lambda ev, L: ev["wr"][0].__setitem__(2, ev["wr"][-1][2])); caught("寫到別的陣列的範圍", x, "寫到範圍外")
    def steal(ev, L):                                                  # 陣列 1 替陣列 0 寫一個 beat，值也對：只有「由誰寫」不對
        for w in ev["wr"]:
            if w[0] == 0: w[0] = 1; break
    caught("陣列 0 的輸出由陣列 1 寫", p(edit=steal), "寫到範圍外")
    x = p(); d = bytearray(Path(f"{x}.dram").read_bytes()); d[3] ^= 1; Path(f"{x}.dram").write_bytes(d); caught("DRAM 存檔有 1 bit 不同", x, "DRAM 的輸出區")
    x = p("B1"); d = bytearray(Path(f"{x}.dram").read_bytes()); d[-1] = 0; Path(f"{x}.dram").write_bytes(d); caught("沒有工作的陣列的輸出區被改過", x, "DRAM 的輸出區")
    x = p(); g = c.files_of(q, "B")["out"]; o = g.read_bytes(); g.write_bytes(bytes([o[0] ^ 1]) + o[1:]); caught("期望值改 1 bit", x, "值不對"); g.write_bytes(o)
    # 搬運量、位址
    x = p(); drop_line(x, ".rd", 40); caught("少讀一筆", x, "手算是")
    caught("最後多讀一筆", p(edit=lambda ev, L: ev["rd"].append(max((r for r in ev["rd"] if r[0] == 1), key=lambda r: r[3])[:])), "手算是")
    def wrong(ev, L):
        for r in ev["rd"]:
            if r[0] == 1 and r[1] > T0: r[2] += L["tensors"][0]["off"] - L["tensors"][1]["off"]
    caught("陣列 1 用到陣列 0 的位址", p(edit=wrong), "位址和案例清單不同")
    caught("最後一個陣列沒有工作", p(edit=lambda ev, L: ev.update(rd=[r for r in ev["rd"] if r[0] != 3 or r[1] < T0], wr=[w for w in ev["wr"] if w[0] != 3])), "手算是")
    for ext in (".rd", ".wr"): x = p(); sub(x, ext, r" 108(\w{7}) ", r" 008\1 ", regex=True); caught(f"{ext} 有一筆沒有走 L2 別名", x, "不在 L2 別名")
    x = p(); sub(x, ".log", r"MEM channel=5 reads=\d+", "MEM channel=5 reads=1", regex=True); caught("一個通道的筆數太少", x, "通道 5 的讀取筆數")
    x = p(); sub(x, ".log", r"(MEM channel=(8|9|1\d) .*\n)+", "", count=0, regex=True); caught("記憶體通道少一半", x, "應為 0～15")
    x = p(); i = next(i for i, l in enumerate(Path(f"{x}.wr").read_text().splitlines()) if "ack" in l); drop_line(x, ".wr", i); caught("少一個寫入回覆", x, "回覆筆數")
    # 時間
    caught("拿掉 barrier，先後執行", p(late=5000), "不是同時工作")
    def shift(n): return lambda ev, L: ev["rd"].__setitem__(2, [2, ev["rd"][2][1] + n, *ev["rd"][2][2:3], ev["rd"][2][3] + n])
    expect("時間起點剛好差 16", not errors(p(edit=shift(16)))); caught("時間起點差 17", p(edit=shift(17)), "時間起點差 17")
    def early(ev, L): ev["reps"][2, 1]["end"] -= 60
    caught("end 早於最後一筆寫入回覆", p(edit=early), "之外")
    def swap(ev, L):                                                   # 第二段的一筆 S 讀取，提早到第一段還沒寫完
        a = next(t["off"] for t in L["tensors"] if t["name"] == "S0") + c.ALIAS + c.MEM_BASE
        w = max(x[5] for x in ev["wr"] if x[0] == 0 and x[2] < a + 2048 and x[2] >= a and x[5] < ev["reps"][1, 0]["end"])
        for r in ev["rd"]:
            if r[0] == 0 and r[2] == a + 1984 and r[1] < ev["reps"][1, 0]["end"]: r[1] = w - swap.n
    swap.n = 1; caught("S 還沒寫完就讀回（回覆前 1 cycle）", p("D2", edit=swap), "S 還沒寫完就讀回")
    swap.n = -1; expect("S 的回覆後 1 cycle 才讀", not errors(p("D2", edit=swap)))
    def early_v(ev, L):
        a = next(t["off"] for t in L["tensors"] if t["name"] == "V0") + c.ALIAS + c.MEM_BASE
        r = next(r for r in ev["rd"] if r[2] == a); r[1] -= 40
    caught("D2 第二段的 V 早於第一段寫完", p("D2", edit=early_v), "早於第一段最後一筆寫入")
    f = c.files_of(q, "B")["layout"]; o = f.read_text()
    for n, good in ((431, True), (432, False)):
        f.write_text(json.dumps({**json.loads(o), "array_min_cycles": n})); expect(f"陣列下限 {n}、量到 431", ("小於下限" in errors(p())) != good)
    f.write_text(o)
    f.write_text(json.dumps({**json.loads(o), "array_min_cycles": 0}))    # 讀寫合計 17,408 bytes，至少 272 cycles；做成每 cycle 收 4 筆就會低於它
    caught("比搬運量 ÷ 64 還快", p(gap=Fraction(1, 4)), "小於下限 272"); f.write_text(o)
    # 記憶體延遲
    def latency(n):
        def f(ev, L):
            for r in ev["rd"][:4]: r[3] = r[1] + n
        return f
    for n, good in ((50, True), (49, False), (99, True), (100, False)):
        expect(f"L_mem = 50 時單獨一筆 {n} cycles", ("延遲可能沒有生效" in errors(p(edit=latency(n)))) != good)
    x = p(memory="m1_l100", edit=latency(84)); caught("名稱是延遲 100，實際是 50", x, "延遲可能沒有生效")
    # 名稱、雜湊、程式結束
    for what, a, b, why in (("設定名稱被改過", "config=quad16_dp", "config=quad16_sp", "第一行的 config"), ("記憶體模型實際的延遲不同", "MEM model=m1 latency=50", "MEM model=m1 latency=100", "實際的 latency"),
                            ("記憶體模型有植入錯誤", "beat=32 id_bits=6 config_sha256=- inject=0", "beat=32 id_bits=6 config_sha256=- inject=3", "實際的 inject"), ("通道數不對", "channels=16", "channels=8", "實際的 channels"),
                            ("沒有正常結束", "P5B-END rc=0", "P5B-END rc=124", "結束碼"), ("被切斷，沒有最後一行", "P5B-END rc=0\n", "", "結束碼"), ("工作的陣列數不同", "active=4", "active=1", "程式收到的 active"),
                            ("程式植入了錯誤", "active=4 inject=0", "active=4 inject=1", "程式收到的 inject"), ("少一行 rep", "P5B rep=2 hart=1", "P5C rep=2 hart=1", "沒有印完")):
        x = p(); sub(x, ".log", a, b); caught(what, x, why)
    for k in ("rtl", "elf", "data", "sim"): x = p(); sub(x, ".log", rf" {k}=\w+", f" {k}=00", regex=True); caught(f"{k} 的雜湊不符", x, "SHA-256")
    x = p(); y = c.RUNS / "measure/quad16_dp_B4_m1_l100_run1"
    for ext in (".log", ".rd", ".wr", ".stall", ".dram"): shutil.copy(str(x) + ext, str(y) + ext)
    caught("延遲 50 的結果改名成 100", y, "和檔名不符")
    # 功能測試不可以有 cycle 數
    f = lambda: p(stage="func")
    x = f(); sub(x, ".log", "start=-", "start=123"); caught("功能測試的 log 有 cycle 數", x, "不准出現的行")
    x = f(); sub(x, ".log", "P5B done\n", "P5B done\n- S i m u l a t i o n   R e p o r t: Verilator\n- Verilator: $finish at 188us; walltime 90.1 s\n"); caught("功能測試有 Verilator 的模擬時間", x, "不准出現的行")
    x = f(); sub(x, ".log", "order_wait=-", "order_wait=7"); caught("功能測試有排序多等的 cycles", x, "不准出現的行")
    x = f(); sub(x, ".rd", r"-$", "77", regex=True); caught("功能測試的 .rd 有 cycle 數", x, ".rd 有 cycle 數")
    x = f(); sub(x, ".wr", "ack -", "ack 77"); caught("功能測試的 .wr 有 cycle 數", x, ".wr 有 cycle 數")
    x = f(); Path(f"{x}.stall").write_text("0 0 0 0 0 0 0\n"); caught("功能測試有 .stall", x, "不可以有 .stall")
    Path(f"{x}.stall").unlink()
    # T
    r = c.check_run(fake_t(q, "T_32x32x32", cycles=(999, 201, 200, 203))); expect(f"T 取第 1～3 次的中位數 {r['errors']}", not r["errors"] and (r["meas"]["cycles"], r["meas"]["cycles_rep3"]) == (201, 203))
    r = c.check_run(fake_t(q, "T_32x32x32", "func")); expect(f"T 的功能測試 {r['errors']}", not r["errors"] and not r["meas"])
    x = fake_t(q, "T_32x32x32"); sub(x, ".log", "rep=2 PASS cycles=200 issue=9 ex_busy=180", "rep=2 FAIL mismatches=1/1024"); caught("T 有一次比對沒過", x, "沒有全部通過")
    caught("T 小於陣列下限", fake_t(q, "T_32x32x32", cycles=(127,) * 4), "小於陣列下限")


def test_supply():
    """資料供應：57.6 的門檻與 12,000 的共同區間。"""
    q = "quad16_dp"
    row = lambda w, b: dict(window_cycles=w, window_bytes=b)
    expect("剛好 57.6", c.supply_ok(row(12000, 691200))); expect("少 1 byte 就是 57.5999", not c.supply_ok(row(12000, 691199))); expect("沒有區間", not c.supply_ok(row(0, 0)))
    r = c.check_run(fake(q, "AI4")); s = r["supply"]
    # 每個陣列 16,384 筆，每 cycle 1 筆：區間是 16,383 − 2,048 = 14,335 cycles，每 cycle 64 bytes
    expect(f"滿速是 64、區間等於手算 {r['errors']} {s[:1]}", not r["errors"] and all((x["window_cycles"], x["bytes_per_cycle"], x["min_window"], x["latency_cycles"]) == (14335, 64.0, 64.0, 84) and c.supply_ok(x) for x in s))
    r = c.check_run(fake(q, "AI4", slow={2: Fraction(10, 9)})); s = r["supply"]
    good = [c.supply_ok(x) for x in s]; expect(f"只有一個陣列剛好在門檻附近：{[x['bytes_per_cycle'] for x in s]}", not r["errors"] and good[0] and good[1] and good[3] and abs(s[2]["bytes_per_cycle"] - 57.6) < 0.05)
    r = c.check_run(fake(q, "AI4", slow={2: 1.2})); s = r["supply"]
    expect("只有一個陣列不到 57.6，平均有過，仍要沒過", not r["errors"] and [c.supply_ok(x) for x in s] == [True, True, False, True] and sum(x["bytes_per_cycle"] for x in s) / 4 > 57.6)
    # 開始時間差太多、共同區間不夠長
    x = fake(q, "AI4", late=1000); caught("先後開始，共同區間不足", x, "至少要 12000")
    for n, good in ((12000, True), (11999, False)): expect(f"共同區間 {n}", (not c.window_error([dict(window_cycles=n)] * 4)) == good)
    expect("1 個陣列不看共同區間", not c.window_error([dict(window_cycles=9000)]))
    r = c.check_run(fake(q, "A1", memory="m1_l200")); expect(f"公式：int8 每列 16 bytes 時上限是 16 {r['errors']}", not r["errors"] and r["supply"][0]["formula_bytes_per_cycle"] == 16)
    r = c.check_run(fake(q, "AI1", memory="m1_l200")); expect("公式：64 × 128 ÷ 234", r["supply"][0]["formula_bytes_per_cycle"] == round(64 * 128 / 234, 2))


def test_conditions():
    """§3.6 通過條件的門檻：剛好等於算通過，再多一點就沒過。"""
    for what, f, good, bad in (("條件 1，小的案例容許 4 cycles", lambda x: c.cond1(x, 273), (277, 269), (278, 268)), ("條件 1，大的案例容許 1%", lambda x: c.cond1(x, 10000), (10100, 9900), (10101, 9899)),
                               ("條件 3、5，10%", lambda x: c.cond3(x, 30000), (33000, 27000), (33001, 26999)), ("步驟 1，下限的 1.10 倍", lambda x: c.step1_limit(x, 8192, 8704), (9574,), (9575,)),
                               ("條件 5，D2 的中點 40,272", lambda x: c.cond5_d2(x, 37298, 41198), (40272,), (40273,)),
                               ("條件 6，5%", lambda x: c.cond6(x, 1000, 1000, 1000), (1050, 950), (1051, 949)),
                               ("條件 7，至少一半的好處", lambda x: c.cond7(x, 1000, 1000, 1200), (1100,), (1099,))):
        expect(what, all(map(f, good)) and not any(map(f, bad)))
    expect("D2 等於不重疊的模型值要沒過，雖然在 10% 以內", c.cond3(41000, 37298) and not c.cond5_d2(41000, 37298, 41198) and not c.cond5_d2(41198, 37298, 41198))
    expect("D2 在中點以下，但比模型快 10% 以上也要沒過", not c.cond5_d2(33000, 37298, 41198))
    expect("步驟 1 的 B 用兩種下限會有不同結論", not c.step1_limit(9300, 8192, 2192) and c.step1_limit(9300, 8192, 8704) and 11 * 8192 // 10 == 9011)
    # judge_64：全部剛好過，再逐項改壞
    pred = {(conf, k, "m2"): dict(model_cycles=str(v)) for conf, k, v in (("one64_dp", "B1", 31000), ("one64_dp", "C1", 42000), ("quad64_dp", "B4", 33000), ("quad64_dp", "C4", 42000), ("quad64_dp", "D2", 37298), ("quad64_dp", "D1", 41198))}
    p5a = c.p5a_reference(64)
    def rows(**new):
        v = {("one64_dp", t, "m1_l50"): p5a[t] for t in c.STEP4_T} | {("one64_dp", "A1", m): 17000 for m in ("m1_l50", "m2")} | {("quad64_dp", "A4", m): 17000 for m in ("m1_l50", "m2")}
        v |= {("one64_dp", "B1", "m2"): 31000, ("one64_dp", "C1", "m2"): 42000, ("quad64_dp", "B4", "m2"): 33000, ("quad64_dp", "C4", "m2"): 42000, ("quad64_dp", "D2", "m2"): 38322, ("quad64_dp", "D1", "m2"): 42222}
        out = []
        for (conf, case, m), cyc in v.items():
            for run in (1, 2) if (case, m) in c.TWICE[conf] else (1,):
                out.append(dict(config=conf, case=case, memory=m, run=run, cycles=str(new.get(case, cyc)), checker="PASS", runs_identical="yes" if (case, m) in c.TWICE[conf] else ""))
        return out
    def results(**new): return [dict(config=conf, case=case, memory=m, run=1, errors=[], supply=[dict(window_cycles=12000, window_bytes=new.get(f"{case}_{m}_{a}", 691200), bytes_per_cycle=57.6) for a in range(n)])
                                for conf, case, n in (("one64_dp", "A1", 1), ("quad64_dp", "A4", 4)) for m in ("m1_l50", "m2")]
    def failed(r, s): return sorted({w.split()[0] for w, _, ok in c.judge_64(r, s, pred) if not ok})
    expect(f"全部剛好過 {failed(rows(), results())}", not failed(rows(), results()))
    for what, r, s, want in (("T 差 5 cycles", rows(T_64x64x64=p5a["T_64x64x64"] + 5), results(), ["1"]), ("A1 在 M2 不到 57.6", rows(), results(A1_m2_0=691199), ["2"]), ("B1 超過 10%", rows(B1=34101), results(), ["3", "6"]),
                             ("A4 只有第 3 個陣列不到", rows(), results(A4_m2_2=691199), ["4"]), ("C4 超過 10%", rows(C4=46201), results(), ["5", "6"]), ("D2 等於不重疊的模型值", rows(D2=41198), results(), ["5", "7"]),
                             ("B4、C4 都比模型快 10% 以上", rows(B4=29000, C4=37000), results(), ["5", "6"]), ("D1 沒有比 D2 慢", rows(D1=38322), results(), ["7"])):
        got = failed(r, s); expect(f"{what}：沒過的條件是 {got}，應為 {want}", got == want)
    r = rows(); r[0]["checker"] = "FAIL: x"; expect("有一次量測沒通過檢查，條件 0 與 1 沒過", failed(r, results()) == ["0", "1"])
    r = [x for x in rows() if x["case"] != "D1"]; expect("少跑 D1 不可以當成通過", failed(r, results()) == ["7"])
    r = [x for x in rows() if x["run"] == 1]; expect("沒有重跑一遍不可以當成通過", failed(r, results()) == ["0"])
    r = rows(); next(x for x in r if x["case"] == "B4" and x["run"] == 2).update(runs_identical="no"); expect("重跑不同", failed(r, results()) == ["0"])
    # 步驟 4：只看 1 個 64x64。4 個 64x64 的結果還沒有、或沒過，都不影響
    four = lambda r, s: [w.split()[0] for w, _, ok in c.judge_step4(r, s, pred) if not ok]
    expect(f"步驟 4 剛好過 {four(rows(), results())}", not four(rows(), results()) and not four(rows(B4=99999), results(A4_m2_2=0)) and not four([x for x in rows() if x["config"] == "one64_dp"], results()[:2]))
    for what, r, s, want in (("沒有任何結果", [], [], None), ("T 差 5 cycles", rows(T_64x64x64=p5a["T_64x64x64"] + 5), results(), ["1"]), ("A1 不到 57.6", rows(), results(A1_m2_0=691199), ["2"]), ("少跑 A1", rows(), results()[2:], ["2", "2"]), ("B1 超過 10%", rows(B1=34101), results(), ["3"]),
                             ("T 沒有重跑", [x for x in rows() if x["run"] == 1], results(), ["0"])):
        got = four(r, s); expect(f"步驟 4，{what}：沒過的條件是 {got}", got == want if want else len(got) == 9)
    for conf, case, m, want in (("quad64_dp", "D2", "m2", "5;7"), ("quad64_sp", "D2", "m2", ""), ("quad64_dp", "A4", "m1_l100", ""), ("one64_dp", "A1", "m2", "2"), ("quad64_dp_q12", "B4", "m2", ""), ("quad16_dp", "B4", "m2", "step1"), ("quad64_dp", "D0", "m2", ""), ("quad64_dp", "B4", "m1_l50", "")):
        expect(f"{conf} {case} {m} 屬於條件「{want}」", c.condition_of(conf, case, m) == want)


def test_overall():
    """換算成整體時間。"""
    fit, ops = c.read_csv(c.HERE / "fit.csv"), c.read_csv(c.HERE / "fit_ops.csv")
    same = c.overall("dp", (1, 1), (1, 1), (1, 1), 0, fit, ops)
    expect(f"比值都是 1、g = 0 時等於步驟 0 的 662,526,972 與 689,466,021 {same}", (same["t256_before"], same["t256_after"], same["t256_one128"], same["ratio_after"], same["result"]) == (662526972, 662526972, 689466021, "0.9609", "keep"))
    expect("RTL 比模型快時比值用 1", c.overall("dp", (9, 10), (1, 2), (3, 4), 0, fit, ops)["t256_after"] == 662526972)
    # 手算：decode 一層 1,595,074，四個全連接 920,734、attention 665,185、其餘 9,155；8 個運算
    d = (107973 + 72534 + 493776 + 246451) * Fraction(11, 10) + 665185 * Fraction(6, 5) + (1595074 - 920734 - 665185) + 8 * 500
    want = 32 * (7324901 * Fraction(21, 20) + 8 * 500) + 2080244 + 8 * (32 * d + 2213869)
    expect("和另外寫的算式相同", c.overall("dp", (110, 100), (105, 100), (120, 100), 500, fit, ops)["t256_after"] == round(want))
    # overall_rows：由量測值取 r_B、r_C、r_D 與 g。每個案例的數字都不同，拿錯任何一個，結果都會不同
    pred = {("quad64_dp", k, "m2"): dict(model_cycles=str(v)) for k, v in (("B4", 1000), ("C4", 2000), ("D2", 3000), ("D1", 4000))}
    row = lambda p, k, v, g, ok="PASS": dict(config=f"quad64_{p}", case=k, memory="m2", run=1, cycles=str(v), switch_cycles=str(g), checker=ok)
    rows = [row("dp", "B4", 1100, 300), row("dp", "C4", 2100, 500), row("dp", "D2", 3600, 400), row("dp", "D1", 9999, 999), row("sp", "B4", 1300, 10), row("sp", "C4", 2600, 20), row("sp", "D2", 3300, 30)]
    r = c.overall_rows(rows, pred); expect(f"overall_rows 雙 port 等於上面的手算：1.10、1.05、1.20，g 取最大的 500 {r[:1]}", len(r) == 2 and r[0]["scratchpad"] == "dp" and r[0]["t256_after"] == round(want) and r[0]["switch_cycles"] == 500)
    d = (107973 + 72534 + 493776 + 246451) * Fraction(13, 10) + 665185 * Fraction(11, 10) + (1595074 - 920734 - 665185) + 8 * 30
    expect("overall_rows 單 port 用單 port 的量測值與雙 port 的模型值", r[1]["scratchpad"] == "sp" and r[1]["t256_after"] == round(32 * (7324901 * Fraction(13, 10) + 8 * 30) + 2080244 + 8 * (32 * d + 2213869)))
    expect("overall_rows：D2 沒有通過檢查就不換算", not c.overall_rows([row("dp", "D2", 3600, 400, "FAIL: x"), *rows[:2]], pred))
    f = [dict(point=f"{s}-{k}", cycles=str(v)) for s in ("4x64", "1x128w2") for k, v in (("prefill", 1000), ("decode", 1000), ("output1", 0), ("output32", 0))]
    o = [dict(point=p, op=n, cycles="250") for p in ("4x64-prefill", "4x64-decode") for n in c.FC] + [dict(point="4x64-decode", op="attn.Attention", cycles="0")]
    for r, want in (((11, 10), "keep"), ((1101, 1000), "ask_user")): expect(f"整體剛好慢 {r}", c.overall("dp", r, r, r, 0, f, o)["result"] == want)


def test_tables():
    """結果表：重跑、CSV 被改過、沒通過就沒有數字。"""
    q = "quad16_dp"; shutil.rmtree(c.RUNS, ignore_errors=True); out = c.W / "csv"; out.mkdir(exist_ok=True)
    pred = {(q, "B4", "m2"): dict(model_cycles="400")}
    for run in (1, 2): fake(q, "B4", "m2", run=run)
    fake(q, "AI4", "m1_l50"); bad = fake(q, "D2", "m2"); drop_line(bad, ".rd", 50)
    make = lambda: dict(zip(("measurements.csv", "supply.csv"), zip(c.measure_rows(c.scan("measure"), pred), (c.MEAS, c.SUPP))))
    t = make(); rows = {(r["case"], r["run"]): r for r in t["measurements.csv"][0]}
    expect(f"誤差與重跑 {rows['B4', 1]}", rows["B4", 1]["error_pct"] == "-1.75" and rows["B4", 2]["runs_identical"] == "yes" and rows["AI4", 1]["runs_identical"] == "")
    expect("沒通過檢查的列沒有 cycle 數", rows["D2", 1]["checker"].startswith("FAIL") and not {"cycles", "read_bytes", "error_pct"} & set(rows["D2", 1]))
    for n, (r, fields) in t.items(): c.write_csv(out / n, r, fields)
    expect("CSV 等於重算", not c.compare_tables(t, out))
    sub(out / "measurements", ".csv", ",393,393,", ",392,393,"); expect("CSV 的 cycle 數被改過", c.compare_tables(t, out))
    c.write_csv(out / "measurements.csv", t["measurements.csv"][0][1:], c.MEAS); expect("CSV 少一列", c.compare_tables(t, out))
    sub(c.RUNS / "measure" / c.stem(q, "B4", "m2", 2), ".stall", "1 0 0 2 5", "1 0 0 2 6"); r = [x for x in make()["measurements.csv"][0] if x["case"] == "B4"]
    expect("重跑的 monitor 紀錄不同，兩列都沒有數字", all(x["runs_identical"] == "no" and "cycles" not in x and x["checker"].startswith("FAIL") for x in r))
    (c.RUNS / "measure" / f"{c.stem(q, 'B1', 'm2', 1)}.rd").write_text(""); expect("有 .rd 沒有 .log 的也列出來", any(x["case"] == "B1" and "沒有 .log" in x["checker"] for x in make()["measurements.csv"][0]))
    # Mac 與 Modal
    two = c.W / "other"; shutil.copytree(c.RUNS / "measure", two); expect("兩個目錄相同", c.compare(c.RUNS / "measure", two))
    sub(two / c.stem(q, "AI4", "m1_l50", 1), ".log", r"end=(\d+)", "end=1", regex=True); expect("兩個目錄有一個 cycle 不同", not c.compare(c.RUNS / "measure", two))


def repo(top, plan="### 3.6 條件\n文字\n#### 小節\n更多\n## 4. 別的\n"):
    """假的 repo 與遠端，測「先固定、commit、push 才能量」。"""
    a, b = top / "repo", top / "remote.git"; git = lambda *x, d=a: subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false", *x], check=True, capture_output=True, text=True).stdout
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(b)], check=True); subprocess.run(["git", "init", "-q", "-b", "main", str(a)], check=True)
    r = a / "arch-explore/rtl-multi"; r.mkdir(parents=True); (a / "project-plan.md").write_text(plan); (r / "README.md").write_text("# x\n## 量測前已經看過的數字\n1\n")
    for n in c.must_freeze():
        if n not in c.SECTIONS: (a / n).parent.mkdir(parents=True, exist_ok=True); (a / n).write_text(n)
    write_predictions(a)
    git("remote", "add", "origin", str(b))
    return a, git


def write_predictions(a, model=1000, skip=None, **new):
    """編造的完整預測。skip：少這一點；new：某個案例的模型值改成別的。"""
    rows = [dict(config=conf, case=k, memory=m, supply_bytes_per_cycle="64.00" if k[0] == "A" else "", model_cycles="" if k[0] == "A" or k == "D0" else str(new.get(k, model))) for conf, points in c.POINTS_64.items() for k, m in points if (conf, k, m) != skip]
    c.write_csv(a / c.PREDICTIONS, rows, ["config", "case", "memory", "model_cycles", "supply_bytes_per_cycle"])


def freeze(a, skip=None): (a / c.FROZEN).write_text("".join(f"{c.frozen_hash(a, n)}  {n}\n" for n in c.must_freeze() if n != skip))


def test_frozen():
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); expect("還沒有固定", "還沒有固定" in "".join(c.frozen_errors(a)))
        freeze(a); expect(f"固定後 {c.frozen_errors(a)}", not c.frozen_errors(a)); expect("還沒有 commit", "還沒有 commit" in "".join(c.push_state(a)[2]))
        git("add", "-A"); git("commit", "-qm", "1"); expect("遠端還沒有 main", "問不到遠端" in "".join(c.push_state(a)[2]))
        git("push", "-q", "origin", "main"); expect(f"commit 並 push 之後可以量 {c.push_state(a)}", not c.push_state(a)[2])
        (a / "x").write_text("1"); git("add", "-A"); git("commit", "-qm", "2"); expect("之後有別的 commit 沒有 push，不影響", not c.push_state(a)[2])
        p = a / c.PREDICTIONS; write_predictions(a, 1001); expect("預測檔改過：雜湊不符", "predictions.csv" in "".join(c.frozen_errors(a))); expect("預測檔改過：沒有 commit", c.push_state(a)[2])
        freeze(a); git("commit", "-qam", "3"); expect("重新固定並 commit，還沒 push", "還沒有 push" in "".join(c.push_state(a)[2])); git("push", "-q", "origin", "main"); expect("push 之後可以", not c.push_state(a)[2])
        q = a / "project-plan.md"; t = q.read_text(); q.write_text(t.replace("更多", "放寬")); expect("條件文字改過", "3.6" in "".join(c.frozen_errors(a))); q.write_text(t.replace("別的", "其他")); expect("改別節不影響", not c.frozen_errors(a)); q.write_text(t)
        f = a / c.FROZEN; o = f.read_text(); f.write_text("".join(l for l in o.splitlines(keepends=True) if "project-plan" not in l)); expect("frozen.sha256 少一項", "沒有 project-plan" in "".join(c.frozen_errors(a))); f.write_text(o)
        # log 第一行要對得上
        rtl = a / ".work/p5b/rtl/quad64_dp.sha256"; c.frozen_state.cache_clear()
        commit, when, _ = c.push_state(a); h = dict(config="quad64_dp", predictions_commit=commit, frozen=c.sha(f), rtl=c.sha(rtl), start_utc="2999-01-01T00:00:00+00:00")
        look = lambda **k: "".join(c.check_frozen_header(dict(header={**h, **k}), a))
        expect(f"第一行都對 {look()}", not look())
        for what, k, why in (("開始時間早於 commit", dict(start_utc="2020-01-01T00:00:00+00:00"), "早於"), ("沒有預測的 commit", dict(predictions_commit="-"), "commit"), ("frozen 的雜湊不同", dict(frozen="0"), "不符"), ("RTL 換過", dict(rtl="0"), "RTL")): expect(what, why in look(**k))
        c.frozen_state.cache_clear(); write_predictions(a, 1002); expect(f"固定之後改過預測，已經量的 log 也不採計 {look()}", "SHA-256 和固定時不同" in look()); write_predictions(a, 1001)
        c.frozen_state.cache_clear(); expect("改回來就可以採計", not look()); c.frozen_state.cache_clear()
        # 固定的清單少任何一項、預測不完整，都不可以量
        for n in c.must_freeze(): freeze(a, skip=n); e = c.frozen_errors(a); expect(f"固定的清單少了 {n}", e == [f"frozen.sha256 沒有 {n}"])
        for what, f in (("只有標題列", lambda: p.write_text("config,case,memory,model_cycles,supply_bytes_per_cycle\n")), ("空的檔案", lambda: p.write_text("")), ("欄位不對", lambda: p.write_text("a,b\n1,2\n")), ("少了 4 個陣列的 D1", lambda: write_predictions(a, skip=("quad64_dp", "D1", "m2"))),
                        ("少了 A1 的 HBM2", lambda: write_predictions(a, skip=("one64_dp", "A1", "m2"))), ("少了 D0 那一列", lambda: write_predictions(a, skip=("quad64_dp", "D0", "m2"))), ("D2 是空的", lambda: write_predictions(a, D2="")), ("B1 是 0", lambda: write_predictions(a, B1=0)), ("C4 不是數字", lambda: write_predictions(a, C4="x"))):
            f(); freeze(a); e = c.frozen_errors(a); expect(f"預測{what}，雜湊相符也不可以量 {e}", len(e) == 1 and e[0].startswith("predictions.csv"))
        write_predictions(a); freeze(a); expect("預測與清單都完整", not c.frozen_errors(a)); git("commit", "-qam", "5"); git("push", "-q", "origin", "main")
        # 4 個 64x64 另外要步驟 4 已通過
        import run
        def refused(conf, stage="measure"):
            try: run.gate(conf, stage, a); return ""
            except run.Refused as x: return str(x)
        expect(f"預測都固定並 push：1 個 64x64 可以量 {refused('one64_dp')}", not refused("one64_dp"))
        shutil.rmtree(c.RUNS, ignore_errors=True)
        for conf in ("quad64_dp", "quad64_sp"): expect(f"{conf}：步驟 4 沒有結果，不可以量 {refused(conf)}", "步驟 4 還沒有通過" in refused(conf)); expect(f"{conf} 的功能測試也還不可以", refused(conf, "func"))
        keep, c.step4_errors = c.step4_errors, lambda root: []; expect("步驟 4 通過之後，4 個 64x64 可以量", not refused("quad64_dp") and not refused("quad64_sp")); c.step4_errors = keep


def test_run():
    """run.py：用一個假的模擬器（把準備好的輸出複製出去的 shell script）測整個流程，確認功能測試不會留下 cycle 數。"""
    import argparse, run
    q = "quad16_dp"; src = c.W / "canned"; src.mkdir(exist_ok=True); sim = c.W / f"sim/{q}/sim"
    def prepare(stage, tail="", last=""):
        p = fake(q, "B4", stage=stage); lines = Path(f"{p}.log").read_text().splitlines()[1:-1]
        for x in (".rd", ".wr", ".stall", ".dram"): (src / f"o{x}").unlink(missing_ok=True); Path(f"{p}{x}").exists() and shutil.move(f"{p}{x}", src / f"o{x}")
        Path(f"{p}.log").unlink(); (src / "log").write_text("[UART] UART0 is here (stdin/stdout).\n" + "\n".join(lines) + "\n" + tail)
        sim.write_text(f'#!/bin/bash\nfor a in "$@"; do case $a in +p5b_out=*) o=${{a#*=}};; esac; done\ncp {src}/o.* "${{o%/*}}"; cd "${{o%/*}}"; for x in o.*; do mv $x out${{x#o}}; done; cat {src}/log\n{last}\n')
        sim.chmod(0o755); (sim.parent / "sim.json").write_text(json.dumps(dict(sim_sha256=c.sha(sim), rtl_sha256=c.sha(c.W / f"rtl/{q}.sha256"), monitor_sha256=c.sha(c.HERE / "dma_monitor.sv"), memory_sha256="m")))
        lib = c.W / "memlib/mac/memory.sha256"; lib.parent.mkdir(parents=True, exist_ok=True); lib.write_text("m\n")
    def go(stage, **k):
        o = argparse.Namespace(**{**dict(runs=None, where="mac", inject=0, mem_inject=0, trace=False, force=True, j=1), **k})
        return run.run_all([(q, "B4", "m1_l50", 1)], stage, o), c.RUNS / stage / c.stem(q, "B4", "m1_l50", 1)
    footer = "- /x/TestDriver.v:158: Verilog $finish\n- S i m u l a t i o n   R e p o r t: Verilator 5.054\n- Verilator: $finish at 188us; walltime 90.123 s; speed 2.1 us/s\n"
    prepare("func", footer); bad, p = go("func"); t = Path(f"{p}.log").read_text()
    expect(f"功能測試的流程 {errors(p)}", not bad and not errors(p) and "188" not in t and "Verilator" not in t and "UART" not in t)
    prepare("measure", footer); bad, p = go("measure"); expect(f"量測的流程 {errors(p)}", not bad and not errors(p) and c.check_run(p)["meas"]["cycles"] == 431)
    done = Path(f"{p}.log").stat().st_mtime_ns; go("measure", force=False); expect("已經有結果的略過", Path(f"{p}.log").stat().st_mtime_ns == done)
    prepare("func", "[188123] %Error: x.sv:12: Assertion failed in y at 188123\n", "exit 134"); bad, p = go("func"); t = Path(f"{p}.log").read_text()
    expect("中途失敗：留下錯誤訊息但沒有數字，結束碼照實記", bad == 1 and "188123" not in t and "Assertion failed" in t and t.endswith("P5B-END rc=134\n") and "結束碼" in errors(p))
    prepare("measure", "", ""); (src / "log").write_text((src / "log").read_text() + "x" * 11_000_000); go("measure"); expect("log 太大", "結束碼是 125" in errors(p.parent.parent / "measure" / p.name))
    prepare("func", "", "sleep 30"); keep = run.TIMEOUT; run.TIMEOUT = 1; bad, p = go("func"); run.TIMEOUT = keep; expect("逾時", bad == 1 and "結束碼是 124" in errors(p))
    # 第一行寫的是記憶體模型實際生效的延遲，不是要求的
    prepare("measure", footer); y = src / "log"; y.write_text(y.read_text().replace("latency=50", "latency=100")); _, p = go("measure"); expect("延遲沒有生效時，第一行照實寫", "mem_latency=100" in Path(f"{p}.log").read_text().splitlines()[0] and "和檔名不符" in errors(p))
    # 程式或資料換過，就不可以略過
    prepare("measure", footer); go("measure"); ids = c.expected_ids(q, "B"); now = c.sha(sim)
    expect("RTL、程式、資料、模擬器任何一個換過都要重跑", run.finished(p, ids, now) and not run.finished(p, ids, "x") and not any(run.finished(p, {**ids, k: "x"}, now) for k in ("rtl", "elf", "data")))
    # 64x64 的功能測試輸出有 cycle 數時，不可以留下任何內容。每一種來源各自單獨出現時都要抓到
    clean = {".log": "P5B rep=1 hart=0 start=- issued=- end=- barrier=-", ".rd": "0 - 1081000000 64 -\n", ".wr": "0 - 1081000000 ff 00\n0 ack -\n", ".dram": "x"}
    def store(conf, **change):
        d = c.W / "leak"; shutil.rmtree(d, ignore_errors=True); d.mkdir(); p = d / c.stem(conf, "B1", "m2", 1); v = {**clean, **{f".{k}": x for k, x in change.items()}}; f = {}
        for x in v:
            if x != ".log": f[x] = c.W / f"leak-in{x}"; f[x].write_text(v[x])
        first = f"P5B-RUN config={conf} case=B1 memory=m2 run=1 stage=func inject=0"
        with contextlib.redirect_stdout(io.StringIO()) as said: run.store(p, first, dict(files=f, lines=v[".log"].splitlines(), rc=0), "func")
        left = {x.name.removeprefix(p.name): x.read_text() for x in d.iterdir()}
        same = {x.stat().st_mtime for x in d.iterdir()} == {run.SAME_TIME}; expect(f"{conf} 的檔案時間{'都相同' if 'quad16' not in conf else '不改'}", same == ("quad16" not in conf))
        return left, left == {".log": f"{first}\nP5B-END rc=97\n"} and not any(x.exists() for x in f.values()), said.getvalue()
    leaks = dict(log="P5B rep=1 hart=0 start=123 issued=130 end=456 barrier=99", rd="0 123 1081000000 64 456\n", wr="0 ack 456\n", stall="0 0 0 0 0 0 0\n", trace="123 0 R 1000000 456\n")
    more = [("log", "P5B sync hart=0 cpu=123"), ("log", footer), ("log", "MEM channel=0 reads=1 writes=1 order_wait=7"), ("log", "AE rec T1 rep=1 PASS cycles=273 issue=1 ex_busy=2"), ("wr", "0 123 1081000000 ff 00\n")]
    for conf in ("one64_dp", "quad64_sp"):
        left, gone, _ = store(conf); expect(f"{conf} 的輸出沒有 cycle 數：全部留著", not gone and set(left) == set(clean) and left[".log"].endswith("P5B-END rc=0\n"))
        for k, x in [*leaks.items(), *more]:
            left, gone, said = store(conf, **{k: x}); expect(f"{conf} 的 .{k} 有 cycle 數（{x[:40]!r}）：整份刪掉，也不印出來", gone and "已刪除" in said and not re.search("123|456|188|273", said))
    left, gone, _ = store(q, log=leaks["log"], rd=leaks["rd"]); expect("16x16 的功能測試有 cycle 數：留著找原因", not gone and "start=123" in left[".log"] and len(left) == 4)
    # 整個流程：模擬器真的印出 cycle 數時，one64_dp 只留下一份沒有內容的 log，而且判 FAIL；畫面上也沒有執行時間
    one, d = "one64_dp", c.W / "sim/one64_dp"; files(one, "B"); (d / "sim").write_text('#!/bin/bash\necho "P5B rep=1 hart=0 start=123 issued=130 end=456 barrier=99"\n'); (d / "sim").chmod(0o755)
    (d / "sim.json").write_text(json.dumps(dict(sim_sha256=c.sha(d / "sim"), rtl_sha256=c.sha(c.W / f"rtl/{one}.sha256"), monitor_sha256=c.sha(c.HERE / "dma_monitor.sv"), memory_sha256="m")))
    ask = argparse.Namespace(runs=None, where="mac", inject=0, mem_inject=0, trace=False, force=True, j=1)
    with contextlib.redirect_stdout(io.StringIO()) as said: run.run_all([(one, "B1", "m2", 1)], "func", ask)
    p = c.RUNS / "func" / c.stem(one, "B1", "m2", 1); t = Path(f"{p}.log").read_text().splitlines()
    expect("one64_dp 的整個流程：有 cycle 數就整份刪掉", len(t) == 2 and t[1] == "P5B-END rc=97" and "結束碼是 97" in errors(p) and [x.name for x in p.parent.glob("one64*")] == [f"{p.name}.log"] and " 秒" not in said.getvalue() and "123" not in said.getvalue())
    expect("步驟 1、2 的案例都放得進它的 SoC", all(c.split_case(x[1])[1] <= c.config_of(x[0])["harts"] for s in ("func", "measure") for x in run.plan(s)))
    with tempfile.TemporaryDirectory() as e:
        for what, f in (("植入錯誤不可以放進正式的目錄", lambda: go("func", inject=1)), ("功能測試不可以錄請求", lambda: go("func", trace=True)), ("1 個陣列的 SoC 要 4 個陣列工作", lambda: run.run_all([(one, "ACHK", "m2", 1)], "func", ask)), ("4 個 64x64 的功能測試", lambda: run.run_all([("quad64_dp", "B4", "m2", 1)], "func", ask)),
                        ("還沒有固定預測，1 個 64x64 的量測", lambda: run.gate("one64_dp", "measure", Path(e))), ("還沒有固定預測，4 個 64x64 的量測", lambda: run.gate("quad64_sp", "measure", Path(e)))):
            try: f(); expect(f"{what} 要拒絕", False)
            except run.Refused: expect(f"{what} 要拒絕", True)


def main():
    random.seed(1); keep = c.W, c.RUNS
    with tempfile.TemporaryDirectory() as d:
        c.W, c.RUNS = Path(d), Path(d) / "runs"
        try:
            for f in (test_conditions, test_overall, test_runs, test_supply, test_tables, test_frozen, test_run): f()
        finally: c.W, c.RUNS = keep
    bad = [w for w, ok in ROWS if not ok]
    print(f"{'FAIL' if bad else 'PASS'}：{len(ROWS)} 項測試，{len(bad)} 項不符預期")
    return not bad
