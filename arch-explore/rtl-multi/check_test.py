"""check.py 的測試：用編造的模擬輸出與數字，不需要模擬器。由 check.py selftest 執行，約 1 分鐘。

fake() 產生一份完全正確的輸出（.log、.rd、.wr、.stall、.dram），每個測試改壞一處，確認 checker 判 FAIL 而且原因是預期的那一條。
這裡的 cycle 數都是編的，和真的 RTL 無關。
"""
import contextlib, io, json, os, random, re, shutil, subprocess, sys, tempfile
from fractions import Fraction
from pathlib import Path
import numpy as np
import check as c

REPS, T0 = 3, 5000
FROZEN_HEAD = ["-", "-", "2026-12-26T00:00:00+00:00"]                  # 第一行的預測 commit、固定清單的雜湊、開始時間；test_steps() 會換成假 repo 的


def tensor(name, array, role, off, bytes_): return dict(name=name, array=array, role=role, off=off, bytes=bytes_, stride=0)


def layout(case, dim, harts, pad=False):
    """小的假案例。位址不重疊、起點對齊 256 bytes。pad：多一個輸入矩陣 A，8 列、每列 1,024 bytes，之後多留 64 bytes 不讀（§3.7）。"""
    at, tensors, arrays = [0x100_0000], [], []
    def new(name, h, role, n): t = tensor(name, h, role, at[0], n); at[0] += (n // 256 + 1) * 256; tensors.append(t); return t
    size = {"AI": 1 << 20, "A": 1 << (18 if dim == 16 else 20)}.get(case, 16384)
    loads = [[new(f"{'IN' if case in c.SUPPLY else 'W'}{h}", h, "load" if case in c.SUPPLY else "weight", size)] for h in range(harts)]
    acts = [{**new(f"A{h}", h, "act", 8 * 1088), "stride": 1088} for h in range(harts)] if pad else []
    values = [new(f"V{h}", h, "weight", 4096) for h in range(harts)] if case == "D2" else []
    outs = [new(f"O{h}", h, "out", 1024) for h in range(harts)]
    ss = [new(f"S{h}", h, "s", 2048) for h in range(harts)] if case == "D2" else []
    for h in range(harts):
        whole = lambda t, **k: dict(off=t["off"], bytes=t["bytes"], **k)
        reads = [whole(t, times=1) for t in loads[h] + values[h:h + 1] + ss[h:h + 1]] + [dict(off=t["off"], bytes=8 * 1024, times=1, rows=8, stride=1088) for t in acts[h:h + 1]]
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
    cfg, f = c.config_of(config), c.files_of(config, base)
    rtl = c.rtl_of(config); r, s = c.W / f"rtl/{rtl}.sha256", c.W / f"sim/{rtl}{'_modal' if cfg['dim'] == 64 else ''}/sim.json"
    for x in (*f.values(), r, s): x.parent.mkdir(parents=True, exist_ok=True)
    L = layout(base, cfg["dim"], cfg["harts"], c.group_of(config, base).endswith("_pad"))
    f["elf"].write_text(base); f["data"].write_text(base); f["out"].write_bytes(golden(L).tobytes()); f["layout"].write_text(json.dumps(L))
    r.write_text(rtl); s.write_text(json.dumps(dict(sim_sha256="ab" * 32)))
    return L


def head(config, case, memory, run, stage):
    ids = c.expected_ids(config, c.split_case(case)[0]); lat = c.MEMORIES[memory] or "-"
    return (f"P5B-RUN config={config} case={case} memory={memory} run={run} stage={stage} inject=0 rtl={ids['rtl']} elf={ids['elf']} data={ids['data']} sim={ids['sim'][0]} "
            f"mem_model={memory[:2]} mem_latency={lat} predictions_commit={FROZEN_HEAD[0]} frozen={FROZEN_HEAD[1]} start_utc={FROZEN_HEAD[2]}\n",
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
    with open(f"{p}.rd", "w") as f: f.writelines(f"{h} {n(a + 7)} {x:010x} {size[0] if size else 64} {n(b + 7)}\n" for h, a, x, b, *size in sorted(ev["rd"], key=lambda r: r[3]))      # monitor 的時間比 CPU 多一個固定值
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


def fake_t(config, case, stage="measure", cycles=(300, 200, 200, 200), run=1):
    M, K, N = map(int, case[2:].split("x")); p = c.RUNS / stage / c.stem(config, case, "m1_l50", run); p.parent.mkdir(parents=True, exist_ok=True); m = stage == "measure"
    n = lambda v: str(v) if m else "-"; first, mem = head(config, case, "m1_l50", run, stage); d = c.config_of(config)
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
    def small(ev, L): ev["rd"][50].append(32)
    caught("有一筆讀取只有 32 bytes，筆數相同", p(edit=small), "1 筆讀取不是 64 bytes")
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


def test_pad():
    """A 每列多留 64 bytes（§3.7）：間隙不可以讀，每一列都要讀到，列距不可以用錯。"""
    for conf, case in (("quad16_dp_n256", "B4"), ("quad16_dp_n256", "C1"), ("one64_dp_n256", "B1"), ("one64_dp_pad", "B1")):
        base = case[0]; L = files(conf, base); r = c.check_run(fake(conf, case, "m2"))
        expect(f"{conf} {case} 每列多留 64 bytes 的對照組 {r['errors']}", not r["errors"] and r["meas"]["read_bytes"] == 16384 + 8192 and "_pad" in str(c.files_of(conf, base)["elf"]))
        reads = L["arrays"][0]["reads"][1]; at = c.ALIAS + c.MEM_BASE + reads["off"]
        def row(ev, k): return [r for r in ev["rd"] if at + k * 1088 <= r[2] < at + k * 1088 + 1024]
        def gap(ev, L): row(ev, 3)[-1][2] += 64
        def gap_too(ev, L): x = row(ev, 3)[-1]; ev["rd"].append([x[0], x[1], x[2] + 64, x[3]])
        def missing(ev, L): drop = [id(x) for x in row(ev, 5)]; ev["rd"][:] = [x for x in ev["rd"] if id(x) not in drop]
        def tight(ev, L):
            for k in range(1, 8):
                for x in row(ev, k): x.append(-64 * k)
            ev["rd"][:] = [[*x[:2], x[2] + (x[4] if len(x) > 4 else 0), x[3]] for x in ev["rd"]]
        for what, edit, why in (("讀到間隙，少讀那一列的最後一筆", gap, "位址和案例清單不同"), ("連間隙也多讀一筆", gap_too, "手算是"), ("少讀一列", missing, "手算是"), ("列距用 K，沒有多留", tight, "位址和案例清單不同")): caught(f"{conf} {case} {what}", fake(conf, case, "m2", edit=edit), why)
    x = fake("one64_dp_n256", "B1", "m2"); f = c.files_of("one64_dp_n256", "B")["layout"]; o = f.read_text(); L = json.loads(o); L["arrays"][0]["reads"][1].pop("rows"); f.write_text(json.dumps(L)); caught("位址表沒有寫列距，RTL 有多留", x, "位址和案例清單不同"); f.write_text(o)
    files("one64_dp_n256_nopad", "B"); r = c.check_run(fake("one64_dp_n256_nopad", "B1", "m2")); expect(f"不多留的對照用原本的案例 {r['errors']}", not r["errors"] and r["meas"]["read_bytes"] == 16384)
    y = c.RUNS / "measure" / c.stem("one64_dp_n256", "B1", "m2", 1)
    for ext in (".log", ".rd", ".wr", ".stall", ".dram"): shutil.copy(str(c.RUNS / "measure" / c.stem("one64_dp_n256_nopad", "B1", "m2", 1)) + ext, str(y) + ext)
    caught("不多留的結果改名成第二版", y, "和檔名不符")
    for name, want in (("one64_dp_n256_A1_m1_l50_run1", "one64_dp_n256"), ("one64_dp_pad_B1_m2_run1", "one64_dp_pad"), ("one64_dp_n256_nopad_C1_m2_run1", "one64_dp_n256_nopad"), ("quad64_dp_n256_q12_B4_m2_run1", "quad64_dp_n256_q12"), ("one64_dp_T_64x64x64_m1_l50_run2", "one64_dp")): expect(f"檔名 {name}", c.split_stem(name)[0] == want)
    for name in ("one64_sp_n256_A1_m2_run1", "one64_dp_n256_pad_B1_m2_run1", "quad16_dp_n256_q12_B4_m2_run1", "quad64_dp_pad_B4_m2_run1"):
        try: c.split_stem(name); expect(f"沒有 {name} 這個設定", False)
        except ValueError: expect(f"沒有 {name} 這個設定", True)
    shutil.rmtree(c.RUNS / "measure")
    for conf in ("one64_dp", "one64_dp_n256", "one64_dp_n256_nopad", "one64_dp_pad"): files(conf, "T_64x64x64"); fake_t(conf, "T_64x64x64", "func")
    expect("只看 one64_dp 時，不可以混進名稱比較長的設定", [[r["config"] for r in c.scan("func", config=x)] for x in ("one64_dp", "one64_dp_n256")] == [["one64_dp"], ["one64_dp_n256"]])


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
    files("quad16_dp_n256", "AI"); r = c.check_run(fake("quad16_dp_n256", "AI1", memory="m1_l200")); expect(f"公式：N = 256 時延遲 234 也是 64 {r['errors']}", not r["errors"] and r["supply"][0]["formula_bytes_per_cycle"] == 64)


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
    for v in c.NAMES: conditions(v)
    for conf, case, m, want in (("one64_dp_pad", "B1", "m2", ""), ("one64_dp_n256_nopad", "C1", "m2", ""), ("quad16_dp_n256", "B4", "m2", ""), ("quad16_dp_n256", "AI4", "m1_l50", ""), ("quad64_dp_n256_q12", "B4", "m2", "")): expect(f"{conf} {case} {m} 只列出，不屬於任何條件", c.condition_of(conf, case, m) == want)
    pred = {(k, "B4", "m2"): k for k in ("quad64_dp", "quad64_dp_n256", "one64_dp_pad", "one64_dp_n256_nopad")}
    for conf, want in (("quad64_sp", "quad64_dp"), ("quad64_dp_q12", "quad64_dp"), ("quad64_sp_n256", "quad64_dp_n256"), ("quad64_dp_n256_q12", "quad64_dp_n256"), *((x, x) for x in c.COMPARE)): expect(f"{conf} 用 {want} 的模型值", c.model_of(pred, conf, "B4", "m2") == want)


def conditions(v):
    """第 v 版的判斷。judge_64：全部剛好過，再逐項改壞。"""
    ONE, DP, SP = (c.NAMES[v][x] for x in ("one", "dp", "sp"))
    pred = {(conf, k, "m2"): dict(model_cycles=str(v)) for conf, k, v in ((ONE, "B1", 31000), (ONE, "C1", 42000), (DP, "B4", 33000), (DP, "C4", 42000), (DP, "D2", 37298), (DP, "D1", 41198))}
    p5a = c.p5a_reference(64)
    def rows(**new):
        at = {(ONE, t, "m1_l50"): p5a[t] for t in c.STEP4_T} | {(ONE, "A1", m): 17000 for m in ("m1_l50", "m2")} | {(DP, "A4", m): 17000 for m in ("m1_l50", "m2")}
        at |= {(ONE, "B1", "m2"): 31000, (ONE, "C1", "m2"): 42000, (DP, "B4", "m2"): 33000, (DP, "C4", "m2"): 42000, (DP, "D2", "m2"): 38322, (DP, "D1", "m2"): 42222}
        at |= {(ONE, "A1", m): 20000 for m in ("m1_l100", "m1_l200")} | {(DP, "A4", "m1_l100"): 20000, (DP, "D0", "m2"): 50000} | {(SP, x, "m2"): 60000 for x in c.WORK_4}      # 只列出的
        out = []
        for (conf, case, m), cyc in at.items():
            twice = (case, m) in c.TWICE.get(conf, ())
            for run in (1, 2) if twice else (1,):
                out.append(dict(config=conf, case=case, memory=m, run=run, cycles=str(new.get(case, cyc) if conf != SP else cyc), checker="PASS", runs_identical="yes" if twice else ""))
        return out
    def results(**new): return [dict(config=conf, case=case, memory=m, run=1, errors=[], supply=[dict(window_cycles=12000, window_bytes=new.get(f"{case}_{m}_{a}", 691200), bytes_per_cycle=57.6) for a in range(n)])
                                for conf, case, n in ((ONE, "A1", 1), (DP, "A4", 4)) for m in ("m1_l50", "m2")]
    def failed(r, s): return sorted({w.split()[0] for w, _, ok in c.judge_64(r, s, pred, v) if not ok})
    expect(f"第 {v} 版，全部剛好過 {failed(rows(), results())}", not failed(rows(), results()))
    for what, r, s, want in (("T 差 5 cycles", rows(T_64x64x64=p5a["T_64x64x64"] + 5), results(), ["1"]), ("A1 在 M2 不到 57.6", rows(), results(A1_m2_0=691199), ["2"]), ("B1 超過 10%", rows(B1=34101), results(), ["3", "6"]),
                             ("A4 只有第 3 個陣列不到", rows(), results(A4_m2_2=691199), ["4"]), ("C4 超過 10%", rows(C4=46201), results(), ["5", "6"]), ("D2 等於不重疊的模型值", rows(D2=41198), results(), ["5", "7"]),
                             ("B4、C4 都比模型快 10% 以上", rows(B4=29000, C4=37000), results(), ["5", "6"]), ("D1 沒有比 D2 慢", rows(D1=38322), results(), ["7"])):
        got = failed(r, s); expect(f"第 {v} 版，{what}：沒過的條件是 {got}，應為 {want}", got == want)
    # 每一條剛好等於門檻是通過，再多 1 cycle 或 1 byte 就只有那一條沒過。條件 6 的模型比值是 33,000 ÷ 31,000、42,000 ÷ 42,000
    for what, ok, bad, want in ([(f"{t} 差 4 與 5", {t: p5a[t] + 4}, {t: p5a[t] + 5}, ["1"]) for t in ("T_64x64x64",)] + [(f"{t} 差 1%", {t: p5a[t] + p5a[t] // 100}, {t: p5a[t] + p5a[t] // 100 + 1}, ["1"]) for t in ("T_128x128x128", "T_128x1024x64")]):
        expect(f"第 {v} 版，條件 1，{what}：{failed(rows(**ok), results())}、{failed(rows(**bad), results())}", not failed(rows(**ok), results()) and failed(rows(**bad), results()) == want)
    for case, n, cond in (("A1", 1, "2"), ("A4", 4, "4")):
        for m in ("m1_l50", "m2"):
            for a in range(n): expect(f"第 {v} 版，條件 {cond}，{case} {m} 的陣列 {a} 差 1 byte", failed(rows(), results(**{f"{case}_{m}_{a}": 691199})) == [cond])
    one = lambda name, r: {w: ok for w, _, ok in c.judge_64(r, results(), pred, v)}[name]
    for case, model, cond in (("B1", 31000, "3"), ("C1", 42000, "3"), ("B4", 33000, "5"), ("C4", 42000, "5"), ("D2", 37298, "5")):
        w = f"{cond} {case} 和模型相差 10% 以內"; up10, down10 = model * 11 // 10, -(-model * 9 // 10)
        expect(f"第 {v} 版，{w}：{down10}～{up10} 通過，外面的沒過", [one(w, rows(**{case: x})) for x in (up10, up10 + 1, down10, down10 - 1)] == [True, False, True, False])
    w = "5 D2 不超過重疊與不重疊的模型值各加 1,024 之後的中點"; expect(f"第 {v} 版，條件 5，D2 的中點 40,272 通過、40,273 沒過", [one(w, rows(D2=x)) for x in (40272, 40273)] == [True, False])
    for k, b1, m in (("B", 31000, Fraction(33000, 31000)), ("C", 42000, Fraction(1))):
        w, top = f"6 {k}：4 個陣列 ÷ 1 個陣列，和模型相差 5% 以內", int(m * Fraction(105, 100) * b1)
        expect(f"第 {v} 版，條件 6，{k} 的 4 ÷ 1：{top} 通過、{top + 1} 沒過", [one(w, rows(**{f"{k}4": x})) for x in (top, top + 1)] == [True, False])
    least = next(d for d in range(38322, 50000) if c.cond7(d, 38322, 37298, 41198)); w = "7 D1 ÷ D2 至少有模型一半的好處"
    expect(f"第 {v} 版，條件 7，重疊的好處：D1 = {least} 通過（1.0523 倍）、少 1 就沒過", least == 40326 and [one(w, rows(D1=x)) for x in (least, least - 1)] == [True, False])
    r = rows(); r.append(dict(r[0], case="T_1x256x256", cycles=str(p5a["T_1x256x256"] + 99))); expect(f"第 {v} 版，T 有跑其他形狀時也要通過", failed(r, results()) == ["1"])
    # 結論：§3.6「結論怎麼寫」的每一種情況
    over = lambda x: [dict(scratchpad="dp", ratio_after=x, result="ask_user" if x > "1.1000" else "keep")]
    end = lambda r, s, o=over("1.0500"): c.conclusion(r, s, pred, o, v)[0]
    alone = lambda **k: [x for x in rows(**k) if x["config"] == ONE]
    for what, got, want in (("全部通過，比值不超過 1.10", end(rows(), results()), "keep"), ("全部通過，比值超過 1.10", end(rows(), results(), over("1.1001")), "ask_user"), ("步驟 5 有一項沒過", end(rows(C4=46201), results()), "not_met"),
                            ("沒有重疊的好處", end(rows(D1=38322), results()), "not_met"), ("T 沒過", end(rows(T_64x64x64=p5a["T_64x64x64"] + 5), results()), "no_result"), ("步驟 4 通過，步驟 5 還沒有做", end(alone(), results()[:2], []), "step5"),
                            ("步驟 4 的 B1 沒過", end(alone(B1=34101), results()[:2], []), "stop_step4"), ("步驟 4 的 A1 沒過", end(alone(), results(A1_m2_0=691199)[:2], []), "stop_step4"), ("步驟 4 少跑 C1", end([x for x in alone() if x["case"] != "C1"], results()[:2], []), "incomplete"),
                            ("步驟 5 少跑 D1", end([x for x in rows() if x["case"] != "D1"], results()), "incomplete"), ("沒有換算的整體時間", end(rows(), results(), []), "incomplete")):
        expect(f"第 {v} 版，結論，{what}：{got}，應為 {want}", got == want)
    for conf, case, m, r, s in ((ONE, "A1", "m1_l200", alone(), results()[:2]), (ONE, "A1", "m1_l100", rows(), results()), (DP, "A4", "m1_l100", rows(), results()), (DP, "D0", "m2", rows(), results()), *((SP, x, "m2", rows(), results()) for x in c.WORK_4)):
        got = c.conclusion([x for x in r if (x["config"], x["case"], x["memory"]) != (conf, case, m)], s, pred, over("1.0500"), v); expect(f"第 {v} 版，只列出的點 {conf} {case} {m} 還沒有結果，不可以下結論：{got}", got[0] == "incomplete" and c.stem(conf, case, m, 1) in got[1])
    expect(f"第 {v} 版，沒過又超過 1.10 時，兩件事都要寫", "交給使用者" in c.conclusion(rows(C4=46201), results(), pred, over("1.2000"), v)[1])
    # Q = 12：1%
    q = lambda cyc, ok="PASS", conf=DP + "_q12": [dict(config=conf, stage="func", case=k, memory=m, checker="PASS") for k in c.FUNC_4[DP + "_q12"] for m in c.FUNC_MEMORIES] + [dict(config=conf, stage="measure", case=k, memory="m2", checker=ok, cycles=str(cyc), cycles_q6="10000") for k in c.WORK_4]
    for x, good in ((10100, True), (9900, True), (10101, False), (9899, False)): expect(f"第 {v} 版，Q = 12 是 {x}、Q = 6 是 10000", [ok for *_, ok in c.judge_q12(q(x))] == [True] + [good] * 3)
    expect(f"第 {v} 版，Q = 12 沒通過檢查的不採計", [ok for *_, ok in c.judge_q12(q(10000, "FAIL: x"))] == [True] + [None] * 3)
    x = q(10000); expect(f"第 {v} 版，Q = 12 的功能測試少一個不可以當成通過，有一個沒過就是沒過", c.judge_q12(x[1:])[0][2] is None and c.judge_q12([{**x[0], "checker": "FAIL: x"}, *x[1:]])[0][2] is False)
    for name in ("quad16_sp_q12", "one64_dp_q12", "one64_dp_n256_q12", "quad16_dp_n256_q12"):
        try: c.config_of(name); expect(f"第 {v} 版，沒有 {name} 這個設定", False)
        except KeyError: expect(f"第 {v} 版，沒有 {name} 這個設定", True)
    r = rows(); r[0]["checker"] = "FAIL: x"; expect(f"第 {v} 版，有一次量測沒通過檢查，條件 0 與 1 沒過", failed(r, results()) == ["0", "1"])
    r = [x for x in rows() if x["case"] != "D1"]; expect(f"第 {v} 版，少跑 D1 不可以當成通過", failed(r, results()) == ["7"])
    r = [x for x in rows() if x["run"] == 1]; expect(f"第 {v} 版，沒有重跑一遍不可以當成通過", failed(r, results()) == ["0"])
    r = rows(); next(x for x in r if x["case"] == "B4" and x["run"] == 2).update(runs_identical="no"); expect(f"第 {v} 版，重跑不同", failed(r, results()) == ["0"])
    # 步驟 4：只看 1 個 64x64。4 個 64x64 的結果還沒有、或沒過，都不影響
    four = lambda r, s: [w.split()[0] for w, _, ok in c.judge_step4(r, s, pred, v) if not ok]
    expect(f"第 {v} 版，步驟 4 剛好過 {four(rows(), results())}", not four(rows(), results()) and not four(rows(B4=99999), results(A4_m2_2=0)) and not four([x for x in rows() if x["config"] == ONE], results()[:2]))
    for what, r, s, want in (("沒有任何結果", [], [], None), ("T 差 5 cycles", rows(T_64x64x64=p5a["T_64x64x64"] + 5), results(), ["1"]), ("A1 不到 57.6", rows(), results(A1_m2_0=691199), ["2"]), ("少跑 A1", rows(), results()[2:], ["2", "2"]), ("B1 超過 10%", rows(B1=34101), results(), ["3"]),
                             ("T 沒有重跑", [x for x in rows() if x["run"] == 1], results(), ["0"])):
        got = four(r, s); expect(f"第 {v} 版，步驟 4，{what}：沒過的條件是 {got}", got == want if want else len(got) == 9)
    for conf, case, m, want in ((DP, "D2", "m2", "5;7"), (SP, "D2", "m2", ""), (DP, "A4", "m1_l100", ""), (ONE, "A1", "m2", "2"), (DP + "_q12", "B4", "m2", ""), ("quad16_dp", "B4", "m2", "step1"), (DP, "D0", "m2", ""), (DP, "B4", "m1_l50", "")):
        expect(f"第 {v} 版，{conf} {case} {m} 屬於條件「{want}」", c.condition_of(conf, case, m) == want)
    # 只列出的對照（§3.7）與另一版的結果，不論好壞都不可以影響這一版的判斷與結論
    other = c.NAMES[3 - v]; noise = [dict(rows()[0], config=conf, case=k, memory="m2", run=1, cycles="99999", checker=ok) for conf in (*c.COMPARE, *other.values()) for k in ("B1", "C1", "B4", "D2") for ok in ("PASS", "FAIL: x")]
    bad = [dict(x, config=other["one" if x["case"] == "A1" else "dp"]) for x in results(A1_m2_0=1, A4_m2_2=1)]
    for r, s in ((rows(), results()), (rows(B1=34101), results()), (alone(), results()[:2])):
        judge = lambda r, s: (c.judge_64(r, s, pred, v), c.judge_step4(r, s, pred, v), c.conclusion(r, s, pred, over("1.0500"), v), c.missing_points(r, ONE, DP, SP)); expect(f"第 {v} 版，對照與另一版的結果不影響判斷 {judge(r, s)[2][0]}", judge(r, s) == judge([*noise, *r], [*bad, *s]))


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
    r = c.overall_rows(rows, pred, 1); expect(f"overall_rows 雙 port 等於上面的手算：1.10、1.05、1.20，g 取最大的 500 {r[:1]}", len(r) == 2 and r[0]["scratchpad"] == "dp" and r[0]["t256_after"] == round(want) and r[0]["switch_cycles"] == 500)
    d = (107973 + 72534 + 493776 + 246451) * Fraction(13, 10) + 665185 * Fraction(11, 10) + (1595074 - 920734 - 665185) + 8 * 30
    expect("overall_rows 單 port 用單 port 的量測值與雙 port 的模型值", r[1]["scratchpad"] == "sp" and r[1]["t256_after"] == round(32 * (7324901 * Fraction(13, 10) + 8 * 30) + 2080244 + 8 * (32 * d + 2213869)))
    expect("overall_rows：D2 沒有通過檢查就不換算", not c.overall_rows([row("dp", "D2", 3600, 400, "FAIL: x"), *rows[:2]], pred, 1))
    two = [dict(x, config=x["config"] + "_n256") for x in rows]; expect("overall_rows 只看指定的那一版", c.overall_rows(two, {("quad64_dp_n256", *k[1:]): x for k, x in pred.items()}, 2) == r and not c.overall_rows(two, pred, 1))
    f = [dict(point=f"{s}-{k}", cycles=str(v)) for s in ("4x64", "1x128w2") for k, v in (("prefill", 1000), ("decode", 1000), ("output1", 0), ("output32", 0))]
    o = [dict(point=p, op=n, cycles="250") for p in ("4x64-prefill", "4x64-decode") for n in c.FC] + [dict(point="4x64-decode", op="attn.Attention", cycles="0")]
    for r, want in (((11, 10), "keep"), ((1101, 1000), "ask_user")): expect(f"整體剛好慢 {r}", c.overall("dp", r, r, r, 0, f, o)["result"] == want)
    # 兩種分母。0.961、1.015 是 README「步驟 0」已公開的比值
    expect(f"沒有修正時，兩種分母的比值是 0.961 與 1.015 {same}", (same["ratio_before"][:5], same["ratio_before_d18"][:5]) == ("0.960", "1.015") and f"{float(same['ratio_before']):.3f}" == "0.961")
    one = 32 * 7356367 + 2059285 + 8 * (32 * 1554370 + 2133374); x = c.overall("dp", (110, 100), (110, 100), (110, 100), 3000, fit, ops)
    expect(f"D18 的分母等於手算，而且只列出：它超過 1.10 時，判斷仍然只看步驟 0 的 {x}", x["t256_one128_d18"] == one and x["ratio_after_d18"] == f"{x['t256_after'] / one:.4f}" and x["ratio_after_d18"] > "1.1" and x["result"] == "keep")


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


def test_compare():
    """對照的表：每一格用自己的模型值，沒有結果時照實寫。"""
    r = lambda conf, case, cyc, model, ok="PASS": dict(config=conf, case=case, memory="m2", run=1, cycles=str(cyc), model_cycles=str(model), error_pct=f"{(cyc / model - 1) * 100:.2f}", checker=ok)
    t = c.compare_table([r("one64_dp", "B1", 35360, 31644), r("one64_dp_pad", "B1", 32000, 31000), r("one64_dp_n256_nopad", "B1", 34000, 31644, "FAIL: x"), r("one64_dp_n256", "B1", 31500, 31000)])
    expect(f"B1、C1 各兩列 {t}", len(t) == 4 and "35360（模型 31644，差 +11.74%）" in t[0] and "32000（模型 31000，差 +3.23%）" in t[0] and "A 連續存放 沒有可採計的結果" in t[1] and "31500" in t[1] and t[2].count("沒有可採計的結果") == 2)


def repo(top, plan="### 3.6 條件\n文字\n#### 小節\n更多\n### 3.7 第二版\n改兩項\n## 4. 別的\n"):
    """假的 repo 與遠端，測「先固定、commit、push 才能量」。"""
    a, b = top / "repo", top / "remote.git"; git = lambda *x, d=a: subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false", *x], check=True, capture_output=True, text=True).stdout
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(b)], check=True); subprocess.run(["git", "init", "-q", "-b", "main", str(a)], check=True)
    r = a / "arch-explore/rtl-multi"; r.mkdir(parents=True); (a / "project-plan.md").write_text(plan); (r / "README.md").write_text("# x\n## 量測前已經看過的數字\n1\n## 第二版量測前已經看過的數字\n2\n")
    for n in c.must_freeze():
        if n not in c.SECTIONS[2]: (a / n).parent.mkdir(parents=True, exist_ok=True); (a / n).write_bytes((json.dumps(dict(sim_sha256="cd" * 32)) if n.endswith("/sim.json") else n + "\r\n" if n.endswith(".patch") else n).encode())      # patch 用 CRLF：固定與公開的內容要逐 byte 比
    write_predictions(a)
    git("remote", "add", "origin", str(b))
    return a, git


def write_predictions(a, model=1000, skip=None, **new):
    """編造的完整的第二版預測。skip：少這一點；new：某個案例的模型值改成別的。"""
    rows = [dict(config=conf, case=k, memory=m, supply_bytes_per_cycle="64.00" if k[0] == "A" else "", model_cycles="" if k[0] == "A" or k == "D0" else str(new.get(k, model))) for conf, points in c.POINTS_64.items() if c.version_of(conf) == 2 for k, m in points if (conf, k, m) != skip]
    c.write_csv(a / c.PREDICTIONS[2], rows, ["config", "case", "memory", "model_cycles", "supply_bytes_per_cycle"])


def freeze(a, skip=None): (a / c.FROZEN[2]).write_text("".join(f"{c.frozen_hash(a, n)}  {n}\n" for n in c.must_freeze() if n != skip))


def freeze_first(a, first=()):
    """第一版的 frozen.sha256：預測、條件文字、這裡用到的案例、一個後來會改的程式。first：第一版的預測。"""
    if first: c.write_csv(a / c.PREDICTIONS[1], first, ["config", "case", "memory", "model_cycles", "supply_bytes_per_cycle"])
    names = {x for conf, k in (("one64_dp", "A"), ("one64_dp", "B"), ("one64_dp", "C"), *(("one64_dp", t) for t in c.STEP4_T), ("quad64_dp", "B")) for x in c.names_of(conf, k).values()} | {c.sim_name("one64_dp")}
    for n in names: (a / n).parent.mkdir(parents=True, exist_ok=True); (a / n).exists() or (a / n).write_text(json.dumps(dict(sim_sha256="cd" * 32)) if n.endswith("sim.json") else n)
    (a / c.FROZEN[1]).write_text("".join(f"{c.frozen_hash(a, n)}  {n}\n" for n in (c.PREDICTIONS[1], c.RTL_MULTI + "check.py", *c.SOURCES, *sorted(names), *c.SECTIONS[1])))


FIRST_64 = ("one64_dp", "quad64_dp", "quad64_sp", "quad64_dp_q12")      # 第一版的 64x64


def test_first():
    """第一版的 log：程式改過仍然可以採計，其他任何一項不同都要判 FAIL。"""
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); freeze_first(a); git("add", "-A"); git("commit", "-qm", "1"); commit = git("rev-parse", "HEAD").strip(); w = a / ".work/p5b"
        h = dict(predictions_commit=commit, frozen=c.sha(a / c.FROZEN[1]), rtl=c.sha(w / "rtl/one64_dp.sha256"), elf=c.sha(w / "elf/o64/B.elf"), data=c.sha(w / "cases/o64/B.bin"), sim="cd" * 32, start_utc="2999-01-01T00:00:00+00:00")
        look = lambda config="one64_dp", case="B1", **k: "".join(c.check_frozen_header(dict(header={x: y for x, y in {**h, **k}.items() if y is not None}), config, case, a))
        expect(f"第一版的 log，都對 {look()}", not look())
        (a / c.RTL_MULTI / "check.py").write_text("改過的程式"); git("commit", "-qam", "2"); expect(f"程式改過、多了 commit，也沒有 push，仍然可以採計 {look()}", not look())
        for k, why in (("start_utc", "沒有開始時間"), ("predictions_commit", "不在現在的歷史裡"), ("frozen", "雜湊不符"), ("rtl", "RTL"), ("elf", "ELF"), ("data", "資料"), ("sim", "模擬器")): expect(f"第一版的 log 第一行缺 {k}：{look(**{k: None})}", why in look(**{k: None}))
        for what, k, why in (("開始時間早於 commit", dict(start_utc="2020-01-01T00:00:00+00:00"), "早於"), ("開始時間沒有時區", dict(start_utc="2999-01-01T00:00:00"), "早於"), ("frozen.sha256 的雜湊不同", dict(frozen="0"), "雜湊不符"), ("commit 是別的字", dict(predictions_commit="HEAD"), "歷史"), ("RTL 換過", dict(rtl="0"), "RTL"), ("ELF 換過", dict(elf="0"), "ELF"), ("資料換過", dict(data="0"), "資料"), ("模擬器換過", dict(sim="0"), "模擬器"), ("用了別的案例的 ELF", dict(case="C1"), "ELF")): expect(f"第一版的 log，{what}：{look(**k)}", why in look(**k))
        for n in ("rtl/one64_dp.sha256", "elf/o64/B.elf", "cases/o64/B.bin", "cases/o64/B.out.bin", "cases/o64/B.layout.json", "sim/one64_dp_modal/sim.json"):
            x = w / n; o = x.read_text(); x.write_text(o + " "); expect(f"第一版固定之後 {n} 改過", f"{n} 的 SHA-256 和固定時不同" in look()); x.write_text(o)
        for n, old, new in ((c.PREDICTIONS[1], "", "x"), ("project-plan.md", "更多", "放寬"), (c.RTL_MULTI + "README.md", "\n1\n", "\n3\n")): x = a / n; o = x.read_text(); x.write_text(o.replace(old, new, 1)); expect(f"第一版固定之後 {n} 改過", "和固定時不同" in look()); x.write_text(o)
        x = w / "cases/q64/B.bin"; x.write_text("別的"); expect("沒有用到的案例改過，不影響", not look())
        expect("沒有列在清單裡的案例不採計", "和固定時不同" in look(config="quad64_dp", case="C4"))
        for k in c.OTHER_PLACES:
            os.environ[k] = "/x"
            try: expect(f"第一版的 log，設了 {k}，不可以採計", k in look())
            finally: del os.environ[k]
        side = git("commit-tree", "HEAD^{tree}", "-m", "x").strip(); expect("commit 存在，但不在現在的歷史裡", "不在現在的歷史裡" in look(predictions_commit=side))
        f = a / c.FROZEN[1]; o = f.read_text(); f.write_text(o + "0  x\n"); expect("frozen.sha256 改過", "雜湊不符" in look() and "不是現在這一份" in look(frozen=c.sha(f)))
        git("commit", "-qam", "3"); expect("改過又 commit，舊的 log 仍然對不上", "不是現在這一份" in look(frozen=c.sha(f)))


def test_frozen():
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); expect("還沒有固定", "還沒有固定" in "".join(c.frozen_errors(a)))
        freeze(a); expect(f"固定後 {c.frozen_errors(a)}", not c.frozen_errors(a)); expect("還沒有 commit", "還沒有 commit" in "".join(c.push_state(a)[2]))
        git("add", "-A"); git("commit", "-qm", "1"); expect("遠端還沒有 main", "問不到遠端" in "".join(c.push_state(a)[2]))
        git("push", "-q", "origin", "main"); expect(f"commit 並 push 之後可以量 {c.push_state(a)}", not c.push_state(a)[2])
        (a / "x").write_text("1"); git("add", "-A"); git("commit", "-qm", "2"); expect("之後有別的 commit 沒有 push，不影響", not c.push_state(a)[2])
        p = a / c.PREDICTIONS[2]; write_predictions(a, 1001); expect("預測檔改過：雜湊不符", "predictions2.csv" in "".join(c.frozen_errors(a))); expect("預測檔改過：沒有 commit", c.push_state(a)[2])
        freeze(a); git("commit", "-qam", "3"); expect("重新固定並 commit，還沒 push", "還沒有 push" in "".join(c.push_state(a)[2])); git("push", "-q", "origin", "main"); expect("push 之後可以", not c.push_state(a)[2])
        q = a / "project-plan.md"; t = q.read_text(); q.write_text(t.replace("更多", "放寬")); expect("條件文字改過", "3.6" in "".join(c.frozen_errors(a))); q.write_text(t.replace("別的", "其他")); expect("改別節不影響", not c.frozen_errors(a)); q.write_text(t.replace("改兩項", "改三項")); expect("§3.7 改過", "3.7" in "".join(c.frozen_errors(a))); q.write_text(t.replace("別的", "其他")); expect("改別節不影響", not c.frozen_errors(a)); q.write_text(t)
        f = a / c.FROZEN[2]; o = f.read_text(); f.write_text("".join(l for l in o.splitlines(keepends=True) if "project-plan.md#3.7" not in l)); expect("frozen2.sha256 少一項", "沒有 project-plan.md#3.7" in "".join(c.frozen_errors(a))); f.write_text(o)
        # log 第一行要對得上
        rtl = a / ".work/p5b/rtl/quad64_dp_n256.sha256"; c.frozen_state.cache_clear()
        commit, when, _ = c.push_state(a); sha = lambda n: c.sha(a / ".work/p5b" / n)
        h = dict(config="quad64_dp_n256", case="B4", predictions_commit=commit, frozen=c.sha(f), rtl=c.sha(rtl), elf=sha("elf/q64_pad/B.elf"), data=sha("cases/q64_pad/B.bin"), start_utc="2999-01-01T00:00:00+00:00")
        one = dict(config="one64_dp_n256", case="T_64x64x64", rtl=sha("rtl/one64_dp_n256.sha256"), elf=sha("elf/o64/T_64x64x64.elf"), data=sha("cases/o64/T_64x64x64.bin"), sim="cd" * 32)
        look = lambda **k: "".join(c.check_frozen_header(dict(header={x: y for x, y in {**h, **k}.items() if y is not None}), k.get("config", h["config"]), k.get("case", h["case"]), a))
        expect(f"第一行都對 {look()} {look(**one)}", not look() and not look(**one))
        expect("1 個 64x64 的模擬器不是固定的那一個", look(**{**one, "sim": "ab" * 32}) == "模擬器和固定時不同")
        for what, k, why in (("開始時間早於 commit", dict(start_utc="2020-01-01T00:00:00+00:00"), "早於"), ("第一行缺開始時間", dict(start_utc=None), "沒有開始時間"), ("開始時間不合格式", dict(start_utc="x"), "沒有開始時間"), ("缺預測的 commit", dict(predictions_commit=None), "commit"), ("缺 RTL", dict(rtl=None), "RTL"), ("缺固定清單的雜湊", dict(frozen=None), "不符"), ("沒有預測的 commit", dict(predictions_commit="-"), "commit"), ("frozen 的雜湊不同", dict(frozen="0"), "不符"), ("RTL 換過", dict(rtl="0"), "RTL"), ("ELF 換過", dict(elf="0"), "ELF"), ("資料換過", dict(data="0"), "資料"), ("用了 1 個陣列的 ELF", dict(elf=one["elf"]), "ELF")): expect(what, why in look(**k))
        c.frozen_state.cache_clear(); write_predictions(a, 1002); expect(f"固定之後改過預測，已經量的 log 也不採計 {look()}", "SHA-256 和固定時不同" in look()); write_predictions(a, 1001)
        c.frozen_state.cache_clear(); expect("改回來就可以採計", not look()); c.frozen_state.cache_clear()
        for n in ("cases/o64_pad/B.out.bin", "cases/o64/C.layout.json", "cases/q64/D2.layout.json", "cases/q64_pad/C.bin", "sim/one64_dp_modal/sim.json"):
            x = a / ".work/p5b" / n; o = x.read_text(); x.write_text(o + " "); expect(f"固定之後 {n} 改過", c.frozen_errors(a) == [f".work/p5b/{n} 的 SHA-256 和固定時不同"]); x.write_text(o)
        for k in c.OTHER_PLACES:
            os.environ[k] = "/x"
            try: expect(f"設了 {k}，不可以採計", k in "".join(c.frozen_errors(a)))
            finally: del os.environ[k]
        # 固定的清單少任何一項、預測不完整，都不可以量
        want = {f"arch-explore/rtl-multi/{x}" for x in ("predictions.csv", "predictions2.csv", "frozen.sha256", "README.md#量測前已經看過的數字", "README.md#第二版量測前已經看過的數字", "check.py", "run.py", "cases.py", "onnxim_rtl.py", "dma_monitor.sv", "sw/p5b.c")} | {"project-plan.md#3.6", "project-plan.md#3.7"} \
            | {f".work/p5b/{x}" for x in (*(f"rtl/{n}.sha256" for n in ("one64_dp", "one64_dp_n256", "quad64_dp_n256", "quad64_sp_n256", "quad64_dp_n256_q12")), "sim/one64_dp_modal/sim.json", "sim/one64_dp_n256_modal/sim.json", "elf/o64_pad/B.elf", "elf/o64_pad/C.elf", "elf/o64/B.elf", "elf/o64/A.elf", "elf/o64/ACHK.elf", "elf/q64_pad/B.elf", "elf/q64/D2.elf", "elf/o64/T_1x256x256.elf", "cases/o64_pad/B.layout.json", "cases/o64_pad/C.out.bin", "cases/q64_pad/C.bin")}
        expect(f"第二版一定要固定的項目，另外寫一份 {want - set(c.must_freeze())}", want <= set(c.must_freeze()))
        for n in c.must_freeze(): freeze(a, skip=n); e = c.frozen_errors(a); expect(f"固定的清單少了 {n}", e == [f"frozen2.sha256 沒有 {n}"])
        for what, f in (("只有標題列", lambda: p.write_text("config,case,memory,model_cycles,supply_bytes_per_cycle\n")), ("空的檔案", lambda: p.write_text("")), ("欄位不對", lambda: p.write_text("a,b\n1,2\n")), ("少了 4 個陣列的 D1", lambda: write_predictions(a, skip=("quad64_dp_n256", "D1", "m2"))),
                        ("少了 A1 的 HBM2", lambda: write_predictions(a, skip=("one64_dp_n256", "A1", "m2"))), ("少了對照的 B1", lambda: write_predictions(a, skip=(c.COMPARE[0], "B1", "m2"))), ("少了 D0 那一列", lambda: write_predictions(a, skip=("quad64_dp_n256", "D0", "m2"))), ("D2 是空的", lambda: write_predictions(a, D2="")), ("B1 是 0", lambda: write_predictions(a, B1=0)), ("C4 不是數字", lambda: write_predictions(a, C4="x"))):
            f(); freeze(a); e = c.frozen_errors(a); expect(f"預測{what}，雜湊相符也不可以量 {e}", len(e) == 1 and e[0].startswith("predictions2.csv"))
        for what, new in (("第一版的 B1", "one64_dp,B1,m2,33000,"), ("沒有這個點", "one64_dp_n256,B4,m2,33000,"), ("16x16 的點", "quad16_dp_n256,B1,m2,33000,")):
            write_predictions(a); p.write_text(p.read_text() + new + "\n"); freeze(a); e = c.frozen_errors(a); expect(f"第二版的預測檔多了{what}，雜湊相符也不可以量 {e}", len(e) == 1 and "有不該有的點" in e[0])
        write_predictions(a); freeze(a); expect("預測與清單都完整", not c.frozen_errors(a)); git("commit", "-qam", "5"); git("push", "-q", "origin", "main")
        # 4 個 64x64 另外要步驟 4 已通過
        import run
        real = c.func_errors; shutil.rmtree(c.RUNS, ignore_errors=True)
        def refused(conf, stage="measure"):
            try: run.gate(conf, stage, a); return ""
            except run.Refused as x: return str(x)
        for conf in ("one64_dp_n256", *c.COMPARE): expect(f"預測都固定並 push，功能測試還沒有做，{conf} 不可以量 {refused(conf)}", "one64_dp_n256 的功能測試還沒有全部 PASS" in refused(conf) and "14/14" in refused(conf))
        asked = []; c.func_errors = lambda conf: asked.append(conf) or []       # 下面當成功能測試已經通過
        expect(f"預測都固定並 push：1 個 64x64 與兩種對照可以量 {refused('one64_dp_n256')}", not any(refused(x) for x in ("one64_dp_n256", *c.COMPARE)) and set(asked) == {"one64_dp_n256"})
        for x in c.COMPARE: expect(f"{x} 只能量測", all("只能量測" in refused(x, stage) for stage in ("build", "func")))
        for x in FIRST_64: expect(f"第一版的 {x} 已經結束，什麼都不可以", all("已經結束" in refused(x, stage) for stage in ("build", "func", "measure")))
        # 固定清單裡的程式沒有公開，或公開的是別的內容，都不可以量
        n = "arch-explore/rtl-multi/run.py"; o = (a / n).read_text()
        git("rm", "-q", "--cached", n); git("commit", "-qm", "a"); git("push", "-q", "origin", "main"); expect(f"公開的 commit 少了一個程式 {refused('one64_dp_n256')}", "遠端的 main 沒有固定的那一份 " + n in refused("one64_dp_n256"))
        (a / n).write_text("別的"); git("add", n); git("commit", "-qm", "b"); git("push", "-q", "origin", "main"); (a / n).write_text(o); expect("公開的程式和固定的不同", "遠端的 main 沒有固定的那一份 " + n in refused("one64_dp_n256"))
        git("add", n); git("commit", "-qm", "c"); expect("補上了，還沒 push", "遠端的 main 沒有" in refused("one64_dp_n256")); git("push", "-q", "origin", "main"); expect(f"補上並 push 之後可以 {refused('one64_dp_n256')}", not refused("one64_dp_n256"))
        q.write_text(q.read_text().replace("更多", "放寬")); git("commit", "-qam", "d"); git("push", "-q", "origin", "main"); q.write_text(t); expect("公開的條件文字和固定的不同", "project-plan.md#3.6" in refused("one64_dp_n256")); git("commit", "-qam", "e"); git("push", "-q", "origin", "main")
        for k in c.OTHER_PLACES:
            os.environ[k] = "/x"
            try: expect(f"設了 {k}：64x64 都不可以，16x16 不受影響", all(k in refused(*x) for x in ((c.COMPARE[0],), ("one64_dp_n256",), ("one64_dp_n256", "func"), ("quad64_dp_n256", "build"), ("quad64_dp_n256",))) and not refused("quad16_dp"))
            finally: del os.environ[k]
        shutil.rmtree(c.RUNS, ignore_errors=True)
        big = [(conf, stage) for conf in ("quad64_dp_n256", "quad64_sp_n256", "quad64_dp_n256_q12") for stage in ("build", "func", "measure")]
        for x in big: expect(f"{x}：步驟 4 沒有結果，不可以做 {refused(*x)}", "步驟 4 還沒有通過" in refused(*x))
        keep = c.step4_errors, real, c.q6_errors
        def after(step4=(), func=(), q6=()):
            """每一關換成指定的結果，看 gate() 有沒有真的問它。回傳准許的。"""
            c.step4_errors, c.func_errors, c.q6_errors = lambda root: list(step4), lambda conf: list(func), lambda: list(q6)
            try: return [x for x in big if not refused(*x)]
            finally: c.step4_errors, c.func_errors, c.q6_errors = keep[0], (lambda conf: []), keep[2]
        only = lambda *st, q=True: [x for x in big if x[1] in st and (q or "q12" not in x[0])]
        expect("步驟 4 沒過，什麼都不可以", after(step4=["沒過"]) == [])
        expect("步驟 4 通過、功能測試還沒有：可以編譯與功能測試，不可以量", after(func=["沒過"], q6=["沒有"]) == only("build", "func", q=False) and after(func=["沒過"]) == only("build", "func"))
        expect("Q = 6 還沒有結果，Q = 12 都不可以", after(q6=["沒有"]) == only("build", "func", "measure", q=False)); expect("全部通過", after() == big)
        for what, f in (("預測改過", lambda: write_predictions(a, 1001)), ("固定的清單少一項", lambda: freeze(a, skip=c.PREDICTIONS[2])), ("重新固定，還沒 commit", lambda: (write_predictions(a, 1001), freeze(a))), ("重新固定，還沒 push", lambda: git("commit", "-qam", "6"))):
            f(); expect(f"{what}：步驟 4 就算通過也不可以", after() == [] and refused("one64_dp_n256")); what == "固定的清單少一項" and (write_predictions(a), freeze(a))
        git("push", "-q", "origin", "main"); expect("push 之後就可以", after() == big and not refused("one64_dp_n256"))
        # 1 個 64x64 的模擬器：編好而且沒換過就不可以重編
        f = c.W / "sim/one64_dp_n256_modal/sim.json"; f.unlink(missing_ok=True); expect("1 個 64x64 還沒有模擬器，可以編", not refused("one64_dp_n256", "build"))
        m = c.W / "memlib/mac/memory.sha256"; rtl = c.W / "rtl/one64_dp_n256.sha256"
        for x, t in ((m, "m\n"), (rtl, "one64")): x.parent.mkdir(parents=True, exist_ok=True); x.write_text(t)
        now = dict(rtl_sha256=c.sha(rtl), monitor_sha256=c.sha(c.HERE / "dma_monitor.sv"), memory_sha256="m", sim_sha256="0"); f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(now)); expect("已經編好，不可以重編", "不可以重編" in refused("one64_dp_n256", "build") and not refused("one64_dp_n256", "func"))
        for k in ("rtl_sha256", "monitor_sha256", "memory_sha256"): f.write_text(json.dumps({**now, k: "x"})); expect(f"{k} 換過才可以重編", not refused("one64_dp_n256", "build"))
        f.unlink(); c.func_errors = real


def to_m2(p):
    """由 T 在固定延遲 50 的功能測試 log 做出 HBM2 的。"""
    q = p.with_name(p.name.replace("m1_l50", "m2")); mem = c.sha(c.HBM2_YAML)[:12]; shutil.copy(f"{p}.log", f"{q}.log")
    for a, b in (("memory=m1_l50", "memory=m2"), ("mem_model=m1 mem_latency=50", "mem_model=m2 mem_latency=-"), ("model=m1 latency=50", "model=m2 latency=-"), ("config_sha256=-", f"config_sha256={mem}")): sub(q, ".log", a, b)


def test_steps():
    """整個流程照順序走一遍：在假的 repo（含遠端）放一份真的程式，結果全部是編造的，用命令列問 run.py gate、build_rtl.sh、check.py。不執行任何模擬。
    第二版：固定 → push → 1 個 64x64 的功能測試 → 步驟 4 → 編譯 → 功能測試 → 步驟 5 → 換算 → Q = 12，每一步都先確認還沒做到時會被拒絕。"""
    keep, real = (c.W, c.RUNS, FROZEN_HEAD[:]), c.ROOT
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); r = a / "arch-explore/rtl-multi"; w = a / ".work/p5b"
        for f in c.HERE.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".sh", ".scala", ".sv", ".v", ".c", ".cc", ".S", ".ld", ".patch", ".txt") or f.name in ("fit.csv", "fit_ops.csv"): (r / f.relative_to(c.HERE)).parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, r / f.relative_to(c.HERE))
        for n in ("arch-explore/rtl-scale/matmul_measurements.csv", "arch-explore/gemmini/env.sh", str(c.HBM2_YAML.relative_to(real))): (a / n).parent.mkdir(parents=True, exist_ok=True); shutil.copy(real / n, a / n)
        py = a / ".work/p4d/onnxim/venv/bin/python"; py.parent.mkdir(parents=True); py.write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n'); py.chmod(0o755); (a / ".gitignore").write_text(".work/\n")
        c.W, c.RUNS = w, w / "runs"
        def cli(*x): p = subprocess.run([str(v) for v in x], cwd=a, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
        gate = lambda conf, stage: cli(py, r / "run.py", "gate", conf, stage)
        def says(what, got, ok, *words): expect(f"流程：{what} {got[1][-300:]}", (got[0] == 0) == ok and all(x in got[1] for x in words))
        try:
            for conf, bases in (("one64_dp_n256", ("A", "B", "C", "ACHK", *c.STEP4_T, *c.STEP4_T_MORE)), *((conf, ("ACHK", "A", "B", "C", "D2", "D1", "D0")) for conf in c.FUNC_4 if c.version_of(conf) == 2)):
                for b in bases: files(conf, b)
            for conf, bases in (("one64_dp", ("A", "B", "C", *c.STEP4_T)), (c.COMPARE[0], "BC"), (c.COMPARE[1], "BC")):
                for b in bases: files(conf, b)
            mem = w / "memlib/mac/memory.sha256"; mem.parent.mkdir(parents=True); mem.write_text("m\n")
            for x in ("one64_dp", "one64_dp_n256"):                    # 1 個 64x64 只有 Modal 編的那一份
                (w / f"sim/{x}_modal/sim.json").write_text(json.dumps(dict(sim_sha256="cd" * 32, rtl_sha256=c.sha(w / f"rtl/{x}.sha256"), monitor_sha256=c.sha(r / "dma_monitor.sv"), memory_sha256="m")))
            # 先試做一次，由編造的結果決定編造的預測：模型值等於量到的，D1 比 D2 慢
            slow = dict(D1=dict(gap=4), D0=dict(gap=4)); p5a = c.p5a_reference(64)
            took = {x: c.check_run(fake("one64_dp_n256" if x in ("B1", "C1") else "quad64_dp_n256", x, "m2", **slow.get(x, {})))["meas"]["cycles"] for x in ("B1", "C1", "B4", "C4", "D2", "D1")}; shutil.rmtree(c.RUNS)
            # 第一版：照順序固定、commit、量測，結果是 B1 沒過
            first = c.check_run(fake("one64_dp", "B1", "m2"))["meas"]["cycles"]; shutil.rmtree(c.RUNS); freeze_first(a, [dict(config=conf, case=k, memory="m2", model_cycles=str(first)) for conf, cases in (("one64_dp", ("B1", "C1")), ("quad64_dp", ("B4", "C4", "D2", "D1"))) for k in cases]); git("add", "-A"); git("commit", "-qm", "0")
            FROZEN_HEAD[:] = [git("rev-parse", "HEAD").strip(), c.sha(a / c.FROZEN[1]), "2999-01-01T00:00:00+00:00"]
            def step4(conf="one64_dp_n256", **k):
                for case, m in c.POINTS_64[conf]:
                    if case[0] == "T": v = p5a[case] + k.get(case, 0); fake_t(conf, case, cycles=(v + 9, v, v, v))
                    else: fake(conf, case, m, **k.get(case, {}))
                if conf not in c.COMPARE: v = p5a["T_128x128x128"]; fake_t(conf, "T_128x128x128", cycles=(v + 9, v, v, v), run=2)
            def judge(): cli(py, r / "check.py", "functional"); m = cli(py, r / "check.py", "measure"); j = cli(py, r / "check.py", "judge"); return j[0], (m[1] if m[0] else "") + j[1]
            step4("one64_dp", B1=dict(gap=1.5)); FIRST, SECOND = "第一版（N = 128，A 連續存放）結論（stop_step4）", "第二版（N = 256，B、C 的 A 每列多留 64 bytes）"
            says("只有第一版：B1 沒過，結束碼不是 0", judge(), False, FIRST, "沒過  3 B1")
            write_predictions(a, **took); freeze(a); git("add", "-A"); git("commit", "-qm", "1")
            says("還沒有 push，1 個 64x64 不可以量", gate("one64_dp_n256", "measure"), False, "拒絕"); git("push", "-q", "origin", "main"); says("push 之後還要功能測試", gate("one64_dp_n256", "measure"), False, "one64_dp_n256 的功能測試", "14/14")
            for m in c.FUNC_MEMORIES:
                for case in c.FUNC_1:
                    if case[0] != "T": fake("one64_dp_n256", case, m, "func")
                    else: x = fake_t("one64_dp_n256", case, "func"); m == "m2" and to_m2(x)
            for x in ("one64_dp_n256", *c.COMPARE): says(f"功能測試全部 PASS，{x} 可以量", gate(x, "measure"), True)
            x = w / "runs/func" / f"{c.stem('one64_dp_n256', 'B1', 'm2', 1)}.log"; o = x.read_text(); s = w / "sim/one64_dp_n256/sim.json"; s.parent.mkdir(exist_ok=True); s.write_text(json.dumps(dict(sim_sha256="ef" * 32))); x.write_text(o.replace("sim=" + "cd" * 32, "sim=" + "ef" * 32))
            says("功能測試用了 Mac 編的另一個模擬器，不可以量", gate("one64_dp_n256", "measure"), False, "1/14"); x.write_text(o); s.unlink()
            says("第一版已經結束", gate("one64_dp", "measure"), False, "已經結束")
            FROZEN_HEAD[:] = [c.push_state(a)[0], c.sha(a / c.FROZEN[2]), "2999-01-01T00:00:00+00:00"]
            says("步驟 4 還沒有結果，不可以編譯 4 個 64x64", cli("bash", r / "build_rtl.sh", "quad64_dp_n256", "sim"), False, "步驟 4 還沒有通過"); says("不可以重編 1 個 64x64", cli("bash", r / "build_rtl.sh", "one64_dp_n256", "sim"), False, "不可以重編")
            step4(T_64x64x64=5); says("T 差 5 cycles", judge(), False, SECOND + "結論（no_result）"); says("T 沒過，不可以編譯", gate("quad64_dp_n256", "build"), False, "步驟 4 還沒有通過", "T_64x64x64")
            step4(A1=dict(gap=1.2)); says("A1 不到 57.6", judge(), False, SECOND + "結論（stop_step4）", "不編譯也不執行"); says("A1 沒過，不可以編譯", gate("quad64_sp_n256", "build"), False, "步驟 4 還沒有通過")
            step4(B1=dict(gap=1.5)); says("B1 比模型慢超過 10%", judge(), False, SECOND + "結論（stop_step4）：停在步驟 4：單一陣列沒有達到，多陣列沒有量。沒過的是「3 B1", "由使用者決定要不要做第二輪"); says("B1 沒過，不可以做功能測試", gate("quad64_dp_n256", "func"), False, "步驟 4 還沒有通過")
            step4(); g = w / "cases/o64_pad/B.out.bin"; o = g.read_bytes(); g.write_bytes(bytes([o[0] ^ 1]) + o[1:]); fake("one64_dp_n256", "B1", "m2"); says("期望值改 1 bit，輸出也跟著錯，不可以編譯", gate("quad64_dp_n256", "build"), False, "B.out.bin"); g.write_bytes(o)
            step4(); f = w / "runs/measure" / c.stem("one64_dp_n256", "A1", "m1_l200", 1); [x.unlink() for x in f.parent.glob(f"{f.name}.*")]; says("少了只列出的 A1，不可以編譯", gate("quad64_dp_n256", "build"), False, "步驟 4 還沒有通過", f.name); says("少了只列出的 A1", judge(), False, SECOND + "結論（incomplete）", f.name)
            step4(); says("第二版步驟 4 通過：第一版仍然印沒過，結束碼只看第二版；對照還沒有量，照實寫", judge(), True, SECOND + "結論（step5）", "讀取延遲最大值 one64_dp_n256 B1 m2：46 cycles", FIRST, "沒過  3 B1", "沒有可採計的結果")
            x = r / "README.md"; o = x.read_text(); x.write_text(o.replace("\n1\n", "\n1\n\n", 1)); out = judge(); says("第一版那一節多了一個空行：第一版的 log 不採計，結束碼要是失敗", out, False, "第一版的 64x64 有 10 個 log 不採計"); x.write_text(o)
            for x in c.COMPARE: step4(x, B1=dict(gap=3), C1=dict(gap=3))
            out = judge(); says("對照比模型慢很多，也不影響判斷", out, True, SECOND + "結論（step5）", "B1，N = 128：A 連續存放", "B1，N = 256：A 連續存放"); expect("流程：對照的表四格都有數字", "沒有可採計的結果" not in out[1])
            x = w / "runs/measure" / f"{c.stem(c.COMPARE[0], 'B1', 'm2', 1)}.rd"; o = x.read_text(); x.write_text("".join(o.splitlines(keepends=True)[:-1])); out = judge(); says("對照沒有通過檢查：不列數字，也不影響判斷", out, True, SECOND + "結論（step5）", "每列多留 64 bytes 沒有可採計的結果", f"{c.COMPARE[0]} B1 m2 run1：FAIL"); says("對照沒有通過檢查，不擋 4 個 64x64", gate("quad64_dp_n256", "build"), True); x.write_text(o)
            for conf in ("quad64_dp_n256", "quad64_sp_n256"): says(f"{conf} 可以編譯與功能測試", (gate(conf, "build")[0] or gate(conf, "func")[0], ""), True); says(f"{conf} 還不可以量", gate(conf, "measure"), False, "功能測試還沒有全部 PASS")
            says("build_rtl.sh 准許之後，才去核對 RTL（這裡沒有 chipyard，所以停在下一關）", cli("bash", r / "build_rtl.sh", "quad64_dp_n256", "sim"), False, "rocket-chip")
            says("Q = 12 還要等 Q = 6", gate("quad64_dp_n256_q12", "build"), False, "Q = 6 的 B4、C4、D2")
            def func(conf):
                c.RUNS = w / ("runs-q12" if conf in c.Q12 else "runs")
                for case in c.FUNC_4[conf]:
                    for m in c.FUNC_MEMORIES: fake(conf, case, m, "func")
                c.RUNS = w / "runs"
            func("quad64_dp_n256"); says("功能測試全部 PASS 就可以量，單 port 的不算", gate("quad64_dp_n256", "measure"), True); says("單 port 還不可以", gate("quad64_sp_n256", "measure"), False, "quad64_sp_n256 的功能測試")
            for case in ("D2", "D1"):
                x = w / "runs/func" / c.stem("quad64_dp_n256", case, "m2", 1); t = Path(f"{x}.log").read_text(); Path(f"{x}.log").unlink(); says(f"少了 {case} 的功能測試，不可以量", gate("quad64_dp_n256", "measure"), False, "1/14", case)
                Path(f"{x}.log").write_text(t.replace("rc=0", "rc=1")); says(f"{case} 的功能測試沒過，不可以量", gate("quad64_dp_n256", "measure"), False, "1/14", case); Path(f"{x}.log").write_text(t)
            func("quad64_sp_n256"); says("單 port 也可以量", gate("quad64_sp_n256", "measure"), True)
            def step5(conf="quad64_dp_n256", **k):
                points = [(x, m, 1) for x, m in c.POINTS_64["quad64_dp_n256"]] + [(x, m, 2) for x, m in c.TWICE["quad64_dp_n256"]] if conf == "quad64_dp_n256" else [(x, "m2", 1) for x in c.WORK_4]
                for case, m, n in points: fake(conf, case, m, run=n, **{**slow.get(case, {}), **k.get(case, {}), **k.get("every", {})})
            step5(); step5("quad64_sp_n256", every=dict(gap=1.3))
            out = judge(); says("步驟 5 全部通過", out, True, SECOND + "結論（keep）", "由 0.9609 變成", "由 1.0154 變成", "換算成整體時間，sp（只列出）", "單 port 比雙 port 慢", "讀取延遲最大值 quad64_dp_n256 D2 m2")
            got = c.read_csv(r / "overall.csv"); expect(f"流程：overall.csv 兩列 {got}", [x["scratchpad"] for x in got] == ["dp", "sp"] and got[0]["ratio_b"] == "1.0000" and got[1]["ratio_b"] > "1.1")
            says("Q = 12 可以編譯", gate("quad64_dp_n256_q12", "build"), True); says("Q = 12 還不可以量", gate("quad64_dp_n256_q12", "measure"), False, "quad64_dp_n256_q12 的功能測試"); func("quad64_dp_n256_q12"); says("Q = 12 可以量", gate("quad64_dp_n256_q12", "measure"), True)
            c.RUNS = w / "runs-q12"; step5("quad64_dp_n256_q12"); c.RUNS = w / "runs"; says("Q = 12 和 Q = 6 相同", cli(py, r / "check.py", "q12"), True, "14/14 PASS", "PASS  quad64_dp_n256_q12 D2 和 Q = 6"); says("Q = 12 的結果不影響正式的判斷", judge(), True, SECOND + "結論（keep）")
            c.RUNS = w / "runs-q12"; fake("quad64_dp_n256_q12", "C4", "m2", gap=1.1); c.RUNS = w / "runs"; says("Q = 12 的 C4 慢超過 1%", cli(py, r / "check.py", "q12"), False, "沒過  quad64_dp_n256_q12 C4")
            for what, k, words in (("A4 有一個陣列不到 57.6", dict(A4=dict(slow={2: 1.2})), (SECOND + "結論（not_met）", "4 A4 m2")), ("C4 比模型慢超過 10%", dict(C4=dict(gap=1.5)), (SECOND + "結論（not_met）", "5 C4", "6 C")), ("D1 沒有比 D2 慢", dict(D1=dict(gap=1)), (SECOND + "結論（not_met）", "7 D1")),
                                   ("D2 比模型慢超過 10%", dict(D2=dict(gap=2)), (SECOND + "結論（not_met）", "5 D2")), ("換一次運算的代價很大，各項都通過但合起來超過 1.10", dict(every=dict(rest=(60000,) * 3)), (SECOND + "結論（ask_user）", "→ ask_user"))):
                step5(**k); says(what, judge(), False, *words)
            step5(); f = w / "runs/measure" / c.stem("quad64_sp_n256", "C4", "m2", 1); [x.unlink() for x in f.parent.glob(f"{f.name}.*")]; says("少跑單 port 的 C4", judge(), False, SECOND + "結論（incomplete）", f.name)
            step5("quad64_sp_n256", every=dict(gap=1.3)); f = w / "runs/measure" / c.stem("quad64_dp_n256", "D1", "m2", 1); [x.unlink() for x in f.parent.glob(f"{f.name}.*")]; says("少跑 D1", judge(), False, SECOND + "結論（incomplete）", "7 D1")
        finally: (c.W, c.RUNS), FROZEN_HEAD[:] = keep[:2], keep[2]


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
    for conf in ("one64_dp_n256", "quad64_sp_n256"):
        left, gone, _ = store(conf); expect(f"{conf} 的輸出沒有 cycle 數：全部留著", not gone and set(left) == set(clean) and left[".log"].endswith("P5B-END rc=0\n"))
        for k, x in [*leaks.items(), *more]:
            left, gone, said = store(conf, **{k: x}); expect(f"{conf} 的 .{k} 有 cycle 數（{x[:40]!r}）：整份刪掉，也不印出來", gone and "已刪除" in said and not re.search("123|456|188|273", said))
    left, gone, _ = store(q, log=leaks["log"], rd=leaks["rd"]); expect("16x16 的功能測試有 cycle 數：留著找原因", not gone and "start=123" in left[".log"] and len(left) == 4)
    # 整個流程：模擬器真的印出 cycle 數時，one64_dp 只留下一份沒有內容的 log，而且判 FAIL；畫面上也沒有執行時間
    one, d = "one64_dp_n256", c.W / "sim/one64_dp_n256"; files(one, "B"); d.mkdir(parents=True, exist_ok=True); (d / "sim").write_text('#!/bin/bash\necho "P5B rep=1 hart=0 start=123 issued=130 end=456 barrier=99"\n'); (d / "sim").chmod(0o755)
    (d / "sim.json").write_text(json.dumps(dict(sim_sha256=c.sha(d / "sim"), rtl_sha256=c.sha(c.W / f"rtl/{one}.sha256"), monitor_sha256=c.sha(c.HERE / "dma_monitor.sv"), memory_sha256="m")))
    ask = argparse.Namespace(runs=None, where="mac", inject=0, mem_inject=0, trace=False, force=True, j=1)
    with contextlib.redirect_stdout(io.StringIO()) as said: run.run_all([(one, "B1", "m2", 1)], "func", ask)
    p = c.RUNS / "func" / c.stem(one, "B1", "m2", 1); t = Path(f"{p}.log").read_text().splitlines()
    expect("one64_dp_n256 的整個流程：有 cycle 數就整份刪掉", len(t) == 2 and t[1] == "P5B-END rc=97" and "結束碼是 97" in errors(p) and [x.name for x in p.parent.glob("one64*")] == [f"{p.name}.log"] and " 秒" not in said.getvalue() and "123" not in said.getvalue())
    expect("每一份清單的案例都放得進它的 SoC，也沒有重複", all(c.split_case(x[1])[1] <= c.config_of(x[0])["harts"] for s in run.LISTS for x in run.plan(s)) and all(len(set(run.plan(s))) == len(run.plan(s)) for s in run.LISTS))
    expect("功能測試的清單不會當成量測", {s for s in run.LISTS if run.stage_of(s) == "func"} == {"func", "small_v2", "step2", "step2_v2", "step5_func", "step5_v2_func", "q12_func", "q12_v2_func", "q12_small_func"})
    expect("第一版與第二版的清單只差設定的名稱", all([(x[0].replace("_n256", ""), *x[1:]) for x in run.plan(s.replace("step4", "step4_v2") if s.startswith("step4") else s.replace("_func", "_v2_func") if s.endswith("_func") else s + "_v2")] == run.plan(s) for s in run.FIRST) and all(c.version_of(x[0]) == 2 for s in run.SECOND for x in run.plan(s)) and all(c.version_of(x[0]) == 1 for s in run.FIRST for x in run.plan(s)))
    expect("第二版步驟 2：ACHK1、A1、B1、C1、三個 T，兩種記憶體", sorted(run.plan("step2_v2")) == sorted((one, a, m, 1) for a in ("ACHK1", "A1", "B1", "C1", "T_64x64x64", "T_128x128x128", "T_128x1024x64") for m in ("m1_l50", "m2")))
    expect("4 個 16x16、N = 256 的功能測試和 N = 128 雙 port 的案例相同", [x[1:] for x in run.plan("small_v2")] == [x[1:] for x in run.plan("func") if x[0] == q] and {x[0] for x in run.plan("small_v2")} == {"quad16_dp_n256"} and len(run.plan("small_v2")) == 26)
    expect("對照：B1、C1，HBM2", sorted(run.plan("step4_v2_compare")) == sorted((x, a, "m2", 1) for x in ("one64_dp_pad", "one64_dp_n256_nopad") for a in ("B1", "C1")))
    # 清單和 §3.6 的表相同，另外寫一份
    m1 = lambda *n: [f"m1_l{x}" for x in n]; got = lambda s: sorted(x[1:] for x in run.plan(s)); T64 = ("T_64x64x64", "T_128x128x128", "T_128x1024x64")
    expect("步驟 4：T、A1 的三種延遲與 HBM2、B1、C1，T 的一個重跑", got("step4_v2") == sorted([(t, "m1_l50", 1) for t in T64] + [("T_128x128x128", "m1_l50", 2)] + [("A1", m, 1) for m in (*m1(50, 100, 200), "m2")] + [("B1", "m2", 1), ("C1", "m2", 1)]) and {x[0] for x in run.plan("step4_v2")} == {one})
    v = run.plan("step5_v2"); expect("步驟 5：雙 port 的 A4、B4、C4、D2、D1、D0，A4、B4、D2 用 HBM2 重跑；單 port 的 B4、C4、D2", sorted(x[1:] for x in v if x[0] == "quad64_dp_n256") == sorted([("A4", m, 1) for m in (*m1(50, 100), "m2")] + [(k, "m2", 1) for k in ("B4", "C4", "D2", "D1", "D0")] + [(k, "m2", 2) for k in ("A4", "B4", "D2")])
           and sorted(x[1:] for x in v if x[0] != "quad64_dp_n256") == [(k, "m2", 1) for k in ("B4", "C4", "D2")] and {x[0] for x in v} == {"quad64_dp_n256", "quad64_sp_n256"})
    expect("要量的案例都先有功能測試", all({(x[0], x[1], "m2") for x in run.plan(m)} <= {x[:3] for x in run.plan(f)} for f, m in (("step2_v2", "step4_v2"), ("step5_v2_func", "step5_v2"), ("q12_v2_func", "q12_v2"), ("q12_small_func", "q12_small"))) and {"D2", "D1", "D0"} <= {x[1] for x in run.plan("step5_v2_func")})
    expect("Q = 12 量 B4、C4、D2", [x[1:] for x in run.plan("q12_v2")] == [("B4", "m2", 1), ("C4", "m2", 1), ("D2", "m2", 1)]); expect("P5a 的 9 個形狀都有", {*c.STEP4_T, *c.STEP4_T_MORE} == set(c.p5a_reference(64)))
    with tempfile.TemporaryDirectory() as e:
        for what, f in (("植入錯誤不可以放進正式的目錄", lambda: go("func", inject=1)), ("功能測試不可以錄請求", lambda: go("func", trace=True)), ("1 個陣列的 SoC 要 4 個陣列工作", lambda: run.run_all([(one, "ACHK", "m2", 1)], "func", ask)), ("4 個 64x64 的功能測試", lambda: run.run_all([("quad64_dp_n256", "B4", "m2", 1)], "func", ask)), ("第一版的功能測試", lambda: run.run_all([("one64_dp", "B1", "m2", 1)], "func", ask)), ("對照的功能測試", lambda: run.run_all([("one64_dp_pad", "B1", "m2", 1)], "func", ask)), ("Q = 12 和 Q = 6 一起跑", lambda: run.run_all([(q, "B4", "m2", 1), (f"{q}_q12", "B4", "m2", 1)], "func", ask)),
                        ("Q = 12 的結果放進正式的目錄", lambda: run.run_all([(f"{q}_q12", "B4", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "runs": c.RUNS}))), ("清單是空的", lambda: run.run_all([], "func", ask)),
                        ("還沒有固定預測，1 個 64x64 的量測", lambda: run.gate("one64_dp_n256", "measure", Path(e))), ("還沒有固定預測，4 個 64x64 的量測", lambda: run.gate("quad64_sp_n256", "measure", Path(e))), *((f"還沒有固定預測，{x} 的量測", lambda x=x: run.gate(x, "measure", Path(e))) for x in (*c.COMPARE, "quad64_dp_n256", "quad64_dp_n256_q12"))):
            try: f(); expect(f"{what} 要拒絕", False)
            except run.Refused: expect(f"{what} 要拒絕", True)
    # 同一個設定只問一次 gate
    asked, keep = [], (run.gate, run.sim_of, run.modal_batch); run.gate, run.sim_of, run.modal_batch = lambda conf, stage: asked.append(conf) or ("-", "-"), lambda conf, where: (sim, "x"), lambda *a: None
    try: run.run_all([(q, "B4", "m1_l50", n) for n in (1, 2)] + [(one, "B1", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "where": "modal", "runs": c.W / "asked"}))
    finally: run.gate, run.sim_of, run.modal_batch = keep
    expect(f"同一個設定只問一次 {asked}", sorted(asked) == sorted([q, one]))
    # 模擬器是哪一份 monitor 編的
    now, first = c.sha(c.HERE / "dma_monitor.sv"), c.frozen_rows(c.ROOT, 1)[c.RTL_MULTI + "dma_monitor.sv"]
    def usable(conf, monitor):
        rtl = c.rtl_of(conf); f = c.W / f"sim/{rtl}_modal/sim.json"; files(conf, "B"); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(dict(sim_sha256="0", rtl_sha256=c.sha(c.W / f"rtl/{rtl}.sha256"), monitor_sha256=monitor, memory_sha256="m")))
        try: return run.sim_of(conf, "modal")[0].parent.name == f"{rtl}_modal"
        except SystemExit as e: return "monitor" not in str(e)
    for conf, old in (("one64_dp_pad", True), (q, True), ("quad16_dp_n256", False), ("one64_dp_n256", False), ("one64_dp_n256_nopad", False)): expect(f"{conf} {'可以' if old else '不可以'}用第一版固定時的 monitor 編的模擬器", usable(conf, first) == old)
    expect("N = 256 與 16x16 可以用現在的 monitor", all(usable(x, now) for x in (q, "quad16_dp_n256", "one64_dp_n256", "one64_dp_n256_nopad"))); expect("別的 monitor 都不可以", not any(usable(x, "0") for x in (q, "one64_dp_pad", "one64_dp_n256")))


def main():
    random.seed(1); keep = c.W, c.RUNS
    with tempfile.TemporaryDirectory() as d:
        c.W, c.RUNS = Path(d), Path(d) / "runs"
        try:
            for f in (test_conditions, test_overall, test_runs, test_pad, test_supply, test_tables, test_compare, test_first, test_frozen, test_steps, test_run): f()
        finally: c.W, c.RUNS = keep
    bad = [w for w, ok in ROWS if not ok]
    print(f"{'FAIL' if bad else 'PASS'}：{len(ROWS)} 項測試，{len(bad)} 項不符預期")
    return not bad
