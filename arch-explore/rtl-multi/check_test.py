"""check.py 的測試：用編造的模擬輸出與數字，不需要模擬器。由 check.py selftest 執行，約 3 分鐘。

fake() 產生一份完全正確的輸出（.log、.rd、.wr、.stall、.dram），每個測試改壞一處，確認 checker 判 FAIL 而且原因是預期的那一條。
這裡的 cycle 數都是編的，和真的 RTL 無關。
"""
import contextlib, io, json, multiprocessing, os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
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
    size = {"AI": 1 << 20, "A": 1 << (18 if dim == 16 else 20), "AS": 1 << (18 if dim == 16 else 20)}.get(case, 16384)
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
    L = layout(base, cfg["dim"], cfg["harts"], cfg["pad"] and base in ("B", "C"))
    x = base + c.group_of(config, base)[3:] if "_ch" in str(f["elf"]) else base; f["elf"].write_text(x); f["data"].write_text(x); f["out"].write_bytes(golden(L).tobytes()); f["layout"].write_text(json.dumps(L))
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
    p = c.runs_of(config) / stage / c.stem(config, case, memory, run); p.parent.mkdir(parents=True, exist_ok=True)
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
    M, K, N = map(int, case[2:].split("x")); p = c.runs_of(config) / stage / c.stem(config, case, "m1_l50", run); p.parent.mkdir(parents=True, exist_ok=True); m = stage == "measure"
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
    for conf, case, m, want in (("quad64_dp_n256_ch", "AS", "m2", ""), ("quad64_dp_n256_ch", "AS", "m1_l50", ""), ("quad16_dp_n256_cha", "B4", "m2", ""), ("quad16_dp_n256_chb", "AIS", "m1_l50", ""), ("one64_dp_pad", "B1", "m2", ""), ("one64_dp_n256_nopad", "C1", "m2", ""), ("quad16_dp_n256", "B4", "m2", ""), ("quad16_dp_n256", "AI4", "m1_l50", ""), ("quad64_dp_n256_q12", "B4", "m2", "")): expect(f"{conf} {case} {m} 只列出，不屬於任何條件", c.condition_of(conf, case, m) == want)
    pred = {(k, "B4", "m2"): k for k in ("quad64_dp", "quad64_dp_n256", "quad64_dp_n256_ch", "one64_dp_pad", "one64_dp_n256_nopad")}
    for conf, want in (("quad64_sp", "quad64_dp"), ("quad64_dp_q12", "quad64_dp"), ("quad64_sp_n256", "quad64_dp_n256"), ("quad64_dp_n256_q12", "quad64_dp_n256"), ("quad64_sp_n256_ch", "quad64_dp_n256_ch"), *((x, x) for x in c.COMPARE)): expect(f"{conf} 用 {want} 的模型值", c.model_of(pred, conf, "B4", "m2") == want)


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
    for conf, case, m, want in ((DP, "D2", "m2", "5;7"), (SP, "D2", "m2", ""), (DP, "A4", "m1_l100", ""), (ONE, "A1", "m2", "2"), *([(DP + "_q12", "B4", "m2", "")] if v < 3 else []), ("quad16_dp", "B4", "m2", "step1"), (DP, "D0", "m2", ""), (DP, "B4", "m1_l50", "")):
        expect(f"第 {v} 版，{conf} {case} {m} 屬於條件「{want}」", c.condition_of(conf, case, m) == want)
    if v == 3: third(rows, results, pred, p5a, failed); return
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
    for name in ("quad16_sp_q12", "one64_dp_q12", "one64_dp_n256_q12", "quad16_dp_n256_q12", "quad64_dp_n256_ch_q12"):
        try: c.config_of(name); expect(f"第 {v} 版，沒有 {name} 這個設定", False)
        except KeyError: expect(f"第 {v} 版，沒有 {name} 這個設定", True)
    # 只列出的對照（§3.7）與另一版的結果，不論好壞都不可以影響這一版的判斷與結論
    other = c.NAMES[3 - v]; noise = [dict(rows()[0], config=conf, case=k, memory="m2", run=1, cycles="99999", checker=ok) for conf in (*c.COMPARE, *other.values()) for k in ("B1", "C1", "B4", "D2") for ok in ("PASS", "FAIL: x")]
    bad = [dict(x, config=other["one" if x["case"] == "A1" else "dp"]) for x in results(A1_m2_0=1, A4_m2_2=1)]
    for r, s in ((rows(), results()), (rows(B1=34101), results()), (alone(), results()[:2])):
        judge = lambda r, s: (c.judge_64(r, s, pred, v), c.judge_step4(r, s, pred, v), c.conclusion(r, s, pred, over("1.0500"), v), c.missing_points(r, ONE, DP, SP)); expect(f"第 {v} 版，對照與另一版的結果不影響判斷 {judge(r, s)[2][0]}", judge(r, s) == judge([*noise, *r], [*bad, *s]))


def third(rows, results, pred, p5a, failed):
    """第三版（§3.9）的結論。rows、results：conditions() 的產生器，數字全部剛好過；這裡另外加上第二版的列與 AS。"""
    ONE, DP, SP = c.NAMES[3].values(); a4 = dict(A4_m2_2=691199); back = {c.NAMES[3][k]: c.NAMES[2][k] for k in c.NAMES[3]}
    over = lambda x: [dict(scratchpad="dp", ratio_after=x, result="ask_user" if x > "1.1000" else "keep")]
    spread = lambda ok="PASS", cyc=17000, m="m2": dict(config=DP, case="AS", memory=m, run=1, cycles=str(cyc), checker=ok, runs_identical="")
    def full(extra=(spread(),), **new):
        """第三版的列，加上 cycle 數相同的第二版的列（B 除外，第二版的 B 是另一種位址）。"""
        r = rows(**new); return [*({**x, "config": back[x["config"]], **(dict(cycles="99999") if x["case"][0] == "B" else {})} for x in r), *r, *extra]
    end = lambda r, s, o=over("1.0500"): c.conclusion3(r, s, pred, o)
    alone = lambda r: [x for x in r if x["config"] not in (DP, SP)]
    for what, got, want, words in (("只有 A4（HBM2）沒過，比值不超過 1.10", end(full(), results(**a4)), "keep_except_a4", ("前提是 decode 的資料照這種方式放", "供應沒有達到", "D18 維持", "比較對象是第二版公開的模型值", "不涵蓋開始時間差很多的情況")), ("比值剛好 1.10", end(full(), results(**a4), over("1.1000")), "keep_except_a4", ()),
                                   ("只有 A4（HBM2）沒過，比值超過 1.10", end(full(), results(**a4), over("1.1001")), "ask_user", ("由使用者重新決定", "4 A4 m2")), ("A4 連固定延遲也沒過", end(full(), results(**a4, A4_m1_l50_0=691199)), "not_met", ("4 A4 m1_l50", "4 A4 m2", "不再改軟體重試")),
                                   ("B4 也沒過", end(full(B4=36301), results(**a4)), "not_met", ("5 B4", "4 A4 m2", "停下來", "不涵蓋開始時間差很多的情況")), ("B4 沒過，比值又超過 1.10", end(full(B4=36301), results(**a4), over("1.2000")), "not_met", ("5 B4", "超過 1.10", "交給使用者")), ("條件 6 的 B 沒過", end(full(B1=30000, B4=34000), results(**a4)), "not_met", ("6 B",)),
                                   ("第二、三版的 D1 都和 D2 一樣慢", end(full(D1=38322), results(**a4)), "not_met", ("7 D1",)), ("A4（HBM2）卻通過了", end(full(), results()), "check_first", ("第二版沒過",)),
                                   ("步驟 3 的 B1 沒過", end(alone(full(B1=34101)), results()[:2], []), "not_met", ("步驟 3", "3 B1", "不做步驟 4", "由使用者決定")), ("步驟 3 的 A1 沒過", end(alone(full()), results(A1_m2_0=691199)[:2], []), "not_met", ("2 A1",)), ("步驟 3 通過", end(alone(full()), results()[:2], []), "step4", ()),
                                   ("第二、三版的 T 都差 5 cycles", end(full(T_64x64x64=p5a["T_64x64x64"] + 5), results(**a4)), "no_result", ("先修",)), ("步驟 3 少跑 C1", end([x for x in alone(full()) if (x["config"], x["case"]) != (ONE, "C1")], results()[:2], []), "incomplete", ()),
                                   ("步驟 4 少跑 D1", end([x for x in full() if (x["config"], x["case"]) != (DP, "D1")], results(**a4)), "incomplete", ("7 D1",)), ("沒有換算的整體時間", end(full(), results(**a4), []), "incomplete", ())):
        expect(f"第三版，結論，{what}：{got}，應為 {want}", got[0] == want and all(w in got[1] for w in words))
    # 沒有改位址的案例，cycle 數和第二版差 1 就要停下來查，不論結論原本是什麼。B 與 AS 不比
    expect(f"第三版，和第二版相同時沒有錯誤 {c.changed_errors(full())}", not c.changed_errors(full()))
    for conf, case, m in ((ONE, "T_64x64x64", "m1_l50"), (ONE, "A1", "m1_l200"), (ONE, "C1", "m2"), (DP, "A4", "m1_l100"), (DP, "C4", "m2"), (DP, "D2", "m2"), (DP, "D0", "m2"), (SP, "D2", "m2")):
        for k in ("cycles", "cycles_rep3"):
            r = full()
            for x in r:
                if (x["config"], x["case"], x["memory"]) == (conf, case, m): x[k] = str(int(x["cycles"]) + 1)
            got = end(r, results(**a4)); expect(f"第三版，{conf} {case} {m} 的 {k} 和第二版差 1：{got}", got[0] == "check_first" and case in got[1] and "停下來查" in got[1])
        for what, r in (("沒有", [x for x in full() if (x["config"], x["case"], x["memory"]) != (back[conf], case, m)]), ("不採計", [{**x, "checker": "FAIL: x"} if (x["config"], x["case"], x["memory"]) == (back[conf], case, m) else x for x in full()])):
            expect(f"第三版，第二版的 {case} {m} {what}，不可以當成相同", end(r, results(**a4))[0] == "check_first")
    # AS 只列出：不論多好、多壞，條件 4 與每一條判斷都不變。試著用 AS 的結果頂替 A4 也不行
    sup = lambda case, m, b, conf=DP, e=(): dict(config=conf, case=case, memory=m, run=1, errors=list(e), supply=[dict(window_cycles=12000, window_bytes=b, bytes_per_cycle=round(b / 12000, 2))] * 4)
    judged = lambda r, s: (c.judge_64(r, s, pred, 3), c.judge_step4(r, s, pred, 3)); base = judged(full(()), results(**a4)); at = lambda v, w: next(ok for x, _, ok in v[0] if x.startswith(w))
    expect("第三版，A4（HBM2）沒過就是沒過", at(base, "4 A4 m2") is False and at(base, "4 A4 m1_l50") is True)
    for what, r, s in (("滿速", full(), [sup("AS", "m2", 768000)]), ("很慢", full(), [sup("AS", "m2", 1)]), ("排在 A4 前面、兩種記憶體都滿速", full((spread(), spread(m="m1_l50"))), [sup("AS", "m2", 768000), sup("AS", "m1_l50", 768000)]), ("沒有通過檢查", full((spread("FAIL: x"),)), [sup("AS", "m2", 768000, e=["x"])]), ("第二版的名稱也滿速", full(), [sup("A4", "m2", 768000, back[DP]), sup("AS", "m2", 768000, back[DP])])):
        for order in (lambda s, x: s + x, lambda s, x: x + s): expect(f"第三版，AS {what}：每一條判斷都不變，條件 4 仍然沒過", judged(r, order(s, results(**a4))) == base)
    got = failed(full(), [sup("AS", "m2", 768000), sup("AS", "m1_l50", 768000), *results()[:2]]); expect(f"第三版，只有 AS、沒有 A4 的供應：條件 4 是沒有結果，不是通過 {got}", got == ["4"] and at(judged(full(), [sup("AS", "m2", 768000), *results()[:2]]), "4 A4 m2") is None)
    for what, extra in (("沒有跑", ()), ("沒有通過檢查", (spread("FAIL: x"),))): got = end(full(extra), results(**a4)); expect(f"第三版，AS {what}：還沒有做完，要寫出來 {got}", got[0] == "incomplete" and c.stem(DP, "AS", "m2", 1) in got[1])
    # 前兩版與對照的結果，不影響第三版的條件 0～7；第三版的也不影響前兩版
    noise = [dict(rows()[0], config=conf, case=k, memory="m2", run=1, cycles="99999", checker=ok) for conf in (*c.COMPARE, *c.NAMES[1].values(), "quad16_dp_n256_cha") for k in ("B1", "C1", "B4", "D2") for ok in ("PASS", "FAIL: x")]
    expect("第三版，別版的結果不影響判斷", judged([*noise, *full()], results(**a4)) == base and end([*noise, *full()], results(**a4))[0] == "keep_except_a4")
    old = {(back[k[0]], *k[1:]): x for k, x in pred.items()}; two = lambda r: (c.judge_64(r, [], old, 2), c.conclusion(r, [], old, over("1.0500"), 2)); expect("第三版的結果不影響第二版的判斷", two(full()) == two([x for x in full() if x["config"] in c.NAMES[2].values()]))
    # 只列出的兩種表
    cause = {(x, k): {"rtl1": n, "rtl2": n + 1, "rtl3": n + 2} for x, n in (("cha", 30000), ("chb", 40000)) for k in ("B1", "B4")}; new = {**pred, **{k: {**pred[k], "listed_new_address": x, "listed_new_address_hash": "41000"} for k, x in (((ONE, "B1", "m2"), "31000"), ((DP, "B4", "m2"), "30000"))}}; text = "\n".join(c.listed_3(full(), cause, new))
    expect(f"第三版，找原因的模型和量到的差，用選中的候選 {text}", "開始時間 rtl1 是 30000（量到的 31000，差 +3.33%）" in text and "（量到的 33000，差 +10.00%）" in text and "40000" not in text and "完全相同（17 點）" in text)
    expect("第三版，新位址的 ONNXim 只列出差多少，不影響任何一條判斷", "用新位址預測 B1：31000（量到的差 +0.00%）；原本的通道雜湊是 41000。只列出，比較對象是 31000" in text and "用新位址預測 B4：30000（量到的差 +10.00%）" in text and (c.judge_64(full(), results(**a4), new, 3), c.judge_step4(full(), results(**a4), new, 3)) == judged(full(), results(**a4)))
    text = "\n".join(c.listed_64([], [{**sup("B4", "m2", 1), "max_read_latency": 50, "start_spread": [3, 40, 300], "active_arrays": 4}, {**sup("B1", "m2", 1, ONE), "max_read_latency": 50, "start_spread": [0, 0, 0], "active_arrays": 1}], 3)); expect(f"第三版，列出 4 個陣列的開始時間差多少，1 個陣列的不列 {text}", "B4 m2（第 1 遍）：三次重複是 3、40、300 cycles" in text and text.count("開始的時間") == 1)
    text = "\n".join(c.listed_64([], [{**sup("AS", "m2", 768000), "max_read_latency": 50}], 3)); expect(f"第三版，AS 要列出，而且寫明不是條件 4 {text}", "64.0、64.0、64.0、64.0 bytes/cycle；只列出，不是條件 4" in text)


def test_choice():
    """選候選甲或乙（§3.9）：2% 的門檻、三組開始時間的中位數、步驟 1 的每一項都做完才可以固定。"""
    for pairs, want in (([(10000, 10200), (5000, 5100)], "chb"), ([(10000, 10201), (5000, 5000)], "cha"), ([(10000, 9000), (5000, 5101)], "cha"), ([(10000, 9000), (5000, 4000)], "chb")): expect(f"甲、乙的 B4 是 {pairs} 就選 {want}", c.pick_candidate(pairs) == want)
    keep, here = (c.W, c.RUNS, c.CANDIDATE), Path(tempfile.mkdtemp(dir=c.W)); c.W, c.RUNS = here, here / "runs"; f = here / c.CAUSE; neg = here / c.RTL_MULTI / "negative_tests.csv"; f.parent.mkdir(parents=True)
    def cause(a=(1000, 1010, 1020, 9999), b=(1000, 1030, 9000, 1), drop=None, more=""):
        """中位數：甲 1010、乙 1030，乙慢 1.98%。rtl1～3 以外的那一組差很多，不可以算進去。"""
        f.write_text("candidate,case,start,cycles\n" + "".join(f"{x},{k},{s},{n}\n" for x, v in (("cha", a), ("chb", b)) for k in ("B1", "B4") for s, n in zip((*c.STARTS, "other"), v) if (x, k, s) != drop) + more)
    def negative(ch, ok="yes", n=7):
        c.write_csv(neg, [dict(injected=f"{'（對照組）' if i < 2 else ''}{c.NEGATIVE[ch]}{i}", expected="PASS" if i < 2 else "FAIL", checker="PASS" if i < 2 else "FAIL", as_expected=ok if i == 8 else "yes", reason="") for i in range(2 + n)], ["injected", "expected", "checker", "as_expected", "reason"])
    why = lambda: "；".join(c.choice(here)[1])
    try:
        for ch, cases in c.FUNC_16.items():
            for case in cases:
                files(f"quad16_dp_n256_{ch}", c.split_case(case)[0])
                for m in c.FUNC_MEMORIES: fake(f"quad16_dp_n256_{ch}", case, m, "func")
        for case in c.FUNC_16["cha"]:                                  # AS、AIS 兩種候選是同一份
            if case not in c.FUNC_16["chb"]: x = c.files_of("quad16_dp_n256_chb", case)["elf"]; x.parent.mkdir(parents=True, exist_ok=True); shutil.copy(c.files_of("quad16_dp_n256_cha", case)["elf"], x)
        for ch in c.CANDIDATES: fake(f"quad16_dp_n256_{ch}", "B4", "m2")
        cause(); negative("chb"); c.CANDIDATE = "chb"; expect(f"乙：都做完了 {c.choice(here)}", not why() and any("甲 1010，乙 1030" in x for x in c.choice(here)[0]))
        c.CANDIDATE = "cha"; expect("照規則該選乙，卻寫甲", "照規則該是 chb" in why()); c.CANDIDATE = None; expect("還沒有寫選哪一種", "CANDIDATE 是 None" in why())
        c.CANDIDATE = "chb"; cause(b=(1000, 1031, 9000, 1)); expect("模型的乙慢 2.08%，卻寫乙", "照規則該是 cha" in why() and "cha：」的 negative test 還沒有" in why()); cause()
        fake("quad16_dp_n256_chb", "B4", "m2", gap=1.1); expect("16x16 的乙慢超過 2%，卻寫乙", "照規則該是 cha" in why()); fake("quad16_dp_n256_chb", "B4", "m2")
        for what, k, word in (("少一組開始時間", dict(drop=("chb", "B4", "rtl2")), "開始時間"), ("B1 少一組", dict(drop=("cha", "B1", "rtl1")), "開始時間"), ("兩種候選的開始時間不同", dict(drop=("chb", "B4", "other")), "相同的開始時間"), ("重複的列", dict(more="cha,B4,rtl1,1\n"), "重複"), ("不是數字", dict(more="cha,B4,x,-5\n"), "不合格式"), ("沒有這個候選", dict(more="chc,B4,x,5\n"), "不合格式")): cause(**k); expect(f"找原因的模型{what}：{why()}", word in why())
        f.unlink(); expect("沒有找原因的模型的預測", "沒有 cause_model.csv" in why()); cause()
        for what, k in (("沒有做", dict(ch="cha")), ("有一項不符預期", dict(ch="chb", ok="NO")), ("少一項", dict(ch="chb", n=6))): negative(**k); expect(f"16x16 的 negative test {what}：{why()}", "negative test 還沒有做完" in why())
        negative("chb")
        x = c.runs_of("quad16_dp_n256_chb") / "func" / f"{c.stem('quad16_dp_n256_chb', 'B1', 'm2', 1)}.log"; o = x.read_text(); x.write_text(o.replace("rc=0", "rc=1")); expect("乙的一個功能測試沒過", "quad16_dp_n256_chb 的功能測試還沒有全部 PASS：1/8" in why()); x.write_text(o)
        x = c.runs_of("quad16_dp_n256_cha") / "func" / f"{c.stem('quad16_dp_n256_cha', 'AS', 'm2', 1)}.log"; o = x.read_text(); x.unlink(); expect("甲少一個功能測試", "quad16_dp_n256_cha 的功能測試還沒有全部 PASS：1/16" in why()); x.write_text(o)
        x = c.files_of("quad16_dp_n256_chb", "AS")["elf"]; o = x.read_text(); x.write_text("別的"); expect("AS 兩種候選不是同一份 ELF", "不是同一份 ELF" in why()); x.write_text(o)
        x = c.runs_of("quad16_dp_n256_cha") / "measure" / f"{c.stem('quad16_dp_n256_cha', 'B4', 'm2', 1)}.log"; o = x.read_text(); x.unlink(); expect("甲的 B4 還沒有量", "沒有可採計的結果" in why()); x.write_text(o); expect("都改回來就可以", not why())
        x = c.files_of("quad16_dp_n256_cha", "AIS"); fake("quad16_dp_n256_cha", "AIS", "m2"); r = c.check_run(c.runs_of("quad16_dp_n256_cha") / "measure" / c.stem("quad16_dp_n256_cha", "AIS", "m2", 1)); expect(f"16x16 的 AIS 一列 64 bytes，也算供應；這裡的假案例很小，只有共同區間不夠長 {r['errors']}", len(r["errors"]) == 1 and "至少要 12000" in r["errors"][0] and r["supply"][0]["formula_bytes_per_cycle"] == 64 and len(r["supply"]) == 4)
    finally: c.W, c.RUNS, c.CANDIDATE = keep


def test_names():
    """第三版的名稱、檔案與目錄。"""
    keep = c.CANDIDATE
    for name, want in (("one64_dp_n256_ch_B1_m2_run1", "one64_dp_n256_ch"), ("quad64_sp_n256_ch_C4_m2_run1", "quad64_sp_n256_ch"), ("quad16_dp_n256_cha_AIW_m2_run1", "quad16_dp_n256_cha"), ("quad16_dp_n256_chb_ASCHK_m1_l50_run1", "quad16_dp_n256_chb"), ("quad64_dp_n256_C4_m2_run1", "quad64_dp_n256")): expect(f"檔名 {name}", c.split_stem(name)[0] == want and c.version_of(want) == (3 if "_ch" in name else 2))
    for name in ("quad16_dp_n256_ch_B4_m2_run1", "one64_dp_n256_cha_B1_m2_run1", "quad64_dp_ch_B4_m2_run1", "quad16_sp_n256_cha_B4_m2_run1", "quad64_dp_n256_ch_AS4_m2_run1", "quad64_dp_n256_ch_A4S_m2_run1"):
        try: c.split_stem(name); expect(f"沒有 {name} 這個設定或案例", False)
        except ValueError: expect(f"沒有 {name} 這個設定或案例", True)
    try:
        for ch in c.CANDIDATES:
            c.CANDIDATE = ch; d = lambda conf, b: c.files_of(conf, b)["elf"].parent.name
            expect(f"選 {ch} 時，只有 B 與 AS 換成新的組", [d("quad64_dp_n256_ch", b) for b in ("B", "AS", "ASCHK", "C", "A", "ACHK", "D2")] == [f"q64_{ch}"] * 3 + ["q64_pad", "q64", "q64", "q64"] and d("one64_dp_n256_ch", "B") == f"o64_{ch}" and d("one64_dp_n256_ch", "T_64x64x64") == "o64")
            expect("16x16 的兩種候選不受 CANDIDATE 影響", [d(f"quad16_dp_n256_{x}", "B") for x in c.CANDIDATES] == ["q16_cha", "q16_chb"]); expect(f"第二版的 B 不變", d("quad64_dp_n256", "B") == "q64_pad")
        c.CANDIDATE = None
        try: c.files_of("quad64_dp_n256_ch", "B"); expect("還沒有選候選時沒有 B 的檔案", False)
        except ValueError as e: expect("還沒有選候選時沒有 B 的檔案", "還沒有選候選" in str(e))
    finally: c.CANDIDATE = keep
    expect("第三版用第二版的 RTL 與模擬器", [c.rtl_of(x) for x in (*c.NAMES[3].values(), "quad16_dp_n256_cha", "quad16_dp_n256_chb", *c.COMPARE)] == [*c.NAMES[2].values(), "quad16_dp_n256", "quad16_dp_n256", "one64_dp", "one64_dp_n256"])
    # 結果放錯目錄：第三版的混進 runs/，或第二版的混進 runs-v3/
    shutil.rmtree(c.RUNS, ignore_errors=True)
    for conf in ("quad16_dp_n256", "quad16_dp_n256_cha"): files(conf, "B")
    a, b = fake("quad16_dp_n256", "B4", stage="func"), fake("quad16_dp_n256_cha", "B4", stage="func"); expect(f"兩個目錄都看，第二版的在前 {[r['errors'] for r in c.scan('func')]}", [(r["config"], r["errors"]) for r in c.scan("func")] == [("quad16_dp_n256", []), ("quad16_dp_n256_cha", [])])
    for x, y in ((a, b), (b, a)):
        p = y.parent / x.name
        for ext in (".log", ".rd", ".wr", ".dram"): shutil.copy(f"{x}{ext}", f"{p}{ext}")
        expect(f"{x.name} 放進 {y.parent.parent.name}/", ["放錯目錄" in "".join(r["errors"]) for r in c.scan("func")].count(True) == 1); [q.unlink() for q in y.parent.glob(f"{x.name}.*")]
    # 把 AS 的結果改名成 A4：名稱、ELF、位址都對不上
    q = "quad64_dp_n256_ch"
    for k in ("A", "AS"): files(q, k)
    x = fake(q, "AS", "m2"); y = x.with_name(c.stem(q, "A4", "m2", 1))
    for ext in (".log", ".rd", ".wr", ".stall", ".dram"): shutil.copy(f"{x}{ext}", f"{y}{ext}")
    caught("AS 的結果改名成 A4", y, "和檔名不符"); sub(y, ".log", "case=AS ", "case=A4 "); caught("連第一行的案例也改成 A4", y, "SHA-256"); caught("連第一行的案例也改成 A4，程式自己印的案例不同", y, "程式收到的 case")
    expect(f"AS 自己是對的，而且算供應 {errors(x)}", not errors(x) and len(c.check_run(x)["supply"]) == 4)
    shutil.rmtree(c.RUNS); shutil.rmtree(c.runs_of(q))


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


def repo(top, plan="### 3.6 條件\n文字\n#### 小節\n更多\n### 3.7 第二版\n改兩項\n### 3.8 面積\n不影響\n### 3.9 第三版\n改位址\n## 4. 別的\n"):
    """假的 repo 與遠端，測「先固定、commit、push 才能量」。"""
    a, b = top / "repo", top / "remote.git"; git = lambda *x, d=a: subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false", *x], check=True, capture_output=True, text=True).stdout
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(b)], check=True); subprocess.run(["git", "init", "-q", "-b", "main", str(a)], check=True)
    r = a / "arch-explore/rtl-multi"; r.mkdir(parents=True); (a / "project-plan.md").write_text(plan); (r / "README.md").write_text("# x\n## 量測前已經看過的數字\n1\n## 第二版量測前已經看過的數字\n2\n## 第三版量測前已經看過的數字\n3\n")
    for n in c.must_freeze():
        if n not in c.SECTIONS[3]: (a / n).parent.mkdir(parents=True, exist_ok=True); (a / n).write_bytes((json.dumps(dict(sim_sha256="cd" * 32)) if n.endswith("/sim.json") else n + "\r\n" if n.endswith(".patch") else n).encode())      # patch 用 CRLF：固定與公開的內容要逐 byte 比
    c.write_csv(a / c.PREDICTIONS[2], prediction_rows(2), PRED); write_predictions(a)
    git("remote", "add", "origin", str(b))
    return a, git


PRED = ["config", "case", "memory", "model_cycles", "supply_bytes_per_cycle"]
def prediction_rows(v, skip=None, **new):
    """編造的第 v 版的每一點，模型值都是 1000。skip：少這一點；new：某個案例的模型值改成別的。"""
    return [dict(config=conf, case=k, memory=m, supply_bytes_per_cycle="64.00" if k[0] == "A" else "", model_cycles="" if k[0] == "A" or k == "D0" else str(new.get(k, 1000))) for conf, points in c.POINTS_64.items() if c.version_of(conf) == v for k, m in points if (conf, k, m) != skip]


def write_predictions(a, listed=2000, skip=None, source="predictions2", **new):
    """編造的完整的第三版預測：和 prediction_rows(2) 相同，B1、B4 另有只列出的值。listed：那些值。"""
    c.write_csv(a / c.PREDICTIONS[3], [{**r, **(dict(model=source, **dict.fromkeys(c.LISTED, listed)) if r["case"][0] == "B" else {})} for r in prediction_rows(3, skip, **new)], [*PRED, "model", *c.LISTED])


def freeze(a, skip=None): (a / c.FROZEN[3]).write_text("".join(f"{c.frozen_hash(a, n)}  {n}\n" for n in c.must_freeze() if n != skip))


def freeze_old(a, v, first=(), confs=None):
    """已經結束的第 v 版的清單：預測、條件文字、這裡用到的案例、一個後來會改的程式。first：那一版的預測。"""
    if first: c.write_csv(a / c.PREDICTIONS[v], first, PRED)
    n = c.NAMES[v]; names = {x for conf, k in ((n["one"], "A"), (n["one"], "B"), (n["one"], "C"), *((n["one"], t) for t in c.STEP4_T), (n["dp"], "B"), *(confs or ())) for x in c.names_of(conf, k).values()} | {c.sim_name(n["one"])}
    for x in names: (a / x).parent.mkdir(parents=True, exist_ok=True); (a / x).exists() or (a / x).write_text(json.dumps(dict(sim_sha256="cd" * 32)) if x.endswith("sim.json") else x)
    (a / c.FROZEN[v]).write_text("".join(f"{c.frozen_hash(a, x)}  {x}\n" for x in (c.PREDICTIONS[v], c.RTL_MULTI + "check.py", *c.SOURCES, *sorted(names), *c.SECTIONS[v])))


OLD_64 = {1: ("one64_dp", "quad64_dp", "quad64_sp", "quad64_dp_q12"), 2: ("one64_dp_n256", "quad64_dp_n256", "quad64_sp_n256", "quad64_dp_n256_q12", *c.COMPARE)}      # 前兩版的 64x64，都已經結束


def test_old(v):
    """已經結束的第 v 版的 log：程式改過仍然可以採計，其他任何一項不同都要判 FAIL。"""
    ONE, DP, name = c.NAMES[v]["one"], c.NAMES[v]["dp"], Path(c.FROZEN[v]).name; b = "_pad" if v == 2 else ""
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); freeze_old(a, v); git("add", "-A"); git("commit", "-qm", "1"); commit = git("rev-parse", "HEAD").strip(); w = a / ".work/p5b"
        h = dict(predictions_commit=commit, frozen=c.sha(a / c.FROZEN[v]), rtl=c.sha(w / f"rtl/{ONE}.sha256"), elf=c.sha(w / f"elf/o64{b}/B.elf"), data=c.sha(w / f"cases/o64{b}/B.bin"), sim="cd" * 32, start_utc="2999-01-01T00:00:00+00:00")
        look = lambda config=ONE, case="B1", **k: "".join(c.check_frozen_header(dict(header={x: y for x, y in {**h, **k}.items() if y is not None}), config, case, a))
        expect(f"第 {v} 版的 log，都對 {look()}", not look())
        (a / c.RTL_MULTI / "check.py").write_text("改過的程式"); git("commit", "-qam", "2"); expect(f"第 {v} 版，程式改過、多了 commit，也沒有 push，仍然可以採計 {look()}", not look())
        for k, why in (("start_utc", "沒有開始時間"), ("predictions_commit", "不在現在的歷史裡"), ("frozen", "雜湊不符"), ("rtl", "RTL"), ("elf", "ELF"), ("data", "資料"), ("sim", "模擬器")): expect(f"第 {v} 版的 log 第一行缺 {k}：{look(**{k: None})}", why in look(**{k: None}))
        for what, k, why in (("開始時間早於 commit", dict(start_utc="2020-01-01T00:00:00+00:00"), "早於"), ("開始時間沒有時區", dict(start_utc="2999-01-01T00:00:00"), "早於"), (f"{name} 的雜湊不同", dict(frozen="0"), "雜湊不符"), ("用了另一版的清單", dict(frozen=c.sha(a / c.FROZEN[3 - v])), "雜湊不符"), ("commit 是別的字", dict(predictions_commit="HEAD"), "歷史"), ("RTL 換過", dict(rtl="0"), "RTL"), ("ELF 換過", dict(elf="0"), "ELF"), ("資料換過", dict(data="0"), "資料"), ("模擬器換過", dict(sim="0"), "模擬器"), ("用了別的案例的 ELF", dict(case="C1"), "ELF")): expect(f"第 {v} 版的 log，{what}：{look(**k)}", why in look(**k))
        for n in (f"rtl/{ONE}.sha256", f"elf/o64{b}/B.elf", f"cases/o64{b}/B.bin", f"cases/o64{b}/B.out.bin", f"cases/o64{b}/B.layout.json", f"sim/{ONE}_modal/sim.json"):
            x = w / n; o = x.read_text(); x.write_text(o + " "); expect(f"第 {v} 版固定之後 {n} 改過", f"{n} 的 SHA-256 和固定時不同" in look()); x.write_text(o)
        for n, old, new in ((c.PREDICTIONS[v], "", "x"), ("project-plan.md", "更多", "放寬"), (c.RTL_MULTI + "README.md", "\n1\n", "\n3\n"), *([("project-plan.md", "改兩項", "改三項"), (c.RTL_MULTI + "README.md", "\n2\n", "\n9\n")] if v == 2 else [])): x = a / n; o = x.read_text(); x.write_text(o.replace(old, new, 1)); expect(f"第 {v} 版固定之後 {n} 改過（{old!r}）", "和固定時不同" in look()); x.write_text(o)
        x = a / "project-plan.md"; o = x.read_text(); x.write_text(o.replace("改位址", "改別的")); expect(f"第 {v} 版固定之後才有的 §3.9 改過，不影響", not look()); x.write_text(o)
        x = w / f"cases/q64{b}/B.bin"; x.write_text("別的"); expect(f"第 {v} 版，沒有用到的案例改過，不影響", not look())
        expect(f"第 {v} 版，沒有列在清單裡的案例不採計", "和固定時不同" in look(config=DP, case="C4"))
        for k in c.OTHER_PLACES:
            os.environ[k] = "/x"
            try: expect(f"第 {v} 版的 log，設了 {k}，不可以採計", k in look())
            finally: del os.environ[k]
        side = git("commit-tree", "HEAD^{tree}", "-m", "x").strip(); expect(f"第 {v} 版，commit 存在，但不在現在的歷史裡", "不在現在的歷史裡" in look(predictions_commit=side))
        f = a / c.FROZEN[v]; o = f.read_text(); f.write_text(o + "0  x\n"); expect(f"{name} 改過", "雜湊不符" in look() and "不是現在這一份" in look(frozen=c.sha(f)))
        git("commit", "-qam", "3"); expect(f"{name} 改過又 commit，舊的 log 仍然對不上", "不是現在這一份" in look(frozen=c.sha(f)))
        f.unlink(); expect(f"沒有 {name}", f"沒有 {name}" in look())


def test_frozen():
    ONE, DP, SP = c.NAMES[3].values()
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); expect("還沒有固定", "還沒有固定" in "".join(c.frozen_errors(a)))
        freeze(a); expect(f"固定後 {c.frozen_errors(a)}", not c.frozen_errors(a)); expect("還沒有 commit", "還沒有 commit" in "".join(c.push_state(a)[2]))
        for ch in (None, "a"): c.CANDIDATE = ch; expect(f"CANDIDATE 是 {ch}，清單都對也不可以量", "還沒有選候選" in "".join(c.frozen_errors(a)))
        c.CANDIDATE = "chb"; expect("固定之後改選另一種候選", any("沒有 .work/p5b/elf/q64_chb/B.elf" in x for x in c.frozen_errors(a))); c.CANDIDATE = "cha"
        git("add", "-A"); git("commit", "-qm", "1"); expect("遠端還沒有 main", "問不到遠端" in "".join(c.push_state(a)[2]))
        git("push", "-q", "origin", "main"); expect(f"commit 並 push 之後可以量 {c.push_state(a)}", not c.push_state(a)[2])
        (a / "x").write_text("1"); git("add", "-A"); git("commit", "-qm", "2"); expect("之後有別的 commit 沒有 push，不影響", not c.push_state(a)[2])
        p = a / c.PREDICTIONS[3]; write_predictions(a, 1001); expect("預測檔改過：雜湊不符", "predictions3.csv" in "".join(c.frozen_errors(a))); expect("預測檔改過：沒有 commit", c.push_state(a)[2])
        freeze(a); git("commit", "-qam", "3"); expect("重新固定並 commit，還沒 push", "還沒有 push" in "".join(c.push_state(a)[2])); git("push", "-q", "origin", "main"); expect("push 之後可以", not c.push_state(a)[2])
        q = a / "project-plan.md"; t = q.read_text()
        for old, new, want in (("更多", "放寬", "3.6"), ("改兩項", "改三項", "3.7"), ("改位址", "改別的", "3.9"), ("別的", "其他", None), ("不影響", "x", None)): q.write_text(t.replace(old, new)); e = "".join(c.frozen_errors(a)); expect(f"條件文字「{old}」改過：{e}", want in e if want else not e); q.write_text(t)
        q2 = a / c.RTL_MULTI / "README.md"; t2 = q2.read_text()
        for i, x in (("1", "#量測前"), ("2", "#第二版量測前"), ("3", "#第三版量測前")): q2.write_text(t2.replace(f"\n{i}\n", "\n8\n")); e = "".join(c.frozen_errors(a)); expect(f"README 第 {i} 節改過：{e}", x in e and e.count("SHA-256") == 1); q2.write_text(t2)
        f = a / c.FROZEN[3]; o = f.read_text(); f.write_text("".join(l for l in o.splitlines(keepends=True) if "project-plan.md#3.9" not in l)); expect("frozen3.sha256 少一項", "沒有 project-plan.md#3.9" in "".join(c.frozen_errors(a))); f.write_text(o)
        for n in (c.PREDICTIONS[1], c.PREDICTIONS[2], c.FROZEN[1], c.FROZEN[2], c.CAUSE): x = a / n; o2 = x.read_text(); x.write_text(o2 + " "); e = c.frozen_errors(a); expect(f"已經固定的 {n} 被改過 {e}", e[0] == f"{n} 的 SHA-256 和固定時不同" and (len(e) == 1 or n == c.PREDICTIONS[2] and "讀不到第二版公開的值" in e[1])); x.write_text(o2)
        # log 第一行要對得上
        c.frozen_state.cache_clear()
        commit, when, _ = c.push_state(a); sha = lambda n: c.sha(a / ".work/p5b" / n)
        h = dict(config=DP, case="B4", predictions_commit=commit, frozen=c.sha(f), rtl=sha("rtl/quad64_dp_n256.sha256"), elf=sha("elf/q64_cha/B.elf"), data=sha("cases/q64_cha/B.bin"), sim="cd" * 32, start_utc="2999-01-01T00:00:00+00:00")
        one = dict(config=ONE, case="T_64x64x64", rtl=sha("rtl/one64_dp_n256.sha256"), elf=sha("elf/o64/T_64x64x64.elf"), data=sha("cases/o64/T_64x64x64.bin"))
        look = lambda **k: "".join(c.check_frozen_header(dict(header={x: y for x, y in {**h, **k}.items() if y is not None}), k.get("config", h["config"]), k.get("case", h["case"]), a))
        expect(f"第一行都對 {look()} {look(**one)}", not look() and not look(**one))
        for what, k in (("1 個 64x64", one), ("4 個 64x64", {}), ("單 port", dict(config=SP, rtl=sha("rtl/quad64_sp_n256.sha256")))): expect(f"{what} 的模擬器不是固定的那一個：{look(**{**k, 'sim': 'ab' * 32})}", look(**{**k, "sim": "ab" * 32}) == "模擬器和固定時不同")
        for what, k, why in (("開始時間早於 commit", dict(start_utc="2020-01-01T00:00:00+00:00"), "早於"), ("第一行缺開始時間", dict(start_utc=None), "沒有開始時間"), ("開始時間不合格式", dict(start_utc="x"), "沒有開始時間"), ("缺預測的 commit", dict(predictions_commit=None), "commit"), ("缺 RTL", dict(rtl=None), "RTL"), ("缺固定清單的雜湊", dict(frozen=None), "不符"), ("沒有預測的 commit", dict(predictions_commit="-"), "commit"), ("frozen 的雜湊不同", dict(frozen="0"), "不符"), ("用第二版的清單", dict(frozen=c.sha(a / c.FROZEN[2])), "不符"), ("RTL 換過", dict(rtl="0"), "RTL"), ("ELF 換過", dict(elf="0"), "ELF"), ("資料換過", dict(data="0"), "資料"), ("用了 1 個陣列的 ELF", dict(elf=one["elf"]), "ELF"), ("用了第二版的 B", dict(elf=sha("elf/q64_pad/C.elf")), "ELF")): expect(what, why in look(**k))
        c.frozen_state.cache_clear(); write_predictions(a, 1002); expect(f"固定之後改過預測，已經量的 log 也不採計 {look()}", "SHA-256 和固定時不同" in look()); write_predictions(a, 1001)
        c.frozen_state.cache_clear(); expect("改回來就可以採計", not look()); c.frozen_state.cache_clear()
        for n in ("cases/o64_cha/B.out.bin", "cases/o64_pad/C.layout.json", "cases/q64/D2.layout.json", "cases/q64_cha/AS.bin", "elf/q64_cha/ASCHK.elf", "sim/one64_dp_n256_modal/sim.json", "sim/quad64_dp_n256_modal/sim.json", "sim/quad64_sp_n256_modal/sim.json"):
            x = a / ".work/p5b" / n; o = x.read_text(); x.write_text(o + " "); expect(f"固定之後 {n} 改過", c.frozen_errors(a) == [f".work/p5b/{n} 的 SHA-256 和固定時不同"]); x.write_text(o)
        for k in c.OTHER_PLACES:
            os.environ[k] = "/x"
            try: expect(f"設了 {k}，不可以採計", k in "".join(c.frozen_errors(a)))
            finally: del os.environ[k]
        # 固定的清單少任何一項、預測不完整，都不可以量
        want = {f"arch-explore/rtl-multi/{x}" for x in ("predictions.csv", "predictions2.csv", "predictions3.csv", "frozen.sha256", "frozen2.sha256", "cause_model.csv", "README.md#量測前已經看過的數字", "README.md#第二版量測前已經看過的數字", "README.md#第三版量測前已經看過的數字", "check.py", "run.py", "cases.py", "onnxim_rtl.py", "dma_monitor.sv", "sw/p5b.c")} | {"project-plan.md#3.6", "project-plan.md#3.7", "project-plan.md#3.9"} \
            | {f".work/p5b/{x}" for x in (*(f"{k}/{n}{s}" for n in ("one64_dp_n256", "quad64_dp_n256", "quad64_sp_n256") for k, s in (("rtl", ".sha256"), ("sim", "_modal/sim.json"))), *(f"elf/{x}.elf" for x in ("o64_cha/B", "o64_pad/C", "o64/A", "o64/ACHK", "q64_cha/B", "q64_cha/AS", "q64_cha/ASCHK", "q64_pad/C", "q64/A", "q64/ACHK", "q64/D2", "q64/D0", "o64/T_1x256x256")), "cases/o64_cha/B.layout.json", "cases/o64_pad/C.out.bin", "cases/q64_cha/B.bin", "cases/q64_cha/AS.out.bin")}
        expect(f"第三版一定要固定的項目，另外寫一份 {want - set(c.must_freeze())}", want <= set(c.must_freeze()))
        for n in c.must_freeze(): freeze(a, skip=n); e = c.frozen_errors(a); expect(f"固定的清單少了 {n}", e == [f"frozen3.sha256 沒有 {n}"])
        for what, f in (("只有標題列", lambda: p.write_text("config,case,memory,model_cycles,supply_bytes_per_cycle\n")), ("空的檔案", lambda: p.write_text("")), ("欄位不對", lambda: p.write_text("a,b\n1,2\n")), ("少了 4 個陣列的 D1", lambda: write_predictions(a, skip=(DP, "D1", "m2"))),
                        ("少了 A1 的 HBM2", lambda: write_predictions(a, skip=(ONE, "A1", "m2"))), ("少了 AS", lambda: write_predictions(a, skip=(DP, "AS", "m2"))), ("少了 D0 那一列", lambda: write_predictions(a, skip=(DP, "D0", "m2"))), ("D2 是空的", lambda: write_predictions(a, D2="")), ("B1 是 0", lambda: write_predictions(a, B1=0)), ("C4 不是數字", lambda: write_predictions(a, C4="x"))):
            f(); freeze(a); e = c.frozen_errors(a); expect(f"預測{what}，雜湊相符也不可以量 {e}", len(e) == 1 and e[0].startswith("predictions3.csv"))
        for what, new in (("第一版的 B1", "one64_dp,B1,m2,33000,"), ("第二版的 B4", "quad64_dp_n256,B4,m2,99999,"), ("沒有這個點", f"{ONE},B4,m2,33000,"), ("16x16 的點", "quad16_dp_n256_cha,B1,m2,33000,")):
            write_predictions(a); p.write_text(p.read_text() + new + "\n"); freeze(a); e = c.frozen_errors(a); expect(f"第三版的預測檔多了{what}，雜湊相符也不可以量 {e}", len(e) == 1 and "有不該有的點" in e[0])
        # D23：B1、B4 的比較對象要是第二版公開的值，其餘的點也要和第二版相同。雜湊相符也要擋下
        write_predictions(a); o = p.read_text(); q3 = a / c.PREDICTIONS[2]; o2 = q3.read_text()
        for what, f, word in (("B1 換成新位址的 ONNXim", lambda: write_predictions(a, B1=2000), f"{ONE} B1 m2 的 model_cycles 是 2000，第二版公開的是 1000"), ("B4 換成新位址的 ONNXim", lambda: write_predictions(a, B4=2000), f"{DP} B4 m2 的 model_cycles 是 2000"), ("B4 多 1 cycle", lambda: write_predictions(a, B4=1001), "第二版的值（D23）"), ("B4 少 1 cycle", lambda: write_predictions(a, B4=999), "第二版的值（D23）"),
                              ("C4 多 1 cycle", lambda: write_predictions(a, C4=1001), f"{DP} C4 m2"), ("T 多 1 cycle", lambda: write_predictions(a, T_64x64x64=1001), "T_64x64x64"), ("A 的供應改低", lambda: p.write_text(o.replace("64.00", "50.00", 1)), "supply_bytes_per_cycle"), ("來源寫成 onnxim", lambda: write_predictions(a, source="onnxim"), "來源要寫 predictions2"), ("沒有只列出的值", lambda: write_predictions(a, ""), "而且要列出"),
                              ("沒有改位址的 C1 多了只列出的值", lambda: p.write_text("".join(l.rstrip("\n").removesuffix(",,,") + ",5,5,5\n" if ",C1," in l else l for l in o.splitlines(keepends=True))), "不該有只列出的值"), ("第二版的檔案跟著一起換", lambda: (write_predictions(a, B4=2000), q3.write_text(o2.replace(f"{c.rtl_of(DP)},B4,m2,1000", f"{c.rtl_of(DP)},B4,m2,3000"))), "第二版公開的是 3000"), ("第二版的檔案沒有 B4", lambda: (write_predictions(a), q3.write_text("".join(l for l in o2.splitlines(keepends=True) if ",B4," not in l))), "第二版公開的是 None")):
            f(); freeze(a); e = c.frozen_errors(a); expect(f"比較對象，{what} {e}", len(e) == 1 and e[0].startswith("predictions3.csv 的比較對象不對") and word in e[0]); q3.write_text(o2)
        write_predictions(a, 9); freeze(a); expect("只列出的值不同，不影響可不可以量", not c.frozen_errors(a))
        write_predictions(a); freeze(a); expect("預測與清單都完整", not c.frozen_errors(a)); git("commit", "-qam", "5"); git("push", "-q", "origin", "main")
        # gate()：每一關都真的有問
        import run
        keep = c.choice_errors, c.step3_errors, c.func_errors, c.negative_errors; shutil.rmtree(c.RUNS, ignore_errors=True)
        def refused(conf, stage="measure"):
            try: run.gate(conf, stage, a); return ""
            except run.Refused as x: return str(x)
        for v, word in ((1, "第一版"), (2, "第二版")):
            for x in OLD_64[v]: expect(f"{word}的 {x} 已經結束，什麼都不可以 {refused(x)}", all(f"{word}的設定，已經結束" in refused(x, stage) for stage in ("build", "func", "measure")))
        for x in c.NAMES[3].values(): expect(f"{x} 不可以編譯", "不另外編譯" in refused(x, "build"))
        c.choice_errors.cache_clear(); expect(f"預測都固定並 push，步驟 1 還沒有做完 {refused(ONE, 'func')}", all("步驟 1 還沒有通過" in refused(x, stage) for x in c.NAMES[3].values() for stage in ("func", "measure"))); c.choice_errors.cache_clear()
        c.choice_errors = lambda root: []
        expect(f"步驟 1 做完：1 個 64x64 可以做功能測試，還不可以量 {refused(ONE)}", not refused(ONE, "func") and f"{ONE} 的功能測試還沒有全部 PASS" in refused(ONE) and "14/14" in refused(ONE))
        big = [(conf, stage) for conf in (DP, SP) for stage in ("func", "measure")]; every = [(ONE, "func"), (ONE, "measure"), *big]
        for x in big: expect(f"{x}：步驟 3 沒有結果，不可以做 {refused(*x)}", "步驟 3 還沒有通過" in refused(*x))
        def after(step3=(), func=(), choice=(), negative=()):
            """每一關換成指定的結果，看 gate() 有沒有真的問它。回傳准許的。"""
            c.step3_errors, c.func_errors, c.choice_errors, c.negative_errors = lambda root: list(step3), lambda conf: list(func), lambda root: list(choice), lambda part, root: list(negative)
            try: return [x for x in every if not refused(*x)]
            finally: _, c.step3_errors, c.func_errors, c.negative_errors = keep; c.choice_errors = lambda root: []
        expect("全部通過", after() == every); expect("候選沒有照規則選，什麼都不可以", after(choice=["沒過"]) == []); expect("步驟 3 沒過，4 個 64x64 什麼都不可以", after(step3=["沒過"]) == every[:2])
        expect("功能測試還沒有全過，都不可以量", after(func=["沒過"]) == [x for x in every if x[1] == "func"]); expect("4 個 64x64 的 negative test 還沒有做，不可以量它", after(negative=["沒過"]) == [x for x in every if x == (ONE, "measure") or x[1] == "func"])
        # 固定清單裡的程式沒有公開，或公開的是別的內容，都不可以做
        now = lambda: refused(ONE, "func"); push = lambda m, *add: (git(*(add or ("add", "-u"))), git("commit", "-qm", m), git("push", "-q", "origin", "main"))
        n = "arch-explore/rtl-multi/run.py"; o = (a / n).read_text()
        push("a", "rm", "-q", "--cached", n); expect(f"公開的 commit 少了一個程式 {now()}", "遠端的 main 沒有固定的那一份 " + n in now())
        (a / n).write_text("別的"); push("b", "add", n); (a / n).write_text(o); expect("公開的程式和固定的不同", "遠端的 main 沒有固定的那一份 " + n in now())
        git("add", n); git("commit", "-qm", "c"); expect("補上了，還沒 push", "遠端的 main 沒有" in now()); git("push", "-q", "origin", "main"); expect(f"補上並 push 之後可以 {now()}", not now())
        q.write_text(t.replace("改位址", "放寬")); push("d"); q.write_text(t); expect("公開的條件文字和固定的不同", "project-plan.md#3.9" in now()); push("e")
        n = c.FROZEN[2]; o = (a / n).read_text(); (a / n).write_text(o + "x"); push("f"); (a / n).write_text(o); expect("公開的第二版清單和固定的不同", n in now()); push("g"); expect(f"改回來就可以 {now()}", not now())
        for k in c.OTHER_PLACES:
            os.environ[k] = "/x"
            try: expect(f"設了 {k}：64x64 都不可以，16x16 不受影響", all(k in refused(*x) for x in every) and not refused("quad16_dp") and not refused("quad16_dp_n256_cha"))
            finally: del os.environ[k]
        for what, f in (("預測改過", lambda: write_predictions(a, 1001)), ("固定的清單少一項", lambda: freeze(a, skip=c.PREDICTIONS[3])), ("重新固定，還沒 commit", lambda: (write_predictions(a, 1001), freeze(a))), ("重新固定，還沒 push", lambda: git("commit", "-qam", "6"))):
            f(); expect(f"{what}：後面幾關就算通過也不可以", after() == []); what == "固定的清單少一項" and (write_predictions(a), freeze(a))
        git("push", "-q", "origin", "main"); expect("push 之後就可以", after() == every)
        c.choice_errors = keep[0]


def test_reuse():
    """沒有改位址的案例沿用第二版的功能測試：RTL、ELF、資料、模擬器都要相同；B 與 AS 一定要自己做。"""
    NEW, OLD = c.NAMES[3]["one"], c.NAMES[2]["one"]; shutil.rmtree(c.RUNS, ignore_errors=True); shutil.rmtree(c.runs_of(NEW), ignore_errors=True)
    for conf in (OLD, NEW):
        for b in dict.fromkeys(c.split_case(x)[0] for x in c.FUNC_1): files(conf, b)
    def func(conf, cases):
        for m in c.FUNC_MEMORIES:
            for case in cases:
                if case[0] != "T": fake(conf, case, m, "func")
                else: x = fake_t(conf, case, "func"); m == "m2" and to_m2(x)
    func(OLD, c.FUNC_1); why = lambda: "".join(c.func_errors(NEW)); expect(f"只有第二版的：新的 B 還沒有做 {why()}", "2/14" in why() and c.stem(NEW, "B1", "m1_l50", 1) in why())
    func(NEW, ["B1"]); expect(f"新的 B 做完，其餘沿用 {why()}", not why())
    x = c.runs_of(NEW) / "func" / f"{c.stem(NEW, 'B1', 'm2', 1)}.log"; o = x.read_text(); x.write_text(o.replace("rc=0", "rc=1")); expect("新的 B 沒過，第二版的 B 過了也不算", "1/14" in why()); x.write_text(o)
    x.unlink(); new, old = c.files_of(NEW, "B"), c.files_of(OLD, "B"); keep = {k: new[k].read_bytes() for k in ("elf", "data")}
    for k in keep: shutil.copy(old[k], new[k])
    expect("就算新的 B 的 ELF 與資料和第二版相同，也要自己做過功能測試", "1/14" in why() and c.stem(NEW, "B1", "m2", 1) in why() or "2/14" in why())
    for k, v in keep.items(): new[k].write_bytes(v)
    x.write_text(o); expect("B 改回來", not why())
    x = c.RUNS / "func" / f"{c.stem(OLD, 'C1', 'm2', 1)}.log"; o = x.read_text()
    for k in ("rtl", "elf", "data", "sim"): x.write_text(re.sub(rf" {k}=\w+", f" {k}=00", o, count=1)); expect(f"第二版的 C1 用的 {k} 不同，不沿用", "1/14" in why() and c.stem(NEW, "C1", "m2", 1) in why())
    x.write_text(o.replace("rc=0", "rc=1")); expect("第二版的 C1 沒過，不沿用", "1/14" in why()); x.unlink(); expect("第二版的 C1 沒有做，不沿用", "1/14" in why())
    func(NEW, ["C1"]); expect("第三版自己做 C1 就可以", not why()); x.write_text(o)
    [q.unlink() for q in (c.runs_of(NEW) / "func").glob("*_C1_*")]; expect("改回來又可以沿用", not why())
    s = c.W / f"sim/{OLD}_modal/sim.json"; o = s.read_text(); s.write_text(json.dumps(dict(sim_sha256="ee" * 32))); expect("模擬器換過，全部都不沿用", "14/14" in why()); s.write_text(o)
    e = c.files_of(NEW, "A")["elf"]; o = e.read_text(); e.write_text("換過"); expect("A 的 ELF 換過，A1 不沿用", "2/14" in why() and "_A1_" in why()); e.write_text(o)
    keep = c.files_of; c.files_of = lambda conf, b: {**keep(conf, b), **({"elf": keep(conf, "B")["elf"]} if (conf, b) == (NEW, "C") else {})}
    try: expect("第三版的 C 換成別的 ELF，第二版的 C 沒有變，也不沿用", "2/14" in why() and "_C1_" in why())
    finally: c.files_of = keep
    shutil.rmtree(c.RUNS); shutil.rmtree(c.runs_of(NEW))


def to_m2(p):
    """由 T 在固定延遲 50 的功能測試 log 做出 HBM2 的。"""
    q = p.with_name(p.name.replace("m1_l50", "m2")); mem = c.sha(c.HBM2_YAML)[:12]; shutil.copy(f"{p}.log", f"{q}.log")
    for a, b in (("memory=m1_l50", "memory=m2"), ("mem_model=m1 mem_latency=50", "mem_model=m2 mem_latency=-"), ("model=m1 latency=50", "model=m2 latency=-"), ("config_sha256=-", f"config_sha256={mem}")): sub(q, ".log", a, b)


def small_steps(ch="cha"):
    """§3.9 步驟 1 的編造結果：4 個 16x16 的兩種候選、找原因的模型、negative test。乙慢 5%，所以該選甲。"""
    for x in c.CANDIDATES:
        for k in dict.fromkeys(c.split_case(y)[0] for y in c.FUNC_16["cha"]): files(f"quad16_dp_n256_{x}", k)
    for x, cases in c.FUNC_16.items():
        for k in c.FUNC_16["cha"][4:]: shutil.copy(c.files_of("quad16_dp_n256_cha", k)["elf"], c.files_of("quad16_dp_n256_chb", k)["elf"])
        for case in cases:
            for m in c.FUNC_MEMORIES: fake(f"quad16_dp_n256_{x}", case, m, "func")
        fake(f"quad16_dp_n256_{x}", "B4", "m2")


def test_steps():
    """整個流程照順序走一遍：在假的 repo（含遠端）放一份真的程式，結果全部是編造的，用命令列問 run.py gate、build_rtl.sh、check.py。不執行任何模擬。
    第一版停在 B1；第二版的 4 個陣列沒有達到；第三版：選候選 → 固定 → push → 1 個 64x64 的新 B 的功能測試 → 步驟 3 → 新 B 的功能測試與 negative test → 步驟 4 → 換算，每一步都先確認還沒做到時會被拒絕。"""
    keep, real = (c.W, c.RUNS, FROZEN_HEAD[:]), c.ROOT; ONE, DP, SP = c.NAMES[3].values(); ONE2, DP2, SP2 = c.NAMES[2].values()
    with tempfile.TemporaryDirectory() as d:
        a, git = repo(Path(d)); r = a / "arch-explore/rtl-multi"; w = a / ".work/p5b"
        for f in c.HERE.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".sh", ".scala", ".sv", ".v", ".c", ".cc", ".S", ".ld", ".patch", ".txt") or f.name in ("fit.csv", "fit_ops.csv"): (r / f.relative_to(c.HERE)).parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, r / f.relative_to(c.HERE))
        def choose(x): (r / "check.py").write_text(re.sub(r"^CANDIDATE = \S+", f"CANDIDATE = {x!r}", (r / "check.py").read_text(), count=1, flags=re.M))
        choose("cha")
        for n in ("arch-explore/rtl-scale/matmul_measurements.csv", "arch-explore/gemmini/env.sh", str(c.HBM2_YAML.relative_to(real))): (a / n).parent.mkdir(parents=True, exist_ok=True); shutil.copy(real / n, a / n)
        py = a / ".work/p4d/onnxim/venv/bin/python"; py.parent.mkdir(parents=True); py.write_text(f'#!/bin/bash\nexec {sys.executable} "$@"\n'); py.chmod(0o755); (a / ".gitignore").write_text(".work/\n")
        c.W, c.RUNS = w, w / "runs"; new_runs = w / "runs-v3"
        def cli(*x): p = subprocess.run([str(v) for v in x], cwd=a, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
        gate = lambda conf, stage: cli(py, r / "run.py", "gate", conf, stage)
        def says(what, got, ok, *words): expect(f"流程：{what} {got[1][-300:]}", (got[0] == 0) == ok and all(x in got[1] for x in words))
        def negative(*parts): c.write_csv(r / "negative_tests.csv", [dict(injected=f"{'（對照組）' if i < 2 else ''}{c.NEGATIVE[x]}{i}", **{k: "PASS" if i < 2 else "FAIL" for k in ("expected", "checker")}, as_expected="yes") for x in parts for i in range(9)], ["injected", "expected", "checker", "as_expected", "reason"])
        try:
            one, four = ("A", "B", "C", "ACHK", *c.STEP4_T, *c.STEP4_T_MORE), ("ACHK", "A", "B", "C", "D2", "D1", "D0")
            for conf, bases in ((ONE2, one), (ONE, one), (DP2, four), (SP2, four), (DP, (*four, "AS", "ASCHK")), (SP, four), ("one64_dp", ("A", "B", "C", *c.STEP4_T))):
                for k in bases: files(conf, k)
            mem = w / "memlib/mac/memory.sha256"; mem.parent.mkdir(parents=True); mem.write_text("m\n")
            for x in ("one64_dp", ONE2, DP2, SP2):                     # 64x64 只有 Modal 編的那一份
                (w / f"sim/{x}_modal/sim.json").write_text(json.dumps(dict(sim_sha256="cd" * 32, rtl_sha256=c.sha(w / f"rtl/{x}.sha256"), monitor_sha256=c.sha(r / "dma_monitor.sv"), memory_sha256="m")))
            # 先試做一次，由編造的結果決定編造的預測：模型值等於量到的，D1 比 D2 慢；A4 在 HBM2 有一個陣列不到 57.6，前兩版以外都一樣
            slow = {("D1", "m2"): dict(gap=4), ("D0", "m2"): dict(gap=4), ("A4", "m2"): dict(slow={2: 1.2})}; p5a = c.p5a_reference(64)
            took = {x: c.check_run(fake(ONE if x in ("B1", "C1") else DP, x, "m2", **slow.get((x, "m2"), {})))["meas"]["cycles"] for x in ("B1", "C1", "B4", "C4", "D2", "D1")}; shutil.rmtree(new_runs)
            def one64(conf, **k):
                for case, m in c.POINTS_64[conf]:
                    if case[0] == "T": v = p5a[case] + k.get(case, 0); fake_t(conf, case, cycles=(v + 9, v, v, v))
                    else: fake(conf, case, m, **k.get(case, {}))
                v = p5a["T_128x128x128"]; fake_t(conf, "T_128x128x128", cycles=(v + 9, v, v, v), run=2)
            def four64(conf, **k):
                points = [(x, m, 1) for x, m in c.POINTS_64[conf]] + [(x, m, 2) for x, m in c.TWICE[conf]] if "_dp" in conf else [(x, "m2", 1) for x in c.WORK_4]
                for case, m, n in points: fake(conf, case, m, run=n, **{**slow.get((case, m), {}), **k.get(case, {}), **k.get("every", {})})
            def func(conf, cases):
                for m in c.FUNC_MEMORIES:
                    for case in cases:
                        if case[0] != "T": fake(conf, case, m, "func")
                        else: x = fake_t(conf, case, "func"); m == "m2" and to_m2(x)
            def judge(func=False): func and cli(py, r / "check.py", "functional"); m = cli(py, r / "check.py", "measure"); j = cli(py, r / "check.py", "judge"); return j[0], (m[1] if m[0] else "") + j[1]
            def head(v): FROZEN_HEAD[:] = [git("log", "-1", "--format=%H", "--", c.FROZEN[v]).strip(), c.sha(a / c.FROZEN[v]), "2999-01-01T00:00:00+00:00"]
            # 第一版、第二版：照順序固定、commit、量測
            first = c.check_run(fake("one64_dp", "B1", "m2"))["meas"]["cycles"]; shutil.rmtree(c.RUNS); freeze_old(a, 1, prediction_rows(1, **dict.fromkeys(took, first))); git("add", "-A"); git("commit", "-qm", "0"); head(1); one64("one64_dp", B1=dict(gap=1.5))
            FIRST, SECOND, THIRD = "第一版（N = 128，A 連續存放）結論（stop_step4）", "第二版（N = 256，B、C 的 A 每列多留 64 bytes）結論（not_met）", "第三版（N = 256，decode 的資料分用記憶體通道）"
            freeze_old(a, 2, prediction_rows(2, **took), [(ONE2, "ACHK"), *((conf, k) for conf in (DP2, SP2) for k in four)]); git("add", "-A"); git("commit", "-qm", "1"); head(2)
            func(ONE2, c.FUNC_1); func(DP2, c.FUNC_4[DP2]); func(SP2, c.FUNC_4[SP2]); one64(ONE2); four64(DP2, B4=dict(gap=1.5)); four64(SP2, every=dict(gap=1.3)); two = judge(True)
            says("第二版沒有達到，結束碼不是 0", two, False, FIRST, SECOND, "沒過  4 A4 m2", "沒過  5 B4"); tables = {n: (r / n).read_text() for n in ("functional.csv", "measurements.csv", "supply.csv", "overall.csv")}; second = [l for l in two[1].splitlines() if not l.startswith(("functional", "measurements", "supply", "overall"))]
            # 第三版的步驟 1、2
            FROZEN_HEAD[:] = ["-", "-", "2026-12-26T00:00:00+00:00"]; small_steps(); negative("cha"); cause = lambda b: (a / c.CAUSE).write_text("candidate,case,start,cycles\n" + "".join(f"{x},{k},{s},{n}\n" for x, n in (("cha", 1000), ("chb", b)) for k in ("B1", "B4") for s in c.STARTS)); cause(1050)
            says("甲：check.py choice", cli(py, r / "check.py", "choice"), True, "該選 cha"); says("還沒有固定預測，不可以做 1 個 64x64 的功能測試", gate(ONE, "func"), False, "還沒有固定預測")
            write_predictions(a, **{**took, "B4": 2000}); freeze(a); says("B4 的比較對象換成新位址的 ONNXim，不可以做", gate(ONE, "func"), False, "比較對象不對", "D23")
            write_predictions(a, **took); freeze(a); git("add", "-A"); git("commit", "-qm", "2"); says("還沒有 push，1 個 64x64 不可以做功能測試", gate(ONE, "func"), False, "拒絕"); git("push", "-q", "origin", "main"); head(3)
            says("push 之後可以做功能測試", gate(ONE, "func"), True); says("還不可以量：新的 B 沒有功能測試，其餘沿用第二版的", gate(ONE, "measure"), False, "2/14", "_B1_")
            says("build_rtl.sh 不接受第三版的名稱", cli("bash", r / "build_rtl.sh", ONE, "sim"), False); says("第二版的不可以重編", cli("bash", r / "build_rtl.sh", DP2, "sim"), False, "已經結束"); says("第二版不可以量", gate(ONE2, "measure"), False, "已經結束")
            func(ONE, ["B1"]); says("新的 B 通過，1 個 64x64 可以量", gate(ONE, "measure"), True); says("步驟 3 還沒有結果，4 個 64x64 不可以做功能測試", gate(DP, "func"), False, "步驟 3 還沒有通過")
            x = w / "runs/func" / f"{c.stem(ONE2, 'C1', 'm2', 1)}.log"; o = x.read_text(); s = w / f"sim/{ONE2}/sim.json"; s.parent.mkdir(exist_ok=True); s.write_text(json.dumps(dict(sim_sha256="ef" * 32))); x.write_text(o.replace("sim=" + "cd" * 32, "sim=" + "ef" * 32))
            says("第二版的 C1 功能測試用了 Mac 編的另一個模擬器，不沿用", gate(ONE, "measure"), False, "1/14", "_C1_"); x.write_text(o); s.unlink()
            # 步驟 3
            one64(ONE, B1=dict(gap=1.5)); says("B1 沒過，不可以做 4 個 64x64", gate(DP, "func"), False, "步驟 3 還沒有通過", "3 B1")
            one64(ONE, C1=dict(gap=1.01)); says("C1 還在 10% 以內，但和第二版不同：停下來查", judge(True), False, THIRD + "結論（check_first）", f"{ONE} C1 m2"); says("C1 和第二版不同，不可以做 4 個 64x64", gate(DP, "func"), False, "步驟 3 還沒有通過", "C1 m2 的 cycles")
            one64(ONE); f = new_runs / "measure" / c.stem(ONE, "A1", "m1_l200", 1); [x.unlink() for x in f.parent.glob(f"{f.name}.*")]; says("少了只列出的 A1，不可以做步驟 4", gate(SP, "func"), False, f.name)
            one64(ONE); out = judge(); says("步驟 3 通過：前兩版的結論不變，結束碼只看第三版", out, True, FIRST, SECOND, THIRD + "結論（step4）", "和第二版完全相同（8 點）", "找原因的模型預測 B1：開始時間 rtl1 是 1000（量到的", "用新位址預測 B1：2000（量到的差", f"模型 {took['B1']}（第二版公開的值，D23）")
            expect("流程：加上第三版之後，前兩版印出來的每一行都不變", [l for l in second if l not in out[1].splitlines()] == [])
            for n, o in tables.items():
                lines, was = (r / n).read_text().splitlines(), o.splitlines(); expect(f"流程：{n} 舊的列原樣保留、順序不變，新的接在後面", lines[:len(was)] == was and (n == "overall.csv" or len(lines) > len(was)))
            x = w / "elf/o64_pad/B.elf"; o = x.read_text(); x.write_text("換過"); says("只有第二版用的 B 的 ELF 換過：第二版的 log 不採計，要發現，結束碼是失敗", cli(py, r / "check.py", "judge"), False, "處不同"); says("重寫 CSV 也一樣", judge(True), False, "第二版的 64x64 有 1 個 log 不採計", THIRD + "結論（step4）"); x.write_text(o)
            # 步驟 4
            for conf in (DP, SP): says(f"{conf} 可以做功能測試", gate(conf, "func"), True); says(f"{conf} 還不可以量", gate(conf, "measure"), False, "功能測試還沒有全部 PASS", "/" + str(2 * len(c.FUNC_4[conf])))
            func(DP, ["B4"]); says("少了只列出的 AS，也不可以量", gate(DP, "measure"), False, "4/18", "_AS_"); func(DP, ["AS", "ASCHK"]); says("功能測試都過了，negative test 還沒有做", gate(DP, "measure"), False, "4 個 64x64，第三版", "negative test 還沒有做完"); negative("cha", "quad64"); says("都做完就可以量", gate(DP, "measure"), True)
            says("單 port 的新 B 還沒有做", gate(SP, "measure"), False, "2/8"); func(SP, ["B4"]); says("單 port 也可以量", gate(SP, "measure"), True)
            four64(DP); four64(SP, every=dict(gap=1.3)); out = judge(True)
            says("只有 A4（HBM2）沒過", out, True, THIRD + "結論（keep_except_a4）", "沒過  4 A4 m2", "前提是 decode 的資料照這種方式放", "只列出，不是條件 4", "和第二版完全相同（17 點）", SECOND, "換算成整體時間，sp（只列出）")
            expect("流程：第二版的 overall.csv 不變，第三版的另外放", (r / "overall.csv").read_text() == tables["overall.csv"] and [x["scratchpad"] for x in c.read_csv(r / "overall3.csv")] == ["dp", "sp"])
            expect("流程：量完 4 個 64x64，前兩版印出來的每一行都不變", [l for l in second if l not in out[1].splitlines()] == [])
            four64(DP, B4=dict(rest=(90000,) * 3)); says("換一次運算的代價很大，合起來超過 1.10", judge(), False, THIRD + "結論（ask_user）", "由使用者重新決定")
            four64(DP, A4=dict(slow={})); says("A4 這次卻都到 57.6：和第二版不同，不可以當成通過", judge(), False, THIRD + "結論（check_first）", "PASS  4 A4 m2")
            four64(DP); says("改選乙，不必重新固定就想量：清單對不上", (choose("chb"), gate(DP, "measure"))[1], False, "check.py 的 SHA-256 和固定時不同"); choose("cha"); cause(1000); says("固定之後改找原因的模型的預測", gate(ONE, "func"), False, "cause_model.csv 的 SHA-256")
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
    for conf in ("one64_dp_n256", "quad64_sp_n256", "quad64_dp_n256_ch"):
        left, gone, _ = store(conf); expect(f"{conf} 的輸出沒有 cycle 數：全部留著", not gone and set(left) == set(clean) and left[".log"].endswith("P5B-END rc=0\n"))
        for k, x in [*leaks.items(), *more]:
            left, gone, said = store(conf, **{k: x}); expect(f"{conf} 的 .{k} 有 cycle 數（{x[:40]!r}）：整份刪掉，也不印出來", gone and "已刪除" in said and not re.search("123|456|188|273", said))
    left, gone, _ = store(q, log=leaks["log"], rd=leaks["rd"]); expect("16x16 的功能測試有 cycle 數：留著找原因", not gone and "start=123" in left[".log"] and len(left) == 4)
    # 整個流程：模擬器真的印出 cycle 數時，one64_dp 只留下一份沒有內容的 log，而且判 FAIL；畫面上也沒有執行時間
    one, d = "one64_dp_n256_ch", c.W / "sim/one64_dp_n256"; files(one, "B"); d.mkdir(parents=True, exist_ok=True); (d / "sim").write_text('#!/bin/bash\necho "P5B rep=1 hart=0 start=123 issued=130 end=456 barrier=99"\n'); (d / "sim").chmod(0o755)
    (d / "sim.json").write_text(json.dumps(dict(sim_sha256=c.sha(d / "sim"), rtl_sha256=c.sha(c.W / "rtl/one64_dp_n256.sha256"), monitor_sha256=c.sha(c.HERE / "dma_monitor.sv"), memory_sha256="m")))
    ask = argparse.Namespace(runs=None, where="mac", inject=0, mem_inject=0, trace=False, force=True, j=1)
    keep = run.gate; run.gate = lambda conf, stage: ("-", "-")         # 什麼時候准做在 test_frozen()、test_steps() 測
    try:
        with contextlib.redirect_stdout(io.StringIO()) as said: run.run_all([(one, "B1", "m2", 1)], "func", ask)
    finally: run.gate = keep
    p = c.RUNS.with_name("runs-v3") / "func" / c.stem(one, "B1", "m2", 1); t = Path(f"{p}.log").read_text().splitlines()
    expect("one64_dp_n256_ch 的整個流程：有 cycle 數就整份刪掉", len(t) == 2 and t[1] == "P5B-END rc=97" and "結束碼是 97" in errors(p) and [x.name for x in p.parent.glob("one64*")] == [f"{p.name}.log"] and " 秒" not in said.getvalue() and "123" not in said.getvalue())
    expect("每一份清單的案例都放得進它的 SoC，也沒有重複", all(c.split_case(x[1])[1] <= c.config_of(x[0])["harts"] for s in run.LISTS for x in run.plan(s)) and all(len(set(run.plan(s))) == len(run.plan(s)) for s in run.LISTS))
    expect("功能測試的清單不會當成量測", {s for s in run.LISTS if run.stage_of(s) == "func"} == {"func", "small_v2", "step2", "step2_v2", "step5_func", "step5_v2_func", "q12_func", "q12_v2_func", "q12_small_func", "small_v3_func", "step3_v3_func", "step4_v3_func"})
    expect("第一版與第二版的清單只差設定的名稱", all([(x[0].replace("_n256", ""), *x[1:]) for x in run.plan(s.replace("step4", "step4_v2") if s.startswith("step4") else s.replace("_func", "_v2_func") if s.endswith("_func") else s + "_v2")] == run.plan(s) for s in run.FIRST) and all(c.version_of(x[0]) == 2 for s in run.SECOND for x in run.plan(s)) and all(c.version_of(x[0]) == 3 for s in run.THIRD for x in run.plan(s)) and all(c.version_of(x[0]) == 1 for s in run.FIRST for x in run.plan(s)))
    expect("第二版步驟 2：ACHK1、A1、B1、C1、三個 T，兩種記憶體", sorted(run.plan("step2_v2")) == sorted(("one64_dp_n256", a, m, 1) for a in ("ACHK1", "A1", "B1", "C1", "T_64x64x64", "T_128x128x128", "T_128x1024x64") for m in ("m1_l50", "m2")))
    expect("4 個 16x16、N = 256 的功能測試和 N = 128 雙 port 的案例相同", [x[1:] for x in run.plan("small_v2")] == [x[1:] for x in run.plan("func") if x[0] == q] and {x[0] for x in run.plan("small_v2")} == {"quad16_dp_n256"} and len(run.plan("small_v2")) == 26)
    expect("對照：B1、C1，HBM2", sorted(run.plan("step4_v2_compare")) == sorted((x, a, "m2", 1) for x in ("one64_dp_pad", "one64_dp_n256_nopad") for a in ("B1", "C1")))
    # 清單和 §3.6 的表相同，另外寫一份
    m1 = lambda *n: [f"m1_l{x}" for x in n]; got = lambda s: sorted(x[1:] for x in run.plan(s)); T64 = ("T_64x64x64", "T_128x128x128", "T_128x1024x64")
    expect("步驟 4：T、A1 的三種延遲與 HBM2、B1、C1，T 的一個重跑", got("step4_v2") == sorted([(t, "m1_l50", 1) for t in T64] + [("T_128x128x128", "m1_l50", 2)] + [("A1", m, 1) for m in (*m1(50, 100, 200), "m2")] + [("B1", "m2", 1), ("C1", "m2", 1)]) and {x[0] for x in run.plan("step4_v2")} == {"one64_dp_n256"})
    v = run.plan("step5_v2"); expect("步驟 5：雙 port 的 A4、B4、C4、D2、D1、D0，A4、B4、D2 用 HBM2 重跑；單 port 的 B4、C4、D2", sorted(x[1:] for x in v if x[0] == "quad64_dp_n256") == sorted([("A4", m, 1) for m in (*m1(50, 100), "m2")] + [(k, "m2", 1) for k in ("B4", "C4", "D2", "D1", "D0")] + [(k, "m2", 2) for k in ("A4", "B4", "D2")])
           and sorted(x[1:] for x in v if x[0] != "quad64_dp_n256") == [(k, "m2", 1) for k in ("B4", "C4", "D2")] and {x[0] for x in v} == {"quad64_dp_n256", "quad64_sp_n256"})
    # 第三版：和第二版步驟 4、5 的點相同，4 個陣列多一點 AS；功能測試只有新的位址
    three = lambda s, n: sorted((x[0].removesuffix("_ch"), *x[1:]) for x in run.plan(s) if x[1] != "AS" or n); expect("第三版步驟 3、4 的量測和第二版步驟 4、5 相同，只多 AS", three("step3_v3", 0) == sorted(run.plan("step4_v2")) and three("step4_v3", 0) == sorted(run.plan("step5_v2")) and [x for x in run.plan("step4_v3") if x[1] == "AS"] == [("quad64_dp_n256_ch", "AS", "m2", 1)] and [len(run.plan(s)) for s in ("step3_v3", "step4_v3")] == [10, 15])
    expect("第三版的功能測試：只有新的 B 與 AS", sorted(run.plan("step3_v3_func")) == [(one, "B1", m, 1) for m in ("m1_l50", "m2")] and sorted(run.plan("step4_v3_func")) == sorted([("quad64_dp_n256_ch", k, m, 1) for k in ("B4", "AS", "ASCHK") for m in ("m1_l50", "m2")] + [("quad64_sp_n256_ch", "B4", m, 1) for m in ("m1_l50", "m2")]))
    expect("4 個 16x16 的兩種候選：B4 都量，要量的都先有功能測試", {(f"quad16_dp_n256_{x}", "B4", "m2", 1) for x in c.CANDIDATES} <= set(run.plan("small_v3")) <= set(run.plan("small_v3_func")) and len(run.plan("small_v3_func")) == 24)
    expect("要量的案例都先有功能測試", all({(x[0], x[1], "m2") for x in run.plan(m)} <= {x[:3] for x in run.plan(f)} for f, m in (("step2_v2", "step4_v2"), ("step5_v2_func", "step5_v2"), ("q12_v2_func", "q12_v2"), ("q12_small_func", "q12_small"))) and {"D2", "D1", "D0"} <= {x[1] for x in run.plan("step5_v2_func")})
    expect("Q = 12 量 B4、C4、D2", [x[1:] for x in run.plan("q12_v2")] == [("B4", "m2", 1), ("C4", "m2", 1), ("D2", "m2", 1)]); expect("P5a 的 9 個形狀都有", {*c.STEP4_T, *c.STEP4_T_MORE} == set(c.p5a_reference(64)))
    with tempfile.TemporaryDirectory() as e:
        for what, f in (("植入錯誤不可以放進正式的目錄", lambda: go("func", inject=1)), ("功能測試不可以錄請求", lambda: go("func", trace=True)), ("1 個陣列的 SoC 要 4 個陣列工作", lambda: run.run_all([(one, "ACHK", "m2", 1)], "func", ask)), ("4 個 64x64 的功能測試", lambda: run.run_all([("quad64_dp_n256_ch", "B4", "m2", 1)], "func", ask)), ("第二版的功能測試", lambda: run.run_all([("one64_dp_n256", "B1", "m2", 1)], "func", ask)), ("第二版的量測", lambda: run.run_all([("quad64_dp_n256", "B4", "m2", 1)], "measure", ask)), ("第一版的功能測試", lambda: run.run_all([("one64_dp", "B1", "m2", 1)], "func", ask)), ("對照的功能測試", lambda: run.run_all([("one64_dp_pad", "B1", "m2", 1)], "func", ask)), ("Q = 12 和 Q = 6 一起跑", lambda: run.run_all([(q, "B4", "m2", 1), (f"{q}_q12", "B4", "m2", 1)], "func", ask)),
                        ("Q = 12 的結果放進正式的目錄", lambda: run.run_all([(f"{q}_q12", "B4", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "runs": c.RUNS}))), ("第三版的結果放進 runs/", lambda: run.run_all([("quad16_dp_n256_cha", "B4", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "runs": c.RUNS}))), ("第二版的結果放進 runs-v3/", lambda: run.run_all([("quad16_dp_n256", "B4", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "runs": c.RUNS.with_name("runs-v3")}))), ("第三版的植入錯誤放進 runs-v3/", lambda: run.run_all([("quad16_dp_n256_cha", "B4", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "inject": 1}))), ("第二、三版一起跑", lambda: run.run_all([("quad16_dp_n256", "B4", "m2", 1), ("quad16_dp_n256_cha", "B4", "m2", 1)], "func", ask)), ("清單是空的", lambda: run.run_all([], "func", ask)),
                        ("還沒有固定預測，1 個 64x64 的量測", lambda: run.gate(one, "measure", Path(e))), *((f"還沒有固定預測，{x} 的量測", lambda x=x: run.gate(x, "measure", Path(e))) for x in ("quad64_sp_n256_ch", "quad64_dp_n256_ch"))):
            try: f(); expect(f"{what} 要拒絕", False)
            except run.Refused: expect(f"{what} 要拒絕", True)
    # 同一個設定只問一次 gate
    files("one64_dp_n256", "B"); asked, keep = [], (run.gate, run.sim_of, run.modal_batch); run.gate, run.sim_of, run.modal_batch = lambda conf, stage: asked.append(conf) or ("-", "-"), lambda conf, where: (sim, "x"), lambda *a: None
    try: run.run_all([(q, "B4", "m1_l50", n) for n in (1, 2)] + [("one64_dp_n256", "B1", "m2", 1)], "func", argparse.Namespace(**{**vars(ask), "where": "modal", "runs": c.W / "asked"}))
    finally: run.gate, run.sim_of, run.modal_batch = keep
    expect(f"同一個設定只問一次 {asked}", sorted(asked) == sorted([q, "one64_dp_n256"]))
    # 模擬器是哪一份 monitor 編的
    now, first = c.sha(c.HERE / "dma_monitor.sv"), c.frozen_rows(c.ROOT, 1)[c.RTL_MULTI + "dma_monitor.sv"]
    def usable(conf, monitor):
        rtl = c.rtl_of(conf); f = c.W / f"sim/{rtl}_modal/sim.json"; files(conf, "B"); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(dict(sim_sha256="0", rtl_sha256=c.sha(c.W / f"rtl/{rtl}.sha256"), monitor_sha256=monitor, memory_sha256="m")))
        try: return run.sim_of(conf, "modal")[0].parent.name == f"{rtl}_modal"
        except SystemExit as e: return "monitor" not in str(e)
    for conf, old in (("one64_dp_pad", True), (q, True), ("quad16_dp_n256", False), ("one64_dp_n256", False), ("one64_dp_n256_nopad", False), ("quad64_dp_n256_ch", False), ("quad16_dp_n256_cha", False)): expect(f"{conf} {'可以' if old else '不可以'}用第一版固定時的 monitor 編的模擬器", usable(conf, first) == old)
    expect("N = 256 與 16x16 可以用現在的 monitor", all(usable(x, now) for x in (q, "quad16_dp_n256", "one64_dp_n256", "one64_dp_n256_nopad", "quad64_dp_n256_ch", "quad16_dp_n256_cha"))); expect("別的 monitor 都不可以", not any(usable(x, "0") for x in (q, "one64_dp_pad", "one64_dp_n256")))


TESTS = dict(steps=test_steps, frozen=test_frozen, runs=test_runs, choice=test_choice, run=test_run, old1=lambda: test_old(1), old2=lambda: test_old(2), reuse=test_reuse, pad=test_pad, supply=test_supply, names=test_names, tables=test_tables, conditions=test_conditions, overall=test_overall, compare=test_compare)


def one_test(name):
    """一組測試，在自己的行程與暫存目錄裡跑。選中的候選一律當成 cha，和 check.py 現在寫的無關。"""
    random.seed(1); keep = c.W, c.RUNS, c.CANDIDATE; del ROWS[:]
    with tempfile.TemporaryDirectory() as d:
        c.W, c.RUNS, c.CANDIDATE = Path(d), Path(d) / "runs", "cha"
        try:
            for b in ("B", "AI", "A", "D2", "T_32x32x32"): files("quad16_dp", b)
            TESTS[name]()
        finally: c.W, c.RUNS, c.CANDIDATE = keep
    return list(ROWS)


def main():
    """各組互不相依，同時跑兩組；慢的先開始。"""
    os.environ["P5B_JOBS"] = "1"                                        # 測試自己叫的 check.py 不再分行程
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool: rows = [x for r in pool.map(one_test, TESTS) for x in r]
    bad = [w for w, ok in rows if not ok]
    print(f"{'FAIL' if bad else 'PASS'}：{len(rows)} 項測試，{len(bad)} 項不符預期")
    return not bad
