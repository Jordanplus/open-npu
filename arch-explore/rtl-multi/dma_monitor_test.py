"""dma_monitor.sv 的單元測試：隨機產生每個 cycle 的訊號，由這裡另外算出應有的 .rd、.wr、.stall，和 monitor 寫的逐字比對。
  dma_monitor_test.py          全部測試，約 3 分鐘；要先有 quad16_dp、quad16_sp 的 Verilog（build_rtl.sh <短名> verilog）
negative test：在 monitor 裡植入 10 種錯誤，每一種都要被比對抓到；讀寫編號對不起來時 monitor 要自己停止。"""
import random, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
P5B = HERE.parents[1] / ".work/p5b"
OUT = P5B / "v2/hw/monitor_test"                                          # 第一版的在 rtl/monitor_test，不覆蓋
GEN = str(P5B / "soc/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.ArchExploreMultiQuad16{}Config/gen-collateral")
CYCLES, RESET, TILES = 1500, 8, 2                                         # 最後一個 .stall 區間不滿 256，也要寫出來
# 欄位與寬度，順序同 dma_monitor_test.sv 的 stim_t
FIELDS = [("ra_v", 1), ("ra_r", 1), ("ra_src", 8), ("ra_size", 4), ("ra_addr", 37), ("rd_v", 1), ("rd_r", 1), ("rd_src", 8), ("rd_size", 4),
          ("wa_v", 1), ("wa_r", 1), ("wa_src", 8), ("wa_size", 4), ("wa_addr", 37), ("wa_mask", 64), ("wa_data", 512), ("wd_v", 1), ("wd_r", 1), ("wd_src", 8),
          ("bank_rv", 4), ("bank_wv", 4), ("bank_rr", 4), ("computing", 1), ("reading", 1), ("writing", 1)]


def stimulus(seed, ids=256):
    """回傳 [cycle][tile] 的訊號值。沒有 valid 或沒有 ready 的 cycle，其他欄位是隨機值，monitor 不可以理會。ids 是 N，編號 0～N−1。"""
    r = random.Random(seed); out = [[] for _ in range(CYCLES)]
    for tile in range(TILES):
        rd, wr = {}, set()                                                # 在途的編號
        for t in range(CYCLES):
            s = {k: r.getrandbits(w) for k, w in FIELDS}
            busy = r.random() < 0.7
            for k in ("computing", "reading", "writing"): s[k] &= busy    # 約三成的 cycle 完全閒置
            if t < RESET:                                                 # reset 期間 valid 都亮著，不可以記錄；bank 的佇列要是空的
                s.update(bank_rv=0, bank_wv=0, bank_rr=15); out[t].append(s); continue
            s["ra_size"], s["wa_size"] = r.choice([(6, 6), (6, 4), (6, 0), (4, 5)])
            for v, src, live in (("ra_v", "ra_src", rd), ("wa_v", "wa_src", wr)):
                free = [i for i in range(ids) if i not in live]
                if free: s[src] = r.choice(free)
                else: s[v] = 0
            for v, src, live in (("rd_v", "rd_src", rd), ("wd_v", "wd_src", wr)):
                if live: s[src] = r.choice(sorted(live))                  # 不照順序回覆
                else: s[v] = 0
            if t % 500 < 200: s["rd_v"] = s["wd_v"] = 0                   # 有一段時間不回覆，讓在途筆數變多
            if s["rd_v"]: s["rd_size"] = rd[s["rd_src"]]
            if s["rd_v"] and s["rd_r"]: del rd[s["rd_src"]]
            if s["wd_v"] and s["wd_r"]: wr.remove(s["wd_src"])
            if s["ra_v"] and s["ra_r"]: rd[s["ra_src"]] = s["ra_size"]
            if s["wa_v"] and s["wa_r"]: wr.add(s["wa_src"])
            out[t].append(s)
    return out


def numbered():
    """讀寫各兩筆同時在途，編號 200 與 72（200 只留 7 bits 就是 72），先回覆 200；其他 cycle 都沒有請求。"""
    out = [[{k: 0 for k, _ in FIELDS} for _ in range(TILES)] for _ in range(CYCLES)]
    for i, src in enumerate((72, 200)):
        for s in out[RESET + i]: s.update(ra_v=1, ra_r=1, ra_src=src, ra_size=6, ra_addr=src << 6, wa_v=1, wa_r=1, wa_src=src, wa_size=6, wa_addr=src << 12, wa_mask=2 ** 64 - 1, wa_data=src)
    for i, src in enumerate((200, 72)):
        for s in out[RESET + 10 + i]: s.update(rd_v=1, rd_r=1, rd_src=src, rd_size=6, wd_v=1, wd_r=1, wd_src=src)
    return out


def expected(stim, single_port, measure):
    """由訊號值算出三個檔應有的行，每個 tile 分開（同一個 cycle 內兩個 tile 誰先寫不保證）。"""
    res = {}
    for tile in range(TILES):
        h = tile + 1; rd, wr, stall, live = [], [], [], {}; count, pending = [0] * 4, [0] * 4; acc = [0] * 5
        c = lambda x: str(x) if measure else "-"
        for t in range(RESET, CYCLES):
            s, n = stim[t][tile], t - RESET
            if s["rd_v"] and s["rd_r"]: t0, a, z = live.pop(s["rd_src"]); rd.append(f"{h} {c(t0)} {a:010x} {2 ** z} {c(n)}")
            if s["ra_v"] and s["ra_r"]: live[s["ra_src"]] = (n, s["ra_addr"], s["ra_size"])
            if s["wd_v"] and s["wd_r"]: wr.append(f"{h} ack {c(n)}")
            if s["wa_v"] and s["wa_r"]: wr.append(f"{h} {c(n)} {s['wa_addr']:010x} {s['wa_mask']:016x} {s['wa_data']:0128x}")
            for b in range(4):                                            # 讀出的佇列只有一格；上個 cycle 讀的資料這個 cycle 才到
                have = count[b] + pending[b]; left = have - (1 if have and s["bank_rr"] >> b & 1 else 0)
                want, write = s["bank_rv"] >> b & 1, s["bank_wv"] >> b & 1
                stop = single_port and write
                if want and left == 0 and stop: acc[b] += 1
                pending[b] = int(want and left == 0 and not stop); count[b] = left
            acc[4] += not (s["computing"] or s["reading"] or s["writing"])
            if n % 256 == 255 or t == CYCLES - 1: stall.append(f"{h} {n >> 8} " + " ".join(map(str, acc))); acc = [0] * 5
        res[h] = {"rd": rd, "wr": wr, "stall": stall if measure else None}
    return res


def build(name, port, monitor, src_bits=8):
    d = OUT / name; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    g = Path(GEN.format(port)); (d / "dma_monitor.sv").write_text(monitor)
    top = next(g.glob("*.top.mems.v")).read_text()
    (d / "mem_ext.v").write_text("".join(re.search(rf"^module {m}\(.*?^endmodule\n", top, re.S | re.M)[0] for m in ["mem_ext", *sorted(set(re.findall(r"^  (split_mem_ext\w*) ", top, re.M)))]))
    cmd = ["verilator", "--binary", "--timing", "-Wno-fatal", "-j", "2", "--top-module", "monitor_test", f"+define+CYCLES={CYCLES}", f"+define+SRC_BITS={src_bits}", "-Mdir", str(d / "obj"), "-o", str(d / "sim"),
           str(d / "dma_monitor.sv"), str(HERE / "dma_monitor_test.sv"), str(g / "ScratchpadBank.sv"), str(g / "mem.sv"), str(d / "mem_ext.v"), str(g / "Queue1_ScratchpadReadResp.sv")]
    p = subprocess.run(cmd, capture_output=True, text=True); (d / "build.log").write_text(p.stdout + p.stderr)
    if p.returncode: sys.exit(f"{name} 編譯失敗：{d / 'build.log'}")
    if not name.startswith("bug") and (w := re.findall(r"^%Warning.*dma_monitor\.sv.*", p.stdout + p.stderr, re.M)): sys.exit(f"{name}：monitor 有 Verilator 警告：{w[0]}")
    return d


def write_stim(path, stim):
    def pack(s):
        v = 0
        for k, w in FIELDS: v = v << w | s[k]
        return v
    width = sum(w for _, w in FIELDS)
    path.write_text("".join(f"{sum(pack(s) << (width * i) for i, s in enumerate(row)):0{(width * TILES + 3) // 4}x}\n" for row in stim))


def run(d, stim_file, *args):
    for f in d.glob("out.*"): f.unlink()
    return subprocess.run([str(d / "sim"), f"+stim={stim_file}", *args], capture_output=True, text=True, timeout=300, cwd=d)


def compare(d, want):
    """回傳第一個不同的地方；完全相同時回傳 None。"""
    for ext in ("rd", "wr", "stall"):
        f = d / f"out.{ext}"
        if want[1][ext] is None:
            if f.exists(): return f"不該有 .{ext}"
            continue
        if not f.exists(): return f"沒有 .{ext}"
        lines = f.read_text().splitlines()
        if sum(len(w[ext]) for w in want.values()) != len(lines): return f".{ext} 有 {len(lines)} 行"
        for h, w in want.items():
            got = [x for x in lines if x.split()[0] == str(h)]
            if got != w[ext]: return f".{ext} 陣列 {h} 不同：" + next((f"{a[:60]} ≠ {b[:60]}" for a, b in zip(got, w[ext]) if a != b), "行數")


# 植入的錯誤：名稱、原文、改成。原文找不到就停止，monitor 改寫時這裡也要跟著改
BUGS = [("讀取的位址依編號的最低 7 bits 存放", "rd_addr[rd_a_source] = rd_a_addr;", "rd_addr[rd_a_source[6:0]] = rd_a_addr;"),
        ("位址截成 32 bits", "rd_addr[rd_a_source] = rd_a_addr;", "rd_addr[rd_a_source] = 37'(rd_a_addr[31:0]);"),
        ("寫入位址少了別名的 bit", "stamp(cyc), wr_a_addr,", "stamp(cyc), wr_a_addr & 37'h0ffffffff,"),
        ("沒有看 ready 就記錄寫入", ".wr_a_fire(gemmini.spad.writer.auto_out_a_valid & gemmini.spad.writer.auto_out_a_ready)", ".wr_a_fire(gemmini.spad.writer.auto_out_a_valid)"),
        ("用最後發出的時間當作每一筆的發出時間", "stamp(rd_t[rd_d_source])", "stamp(rd_t[rd_a_source])"),
        ("cycle 多 1", "stamp(cyc));\n        end\n        if (rd_a_fire)", "stamp(cyc + 1));\n        end\n        if (rd_a_fire)"),
        ("沒有 +p5b_measure 也寫 cycle", "return measure ?", "return 1 ?"),
        ("被擋住沒有扣掉佇列放不下的 cycles", "== 2'd0))", ">= 2'd0))"),
        ("閒置沒有看寫入", "computing || reading || writing", "computing || reading"),
        ("最後不滿 256 的區間沒有寫", "cyc[7:0] != 0) write_stall()", "0) write_stall()")]


def main():
    src = (HERE / "dma_monitor.sv").read_text(); OUT.mkdir(parents=True, exist_ok=True)
    stims = {n: stimulus(n) for n in (1, 2)}; bad = 0
    for n, s in stims.items(): write_stim(OUT / f"stim{n}.hex", s)
    def report(ok, text):
        nonlocal bad; bad += not ok; print("PASS" if ok else "FAIL", text, flush=True)
    jobs = [("sp", "Sp", src), ("dp", "Dp", src), ("n128", "Dp", src, 7)]
    for i, (name, old, new) in enumerate(BUGS):
        if src.count(old) != 1: sys.exit(f"植入錯誤「{name}」的原文在 monitor 裡出現 {src.count(old)} 次，應為 1 次")
        jobs.append((f"bug{i}", "Sp", src.replace(old, new)))
    with ThreadPoolExecutor(2) as ex: dirs = dict(zip([j[0] for j in jobs], ex.map(lambda j: build(*j), jobs)))
    out = "+p5b_out=out"
    for port in ("sp", "dp"):
        for n, s in stims.items():
            for measure in (True, False):
                want = expected(s, port == "sp", measure)
                p = run(dirs[port], OUT / f"stim{n}.hex", out, *(["+p5b_measure"] if measure else [])); diff = compare(dirs[port], want)
                stalls = sum(int(x) for w in want.values() for l in w["stall"] or [] for x in l.split()[2:6])
                report(p.returncode == 0 and not diff and (not measure or (stalls > 0) == (port == "sp")),
                       f"{port} 輸入 {n} {'量測' if measure else '功能測試'}：讀 {sum(len(w['rd']) for w in want.values())} 筆、寫 {sum(len(w['wr']) for w in want.values())} 行、bank 被擋住 {stalls if measure else '-'} {diff or ''}")
    for d, text, s in (("sp", "編號 200 與 72 的讀寫同時在途", numbered()), ("n128", "編號只有 7 bits 的 RTL（N = 128）", stimulus(3, 128))):
        want = expected(s, False, True); write_stim(OUT / f"{d}.hex", s); p = run(dirs[d], OUT / f"{d}.hex", out, "+p5b_measure"); diff = compare(dirs[d], want)
        report(p.returncode == 0 and not diff, f"{text}：讀 {sum(len(w['rd']) for w in want.values())} 筆、寫 {sum(len(w['wr']) for w in want.values())} 行 {diff or ''}")
    p = run(dirs["sp"], OUT / "stim1.hex", "+p5b_measure"); report(p.returncode == 0 and not list(dirs["sp"].glob("out.*")), "沒有 +p5b_out 時不寫檔")
    for name, change in (("沒有請求的讀取回覆", dict(rd_v=1, rd_r=1)), ("沒有請求的寫入回覆", dict(wd_v=1, wd_r=1)), ("超過一個 beat 的讀取", dict(ra_v=1, ra_r=1, ra_size=7))):
        s = stimulus(1); s[RESET][0].update(change); write_stim(OUT / "bad.hex", s)                # reset 後第一個 cycle，還沒有任何在途的請求
        p = run(dirs["sp"], OUT / "bad.hex", out); report(p.returncode != 0 and "p5b_monitor:" in p.stdout + p.stderr, f"negative test：{name}，monitor 停止")
    for i, (name, *_) in enumerate(BUGS):
        diffs = []
        for measure in (True, False):
            run(dirs[f"bug{i}"], OUT / "stim1.hex", out, *(["+p5b_measure"] if measure else [])); diffs.append(compare(dirs[f"bug{i}"], expected(stims[1], True, measure)))
        report(any(diffs), f"negative test：植入「{name}」，比對抓到：{diffs[0] or diffs[1]}")
    print(f"{'全部 PASS' if not bad else f'{bad} 項 FAIL'}"); sys.exit(bool(bad))


if __name__ == "__main__": main()
