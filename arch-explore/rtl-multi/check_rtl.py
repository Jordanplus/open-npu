"""由產生出來的 Verilog 核對 project-plan.md §3.6「RTL 設定」與 §3.7（N = 256）的參數，不看 Scala 設定檔。任何一項不符就是 FAIL，回傳值不是 0。
  check_rtl.py <短名>...     核對；短名是 quad16_dp、quad16_sp、one64_dp、quad64_dp、quad64_sp，以及 Q = 12 的 quad16_dp_q12、quad64_dp_q12；
                             第二版（N = 256）的 quad16_dp_n256、one64_dp_n256、quad64_dp_n256、quad64_sp_n256、quad64_dp_n256_q12
  check_rtl.py selftest      negative test：拿 quad16_dp、quad16_sp 的 Verilog 改成錯的，每一種都要 FAIL，而且只有該項 FAIL。
                             有修正前的 Verilog（.work/p5b/before-fix/verilog/）時，五份也都要因為 TLToAXI4 那一項 FAIL；
                             有 Q = 12 的 Verilog 時，它和 Q = 6 的互換名稱，都要只因為 tag queue 那一項 FAIL；
                             有 N = 256 的 Verilog 時，它和 N = 128 的互換名稱，都要剛好因為讀取在途、寫入在途、同時追蹤的 mvin 三項 FAIL
數量都是由 TestHarness 往下逐層數實例得到的整個 SoC 的總數，所以檔案存在但沒有用到的模組不會被算進去。64x64 只讀文字，不編譯也不模擬。
沒有在這裡核對、要在執行時檢查的：DMA 有沒有真的走 L2 別名（monitor 看位址 bit 36）、AXI port 和通道的對應（記憶體模型）。"""
import re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHIPYARD = ROOT / ".work/p5b/soc/chipyard"
BEFORE = ROOT / ".work/p5b/before-fix/verilog"          # 修 TLToAXI4（D20）之前的五份 Verilog
#            tile, 陣列邊長, 雙 port, Q（tag queue 筆數）, N（在途筆數）
CONFIGS = {"quad16_dp": (4, 16, True, 6, 128), "quad16_sp": (4, 16, False, 6, 128), "one64_dp": (1, 64, True, 6, 128), "quad64_dp": (4, 64, True, 6, 128), "quad64_sp": (4, 64, False, 6, 128),
           "quad16_dp_q12": (4, 16, True, 12, 128), "quad64_dp_q12": (4, 64, True, 12, 128),
           "quad16_dp_n256": (4, 16, True, 6, 256), "one64_dp_n256": (1, 64, True, 6, 256), "quad64_dp_n256": (4, 64, True, 6, 256), "quad64_sp_n256": (4, 64, False, 6, 256),
           "quad64_dp_n256_q12": (4, 64, True, 12, 256)}
# §3.6 寫死的值；「同時追蹤的 mvin」是 N ÷ D + 1：64x64 在 N = 128 是 3、N = 256 是 5
CHANNELS, L2_BANKS, BUS_BITS, CHANNEL_BITS, AXI_ID_BITS = 16, 8, 512, 256, 6
CAPACITY_KIB = {16: (32, 16), 64: (512, 256)}


def first(short):
    """N = 128、Q = 6 的同一個設定。標頭檔不含 N 與 Q，所以要和它的完全相同，才能共用同一個測試程式。"""
    return short.removesuffix("_q12").removesuffix("_n256")


def generated(short):
    return CHIPYARD / "sims/verilator/generated-src/chipyard.harness.TestHarness.ArchExploreMulti{}Config".format("".join(w.capitalize() for w in short.split("_")))


def load(short, top=None):
    """回傳 {檔名: 去掉註解的內容}：模擬器會用到的 Verilog，加上測試程式用的標頭檔。"""
    top = top or generated(short)
    files = [Path(l) for l in (top / "sim_files.common.f").read_text().split()]
    src = {f.name: re.sub(r"[ \t]*//.*", "", (top / "gen-collateral" / f.name).read_text()) for f in files if f.suffix in (".sv", ".v")}
    header = lambda name: (CHIPYARD / f"generators/gemmini/software/gemmini-rocc-tests/include/gemmini_params_multi_{name}.h").read_text()
    src["header"] = header(short)
    if first(short) != short: src["header_first"] = header(first(short))
    return src


def b_delay_next(text):
    """由 TLToAXI4 的 Verilog 算出寫入回覆等不到時，b_delay 由 0～7 各會變成多少。上游是 1～7、0（繞回去，寫入可能一直輪不到）；修正後是 1～7、7。
    仲裁的其他部分和上游不同時也算讀不到（ValueError）。"""
    one = lambda p: (lambda v: v[0] if len(v) == 1 else (_ for _ in ()).throw(ValueError(p[:20])))(re.findall(p, text))
    text = text.replace("~(&b_delay)", "b_delay != 3'h7")                # 同一件事，firtool 有兩種寫法
    if one(r"wire\s+r_wins = (.*?);") != "auto_out_r_valid & b_delay != 3'h7 | r_holds_d": raise ValueError("r_wins 和上游不同")
    e = one(r"\bb_delay <= auto_out_b_valid & ~nodeOut_b_ready \? (.*?) : 3'h0;")
    e = re.sub(r"\{2'h0, (.*?)\}", r"(\1)", e); e = re.sub(r"3'h(\d)", r"\1", e)
    if not re.fullmatch(r"(b_delay|[ ()+0-7]|!=)+", e): raise ValueError(f"看不懂 {e}")
    return [eval(e, {}, {"b_delay": i}) % 8 for i in range(8)]


class Design:
    def __init__(self, src):
        self.body = {}
        for name, text in src.items():
            if not name.startswith("header"):
                for m in re.finditer(r"^module\s+(\w+)(.*?)^endmodule", text, re.S | re.M): self.body[m[1]] = m[2]
        self.inst = {m: [(k, i) for k, i in re.findall(r"^[ \t]+(\w+)\s+(?:#\([^;]*?\n\s*\)\s*)?(\w+)\s*\(\s*$", b, re.M) if k in self.body] for m, b in self.body.items()}
        self.memo = {}

    def count(self, top):
        """top 底下（含自己）每種模組的總數。"""
        if top not in self.memo:
            c = Counter({top: 1})
            for k, _ in self.inst[top]: c.update(self.count(k))
            self.memo[top] = c
        return self.memo[top]

    def total(self, top, pattern): return sum(n for m, n in self.count(top).items() if re.fullmatch(pattern, m))
    def modules(self, top, pattern): return sorted(m for m in self.count(top) if re.fullmatch(pattern, m))
    def ids(self, module, pattern): return len(set(re.findall(pattern, self.body[module])))

    def bits(self, module, port):
        """port 的寬度；沒有這個 port 是 0。"""
        m = re.search(rf"^\s*(?:input|output)\s+(?:\[(\d+):0\]\s+)?{port}\b", self.body[module], re.M)
        return 0 if not m else int(m[1] or 0) + 1

    def sram(self, module):
        """（列數, bits, port 種類）"""
        if self.bits(module, "RW0_addr"): return 2 ** self.bits(module, "RW0_addr"), self.bits(module, "RW0_rdata"), "共用一個 port"
        return 2 ** self.bits(module, "R0_addr"), self.bits(module, "R0_data"), "讀寫各一個 port" if self.bits(module, "W0_addr") else "唯讀"


def check(short, src):
    """回傳 [(項目, 應為, 實際)]"""
    tiles, dim, dual, q, n = CONFIGS[short]; d = Design(src); H = "TestHarness"; out = []
    spad_kib, acc_kib = CAPACITY_KIB[dim]
    def item(name, want, get):
        try: got = get()
        except (KeyError, IndexError, ValueError, TypeError) as e: got = f"讀不到（{type(e).__name__} {e}）"
        out.append((name, want, got))
    one = lambda module, pattern: (lambda v: v[0] if len(v) == 1 else tuple(v))(d.modules(module, pattern))      # 只該有一種
    kib = lambda top, pattern: sum(d.sram(m)[0] * d.sram(m)[1] * n for m, n in d.count(top).items() if re.fullmatch(pattern, m)) // 8192

    item("tile（各有 1 個 Rocket、1 個 Gemmini）", (tiles, tiles, tiles, 1, 1),
         lambda: (d.total(H, "RocketTile"), d.total(H, "Rocket"), d.total(H, r"Gemmini(_\d+)?"), d.total("RocketTile", "Rocket"), d.total("RocketTile", "Gemmini")))
    item("每個 Gemmini 的 PE", dim * dim, lambda: d.total(one("Gemmini", r"Mesh(_\d+)?"), r"PE_\d+"))
    item("scratchpad：bank 數、KiB", (4, spad_kib), lambda: (d.total("Gemmini", "ScratchpadBank"), kib("Gemmini", "mem")))
    item("scratchpad 的 port", "讀寫各一個 port" if dual else "共用一個 port", lambda: d.sram(one("ScratchpadBank", "mem"))[2])
    item("accumulator：bank 數、KiB", (2, acc_kib), lambda: (d.total("Gemmini", "AccumulatorMem"), kib("AccumulatorMem", r"mem_\d+") * d.total("Gemmini", "AccumulatorMem")))
    item("DMA 讀、寫的寬度，bits", (BUS_BITS,) * 3, lambda: (d.bits("StreamReaderCore", "auto_out_d_bits_data"), d.bits("StreamWriter", "auto_out_a_bits_data"), d.bits("StreamReaderCore", "auto_out_a_bits_mask") * 8))
    item("讀取在途筆數 N", n, lambda: d.ids(one("StreamReader", r"XactTracker(_\d+)?"), r"reg\s+entries_(\d+)_valid"))
    item("寫入在途筆數", n, lambda: int(re.search(r"reg\s+\[(\d+):0\]\s+xactBusy;", d.body["StreamWriter"])[1]) + 1)
    item("同時追蹤的 mvin", n // dim + 1, lambda: d.ids(one("LoadController", r"DMACommandTracker(_\d+)?"), r"reg\s+cmds_(\d+)_valid"))
    item("tag queue 筆數 Q（兩個佇列）", (q, q), lambda: (d.ids(one("MeshWithDelays", "TagQueue"), r"reg\s+(?:\[\d+:0\]\s+)?regs_(\d+)_tag_rob_id_valid"),
                                                     int(re.fullmatch(r"Queue(\d+)_\w+", one("MeshWithDelays", r"Queue\d+_TagWithIdAndTotalRows"))[1])))
    item("TLB 筆數", 4, lambda: d.ids(one(one("Gemmini", r"DecoupledTLB(_\d+)?"), r"DTLB_\d+"), r"reg\s+(sectored_entries_\d+_\d+_valid_\d+);"))
    xbar = lambda: one("SystemBus", r"TLXbar_sbus_\w+")
    item("系統匯流排每個 port 的寬度，bits", {BUS_BITS}, lambda: {int(w) + 1 for w in re.findall(r"\[(\d+):0\]\s+auto_anon_(?:in|out)_\d+_[ad]_bits_data\b", d.body[xbar()])})
    item("Gemmini 到系統匯流排之間換寬度的模組", 0, lambda: d.total("Gemmini", r"TLWidthWidget\w*"))
    # 每 64 bytes 換一個通道：別名（0x10_8000_0000 起）的解碼是「位址 [36:6] 減去起點後的最低 4 bits」等於 0～15
    item("L2 別名：通道數、換通道的單位是 64 bytes", (CHANNELS, CHANNELS, set(range(1, CHANNELS))), lambda: (
        d.total("SystemBus", r"TLInterconnectCoupler_sbus_to_memory_controller_bypass_port_named_axi4(_\d+)?"),
        sum(bool(re.search(r"assign auto_out_a_bits_address = auto_in_a_bits_address\[31:0\];", d.body[m])) for m in d.modules("SystemBus", r"RegionReplicator(_\d+)?")),
        {int(x, 16) - 0x42000000 for x in re.findall(r"auto_anon_in_0_a_bits_address\[36:6\] \^ 31'h(42\w+);", d.body[xbar()])}))
    item("L2：bank 數、合計 KiB", (L2_BANKS, 512), lambda: (d.total(H, r"InclusiveCacheBankScheduler(_\d+)?"), kib(H, r"cc_banks_\d+")))
    item("serial TileLink 的 sink ID，bits", 10, lambda: int(re.search(r"k(\d+)z", one("DigitalTop", r"TLDToBeat_serial_tl_0_\w+"))[1]))
    params = lambda: [dict(re.findall(r"\.(\w+)\((?:\d+'[dh])?(\w+)\)", p)) for p in re.findall(r"^\s+SimDRAM #\((.*?)\n\s*\) \w+ \(", d.body[H], re.S | re.M)]
    item("記憶體通道數", CHANNELS, lambda: d.total(H, "SimDRAM"))
    item("每個通道：bits、AXI ID bits、Hz、bytes、起點", {(str(CHANNEL_BITS), str(AXI_ID_BITS), "1000000000", str(256 << 20), str(0x80000000))},
         lambda: {tuple(p[k] for k in ("DATA_BITS", "ID_BITS", "CLOCK_HZ", "MEM_SIZE", "MEM_BASE")) for p in params()})
    item("各匯流排的時脈來源", {"uncore"}, lambda: set(re.findall(r"assign auto_clock_group_combiner_out_member_allClocks_\w+_clock =\s*auto_clock_group_combiner_in_member_allClocks_(\w+)_clock;", d.body["ClockGroupCombiner"])))
    item("TLToAXI4：個數、寫入回覆等到第 7 個 cycle 之後計數停住（D20）", (CHANNELS, {(1, 2, 3, 4, 5, 6, 7, 7)}),
         lambda: (d.total(H, r"TLToAXI4(_\d+)?"), {tuple(b_delay_next(d.body[m])) for m in d.modules(H, r"TLToAXI4(_\d+)?")}))
    h = dict(re.findall(r"^#define (\w+) (\d+)$", src["header"], re.M))
    item("標頭檔的 DIM、BANK_NUM、BANK_ROWS、ACC_ROWS、MAX_BYTES", (dim, 4, spad_kib * 256 // dim, acc_kib * 256 // dim, 64), lambda: tuple(int(h[k]) for k in ("DIM", "BANK_NUM", "BANK_ROWS", "ACC_ROWS", "MAX_BYTES")))
    if first(short) != short: item(f"標頭檔和 {first(short)} 的完全相同（共用同一個測試程式）", True, lambda: src["header"] == src["header_first"])
    return out


def report(short, src, quiet=False):
    rows = check(short, src); bad = [r for r in rows if r[1] != r[2]]
    if not quiet:
        for name, want, got in rows: print(f"  {'PASS' if want == got else 'FAIL'}  {name}：{got}" + ("" if want == got else f"，應為 {want}"))
        print(f"{'PASS' if not bad else 'FAIL'} {short}：{len(rows)} 項，{len(bad)} 項不符", flush=True)
    return [r[0] for r in bad]


def selftest():
    dp, sp = load("quad16_dp"), load("quad16_sp"); bad = 0
    def sub(files, pattern, repl, times):
        """改 dp 的一個檔案；要剛好改到 times 處，才知道錯誤真的植入了。"""
        text, n = re.subn(pattern, repl, dp[files], flags=re.M)
        if n != times: sys.exit(f"植入錯誤失敗：{files} 的 {pattern} 改到 {n} 處，應為 {times}")
        return {files: text}
    top = next(k for k in dp if k.endswith(".top.mems.v")); xbar = next(k for k in dp if k.startswith("TLXbar_sbus_"))
    above = lambda first, last: "(?:" + "|".join(map(str, range(first, last))) + ")"
    cases = [("沒有改", {}, None),
        ("N 設成 16，名稱寫 128", sub("XactTracker.sv", rf"^  reg( +)entries_{above(16, 128)}_valid;", r"  wire\1gone;", 112) | sub("StreamWriter.sv", r"reg +\[127:0\] +xactBusy;", "reg [15:0] xactBusy;", 1)
            | sub("DMACommandTracker.sv", rf"^  reg( +)cmds_{above(2, 9)}_valid;", r"  wire\1gone;", 7), ["讀取在途筆數", "寫入在途筆數", "同時追蹤的 mvin"]),
        ("單 port 的 RTL，名稱寫雙 port", {k: v for k, v in sp.items() if k in ("mem.sv", "ScratchpadBank.sv", "Scratchpad.sv")}, ["scratchpad 的 port"]),
        ("只有一半的記憶體通道", sub("TestHarness.sv", r"^  SimDRAM (#\([^;]*?\n  \) simdram_(?:8|9|1\d) \()", r"  Removed \1", 8), ["記憶體通道數"]),
        ("別名只接一半的通道", sub("SystemBus.sv", r"^  (TLInterconnectCoupler_sbus_to_memory_controller_bypass_port_named_axi4_(?:8|9|1\d)) (\w+ \()", r"  Removed \2", 8), ["L2 別名"]),
        ("通道寬度少一半", sub("TestHarness.sv", r"\.DATA_BITS\(256\)", ".DATA_BITS(128)", 16), ["每個通道"]),
        ("只有一個通道的 AXI ID 是 4 bits", {"TestHarness.sv": dp["TestHarness.sv"].replace(".ID_BITS(6)", ".ID_BITS(4)", 1)}, ["每個通道"]),
        ("每 128 bytes 換一個通道", {xbar: re.sub(r"(auto_anon_in_0_a_bits_address\[36:6\] \^ 31'h)(42\w+)", lambda m: f"{m[1]}{0x42000000 + 2 * (int(m[2], 16) - 0x42000000):X}", dp[xbar])}, ["L2 別名"]),
        ("DMA 是 128 bits", sub("StreamReaderCore.sv", r"\[511:0\]( +auto_out_d_bits_data)", r"[127:0]\1", 1), ["DMA 讀、寫的寬度"]),
        ("系統匯流排有一個 port 是 128 bits", sub(xbar, r"\[511:0\]( +auto_anon_in_3_a_bits_data)", r"[127:0]\1", 1), ["系統匯流排每個 port"]),
        ("L2 只有 4 個 bank", sub("InclusiveCache.sv", r"^  InclusiveCacheBankScheduler (inclusive_cache_bank_sched_[4-7] \()", r"  Removed \1", 4), ["L2："]),
        ("Q 是 5", sub("TagQueue.sv", r"^  reg( +)regs_5_tag_rob_id_valid;", r"  wire\1gone;", 1), ["tag queue"]),
        ("少一個 PE", sub("Mesh.sv", r"^  Tile (mesh_15_15 \()", r"  Removed \1", 1), ["每個 Gemmini 的 PE"]),
        ("只有 3 個 tile", sub("DigitalTop.sv", r"^  TilePRCIDomain (tile_prci_domain_3 \()", r"  Removed \1", 1), ["tile（"]),
        ("scratchpad 大一倍", sub("mem.sv", r"\[8:0\]( +[RW]0_addr)", r"[9:0]\1", 2), ["scratchpad：bank 數"]),
        ("記憶體匯流排用另一個時脈", sub("ClockGroupCombiner.sv", r"(allClocks_mbus_0_clock =\s*auto_clock_group_combiner_in_member_allClocks_)uncore_clock", r"\1mbus_0_clock", 1), ["各匯流排的時脈來源"]),
        ("只有一個 TLToAXI4 沒有修", sub("TLToAXI4_7.sv", r"(b_delay <= auto_out_b_valid & ~nodeOut_b_ready \? ).*?( : 3'h0;)", r"\1b_delay + 3'h1\2", 1), ["TLToAXI4"]),
        ("TLToAXI4 的計數停在 6", {k: re.sub(r"(b_delay <= auto_out_b_valid & ~nodeOut_b_ready \? ).*?( : 3'h0;)", r"\1b_delay + {2'h0, b_delay != 3'h6}\2", v) for k, v in dp.items() if k.startswith("TLToAXI4")}, ["TLToAXI4"]),
        ("TLToAXI4 不管一筆讀取有沒有送完", sub("TLToAXI4.sv", r"(wire +r_wins = .*?) \| r_holds_d;", r"\1;", 1), ["TLToAXI4"]),
        ("標頭檔是別的陣列大小", sub("header", r"^#define DIM 16$", "#define DIM 64", 1), ["標頭檔"])]
    for name, change, want in cases:
        got = report("quad16_dp", dp | change, quiet=True)
        ok = not got if want is None else len(got) == len(want) and all(g.startswith(w) for g, w in zip(got, want))
        bad += not ok; print("PASS" if ok else "FAIL", f"{name}：{'全部符合' if not got else '判為 FAIL，不符的是 ' + '、'.join(got)}", flush=True)
    got = report("one64_dp", dp, quiet=True); ok = {g.split("（")[0].split("：")[0] for g in got} >= {"tile", "每個 Gemmini 的 PE", "同時追蹤的 mvin"}      # 拿錯設定
    bad += not ok; print("PASS" if ok else "FAIL", f"把 quad16_dp 當成 one64_dp：{len(got)} 項不符")
    for short in (s for s in CONFIGS if first(s) == s):      # 修 TLToAXI4 之前真的產生過的 Verilog
        if not (BEFORE / short).exists(): print(f"略過  {short} 修正前的 Verilog：沒有 {(BEFORE / short).relative_to(ROOT)}"); continue
        got = report(short, load(short, BEFORE / short), quiet=True); ok = len(got) == 1 and got[0].startswith("TLToAXI4"); bad += not ok
        print("PASS" if ok else "FAIL", f"{short} 修正前的 Verilog：{'判為 FAIL，不符的是 ' + '、'.join(got) if got else '全部符合'}", flush=True)
    by_n = ["讀取在途筆數", "寫入在途筆數", "同時追蹤的 mvin"]
    for a, b, want in (("quad16_dp", "quad16_dp_q12", ["tag queue"]), ("quad64_dp", "quad64_dp_q12", ["tag queue"]), ("quad64_dp_n256", "quad64_dp_n256_q12", ["tag queue"]),
                       *((s.replace("_n256", ""), s, by_n) for s in CONFIGS if "_n256" in s)):
        if not generated(b).exists(): print(f"略過  {b}：還沒有產生 Verilog"); continue
        for real, name in ((a, b), (b, a)):
            src = load(real); src["header_first"] = src["header"]; got = report(name, src, quiet=True); ok = len(got) == len(want) and all(g.startswith(w) for g, w in zip(got, want)); bad += not ok
            print("PASS" if ok else "FAIL", f"{real} 的 RTL，名稱寫 {name}：{'判為 FAIL，不符的是 ' + '、'.join(got) if got else '全部符合'}", flush=True)
    print("全部 PASS" if not bad else f"{bad} 項 FAIL"); return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]: sys.exit(bool(selftest()))
    if not sys.argv[1:] or not set(sys.argv[1:]) <= set(CONFIGS): sys.exit(__doc__)
    sys.exit(bool(sum(len(report(s, load(s))) for s in sys.argv[1:])))
