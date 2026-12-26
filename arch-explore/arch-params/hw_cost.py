"""粗估「1 個 128x128、每 cycle 載入兩列 weight」和 4 個 64x64 的硬體成本。只用暫存器位元、SRAM 位元與埠寬、邏輯閘數比較，不換算成面積或功耗。

用法：
  hw_cost.py synth     用 yosys 把 P5a 產生的 Verilog 逐個模組轉成邏輯閘（同時最多 4 個，約 3 分鐘），結果放 .work/p4d/wide/hw_cost/
  hw_cost.py negative  植入錯誤，確認自我檢查抓得到
  hw_cost.py           由上面的結果與公式算出 hw_cost.csv，並印出摘要；加 --check 不寫檔，只確認相同

四種硬體：
  A   4 個 64x64，合計 scratchpad 2 MiB、accumulator 1 MiB（P4d 建議的規格）
  B   1 個 128x128，每 cycle 載入 1 列 weight，容量同上
  C   1 個 128x128，每 cycle 載入 2 列 weight（上下兩半各有一個入口），容量同上
  C1  同 C，容量 1 MiB／512 KiB

依據是 ArchExploreScale64Config 與 ArchExploreScale128Config 的 Verilog。它們和 A、B 不同的地方與換算方式：
  - 容量是每個陣列 1 MiB／512 KiB。SRAM 用公式換算；控制邏輯的位址會少或多 1 bit，沒有換算
  - 同時支援 WS 與 OS，累加 20 bits。陣列改用只有 WS、累加 22（D = 64）或 23 bits（D = 128）的公式
  - DMA 匯流排每 cycle 16 bytes。A 要加寬成 4 x 64、B 與 C 是 1 x 256，加寬匯流排的部分都沒有算（1 x 256 推測比 4 x 64 多）
  - 匯流排加寬後，A 的每個陣列 64 bytes/cycle 剛好是一筆 DMA、一列，不用改 RTL。B、C 一筆最多 64 bytes、每 cycle 一筆、一次寫一列，
    要收滿 256 必須改 RTL。要多少硬體取決於做法，所以合計給兩種：
      做法一 改得最少：多 1 份 BeatMerger 與 1 條寫入路徑（前提是一筆 DMA 改成 128 bytes，每 cycle 收兩筆；請求與追蹤電路沒有算）
      做法二 改成 4 條各 64 bytes/cycle 的讀取通道，每條有自己的請求、追蹤、BeatMerger 與寫入路徑
  - Q 是 6 筆。只列出每加 1 筆要多少暫存器
邏輯閘數用 2 輸入 NAND 當單位：NOT 0.5、AND 與 OR 1.5、XOR 與 MUX 3（電晶體數 ÷ 4）。沒有時序限制，也沒有用任何製程的 cell library，只能看比例。
"""
import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "hw_cost.csv"
WORK = ROOT / ".work/p4d/wide/hw_cost"
GEN = ROOT / ".work/gemmini/chipyard-big/sims/verilator/generated-src"
FIELDS = "group,item,unit,a_4x64,b_1x128_w1,c_1x128_w2,c1_1x128_w2_half_memory,basis,note".split(",")
NAND2 = {"$_NOT_": 0.5, "$_AND_": 1.5, "$_OR_": 1.5, "$_XOR_": 3, "$_MUX_": 3}
ARRAY = {"Mesh", "MeshWithDelays", "AlwaysOutTransposer"}     # 太大，只數暫存器；邏輯閘用一個 PE 乘上個數
REG = re.compile(r"^\s*reg\s+(?:\[(\d+):0\]\s*)?(\w+)(?:\s*\[0:(\d+)\])?\s*;", re.M)
# 只有 WS 的 PE，乘法器分開轉，累加位寬不同時才不會因為最佳化的隨機差異而比不準
PE_WS = """module pe_mul (input signed [7:0] a, w, output signed [15:0] m);
  assign m = a * w;
endmodule
module pe_rest #(parameter P = 20) (input clock, input signed [7:0] d, input signed [P-1:0] b, input signed [15:0] m,
  input prop, valid, output signed [7:0] w, out_c, output signed [P-1:0] out_b);
  reg signed [7:0] c1, c2;
  assign w = prop ? c2 : c1;
  assign out_c = prop ? c1 : c2;
  assign out_b = b + m;
  always @(posedge clock) if (valid) if (prop) c1 <= d; else c2 <= d;
endmodule
"""


def config(D):
    name = f"chipyard.harness.TestHarness.ArchExploreScale{D}Config"
    return GEN / name / "top_module_hierarchy.json", GEN / name / "gen-collateral"


def instances(D):
    """Gemmini 底下每個模組出現在哪些路徑：[(模組, 上層模組的 tuple)]。"""
    def find(n):
        if n["module_name"] == "Gemmini":
            return n
        return next((r for r in map(find, n["instances"]) if r), None)
    out = []

    def walk(n, path):
        out.append((n["module_name"], path))
        for i in n["instances"]:
            walk(i, path + (n["module_name"],))
    walk(find(json.loads(config(D)[0].read_text())), ())
    return out


def declared_bits(D, module):
    """Verilog 裡宣告的暫存器位元。排除 casez_tmp（組合邏輯）與 _RANDOM_MEM（只在模擬時用）。"""
    total = 0
    for w, name, depth in REG.findall((config(D)[1] / f"{module}.sv").read_text()):
        if not name.startswith(("casez_tmp", "_RANDOM")):
            total += (int(w or 0) + 1) * (int(depth or 0) + 1)
    return total


# ---------------------------------------------------------------- yosys

SCRIPT = ("proc; opt -fast; wreduce; peepopt; opt_clean; alumacc; opt; memory; opt -fast; techmap; opt -fast; "
          "dfflegalize -cell $_DFF_P_ x -cell $_DFF_N_ x; opt -fast; abc -g simple -script +strash;dc2;map; opt_clean; ")


def yosys(tag, files, top, script=SCRIPT, extra=""):
    out = WORK / f"{tag}.json"
    if out.exists():
        return None
    tmp = WORK / f"{tag}.tmp"
    cmd = f"read_verilog -sv -DSYNTHESIS {' '.join(map(str, files))}; {extra}hierarchy -top {top}; {script}tee -q -o {tmp} stat -width -json"
    try:
        r = subprocess.run(["yosys", "-q", "-p", cmd], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return f"{tag}: 超過 600 秒"
    if r.returncode:
        return f"{tag}: {r.stderr[-300:]}"
    tmp.rename(out)
    return None


def plain(D, module):
    """yosys 不接受 packed array 的 '{...}，改成意義相同的 {...}。"""
    src = config(D)[1] / f"{module}.sv"
    text = src.read_text()
    if "'{" not in text:
        return src
    out = WORK / f"src_{D}_{module}.sv"
    out.write_text(text.replace("'{", "{"))
    return out


def synth():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "pe_ws.v").write_text(PE_WS)
    jobs = [(f"pe_rest_{p}", [WORK / "pe_ws.v"], "pe_rest", SCRIPT, f"chparam -set P {p} pe_rest; ") for p in (20, 21, 22, 23)]
    jobs.append(("pe_mul", [WORK / "pe_ws.v"], "pe_mul", SCRIPT, ""))
    # 把 16x16 的 PE 固定成 WS，攤平後數暫存器，用來核對 WS 的公式
    gen16 = config(16)[1]
    head, body = (gen16 / "PE_256.sv").read_text().split(");", 1)
    (WORK / "PE_256_ws.sv").write_text(head + ");" + re.sub(r"\bio_in_control_dataflow\b", "1'b1", body))
    jobs.append(("mesh16_ws", [gen16 / "Mesh.sv", gen16 / "Tile.sv", WORK / "PE_256_ws.sv", gen16 / "MacUnit.sv"], "Mesh",
                 "proc; flatten; opt -full; wreduce; opt -full; simplemap t:$dff t:$dffe; opt -full; opt_clean; ", ""))
    for D in (64, 128):
        for m in sorted({m for m, _ in instances(D)} - ARRAY):
            if (config(D)[1] / f"{m}.sv").exists() and not m.startswith("TLMonitor"):
                jobs.append((f"{D}_{m}", [plain(D, m)], m, SCRIPT, ""))
                jobs.append((f"raw_{D}_{m}", [plain(D, m)], m, "proc; ", ""))    # 還沒最佳化，核對暫存器位元用
    with ThreadPoolExecutor(4) as pool:
        bad = [x for x in pool.map(lambda j: yosys(*j), jobs) if x]
    print("\n".join(bad) or f"{len(jobs)} 個工作都完成")
    return 1 if bad else 0


def cells(tag):
    """(邏輯閘數（NAND2）, 暫存器位元)。暫存器的 enable 與 reset 邏輯沒有算在閘數裡。"""
    c = json.loads((WORK / f"{tag}.json").read_text())["design"]["num_cells_by_type"]
    odd = [k for k in c if k.startswith("$_") and k not in NAND2 and "DFF" not in k and "DLATCH" not in k]
    assert not odd, (tag, odd)
    return sum(n * NAND2.get(k, 0) for k, n in c.items()), sum(n for k, n in c.items() if "DFF" in k)


def raw_bits(D, module):
    """yosys 讀進來、還沒最佳化時的暫存器位元。ram_* 只看記憶體本身，因為寫入埠會暫時多出暫存器。"""
    d = json.loads((WORK / f"raw_{D}_{module}.json").read_text())["design"]
    if d["num_memory_bits"]:
        return d["num_memory_bits"]
    return sum(n * int(k.rsplit("_", 1)[1]) for k, n in d["num_cells_by_type"].items() if "dff" in k)


# ---------------------------------------------------------------- 分組與公式

GROUPS = [   # 依序比對：路徑（含自己）裡有任何一個名稱就歸到那一組
    ("array", ("MeshWithDelays",)),
    ("output_scale", ("AccumulatorScale", "Queue2_NormalizedInput")),
    ("accumulator", ("AccumulatorMem", "AccPipeShared")),
    ("scratchpad_pipe", ("ScratchpadBank", "Queue4_ScratchpadReadResp", "Arbiter2_ScratchpadReadReq")),
    ("dma", ("Scratchpad",)),                         # Scratchpad 底下其餘的：讀寫 DMA、TileLink 緩衝、請求佇列、mvin 縮放
    ("tlb", ("FrontendTLB",)),
    ("operand_select", ("ExecuteController",)),       # 陣列以外的執行控制，含選 bank 與補 0 的 D 寬資料路徑
    ("control", ("Gemmini",)),                        # 指令佇列、LoopConv、LoopMatmul、load／store 控制、計數器
]
LABEL = {
    "output_scale": "accumulator 讀出後的縮放（每欄一套浮點乘法與轉換）",
    "accumulator": "accumulator 的 32-bit 加法器與 SRAM 前後的暫存器",
    "scratchpad_pipe": "scratchpad 每個 bank 的讀出佇列",
    "dma": "DMA、請求佇列、mvin 縮放",
    "tlb": "位址轉換（TLB）",
    "operand_select": "執行控制：選 bank、補 0、送進陣列",
    "control": "指令佇列、LoopConv、LoopMatmul、load／store 控制",
}


def rtl_groups(D):
    regs, gates = Counter(), Counter()
    for m, path in instances(D):
        if m == "plusarg_reader" or m.startswith("TLMonitor") or m.endswith("_ext"):   # 模擬用的模組與 SRAM
            continue
        group = next(g for g, names in GROUPS if set(names) & {m, *path})
        if group == "array":
            continue
        g, r = cells(f"{D}_{m}")
        gates[group] += g
        regs[group] += r
    return regs, gates


tri = lambda D: D * (D - 1) // 2


def mesh_both(D, P=20):
    """Gemmini 產生的 Mesh：WS 與 OS 都支援。每個 PE 一組 a 8、b P、d P、控制 7、valid 1、id 3、last 1，第 0 列的 b、d 是 8 bits。"""
    return D * D * (8 + 2 * P + 12) - 2 * D * (P - 8) + 2 * P * D + 6


def mesh_ws(D, P, extra_c=True):
    """只有 WS：每個 PE 的 a 8、b P、d 8、propagate 1、valid 1；id、last 只留第 0 行；PE 內 c1、c2 各 8。"""
    pipe = D * D * (8 + P + 8 + 2) - D * (P - 8) + 4 * D + (P + 8) * D + 5
    return pipe + (16 * D * D if extra_c else 0)


def skew_both(D, P=20):
    """MeshWithDelays 的斜向延遲與輸入暫存器：a、b、d 各 8、控制 7、valid 1、id 3、last 1、輸出 P。"""
    return tri(D) * (24 + 12 + P) + 5 * (D - 1) + 24 * D


def skew_ws(D, P):
    return tri(D) * (24 + 2 + P) + 5 * (D - 1) + 24 * D


def acc_bits(D):
    """D 個 INT8 x INT8 相加，含正負號，最少要幾 bits。最大值是 D x (-128)^2。"""
    return (D * 128 * 128).bit_length() + 1


def table():
    rows, checks = [], []

    def add(group, item, unit, a, b, c, c1, basis, note=""):
        f = lambda x: x if isinstance(x, str) else int(round(x))
        rows.append(dict(zip(FIELDS, [group, item, unit, f(a), f(b), f(c), f(c1), basis, note])))

    def check(name, got, want, tolerance=0.0):
        ok = abs(got - want) <= tolerance * abs(want)
        checks.append((name, got, want, tolerance, ok))

    D = 128
    P64, P128 = acc_bits(64), acc_bits(128)
    r64, g64 = rtl_groups(64)
    r128, g128 = rtl_groups(128)
    pe = {p: cells("pe_mul")[0] + cells(f"pe_rest_{p}")[0] for p in (20, 21, 22, 23)}

    # ---- 陣列
    n = 16384
    add("array", "PE（每個一個 8x8 乘法器、一個加法器）", "count", n, n, n, n, "rtl", "RTL 的 Tile 個數：4 x 4,096 與 16,384")
    add("array", "累加位寬", "bits", P64, P128, P128, P128, "formula", "RTL 是 20 bits，兩種陣列都要加寬")
    add("array", "PE 與 PE 之間的暫存器", "register_bits", 4 * mesh_ws(64, P64), *[mesh_ws(D, P128)] * 3, "formula", "只有 WS；C 不加暫存器在 PE 內")
    add("array", "PE 的運算邏輯", "nand2_gates", n * pe[P64], *[n * pe[P128]] * 3, "formula", f"一個只有 WS 的 PE 用 yosys 轉成閘數（{pe[P64]:.0f}、{pe[P128]:.0f}），乘上個數")
    add("array", "斜向延遲與輸入暫存器（原有）", "register_bits", 4 * skew_ws(64, P64), *[skew_ws(D, P128)] * 3, "formula",
        "三角形：第 i 列或第 i 行晚 i cycles")
    add("array", "轉置用的暫存器", "register_bits", *[8 * n] * 4, "rtl",
        "AlwaysOutTransposer。每 cycle 只能轉一列；C 若轉置的 weight 也要每 cycle 兩列，要再加一份（131,072），沒有算進來")
    # ---- C 新增
    add("wide_load", "第二個 weight 入口的輸入暫存器", "register_bits", 0, 0, 8 * D, 8 * D, "formula", "D x 8")
    add("wide_load", "第二個 weight 入口的斜向延遲", "register_bits", 0, 0, 8 * tri(D), 8 * tri(D), "formula", "D(D-1)/2 x 8")
    add("wide_load", "下半部 weight 延後 D/2 cycles", "register_bits", 0, 0, 8 * D * D // 2, 8 * D * D // 2, "formula",
        "上下兩半同一個 cycle 讀 scratchpad 時才需要；可以沿著上半部每列放一級，同時解決長繞線。改成下半部晚 D/2 cycles 才讀，就是 0，"
        "但每塊 weight 的起始列要對齊 D")
    add("wide_load", "scratchpad 每個 bank 拆成 2 個後，多出的讀出佇列", "register_bits", 0, 0, *[r128["scratchpad_pipe"]] * 2, "assumed",
        "假設多出的 4 個 bank 照 RTL 各有一套讀出佇列：1 級，再分給 DMA 與陣列各 4 級（Scratchpad.scala 117、547～548 行）")
    add("wide_load", "同上，佇列的讀寫選擇", "nand2_gates", 0, 0, *[g128["scratchpad_pipe"]] * 2, "assumed", "同上")
    mux = (7 + 4 + 4 + 4) * 8 * D * 3 + 8 * D * 1.5
    add("wide_load", "多出的 bank 選擇器與補 0", "nand2_gates", 0, 0, mux, mux, "assumed",
        "每塊 weight 的起始列不必對齊 D，所以第二個 weight 入口是 8 選 1；第一個入口、activation 與寫回由 4 選 1 變成 8 選 1")
    add("wide_load", "第二組 weight 讀取位址與控制", "nand2_gates", 0, 0, "", "", "assumed", "沒有估；相對於執行控制應該很小（推測）")
    # ---- B、C 的 DMA 每 cycle 256 bytes，是 4 筆、兩列；A 的每個陣列 64 bytes，是一筆、一列
    path = {"VectorScalarMultiplier", "Queue2_VectorScalarMultiplierReq", "PixelRepeater_1"}
    extra = [cells(f"128_{m}") for m, up in instances(D) if path & {m, *up}]
    second = [sum(x[i] for x in extra) for i in (0, 1)]
    reader = [cells(f"128_{m}") for m, up in instances(D) if "StreamReader" in {m, *up} and m != "BeatMerger"]
    merger, control = cells("128_BeatMerger"), [sum(x[i] for x in reader) for i in (0, 1)]
    add("dma", "每 cycle 最多寫進 scratchpad 幾 bytes（只加寬匯流排，其他照現有 RTL）", "bytes_per_cycle", 4 * 64, *[64] * 3, "rtl",
        "SRAM 寫入埠一次一列，B、C 是 128 bytes（Scratchpad.scala 568～612 行）；但一筆 DMA 最多 64 bytes（dma_maxbytes，Configs.scala 68 行），"
        "每 cycle 最多一筆（DMA.scala 180～203 行、BeatMerger.scala 36、64、68～75 行），所以是 64。dma_maxbytes 改成 128 也只到一列 128；要 256 必須改 RTL")
    for i, unit in ((1, "register_bits"), (0, "nand2_gates")):
        add("dma", "收滿 256 bytes/cycle：第二條寫入路徑", unit, 0, *[second[i]] * 3, "assumed", "假設把 mvin 縮放、重複像素與它們的佇列各多放一份")
        add("dma", "收滿 256 bytes/cycle：多 1 份 BeatMerger", unit, 0, *[merger[i]] * 3, "assumed", "做法一。一份每 cycle 只能輸出一筆；兩份都要一筆 128 bytes 才夠 256")
    for i, unit in ((1, "register_bits"), (0, "nand2_gates")):
        more = 2 * second[i] + 2 * merger[i] + 3 * control[i]
        add("dma_upper", "做法二：改成 4 條 64 bytes/cycle 的讀取通道，比做法一再多的部分", unit, 0, *[more] * 3, "assumed",
            "再多 2 份 BeatMerger、2 條寫入路徑、3 份請求與追蹤（StreamReader 其餘的部分）。只算進「DMA 做法二」的合計。多出的 TLB 埠沒有算")
    # ---- SRAM
    kib = 1024 * 8
    sp = lambda total: total * kib
    add("scratchpad", "容量", "sram_bits", sp(2048), sp(2048), sp(2048), sp(1024), "formula", "")
    add("scratchpad", "SRAM 個數 x 深度 x 寬度", "shape", f"{4 * 4}x{512 * kib // 4 // 512}x512", f"4x{sp(2048) // 4 // 1024}x1024",
        f"8x{sp(2048) // 8 // 1024}x1024", f"8x{sp(1024) // 8 // 1024}x1024", "formula", "每個 SRAM 一個埠，讀寫共用。C 依列號把每個 bank 拆成兩個，同一塊 weight 的兩列才不會撞在一起")
    add("scratchpad", "SRAM 資料埠總寬度", "bits_per_cycle", 16 * 512, 4 * 1024, 8 * 1024, 8 * 1024, "formula", "個數 x 寬度")
    add("scratchpad", "陣列全速時每 cycle 要讀", "bytes_per_cycle", 4 * (64 + 64), 128 + 128, 256 + 128, 256 + 128, "formula", "weight 加 activation")
    add("accumulator", "容量", "sram_bits", sp(1024), sp(1024), sp(1024), sp(512), "formula", "")
    add("accumulator", "SRAM 個數 x 深度 x 寬度", "shape", f"{4 * 2}x{256 * kib // 2 // 2048}x2048", *[f"2x{sp(1024) // 2 // 4096}x4096"] * 2,
        f"2x{sp(512) // 2 // 4096}x4096", "formula", "每個 SRAM 一讀一寫兩個埠")
    add("accumulator", "SRAM 資料埠總寬度，讀與寫各", "bits_per_cycle", 8 * 2048, *[2 * 4096] * 3, "formula", "A 合計 256 欄，B、C 是 128 欄")
    add("accumulator", "每 cycle 最多寫入的結果", "bytes_per_cycle", 4 * 64 * 4, *[128 * 4] * 3, "formula", "每欄 32 bits")
    add("accumulator", "32-bit 加法器", "count", 256, 128, 128, 128, "rtl", "AccPipe 的個數")
    add("output_scale", "縮放單元（浮點乘法加兩次轉換）", "count", 256, 128, 128, 128, "rtl", "每欄一個；可以用現有參數 num_scale_units 減少")
    # ---- RTL 直接數
    for g, _ in GROUPS[1:]:
        for unit, x64, x128 in (("register_bits", r64, r128), ("nand2_gates", g64, g128)):
            a, b, c1 = 4 * x64[g], x128[g], x128[g]
            add(g, LABEL[g], unit, a, b, b, c1, "rtl", "RTL 的一份 x 4 與 x 1")
    tag = [declared_bits(d, "TagQueue") // 6 + (declared_bits(d, m) // 6) for d, m in ((64, "ram_6x10"), (128, "ram_6x11"))]
    add("control", "Q 每加 1 筆", "register_bits", 4 * tag[0], tag[1], tag[1], tag[1], "rtl",
        "沒有算進合計。C 換 weight 變快，一個指令佔 2D + 1 + D/2 cycles、每 D/2 cycles 進一個，同時有 6 個，所以 Q 至少要 7")
    add("dma", "份數", "count", 4, 1, 1, 1, "rtl", "控制、DMA、TLB、佇列都是每個陣列一份")
    add("dma", "資料寬度合計", "bytes_per_cycle", *[256] * 4, "formula", "4 x 64 與 1 x 256。RTL 是每份 16，加寬匯流排增加的部分沒有算；1 x 256 需要更寬的移位器，或每 cycle 4 筆請求，推測比 4 x 64 多")

    # ---- 合計
    num = lambda r, k: r[k] if isinstance(r[k], int) else 0
    keys, missing = FIELDS[3:7], ("沒有算：SRAM、加寬 DMA 匯流排、陣列之間共用 HBM2 的仲裁、C 的第二組 weight 位址與控制（對 C 有利）、"
                                  "A 分配 4 個陣列指令的電路或多出的 CPU（對 A 有利；現有設定是 1 個 CPU 配 1 個 Gemmini）")
    whole = {}
    for unit in ("register_bits", "nand2_gates"):
        some = [r for r in rows if r["unit"] == unit and r["item"] != "Q 每加 1 筆"]
        part = lambda skip: [sum(num(r, k) for r in some if r["group"] not in skip) for k in keys]
        scale = next(r for r in some if r["group"] == "output_scale")
        less = lambda x: [x[0] - scale["a_4x64"] + scale["b_1x128_w1"], *x[1:]]        # A 的縮放單元也減到合計 128 個
        low, high = part(("dma_upper",)), part(())
        add("total", "合計，DMA 做法一", unit, *low, "formula", missing)
        add("total", "合計，DMA 做法一，不含陣列", unit, *part(("dma_upper", "array")), "formula", missing)
        add("total", "合計，DMA 做法二", unit, *high, "assumed", missing)
        add("total", "合計，DMA 做法一，A 的縮放單元也減到合計 128 個", unit, *less(low), "assumed", "縮放單元多不是切成 4 個陣列必然的結果")
        add("total", "合計，DMA 做法二，A 的縮放單元也減到合計 128 個", unit, *less(high), "assumed", "同上")
        whole[unit] = dict(low=low, high=high, low_less=less(low), high_less=less(high))
    # 和 A 的差距。暫存器換算成閘數的倍數是假設，只用來看差距會變多少
    both = {k: [g + 6 * x for g, x in zip(whole["nand2_gates"][k], whole["register_bits"][k])] for k in whole["nand2_gates"]}
    for what, x in (("邏輯閘", whole["nand2_gates"]), ("暫存器", whole["register_bits"]), ("邏輯閘加暫存器（假設每 bit 暫存器當 6 個 NAND2）", both)):
        for name, k in (("DMA 做法一", "low"), ("DMA 做法二", "high"), ("DMA 做法一，A 的縮放單元減到 128 個", "low_less"), ("DMA 做法二，A 的縮放單元減到 128 個", "high_less")):
            add("compare", f"{what}比 A 多幾 %：{name}", "percent", *[f"{100 * (v / x[k][0] - 1):.1f}" for v in x[k]], "formula",
                "負數是比 A 少。不含 SRAM，所以不是整顆晶片或面積的差距；沒有算的項目見 total")

    # ---- 自我檢查
    for d in (16, 64, 128):
        check(f"Mesh 暫存器，{d}x{d}，RTL 對公式", declared_bits(d, "Mesh"), mesh_both(d))
        check(f"PE 內暫存器，{d}x{d}，RTL 對 c1 32 + c2 32 + last_s 1", declared_bits(d, f"PE_{d * d}") * d * d, 65 * d * d)
        got = declared_bits(d, "MeshWithDelays")
        check(f"斜向延遲，{d}x{d}，RTL 減公式是幾十 bits 的控制欄位", 0 <= got - skew_both(d) < 50, True)
        count = Counter(m for m, _ in instances(d))
        check(f"PE 個數，{d}x{d}", count[f"PE_{d * d}"], d * d)
        check(f"轉置暫存器，{d}x{d}", count["PE"] * declared_bits(d, "PE"), 8 * d * d)
    check("只有 WS 的 16x16 Mesh，yosys 對公式（部分和的高位元會被省掉，所以略少）", cells("mesh16_ws")[1], mesh_ws(16, 20), 0.01)
    for d, name, bits in ((64, "mem_ext", 1024 * kib // 4), (64, "mem_0_ext", 512 * kib // 2), (128, "mem_ext", 1024 * kib // 4), (128, "mem_0_ext", 512 * kib // 2)):
        conf = (config(d)[0].parent / (config(d)[0].parent.name + ".top.mems.conf")).read_text()
        depth, width = re.search(rf"^name {name} depth (\d+) width (\d+)", conf, re.M).groups()
        check(f"SRAM，{d}x{d}，{name} 深度 x 寬度對容量 ÷ bank 數", int(depth) * int(width), bits)
        check(f"SRAM，{d}x{d}，{name} 寬度對一列的位元", int(width), d * (8 if name == "mem_ext" else 32))
        want = 4 if name == "mem_ext" else 2
        check(f"SRAM 個數，{d}x{d}，{name}", sum(m == name for m, _ in instances(d)), want)
    for r in rows:
        if r["unit"] == "shape":
            cap = next(x for x in rows if x["group"] == r["group"] and x["unit"] == "sram_bits")
            for k in FIELDS[3:7]:
                a, b, c = map(int, r[k].split("x"))
                check(f"{r['group']} {k} 個數 x 深度 x 寬度對容量", a * b * c, cap[k])
    for d in (64, 128):
        wrong = [m for m in {m for m, _ in instances(d)} - ARRAY if (WORK / f"raw_{d}_{m}.json").exists() and raw_bits(d, m) != declared_bits(d, m)]
        check(f"陣列以外，{d}x{d}，yosys 最佳化前的暫存器和 Verilog 宣告不同的模組", len(wrong), 0)
    banks = Counter(m for m, _ in instances(128))
    check("scratchpad 每個 bank 的讀出佇列：1 級的 1 個、4 級的 2 個", (banks["Queue1_ScratchpadReadResp"], banks["Queue4_ScratchpadReadResp"]) == (4, 8), True)
    check("BeatMerger 只有 1 個，一筆最多 64 bytes（bytes_to_read 是 7 bits）", banks["BeatMerger"] == 1 and "input  [6:0]    io_req_bits_bytes_to_read" in (config(128)[1] / "BeatMerger.sv").read_text(), True)
    hand = {k: sum(num(r, k) for r in rows if r["unit"] == "nand2_gates" and r["group"] in {g for g, _ in GROUPS} | {"wide_load"}) for k in keys}
    check("合計，DMA 做法一，另外由各組加起來", hand["c_1x128_w2"], whole["nand2_gates"]["low"][2])
    for d in (64, 128):
        worst = d * 128 * 128
        check(f"累加位寬 {acc_bits(d)} bits 放得下、少 1 bit 放不下，D = {d}",
              2 ** (acc_bits(d) - 2) - 1 < worst <= 2 ** (acc_bits(d) - 1) - 1, True)
    return rows, checks


def negative():
    """植入錯誤，確認自我檢查抓得到。"""
    planted = [("斜向三角形多一條", "tri", lambda D: D * (D + 1) // 2),
               ("Mesh 的公式少算 id", "mesh_both", lambda D, P=20: mesh0(D, P) - 3 * D * D),
               ("只有 WS 的公式多算 1 bit", "mesh_ws", lambda D, P: ws0(D, P) + D * D),
               ("累加少 1 bit", "acc_bits", lambda D: bits0(D) - 1),
               ("漏數一種暫存器寫法", "REG", re.compile(r"^\s*reg\s+(?:\[(\d+):0\]\s*)(\w+)(?:\s*\[0:(\d+)\])?\s*;", re.M))]
    mesh0, ws0, bits0 = mesh_both, mesh_ws, acc_bits
    missed = 0
    for name, target, wrong in planted:
        keep = globals()[target]
        globals()[target] = wrong
        found = [c[0] for c in table()[1] if not c[-1]]
        globals()[target] = keep
        missed += not found
        print("PASS" if found else "FAIL", f"{name}：{len(found)} 項檢查抓到")
    return 1 if missed else 0


def main():
    if sys.argv[1:] == ["synth"]:
        return synth()
    if sys.argv[1:] == ["negative"]:
        return negative()
    rows, checks = table()
    for name, got, want, tol, ok in checks:
        if not ok or "-v" in sys.argv:
            print("PASS" if ok else "FAIL", name, got, want)
    bad = [c for c in checks if not c[-1]]
    print(f"自我檢查 {len(checks) - len(bad)}/{len(checks)} PASS")
    if bad:
        return 1
    if "--check" in sys.argv:
        same = list(csv.DictReader(OUT.open())) == [{k: str(v) for k, v in r.items()} for r in rows]
        print("PASS" if same else "FAIL：和 hw_cost.csv 不同")
        return 0 if same else 1
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['group']:16}{r['unit']:15}" + "".join(f"{r[k]:>14}" for k in FIELDS[3:7]) + f"  {r['item']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
