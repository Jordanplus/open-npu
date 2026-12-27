"""面積粗估（project-plan.md §3.8）：scratchpad 單 port 改雙 port、N 由 128 改 256，各多多少面積。結論在 README.md。

用法：
  area.py synth      用 yosys 把 Verilog 逐個模組轉成閘數，結果放 .work/area/yosys/（同時最多 5 個；已經有的不重做）；
                     再把 PE_4096 用有資源共用的步驟轉一次，證明功能和 RTL 相同，結果放 .work/area/yosys-share/（每次都重做，約 2 秒）
  area.py            由 yosys 的結果與 sources.csv 算出並寫 area.csv；逐模組與逐記憶體的明細寫到 .work/area/modules.csv、sram.csv
  area.py check      不寫檔，核對 area.csv 等於重算的
  area.py selftest   手算得出的小例子、對 Verilog 的核對，再植入錯誤，確認檢查抓得到（平行執行，約 20 秒）

四種組合都有 Verilog，都是 4 個 64x64，沒有用推算的：
  sp_n128 Quad64Sp、dp_n128 Quad64Dp、sp_n256 Quad64SpN256、dp_n256 Quad64DpN256
One64Dp、One64DpN256 只用來核對「1 個陣列的 Gemmini 和 4 個時每一個都相同」。

怎麼數：
  - 每個模組只轉一次，不含子模組，再乘上由 ChipTop 往下數的實例數，所以子模組不會重複計算。
  - 內容相同的模組（去掉註解、模組名稱之後逐字相同）共用一份結果，所以兩種設定之間的差不會混進最佳化的隨機差異。
  - 邏輯閘用 2 輸入 NAND 當單位：NOT 0.5、AND 與 OR 1.5、XOR 與 MUX 3（電晶體數 ÷ 4，和 arch-params/hw_cost.py 相同）。沒有時序限制，也沒有用任何製程的 cell library。
  - 暫存器的 enable 與同步 reset 沒有算在邏輯閘裡，另外一列：enable 每 bit 一個 MUX、reset 每 bit 一個 AND。
  - Gemmini 以外只數「N 改變時不同的模組」。
PE_4096 的資源共用：RTL 替 c1、c2 各寫了一套移位、捨入、飽和電路，同一個 cycle 只用其中一套。上面的步驟不會合併，兩套都算（2 倍）。
  合成工具可能會合併成一套，所以把「有沒有合併」當成一個假設，兩種都放進 low、high。這一項是第一版寫完、獨立重算之後才加的。
  有合併的閘數由 yosys 得到：先做 opt -full 與 share -aggressive，再走原本的步驟（SHARING["share"]）。合併的順序不同，結果也不同，SHARING["share_late"] 是另一種順序，只用來看差多少。
  功能相同由 prove_same() 用 yosys 的 sat 證明（形式證明，不是隨機測試）。
  RTL 直接計數的列、四種組合的 um2 都維持沒有合併的，合併後的另外列；item 裡有寫「資源共用」。
SRAM 與暫存器的判準：firtool 把同步讀取（給位址後下一個 cycle 才有資料）的記憶體抽成名稱以 _ext 結尾的模組，列在 *.top.mems.conf，這些算 SRAM；
  同一個 cycle 就讀出的記憶體（Queue 的 ram_*、data_*、regfile 等）在 Verilog 裡是一般的 reg 陣列，算暫存器，讀取的選擇器算邏輯閘。
只在模擬用、不算的：TLMonitor*、plusarg_reader、assert（`ifndef SYNTHESIS 的部分與 yosys 的 $check）。SimDRAM 等在 ChipTop 之外，本來就數不到。
逐個模組轉會略為偏多，因為上層沒用到的欄位不會被拿掉。攤平後再轉的對照（每個實例，N 128 → 256 的增加量；另外跑一次的結果，沒有用在 area.csv）：
  StreamReader 含記錄表：暫存器 17,029 → 16,261 bits，邏輯閘 58,937 → 60,692；AXI4UserYanker：暫存器 55,476 → 55,476，邏輯閘 293,480 → 218,236（逐個模組 → 攤平）。
換算成 um2（見 parts()）：
  - 邏輯閘 x NAND2 面積、暫存器 x DFF 面積、SRAM 位元 ÷ 單 port 巨集密度；1R1W 的 SRAM 再乘面積比。同一次計算只用同一個製程的數字。
  - accumulator 四種組合都是 1R1W，所以也乘面積比，用同一個比值。
  - low、high 是把面積比、製程、同製程的不同密度、enable 與 reset 算或不算、PE_4096 有沒有做資源共用，這五項的全部組合都算一遍的最小與最大。
    分子和分母用同一組假設。沒有放進來的不確定性列在 README.md 的「限制」。
  - 分母除非 item 另外寫明，都是 sp_n128 的 4 個 Gemmini（含 scratchpad 與 accumulator），不含 CPU、L2、匯流排。Gemmini 以外的增加量也除以這個分母。
  - 四種組合的欄位有值的列，用一組固定的假設，low、high 留空；有範圍的列相反。
  - basis 只要含一項假設就寫 assumed。TSMC N5 的數字是分析師的估計，所以也是 assumed。
對 Verilog 做的改寫只有一種：yosys 不接受 packed array 的 '{...}，改成意義相同的 {...}（寫在 .work/area/src/，不動原檔）。
"""
import csv
import hashlib
import json
import multiprocessing
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / ".work/area"
YOSYS = WORK / "yosys"
SHARED = WORK / "yosys-share"
GEN = ROOT / ".work/p5b/soc/chipyard/sims/verilator/generated-src"
FIELDS = "group,item,unit,sp_n128,dp_n128,sp_n256,dp_n256,low,high,basis,sources,note".split(",")
CONFIGS = {"sp_n128": "Quad64Sp", "dp_n128": "Quad64Dp", "sp_n256": "Quad64SpN256", "dp_n256": "Quad64DpN256"}
ONE = {"dp_n128": "One64Dp", "dp_n256": "One64DpN256"}
NAND2 = {"$_NOT_": 0.5, "$_AND_": 1.5, "$_OR_": 1.5, "$_XOR_": 3, "$_MUX_": 3}
SIM_ONLY = ("TLMonitor", "plusarg_reader", "SimDRAM", "SimTSI", "SimJTAG", "SimUART")
REG = re.compile(r"^\s*reg\s+(?:\[(\d+):0\]\s*)?(\w+)(?:\s*\[0:(\d+)\])?\s*;", re.M)
INSTANCE = re.compile(r"^  (\w+) (?:#\(.*?\n  \) )?(\w+) \(", re.M | re.S)

# 依序比對：路徑（含自己）裡有任何一個模組名稱以這些字開頭，就歸到那一組
INSIDE = [
    ("運算陣列（PE、斜向延遲、轉置）", ("MeshWithDelays",)),
    ("讀取 DMA：在途請求的記錄表（XactTracker）", ("XactTracker",)),
    ("讀取 DMA：回來資料的對齊（BeatMerger）", ("BeatMerger",)),
    ("讀取 DMA：送出請求（StreamReader 其餘）", ("StreamReader",)),
    ("寫入 DMA（StreamWriter）", ("StreamWriter",)),
    ("DMA 對外的 TileLink 緩衝與合併", ("TLBuffer", "TLXbar")),
    ("accumulator 讀出後的縮放", ("AccumulatorScale", "Queue2_NormalizedInput")),
    ("accumulator 的加法器與 SRAM 前後的暫存器", ("AccumulatorMem", "AccPipeShared")),
    ("scratchpad 每個 bank 的讀出佇列與選擇", ("ScratchpadBank", "Queue4_ScratchpadReadResp", "Arbiter2_ScratchpadReadReq")),
    ("scratchpad 其餘（請求佇列、mvin 縮放、bank 的仲裁）", ("Scratchpad",)),
    ("位址轉換（TLB）", ("FrontendTLB",)),
    ("mvin 控制與追蹤（LoadController、DMACommandTracker）", ("LoadController",)),
    ("mvout 控制與追蹤（StoreController、DMACommandTracker_1）", ("StoreController",)),
    ("執行控制（ExecuteController 其餘）", ("ExecuteController",)),
    ("指令佇列、LoopConv、LoopMatmul、計數器", ("Gemmini",)),
]
OUTSIDE = [
    ("AXI4UserYanker（每個 AXI ID 一個佇列，存來源編號）", ("AXI4UserYanker",)),
    ("AXI4IdIndexer", ("AXI4IdIndexer",)),
    ("TLToAXI4（每個來源編號的在途計數）", ("TLToAXI4",)),
    ("L2 與它的介面", ("CoherenceManagerWrapper",)),
    ("控制用匯流排與周邊（cbus、pbus、PLIC、CLINT、debug、UART、boot ROM 等）",
     ("PeripheryBus", "CLINT", "PLIC", "TLDebugModule", "TLUART", "bootrom", "ChipyardPRCICtrl", "TLInterconnectCoupler_sbus_to_bus_named_cbus")),
    ("系統與記憶體匯流排的 TLXbar", ("TLXbar",)),
    ("寬度轉換（TLWidthWidget）與 RegionReplicator", ("TLWidthWidget", "RegionReplicator")),
    ("tile 對外的 TileLink 緩衝", ("TLBuffer",)),
    ("其餘（只有接線的上層模組等）", ("",)),
]


# ---------------------------------------------------------------- Verilog

def folder(name):
    return GEN / f"chipyard.harness.TestHarness.ArchExploreMulti{name}Config"


def source(name, module):
    return folder(name) / "gen-collateral" / f"{module}.sv"


def simulation(module):
    return module.startswith(SIM_ONLY)


@lru_cache(None)
def instances(name):
    """ChipTop 底下的每個實例：[(模組, 上層模組的 tuple)]，不含只在模擬用的模組。"""
    out = []

    def walk(n, path):
        m = n["module_name"]
        if simulation(m):
            return
        out.append((m, path))
        for i in n["instances"]:
            walk(i, path + (m,))
    walk(json.loads((folder(name) / "top_module_hierarchy.json").read_text()), ())
    return out


@lru_cache(None)
def verilog_counts(name):
    """不看 hierarchy.json，直接由每個 .sv 裡的實例化敘述往下乘，數 ChipTop 底下每個模組的實例數。"""
    files = {p.stem for p in (folder(name) / "gen-collateral").glob("*.sv")}

    @lru_cache(None)
    def children(m):
        if m not in files:
            return Counter()
        found = Counter(k for k, _ in INSTANCE.findall(re.sub(r"//.*", "", source(name, m).read_text())))
        return Counter({k: v for k, v in found.items() if k not in ("module", "if", "for", "always") and not simulation(k)})

    @lru_cache(None)
    def below(m):
        total = Counter({m: 1})
        for k, v in children(m).items():
            for a, b in below(k).items():
                total[a] += v * b
        return total
    return below("ChipTop")


@lru_cache(None)
def key(name, module):
    """模組內容的雜湊：去掉註解、空白，自己與子模組的名稱換成固定字，內容相同就會相同。沒有 .sv 的回傳 None。"""
    path = source(name, module)
    if not path.exists():
        return None
    names = module_names(name)
    text = re.sub(r"//.*", "", path.read_text())
    text = re.sub(r"\b[A-Za-z_]\w*\b", lambda w: "SELF" if w[0] == module else "MODULE" if w[0] in names else w[0], text)
    return hashlib.sha256(re.sub(r"\s+", " ", text).encode()).hexdigest()[:20]


@lru_cache(None)
def module_names(name):
    return {p.stem for p in (folder(name) / "gen-collateral").glob("*.sv")}


@lru_cache(None)
def declared_bits(name, module):
    """Verilog 裡宣告的暫存器位元。排除 casez_tmp（組合邏輯）與 _RANDOM（只在模擬時用）。"""
    return sum((int(w or 0) + 1) * (int(depth or 0) + 1) for w, reg, depth in REG.findall(source(name, module).read_text())
               if not reg.startswith(("casez_tmp", "_RANDOM")))


# ---------------------------------------------------------------- yosys

# 和 arch-params/hw_cost.py 相同，另外加 chformal -remove（拿掉 assert）
SCRIPT = ("opt -fast; wreduce; peepopt; opt_clean; alumacc; opt; memory; opt -fast; techmap; opt -fast; "
          "dfflegalize -cell $_DFF_P_ x -cell $_DFF_N_ x{more}; opt -fast; abc -g simple -script +strash;dc2;map; opt_clean; ")
ASYNC = " -cell $_DFF_???_ x"          # 有非同步 reset 的模組才加
NO_ASSERT = "chformal -remove; "
ONLY_REGISTERS = "opt_dff; opt_clean; "       # Mesh 太大，而且除了暫存器只有接線，不必轉成閘
PE = "PE_4096"
SHARING = {"share": "opt -full; share -aggressive; " + SCRIPT.replace("{more}", ""),       # 放進 low、high 的
           "share_late": "opt -full; " + SCRIPT.replace("{more}", "").replace("alumacc; ", "alumacc; share -aggressive; ")}


def run_yosys(out, path, top, script, timeout=1500):
    """轉一個模組。out.json 是結果，out.raw.json 是還沒最佳化時的（核對暫存器位元用）。成功回傳 None。"""
    raw, tmp = out.with_suffix(".raw.json"), out.with_suffix(".tmp")
    cmd = (f"read_verilog -sv -DSYNTHESIS {path}; hierarchy -top {top}; proc; tee -q -o {raw} stat -width -json; "
           f"{NO_ASSERT}{script}tee -q -o {tmp} stat -width -json")
    try:
        r = subprocess.run(["yosys", "-q", "-p", cmd], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"{top}: 超過 {timeout} 秒"
    if r.returncode:
        return f"{top}: {r.stderr[-300:]}"
    tmp.rename(out)
    return None


def synth_one(job):
    k, name, module = job
    out = YOSYS / f"{k}.json"
    if out.exists():
        return None
    path = source(name, module)
    text = path.read_text()
    if "'{" in text:
        path = WORK / "src" / f"{k}.sv"
        path.write_text(text.replace("'{", "{"))
    more = ASYNC if re.search(r"always.*@\(posedge \w+ or (pos|neg)edge", text) else ""
    return run_yosys(out, path, module, ONLY_REGISTERS if module == "Mesh" else SCRIPT.replace("{more}", more))


def prove_same(netlist, rtl, mac):
    """證明轉完的 PE_4096 和 RTL 功能相同，相同回傳 None。乘加器 MacUnit 拿掉：它的輸出當成任意輸入，送給它的值也要相同。
    比較所有輸出與暫存器 c1、c2、last_s 的 32、32、1 bits。用 sat 證明三件事。合起來是：只要出現過第 3 種開頭，之後不論輸入是什麼，永遠相同：
      1. 某個 cycle 相同，下一個 cycle 不論輸入是什麼都相同。
      2. OS 模式的一個有效 cycle 之後相同，前提是乘加器的輸出兩邊相同。OS 一次只有一個由輸入載入，另一個在舊值上累加，所以實際上兩邊的 c1、c2 低 20 bits 要先相同。
      3. 不論一開始的值，WS 模式連續兩個有效 cycle（propagate 先 1 後 0，各載入一個）之後就相同。
    載入之前不保證相同：c1、c2 沒有 reset，RTL 的高 12 bits 開機時是任意值，yosys 則合併成符號位元。沒有做資源共用的那一版也是這樣。"""
    ready = "expose -evert {0}/c:mac_unit {0}/w:c1 {0}/w:c2 {0}/w:last_s; design -stash {0}; "
    at = lambda n, **v: "".join(f"-set-at {n} in_io_in_{k} {x} " for k, x in v.items())
    prove = lambda n, given: f"sat -verify -seq {n} {given}-prove-skip {n - 1} -prove trigger 0 miter; "
    cmd = (f"read_rtlil {netlist}; read_verilog -sv -DSYNTHESIS {mac}; rename {PE} gate; dffunmap; {ready.format('gate')}"
           f"read_verilog -sv -DSYNTHESIS {rtl} {mac}; hierarchy -top {PE}; proc; {NO_ASSERT}rename {PE} gold; dffunmap; {ready.format('gold')}"
           "design -copy-from gate -as gate gate; design -copy-from gold -as gold gold; miter -equiv -make_outputs -flatten gold gate miter; hierarchy -top miter; opt_clean; "
           + prove(2, "-set-at 1 trigger 0 ") + prove(2, at(1, valid=1, control_dataflow=0))
           + prove(3, at(1, valid=1, control_dataflow=1, control_propagate=1) + at(2, valid=1, control_dataflow=1, control_propagate=0)))
    r = subprocess.run(["yosys", "-p", cmd], capture_output=True, text=True, timeout=300)
    proved = r.stdout.count("SAT proof finished - no model found: SUCCESS!")
    return None if r.returncode == 0 and proved == 3 else f"3 個證明只過了 {proved} 個：{r.stderr.strip()[-200:]}"


def share_pe(kind, folder, rtl=None):
    """把 PE_4096 用有資源共用的步驟轉一次，並證明和 RTL 相同。rtl 只有植入錯誤時才換。成功回傳 None。"""
    right = source("Quad64Dp", PE)
    out = folder / f"{key('Quad64Dp', PE)}.{kind}.json"
    netlist = out.with_suffix(".il")
    return run_yosys(out, rtl or right, PE, f"{SHARING[kind]}write_rtlil {netlist}; ") or prove_same(netlist, right, source("Quad64Dp", "MacUnit"))


def needed():
    """要轉的模組：{內容雜湊: (設定, 模組)}。Gemmini 全部，加上外面 N 改變時不同的。"""
    out = {}
    for combo, name in CONFIGS.items():
        for (side, _, k), (_, module) in tally(name)[1].items():
            if k and (side == "in" or k in changed_keys(combo)):
                out.setdefault(k, (name, module))
    return out


def synth():
    for d in (YOSYS, WORK / "src"):
        d.mkdir(parents=True, exist_ok=True)
    recipe, version = YOSYS / "script.txt", subprocess.run(["yosys", "-V"], capture_output=True, text=True).stdout.strip()
    now = "\n".join([version, NO_ASSERT, SCRIPT, ASYNC, ONLY_REGISTERS])
    if recipe.exists() and recipe.read_text() != now:
        print(f"yosys 的版本或步驟和 {YOSYS} 裡的結果不同，先刪掉那個目錄再跑")
        return 1
    recipe.write_text(now)
    jobs = sorted(((k, *v) for k, v in needed().items()), key=lambda j: -source(j[1], j[2]).stat().st_size)
    big = [j for j in jobs if source(j[1], j[2]).stat().st_size > 1_500_000]       # 一個最多用到約 6 GB，一次只跑一個
    with ThreadPoolExecutor(1) as one, ThreadPoolExecutor(4) as four:
        a, b = one.map(synth_one, big), four.map(synth_one, jobs[len(big):])
        bad = [x for x in [*a, *b] if x]
    print("\n".join(bad) or f"{len(jobs)} 個模組都完成")
    SHARED.mkdir(exist_ok=True)
    (SHARED / "script.txt").write_text("\n".join([version, NO_ASSERT, *(f"{k}: {v}" for k, v in SHARING.items())]))
    for kind in SHARING:
        problem = share_pe(kind, SHARED)
        print(f"{PE} 做資源共用（{kind}）：" + (problem or f"{read_cells(SHARED / (key('Quad64Dp', PE) + f'.{kind}.json'))[0]} 個 NAND2，已證明功能和 RTL 相同"))
        bad += [problem] if problem else []
    return 1 if bad else 0


def read_cells(path):
    """(邏輯閘數（NAND2）, 暫存器位元, 有 enable 的位元, 有同步或非同步 reset 的位元)。"""
    gates, bits, enable, reset = 0.0, 0, 0, 0
    for cell, n in json.loads(path.read_text())["design"]["num_cells_by_type"].items():
        if not cell.startswith("$") or cell == "$scopeinfo":
            continue                                          # 子模組，另外算；$scopeinfo 是攤平時留下的名稱紀錄，不是電路
        if cell in NAND2:
            gates += n * NAND2[cell]
        elif m := re.fullmatch(r"\$_(S?)DFFC?(E?)_(\w+)_", cell):
            bits += n
            enable += n * bool(m[2])
            reset += n * (bool(m[1]) or len(m[3]) >= 3 + bool(m[2]))
        elif m := re.fullmatch(r"\$dff(e?)_(\d+)", cell):       # 只有 Mesh
            bits += n * int(m[2])
            enable += n * int(m[2]) * bool(m[1])
        else:
            raise ValueError(f"{path.name}：沒有處理的 cell {cell}")
    return gates, bits, enable, reset


@lru_cache(None)
def cells(k, sharing=""):
    """一個模組的結果。sharing 是 SHARING 的 key，只有 PE_4096 有。"""
    path = SHARED / f"{k}.{sharing}.json" if sharing else YOSYS / f"{k}.json"
    if not path.exists():
        raise SystemExit(f"沒有 {path}：先跑 area.py synth（或 Verilog 變了）")
    return read_cells(path)


def raw_bits(path):
    """yosys 讀進來、還沒最佳化時的暫存器位元。有記憶體陣列的模組只看陣列，因為寫入 port 會暫時多出暫存器。"""
    d = json.loads(path.read_text())["design"]
    return d["num_memory_bits"] or sum(n * int(c.rsplit("_", 1)[1]) for c, n in d["num_cells_by_type"].items() if "dff" in c)


# ---------------------------------------------------------------- 邏輯與暫存器

def group_of(module, path):
    chain = (*path, module)
    side, table = ("in", INSIDE) if "Gemmini" in chain else ("out", OUTSIDE)
    return side, next(label for label, names in table if any(m.startswith(names) for m in chain))


@lru_cache(None)
def tally(name):
    """(實例數, 代表)：兩個都以 (Gemmini 內或外, 組, 內容雜湊) 當 key；代表是 (設定, 模組名稱)。沒有 .sv 的（SRAM、IO）雜湊是 None。"""
    count, example = Counter(), {}
    for module, path in instances(name):
        k = (*group_of(module, path), key(name, module))
        count[k] += 1
        example.setdefault(k, (name, module))
    return count, example


@lru_cache(None)
def changed(combo):
    """Gemmini 以外，N 改變時不同的：{(組, 雜湊): 實例數}。比較同樣 port、另一種 N 的 Verilog，相同的互相抵消。"""
    port, n = combo.split("_")
    other = f"{port}_{'n256' if n == 'n128' else 'n128'}"
    pick = lambda c: Counter({k[1:]: v for k, v in tally(CONFIGS[c])[0].items() if k[0] == "out"})
    return pick(combo) - pick(other)


@lru_cache(None)
def changed_keys(combo):
    return {k for _, k in changed(combo)}


def logic(combo, sharing=""):
    """{("in" 或 "out", 組): [邏輯閘, 暫存器, 有 enable 的, 有 reset 的]}，4 個 64x64 合計。sharing 不是空的，PE_4096 就用有資源共用的。"""
    pe = key(CONFIGS[combo], PE)
    out = defaultdict(lambda: [0.0, 0, 0, 0])
    inside = {k[1:]: v for k, v in tally(CONFIGS[combo])[0].items() if k[0] == "in"}
    for side, part in (("in", inside), ("out", changed(combo))):
        for (label, k), n in part.items():
            if k:
                out[side, label] = [a + n * b for a, b in zip(out[side, label], cells(k, sharing if k == pe else ""))]
    return out


# ---------------------------------------------------------------- SRAM

SRAM_USE = {      # 記憶體的名稱：用途。名稱以 _ext 結尾的模組
    "mem_ext": "scratchpad", "mem_0_ext": "accumulator", "cc_banks_0_ext": "L2 資料", "cc_dir_ext": "L2 目錄（tag）",
    "rockettile_dcache_data_arrays_0_ext": "CPU 的 D-cache 資料", "rockettile_dcache_tag_array_ext": "CPU 的 D-cache tag",
    "rockettile_icache_data_arrays_0_ext": "CPU 的 I-cache 資料", "rockettile_icache_tag_array_ext": "CPU 的 I-cache tag",
    "mem_1_ext": "記憶體匯流排上的 64 KiB 暫存 RAM"}


def srams(name):
    """{記憶體: (實例數, 深度, 寬度, port, 寫入遮罩的粒度)}，由 *.top.mems.conf 與實例數得到。"""
    count, out = Counter(m for m, _ in instances(name)), {}
    for line in (folder(name) / f"{folder(name).name}.top.mems.conf").read_text().splitlines():
        w = line.split()
        d = dict(zip(w[::2], w[1::2]))
        out[d["name"]] = (count[d["name"]], int(d["depth"]), int(d["width"]), d["ports"], int(d.get("mask_gran", d["width"])))
    return out


PORTS = {"mrw": "1 個讀寫共用", "rw": "1 個讀寫共用", "mwrite,read": "1 個讀、1 個寫"}


def port_pins(name, wrapper):
    """由包住 SRAM 的 .sv 直接看 port：RW0_ 是讀寫共用，R0_、W0_ 是各自一個。"""
    pins = set(re.findall(r"\b(RW\d|R\d|W\d)_addr", source(name, wrapper).read_text().split(");")[0]))
    return {("RW0",): "1 個讀寫共用", ("R0", "W0"): "1 個讀、1 個寫"}[tuple(sorted(pins))]


def behavioural_bits(name, memory):
    """上游模擬用的 SRAM 描述（*.top.mems.v）裡一份記憶體的位元數：split_ 個數 x 陣列大小。"""
    text = (folder(name) / "gen-collateral" / f"{folder(name).name}.top.mems.v").read_text()
    body = lambda m: re.search(rf"^module {m}\(.*?^endmodule", text, re.M | re.S)[0]
    w, depth = re.search(r"reg \[(\d+):0\] ram \[0:(\d+)\]", body(f"split_{memory}")).groups()
    return len(re.findall(rf"^\s*split_{memory}\s+\w+", body(memory), re.M)) * (int(w) + 1) * (int(depth) + 1)


# ---------------------------------------------------------------- 表

def row(group, item, unit, values, basis, note="", low="", high="", sources=""):
    return dict(zip(FIELDS, [group, item, unit, *values, low, high, basis, sources, note]))


def totals(sharing=""):
    """換算面積用：{組合: {gemmini_gates, gemmini_registers, gemmini_enable_reset_gates, gemmini_reset_gates, outside_…, scratchpad_bits, …}}，4 個 64x64 合計。
    outside_ 只含 N 改變時不同的模組。_1r1w 是這種 SRAM 要不要乘面積比，由 mems.conf 的 port 判斷。"""
    out = {}
    for combo, name in CONFIGS.items():
        t = out[combo] = {}
        for side, word in (("in", "gemmini"), ("out", "outside")):
            g, r, e, s = (sum(v[i] for (x, _), v in logic(combo, sharing).items() if x == side) for i in range(4))
            t.update({f"{word}_gates": g, f"{word}_registers": r, f"{word}_enable_reset_gates": enable_reset(e, s), f"{word}_reset_gates": enable_reset(0, s)})
        for memory, word in (("mem_ext", "scratchpad"), ("mem_0_ext", "accumulator")):
            n, depth, width, ports, _ = srams(name)[memory]
            t[f"{word}_bits"] = n * depth * width
            t[f"{word}_1r1w"] = PORTS[ports] == PORTS["mwrite,read"]
    return out


def assumptions():
    """PE_4096 沒有做、有做資源共用的兩份 totals()。範圍要兩份都算。"""
    return [totals(), totals("share")]


def enable_reset(enable, reset):
    return enable * NAND2["$_MUX_"] + reset * NAND2["$_AND_"]


def rtl_rows():
    """group 是 logic、sram，以及 RTL 就能算的 compare。"""
    rows = []
    whole = lambda x: int(round(x))
    data = {c: logic(c) for c in CONFIGS}
    get = lambda side, label, i: [whole(data[c][side, label][i]) for c in CONFIGS]
    for side, table, where in (("in", INSIDE, "Gemmini"), ("out", OUTSIDE, "Gemmini 以外")):
        note = "" if side == "in" else "只含 N 改變時不同的模組"
        for label, _ in table:
            for i, unit in ((1, "register_bits"), (0, "nand2_gates")):
                if any(v := get(side, label, i)):
                    rows.append(row("logic", f"{where}：{label}", unit, v, "rtl", note))
    t = totals()
    pick = lambda word: [whole(t[c][word]) for c in CONFIGS]
    for word, where, note in (("gemmini", "4 個 Gemmini 合計", ""), ("outside", "Gemmini 以外合計", "只含 N 改變時不同的模組")):
        rows.append(row("logic", where, "register_bits", pick(f"{word}_registers"), "rtl", note))
        rows.append(row("logic", where, "nand2_gates", pick(f"{word}_gates"), "rtl", "；".join(filter(None, [note, "不含暫存器的 enable 與 reset", "" if word == "gemmini" else "L2 那一列略減是 yosys 最佳化的隨機差異，不是真的變小"]))))
        rows.append(row("logic", f"{where}，暫存器的 enable 與 reset", "nand2_gates", pick(f"{word}_enable_reset_gates"), "assumed",
                        "；".join(filter(None, [note, "假設 enable 每 bit 一個 MUX（3）、reset 每 bit 一個 AND（1.5）；用 clock gating 會少很多。上一列沒有包含"]))))
    shared = "假設合成工具會把 c1、c2 各一套的移位、捨入、飽和電路合併成一套；閘數由 yosys 得到，已證明功能和 RTL 相同"
    late = "同上，但資源共用排在 alumacc 之後。只用來看步驟順序的影響，不在 low、high 裡"
    for kind, name, basis, note in (("", "照 RTL 直接轉", "rtl", ""), ("share", "有做資源共用", "assumed", shared), ("share_late", "有做資源共用，另一種步驟順序", "assumed", late)):
        one = [cells(key(c, PE), kind) for c in CONFIGS.values()]
        rows.append(row("logic", f"1 個 {PE}，不含 MacUnit，{name}", "register_bits", [v[1] for v in one], basis, note))
        rows.append(row("logic", f"1 個 {PE}，不含 MacUnit，{name}", "nand2_gates", [v[0] for v in one], basis, note))
    after = {c: logic(c, "share") for c in CONFIGS}
    rows.append(row("logic", f"Gemmini：{ARRAY}，{PE} 有做資源共用", "nand2_gates", [whole(after[c]["in", ARRAY][0]) for c in CONFIGS], "assumed", shared))
    rows.append(row("logic", f"4 個 Gemmini 合計，{PE} 有做資源共用", "nand2_gates",
                    [whole(sum(v[0] for (side, _), v in after[c].items() if side == "in")) for c in CONFIGS], "assumed", f"{shared}；不含暫存器的 enable 與 reset"))
    for memory, use in SRAM_USE.items():
        info = [srams(name)[memory] for name in CONFIGS.values()]
        shapes = {c: f"{n} 個 {d} x {w}，每個 {PORTS[p]}，寫入遮罩每 {g} bits" for c, (n, d, w, p, g) in zip(CONFIGS, info)}
        text = shapes["sp_n128"] if len(set(shapes.values())) == 1 else "；".join(
            f"{a[:2]}：{shapes[a]}" for a in ("sp_n128", "dp_n128"))
        assert shapes["sp_n128"] == shapes["sp_n256"] and shapes["dp_n128"] == shapes["dp_n256"]
        inside = memory in ("mem_ext", "mem_0_ext")
        extra = "每個 Gemmini 4 個 bank" if memory == "mem_ext" else "每個 Gemmini 2 個 bank" if inside else "不屬於 Gemmini，四種相同，只列出"
        rows.append(row("sram", use if inside else f"Gemmini 以外：{use}", "sram_bits", [n * d * w for n, d, w, *_ in info], "rtl", f"{text}；{extra}"))
    base = t["sp_n128"]
    percent = lambda f: [f"{100 * f(t[c]):.4f}" for c in CONFIGS]
    for word, name in (("registers", "暫存器"), ("gates", "邏輯閘")):
        b = base[f"gemmini_{word}"]
        rows.append(row("compare", f"4 個 Gemmini 的{name}，比 sp_n128 多幾 %", "percent", percent(lambda x: x[f"gemmini_{word}"] / b - 1), "rtl", "不含 SRAM"))
        rows.append(row("compare", f"Gemmini 以外增加的{name}，是 sp_n128 的 4 個 Gemmini 的幾 %", "percent",
                        percent(lambda x: (x[f"outside_{word}"] - base[f"outside_{word}"]) / b), "rtl", "不含 SRAM"))
    return rows


# ---------------------------------------------------------------- 換算成 um2

# 每個製程的 sources.csv id。同一項有兩個時，第一個用在四種組合的欄位，兩個都用在 low、high
PROCESSES = {
    "ASAP7": dict(nand2=["asap7_nand2", "asap7_nand2_x1"], dff=["asap7_dff"], sram=["asap7_sram_density", "asap7_sram_density_thesis"]),
    "TSMC N5": dict(nand2=["tsmc_n5_nand2"], dff=["tsmc_n5_dff"], sram=["tsmc_n5_sram_density"]),
    "SkyWater sky130": dict(nand2=["sky130_nand2"], dff=["sky130_dff"], sram=["sky130_sram_density"]),
    "IHP SG13G2 130 nm": dict(nand2=["ihp130_nand2"], dff=["ihp130_dff"], sram=["ihp130_sram_density", "ihp130_sram_density_max"]),
}
BIT_CELL = {"TSMC N5": "tsmc_n5_1rw_cell"}                # 只用來核對：每 bit 的巨集面積一定大於 bit cell
SHORT = {"ASAP7": "ASAP7", "TSMC N5": "N5", "SkyWater sky130": "sky130", "IHP SG13G2 130 nm": "IHP 130 nm"}
DFF_HAS_RESET = {"IHP SG13G2 130 nm"}                     # 這個製程的 DFF 面積已經含 reset，不再加 reset 的閘
SCOPES = {"ASAP7 與 N5": ["ASAP7", "TSMC N5"], "4 個製程": list(PROCESSES)}
RATIO = "macro_ratio_1r1w_vs_1rw"                         # 只用 1R1W 對單 port、含周邊的巨集；只有 bit cell 的、2RW、1RW1R 不用
ARRAY = "運算陣列（PE、斜向延遲、轉置）"
YANKER = "AXI4UserYanker（每個 AXI ID 一個佇列，存來源編號）"


@lru_cache(None)
def sources():
    with (HERE / "sources.csv").open(encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def value(i):
    return float(sources()[i]["value"])


def ratios():
    """{面積比: [來源 id]}，由小到大。"""
    out = defaultdict(list)
    for i, r in sources().items():
        if r["quantity"] == RATIO:
            out[float(r["value"])].append(i)
    return dict(sorted(out.items()))


def parts(t, cost, ratio):
    """一種組合換成 um2。cost 是 (NAND2 um2, DFF um2, 單 port 密度 Mb/mm2, 算不算 enable 與 reset, DFF 是否已含 reset)。
    1 Mb/mm2 = 10^6 bits / 10^6 um2 = 每 um2 1 bit，所以位元數直接除以密度。"""
    nand2, dff, density, with_enable_reset, dff_has_reset = cost
    out = {}
    for side in ("gemmini", "outside"):
        extra = t[f"{side}_enable_reset_gates"] - (t[f"{side}_reset_gates"] if dff_has_reset else 0)
        out[side, "gates"] = t[f"{side}_gates"] * nand2
        out[side, "registers"] = t[f"{side}_registers"] * dff
        out[side, "enable_reset"] = extra * nand2 if with_enable_reset else 0
    for memory in ("scratchpad", "accumulator"):
        out["gemmini", memory] = t[f"{memory}_bits"] / density * (ratio if t[f"{memory}_1r1w"] else 1)
    return out


def total(p, side):
    return sum(v for (s, _), v in p.items() if s == side)


def costs(process):
    """這個製程的所有假設組合，第一個是代表。"""
    ids = PROCESSES[process]
    return [(value(n), value(d), value(m), er, process in DFF_HAS_RESET)
            for n, d, m, er in product(ids["nand2"], ids["dff"], ids["sram"], (True, False))]


def stated():
    """有寫製程的面積比（TSMC 與 NVIDIA 的專利沒有寫）。"""
    return [r for r, ids in ratios().items() if not all(sources()[i]["process"].startswith("沒有寫") for i in ids)]


def ws_only(t, sharing=""):
    """把陣列換成只有 WS、累加 22 bits 的版本。整個陣列都換掉，所以和 PE_4096 有沒有做資源共用無關：
    只有 WS 的 PE 沒有移位、捨入、飽和電路，沒有可以合併的（用 SHARING["share"] 轉，閘數不變）。閘數與暫存器取自 arch-params/hw_cost.csv 的 A（4 個 64x64）；enable 與 reset 依暫存器的比例縮小。"""
    with (HERE.parent / "arch-params/hw_cost.csv").open(encoding="utf-8") as f:
        a = {r["item"]: int(r["a_4x64"]) for r in csv.DictReader(f) if r["group"] == "array"}
    bits = a["PE 與 PE 之間的暫存器"] + a["斜向延遲與輸入暫存器（原有）"] + a["轉置用的暫存器"]
    gates, registers, enable, reset = logic("sp_n128", sharing)["in", ARRAY]           # 四種組合的陣列相同
    left = 1 - bits / registers
    return {**t, "gemmini_gates": t["gemmini_gates"] - gates + a["PE 的運算邏輯"], "gemmini_registers": t["gemmini_registers"] - registers + bits,
            "gemmini_enable_reset_gates": t["gemmini_enable_reset_gates"] - left * enable_reset(enable, reset),
            "gemmini_reset_gates": t["gemmini_reset_gates"] - left * enable_reset(0, reset)}


def differences(t, cost, ratio):
    """在同一組假設下，各項多出的 um2 與百分比。"""
    p = {c: parts(t[c], cost, ratio) for c in CONFIGS}
    base = total(p["sp_n128"], "gemmini")
    port = total(p["dp_n128"], "gemmini") - base
    inside = total(p["sp_n256"], "gemmini") - base
    outside = total(p["sp_n256"], "outside") - total(p["sp_n128"], "outside")
    both = total(p["dp_n256"], "gemmini") - base + total(p["dp_n256"], "outside") - total(p["dp_n128"], "outside")
    single = p["sp_n128"]["gemmini", "scratchpad"]
    percent = {"port": port / base, "inside": inside / base, "outside": outside / base, "n": (inside + outside) / base, "both": both / base,
               "port_vs_inside": port / inside, "port_vs_n": port / (inside + outside), "break_even": (inside + outside) / single,
               "n_dp": (inside + outside) / total(p["dp_n128"], "gemmini")}
    return {"base": base, "port": port, "inside": inside, "outside": outside}, {k: 100 * v for k, v in percent.items()}


def span(ts, processes, which, name, only=None):
    """(low, high)：ts 裡每一份 totals()、這些製程、所有密度、所有面積比（或 only 指定的）裡的最小與最大。which 0 是 um2、1 是百分比。"""
    values = [differences(t, c, r)[which][name] for t in ts for x in processes for c in costs(x) for r in (only or ratios())]
    return min(values), max(values)


COMPARE = {       # 名稱：(說明, 註解)
    "port": ("雙 port 多的面積，是 4 個 Gemmini 的幾 %", ""),
    "inside": ("N = 256 在 Gemmini 內多的面積，是 4 個 Gemmini 的幾 %", ""),
    "outside": ("N = 256 在 Gemmini 以外多的面積，是 4 個 Gemmini 的幾 %", "分子不在分母裡；超過 9 成在 AXI4UserYanker"),
    "n": ("N = 256 內外合計多的面積，是 4 個 Gemmini 的幾 %", ""),
    "n_dp": ("N = 256 內外合計多的面積，是雙 port 版 4 個 Gemmini 的幾 %", "分母改成 dp_n128"),
    "both": ("兩項都做，內外合計多的面積，是 4 個 Gemmini 的幾 %", ""),
    "port_vs_inside": ("雙 port 多的面積，是 N = 256 在 Gemmini 內多的幾 %", "大於 100 表示雙 port 較大"),
    "port_vs_n": ("雙 port 多的面積，是 N = 256 內外合計多的幾 %", "大於 100 表示雙 port 較大"),
    "break_even": ("雙 port SRAM 要比單 port 大幾 %，多的面積才等於 N = 256 內外合計多的", "例如 80 表示面積比 1.8"),
}
BASE = "分母是 sp_n128 的 4 個 Gemmini，含 scratchpad 與 accumulator，不含 CPU、L2、匯流排"


def literature_rows():
    """group 是 area 與 compare，用 sources.csv 換算。"""
    rows, ts, empty = [], assumptions(), [""] * 4
    t, shared = ts                                             # 四種組合的欄位用沒有做資源共用的
    ratio_ids = [i for ids in ratios().values() for i in ids]
    lowest, highest = min(ratios()), max(ratios())
    whole = lambda x: str(int(round(x)))
    percent = lambda x: f"{x:.2f}"
    ids_of = lambda processes: ";".join(i for x in processes for ids in PROCESSES[x].values() for i in ids)
    for x, ids in PROCESSES.items():
        first = costs(x)[0]
        used = {k: v[0] for k, v in ids.items()}
        soft = "assumed" if x == "TSMC N5" else "literature"
        add = lambda item, f, basis, note, src: rows.append(row("area", f"{SHORT[x]}：{item}", "um2", [whole(f(c)) for c in CONFIGS], basis, note, sources=src))
        p = {(c, r): parts(t[c], first, r) for c in CONFIGS for r in ratios()}
        add("4 個 Gemmini 的邏輯閘", lambda c: p[c, lowest]["gemmini", "gates"], soft, "", used["nand2"])
        add(f"4 個 Gemmini 的邏輯閘，{PE} 有做資源共用", lambda c: parts(shared[c], first, lowest)["gemmini", "gates"], "assumed", "下面的合計用沒有做的那一列", used["nand2"])
        add("4 個 Gemmini 的暫存器", lambda c: p[c, lowest]["gemmini", "registers"], soft, "DFF 已含 reset" if x in DFF_HAS_RESET else "", used["dff"])
        add("4 個 Gemmini 的暫存器 enable 與 reset", lambda c: p[c, lowest]["gemmini", "enable_reset"], "assumed",
            "只有 enable，reset 已含在 DFF" if x in DFF_HAS_RESET else "", used["nand2"])
        add("N 改變時 Gemmini 以外多出的面積", lambda c: total(p[c, lowest], "outside") - total(p[c[:2] + "_n128", lowest], "outside"), "assumed",
            "比 N = 128 多的，含暫存器的 enable 與 reset", ";".join(used[k] for k in ("nand2", "dff")))
        for r in (lowest, highest):
            src = ";".join([used["sram"], *ratios()[r]])
            add(f"scratchpad，面積比 {r:g}", lambda c: p[c, r]["gemmini", "scratchpad"], soft, "單 port 不乘面積比", src)
            add(f"accumulator，面積比 {r:g}", lambda c: p[c, r]["gemmini", "accumulator"], soft, "四種組合都是 1R1W，都要乘面積比", src)
            add(f"4 個 Gemmini 合計，面積比 {r:g}", lambda c: total(p[c, r], "gemmini"), "assumed", "上面各項相加，含暫存器的 enable 與 reset；不含 CPU、L2、匯流排",
                ";".join([*used.values(), *ratios()[r]]))
        for name, item in (("base", "4 個 Gemmini 合計，單 port、N = 128"), ("port", "雙 port 比單 port 多的面積"), ("inside", "N = 256 在 Gemmini 內多的面積"), ("outside", "N = 256 在 Gemmini 以外多的面積")):
            low, high = span(ts, [x], 0, name)
            rows.append(row("area", f"{SHORT[x]}：{item}", "um2", empty, "assumed", "", whole(low), whole(high), ";".join([ids_of([x]), *(ratio_ids if name in ("base", "port") else [])])))
    rows.append(row("compare", "scratchpad 的 SRAM，雙 port 比單 port 多幾 %", "percent", empty, "literature", "只看 SRAM，和製程密度無關",
                    percent(100 * (lowest - 1)), percent(100 * (highest - 1)), ";".join(ratio_ids)))
    for scope, processes in [*SCOPES.items(), *((SHORT[x], [x]) for x in PROCESSES)]:
        src = ";".join([ids_of(processes), *ratio_ids])
        for name, (item, note) in COMPARE.items():
            rows.append(row("compare", f"{scope}：{item}", "percent", empty, "assumed", "；".join(filter(None, [note, BASE if name in ("port", "inside", "outside", "n", "both") else ""])),
                            *map(percent, span(ts, processes, 1, name)), src))
    for scope, processes in SCOPES.items():
        for r, ids in ratios().items():
            rows.append(row("compare", f"{scope}：{COMPARE['port'][0]}，面積比 {r:g}", "percent", empty, "assumed", "面積比固定，範圍只來自製程與密度",
                            *map(percent, span(ts, processes, 1, "port", [r])), ";".join([ids_of(processes), *ids])))
    named = [i for r in stated() for i in ratios()[r]]
    intel = [r for r, ids in ratios().items() if ids[0].startswith("intel14")]
    late = totals("share_late")
    for scope, processes in SCOPES.items():
        for name in ("port", "inside", "outside", "n", "both"):
            for label, use, only, note, ids in (
                    (f"{PE} 沒有做資源共用", [t], None, "第一版的範圍，留著對照", ratio_ids),
                    ("只用有寫製程的面積比", ts, stated(), f"面積比 {min(stated()):g}～{max(stated()):g}，不含沒有寫製程的兩篇專利", named)):
                rows.append(row("compare", f"{scope}，{label}：{COMPARE[name][0]}", "percent", empty, "assumed", f"{note}；{BASE}", *map(percent, span(use, processes, 1, name, only)),
                                ";".join([ids_of(processes), *ids])))
        for name in ("port", "n", "both"):
            rows.append(row("compare", f"{scope}，{PE} 的資源共用換另一種步驟順序：{COMPARE[name][0]}", "percent", empty, "assumed", f"只看步驟順序的影響，不在其他列的範圍裡；{BASE}",
                            *map(percent, span([t, late], processes, 1, name)), ";".join([ids_of(processes), *ratio_ids])))
        rows.append(row("compare", f"{scope}，Intel 的 14.5 Mb/mm2 若以 10^6 bits 計：{COMPARE['port'][0]}", "percent", empty, "assumed",
                        f"只用 Intel 的三個面積比，都除以 1.048576（1R1W 的密度是以 2^20 bits 計）；{BASE}",
                        *map(percent, span(ts, processes, 1, "port", [r / 1.048576 for r in intel])), ";".join([ids_of(processes), *(i for r in intel for i in ratios()[r])])))
    ws = [{c: ws_only(v, kind) for c, v in x.items()} for kind, x in zip(("", "share"), ts)]
    for scope, processes in SCOPES.items():
        for name in ("port", "inside", "outside", "n"):
            rows.append(row("compare", f"{scope}，陣列換成只有 WS：{COMPARE[name][0]}", "percent", empty, "assumed",
                            "對照用。陣列取自 arch-params/hw_cost.csv 的公式（只有 WS、累加 22 bits），不是這份 RTL；其他部分不變。整個陣列都換掉，所以 PE_4096 有沒有做資源共用不影響這一列", *map(percent, span(ws, processes, 1, name)),
                            ";".join([ids_of(processes), *ratio_ids])))
    return rows


def all_rows():
    rows = [{k: str(v) for k, v in r.items()} for r in rtl_rows() + literature_rows()]
    keys = Counter((r["group"], r["item"], r["unit"]) for r in rows)
    assert max(keys.values()) == 1, "key 重複"
    return rows


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def details():
    """逐模組、逐記憶體的明細，給重算的人對。"""
    fields = "combo,side,group,module,key,instances,gates,register_bits,enable_bits,reset_bits,declared_bits".split(",")
    rows = []
    for combo, name in CONFIGS.items():
        count, example = tally(name)
        outside = changed(combo)
        for (side, label, k), n in count.items():
            n = n if side == "in" else outside.get((label, k), 0)
            if k and n:
                module = example[side, label, k][1]
                rows.append(dict(zip(fields, [combo, side, label, module, k, n, *cells(k), declared_bits(name, module)])))
    write_csv(WORK / "modules.csv", fields, rows)
    fields = "combo,memory,use,instances,depth,width,ports,mask_bits,total_bits".split(",")
    write_csv(WORK / "sram.csv", fields, [dict(zip(fields, [c, m, SRAM_USE[m], n, d, w, p, g, n * d * w]))
                                         for c, name in CONFIGS.items() for m, (n, d, w, p, g) in srams(name).items()])


# ---------------------------------------------------------------- 自我檢查

TOY = """module toy(input clock, en, reset, input [7:0] a, b, output [7:0] x, n, output reg [7:0] q, output reg [3:0] r, output [4:0] c);
  assign x = a ^ b;
  assign n = a & b;
  always @(posedge clock) begin if (en) q <= a; if (reset) r <= 0; else r <= b[3:0]; end
  toy_child c0(.clock(clock), .d(a[4:0]), .q(c));
`ifndef SYNTHESIS
  reg [99:0] only_simulation; always @(posedge clock) only_simulation <= {100{a[0]}};
`endif
  reg [6:0] only_assert; always @(posedge clock) begin only_assert <= a[6:0]; end
  always @(posedge clock) assert (only_assert != 7'd3);
endmodule
module toy_ram(input clock, we, input [1:0] wa, ra, input [2:0] d, output [2:0] q);
  reg [2:0] Memory[0:3]; always @(posedge clock) if (we) Memory[wa] <= d;
  assign q = Memory[ra];
endmodule
"""


def toy_checks(add):
    """手算得出的小模組。"""
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        d = Path(d)
        (d / "toy.sv").write_text(TOY)
        for top in ("toy", "toy_ram"):
            problem = run_yosys(d / f"{top}.json", d / "toy.sv", top, SCRIPT.replace("{more}", ""))
            add(f"yosys 轉得出 {top}", problem, None)
        add("enable 與 reset 換成閘數對手算：8 個 MUX（24）加 4 個 AND（6）", enable_reset(8, 4), 30.0)
        # 8 個 XOR（24）加 8 個 AND（12）；暫存器 q 8、r 4；子模組、ifndef SYNTHESIS、只給 assert 用的都不算
        add("小模組：閘數、暫存器、enable、reset 對手算", read_cells(d / "toy.json"), (36.0, 12, 8, 4))
        gates, bits, enable, _ = read_cells(d / "toy_ram.json")
        add("4 x 3 的小記憶體：12 bits 暫存器，都有 enable", (bits, enable), (12, 12))
        # 讀取是 3 個 4 選 1，每個 3 個 MUX，共 27。寫入解碼最少 6 個 AND、2 個 NOT（10）；
        # 最多每個 word 各用 2 個 AND、不共用（8 個），yosys 另外把資料與位址先和 we 做 AND（3 + 2 個），共 13 個 AND、2 個 NOT（20.5）
        add("4 x 3 的小記憶體：閘數在手算的 37 到 47.5 之間", 37 <= gates <= 47.5, True)


def mesh_bits(d, p=20):
    """64x64 陣列 PE 之間的暫存器：每個 PE 一組 a 8、b p、d p、控制 7、valid 1、id 3、last 1；第 0 列的 b、d 是 8 bits；最下面一列再送出。"""
    return d * d * (8 + 2 * p + 12) - 2 * d * (p - 8) + 2 * p * d + 6


def rtl_checks(add, combos=tuple(CONFIGS)):
    for combo in combos:
        name = CONFIGS[combo]
        count = Counter(m for m, _ in instances(name))
        direct = verilog_counts(name)
        wrong = {m for m in count | direct if count[m] != direct[m]}
        add(f"{combo}：實例數和直接由 Verilog 數的不同的模組", sorted(wrong)[:5], [])
        add(f"{combo}：只在模擬用的模組被算進去", sorted(m for m in count if re.match(r"TLMonitor|plusarg_reader|Sim[A-Z]", m))[:5], [])
        add(f"{combo}：Gemmini 與 PE 的個數", (count["Gemmini"], count["PE_4096"], count["PE"]), (4, 4 * 4096, 4 * 4096))
        n = int(combo[-3:])
        text = source(name, "XactTracker").read_text()
        add(f"{combo}：記錄表剛好 {n} 筆", (f"entries_{n - 1}_valid" in text, f"entries_{n}_valid" in text), (True, False))
        # 每個實例只屬於一組：各組加起來等於不分組直接加
        plain = [0.0, 0, 0, 0]
        for m, path in instances(name):
            if "Gemmini" in (*path, m) and key(name, m):
                plain = [a + b for a, b in zip(plain, cells(key(name, m)))]
        grouped = [sum(v[i] for (s, _), v in logic(combo).items() if s == "in") for i in range(4)]
        add(f"{combo}：Gemmini 各組加起來等於逐個實例直接加", grouped, plain)
        # SRAM
        for memory, (k, depth, width, ports, _) in srams(name).items():
            add(f"{combo}：{memory} 深度 x 寬度對 SRAM 描述裡的陣列", depth * width, behavioural_bits(name, memory))
            add(f"{combo}：{memory} 的 port 對 Verilog 的接腳", PORTS[ports], port_pins(name, memory.removesuffix("_ext")))
            add(f"{combo}：{memory} 的實例數對 Verilog", k, direct[memory])
        add(f"{combo}：scratchpad 4 x 512 KiB、accumulator 4 x 256 KiB",
            (totals()[combo]["scratchpad_bits"], totals()[combo]["accumulator_bits"]), (4 * 512 * 8192, 4 * 256 * 8192))
        add(f"{combo}：scratchpad 每個 bank 的 port", PORTS[srams(name)["mem_ext"][3]], "1 個讀寫共用" if combo.startswith("sp") else "1 個讀、1 個寫")
        add(f"{combo}：沒有歸類的 SRAM", sorted({m for m in count if m.endswith("_ext")} ^ set(SRAM_USE)), [])


def whole_checks(add):
    """不分組合的 RTL 核對。"""
    raw = {k: raw_bits(YOSYS / f"{k}.raw.json") for k in needed()}
    add("yosys 最佳化前的暫存器和 Verilog 宣告不同的模組", [m for k, (name, m) in needed().items() if raw[k] != declared_bits(name, m)], [])
    add("最佳化後暫存器反而變多的模組", [m for k, (_, m) in needed().items() if cells(k)[1] > raw[k]], [])
    for depth, width in ((31, 21), (32, 21), (47, 23), (48, 23)):
        name = "Quad64Dp" if width == 21 else "Quad64DpN256"
        add(f"ram_{depth}x{width} 是 {depth} x {width} bits 的暫存器", cells(key(name, f"ram_{depth}x{width}"))[1], depth * width)
    add("Mesh 的暫存器對公式", cells(key("Quad64Dp", "Mesh"))[1], mesh_bits(64))
    side = lambda name, s: Counter({k: v for k, v in tally(name)[0].items() if k[0] == s})
    for a, b in (("Quad64Sp", "Quad64Dp"), ("Quad64SpN256", "Quad64DpN256")):
        add(f"{a} 和 {b}：Gemmini 以外完全相同", side(a, "out") == side(b, "out"), True)
    for combo, one in ONE.items():
        four = Counter({k: 4 * v for k, v in side(one, "in").items()})
        add(f"{combo}：4 個時的每個 Gemmini 和 1 個 64x64 的 Verilog 相同", side(CONFIGS[combo], "in") == four, True)


# 用紙筆由電路結構數的閘數，不看 yosys 的輸出，也不用 cells()。只數一定要有的電路，不算扇出、解碼的重複與工具的額外邏輯，
# 所以工具的結果應該比較大。訂 1.0～1.6 倍：多一倍、少一半都一定在範圍外。這個範圍是看過工具的結果（1.06～1.47 倍）之後訂的。
HAND = (1.0, 1.6)


def hand_adder(n):
    """n bits 加法器（Brent-Kung，yosys 用的那種）：每 bit 的 generate、propagate 各一個閘，字首運算的節點，最後每 bit 一個 XOR。"""
    return n * (1.5 + 3) + (2 * n - 2 - n.bit_length()) * 4.5 + n * 3


def hand_mul_add(a, b, n):
    """a x b 的乘法再加一個 n bits 的數：部分乘積每 bit 一個 AND；full adder（2 XOR、2 AND、1 OR = 10.5）每個消掉 1 bit，壓到剩 2 列，再用加法器。"""
    return a * b * 1.5 + (a * b + n - 2 * n) * 10.5 + hand_adder(n)


def hand_pe(copies):
    """PE_4096，不含 MacUnit。c1、c2 有效的是 20 bits，高 12 bits 是符號。copies 是移位、捨入、飽和電路有幾套。MUX、XOR 是 3，AND、OR 是 1.5。"""
    one = (5 * 19 * 3            # 算術右移：5 級，每級 19 個 MUX（最高位是符號，不用選）
           + 20 * 3              # 捨入用的那一個 bit：20 選 1
           + 19 * 4 * 1.5        # 更低的 bits 有沒有 1：遮罩解碼、AND、OR
           + 20 * (3 + 1.5)      # 捨入的加 1：每 bit 一個 XOR、一個 AND
           + 20 * 3 + 10)        # 飽和：選擇與比較
    both = (30                   # 移位量減 1，以及要不要移位
            + 2 * 20 * 3         # c1、c2 的輸入各二選一
            + (8 + 20 + 20) * 3  # 送給乘法器的 weight、送給加法器的部分和（c1 或 c2，再選 io_in_b）
            + 20 * 3             # io_out_b 二選一
            + 2 * 20 * 3 + 10)   # io_out_c：WS 時選 c1 或 c2，再選 WS 或 OS；暫存器的 enable
    return copies * one + (copies - 1) * 20 * 3 + both


def hand_memory(depth, width):
    """用暫存器做的記憶體，一個讀、一個寫：讀取每 bit 是 depth 選 1，寫入每個 word 兩個 AND。"""
    return (depth - 1) * width * 3 + depth * 2 * 1.5


def gate_checks(add):
    """主要模組的閘數對紙筆數的。Gemmini 內涵蓋約 9 成邏輯閘；Gemmini 以外涵蓋 AXI4UserYanker。"""
    def near(what, got, hand):
        add(f"{what}：{got:,.0f} 是紙筆數的 {hand:,.0f} 的 {got / hand:.2f} 倍，應該在 {HAND[0]}～{HAND[1]}", HAND[0] <= got / hand <= HAND[1], True)

    gates = lambda module, name="Quad64Dp": cells(key(name, module))[0]
    pe = key("Quad64Dp", PE)
    near(f"{PE}，照 RTL 兩套", gates(PE), hand_pe(2))
    near(f"{PE}，資源共用後一套", cells(pe, "share")[0], hand_pe(1))
    add(f"{PE} 資源共用前後的暫存器、enable、reset 相同，都是 c1、c2 各 20 bits 加 last_s", (cells(pe)[1:], cells(pe, "share")[1:]), ((41, 41, 0),) * 2)
    near("MacUnit：8 x 8 加 20 bits", gates("MacUnit"), hand_mul_add(8, 8, 20))
    near("MulAddRecFN_e8_s24：24 x 24 加 48 bits", gates("MulAddRecFN_e8_s24"), hand_mul_add(24, 24, 48))
    for combo, name in CONFIGS.items():
        n = int(combo[-3:])
        fields = re.findall(r"^\s*reg\s+(?:\[(\d+):0\]\s*)?entries_0_\w+;", re.sub(r"//.*", "", source(name, "XactTracker").read_text()), re.M)
        width = sum(int(w or 0) + 1 for w in fields)
        near(f"{combo}：XactTracker，{n} 筆、每筆 {width} bits", gates("XactTracker", name), hand_memory(n, width))
        for sharing, copies in (("", 2), ("share", 1)):
            near(f"{combo}：陣列，{4 * 4096} 個 PE{'，有做資源共用' if sharing else ''}", logic(combo, sharing)["in", ARRAY][0], 4 * 4096 * (hand_pe(copies) + hand_mul_add(8, 8, 20)))
        # 每個記憶體通道的 AXI ID 是 6 bits，讀與寫各 64 個佇列；其中 90 個深 32（N = 256 是 48），38 個深 31（47）。每筆 21 bits（23）
        extra, width, pointer = {128: (0, 21, 5), 256: (16, 23, 6)}[n]
        queues = {32 + extra: 90, 31 + extra: 38}
        got = logic(combo)["out", YANKER]
        add(f"{combo}：AXI4UserYanker 的佇列，每個通道 2 x 64 個", sum(queues.values()), 2 * 64)
        add(f"{combo}：AXI4UserYanker 的暫存器：16 個通道，每個佇列有資料、讀寫兩個指標、1 bit 滿", got[1], 16 * sum(q * (d * width + 2 * pointer + 1) for d, q in queues.items()))
        near(f"{combo}：AXI4UserYanker", got[0], 16 * sum(q * hand_memory(d, width) for d, q in queues.items()))


def share_checks(add):
    """重新轉一次，證明 PE_4096 做資源共用後功能和 RTL 相同，而且和存起來的結果相同。"""
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        for kind in SHARING:
            add(f"{PE} 做資源共用（{kind}）後，證明功能和 RTL 相同", share_pe(kind, Path(d)), None)
            k = key("Quad64Dp", PE)
            add(f"{PE} 做資源共用（{kind}）：重新轉的和存起來的相同", read_cells(Path(d) / f"{k}.{kind}.json"), cells(k, kind))


FLAT = "Quad64DpN256"


def flat(add, top, script):
    """把一個子樹攤平再轉：(每種模組在一份裡有幾個, 結果)。"""
    count = Counter(m for m, path in instances(FLAT) if top in (*path, m))
    each = {m: n // count[top] for m, n in count.items()}
    with tempfile.TemporaryDirectory(dir=WORK) as d:
        out = Path(d) / "flat.json"
        problem = run_yosys(out, " ".join(str(source(FLAT, m)) for m in each), top, "flatten; " + script)
        add(f"yosys 轉得出攤平的 {top}", problem, None)
        return each, raw_bits(out) if not script else read_cells(out)


def flat_exact_checks(add):
    """整個子樹攤平，和逐個模組乘實例數相加比，確認子模組沒有漏算或重複算。不最佳化，必須完全相同。"""
    each, bits = flat(add, "AccPipeShared", "")
    add("AccPipeShared（含 64 個 AccPipe）攤平、不最佳化的暫存器，對逐個模組相加", bits, sum(n * declared_bits(FLAT, m) for m, n in each.items()))


def flat_near_checks(add):
    """同上，但最佳化。攤平後，上層沒用到的佇列欄位會被拿掉，所以只會變少。"""
    each, got = flat(add, "LoadController", SCRIPT.replace("{more}", ""))
    for i, what in ((0, "閘數"), (1, "暫存器")):
        total = sum(n * cells(key(FLAT, m))[i] for m, n in each.items())
        add(f"LoadController 攤平後的{what} {got[i]:.0f}，比逐個模組相加的 {total:.0f} 少 0%～10%", 0.9 <= got[i] / total <= 1, True)


def recalculated():
    """sources.csv 的每一筆，只由 quote 的原文（容量由 url 的檔名）重算 value。"""
    s, out = sources(), {}
    quote = lambda i: s[i]["quote"]
    first = lambda pattern, i, field="quote": float(re.search(pattern, s[i][field])[1])
    sizes = lambda i: [float(a) * float(b) for a, b in re.findall(r"SIZE ([\d.]+) BY ([\d.]+)", quote(i))]
    for i in s:
        if s[i]["quantity"] in ("nand2_area", "dff_area") and "SIZE" in quote(i):
            out[i], = sizes(i)
        elif i.startswith("ihp130_ratio"):
            out[i] = sizes(i)[0] / sizes(i)[1]
        elif i.startswith(("ihp130_sram", "asap7_sram")) and "SIZE" in quote(i):
            shape = re.search(r"/(?:srambank_|RM_IHPSG13_1P_)([\dx]+)_", s[i]["url"])[1]      # 例如 256x4x64
            bits = 1
            for x in shape.split("x"):
                bits *= int(x)
            out[i] = bits / sizes(i)[0]
        elif i.startswith("alt_split"):
            n = int(i[-2])                                    # 切成幾顆：2 顆用第二個 SIZE，4 顆用第三個
            out[i] = n * sizes(i)[n // 2] / sizes(i)[0]
        elif i.startswith("sky130_ratio_macro"):
            (w2, h2), (w1, h1) = [[float(x) for x in half.split()[-2:]] for half in quote(i).split(" ... ")]
            out[i] = w2 * h2 / (w1 * h1)
    w, h = map(float, quote("sky130_sram_density").split()[-2:])
    out["sky130_sram_density"] = 8 * first(r"SRAM12 (\d+) 1RW", "sky130_sram_density") / (w * h)
    a, b = map(float, re.findall(r"([\d.]+)µm2", quote("sky130_ratio_cell")))
    out["sky130_ratio_cell"] = a / b
    out["asap7_sram_density_thesis"] = 1024 * first(r"\((\d+)k-bit\)", "asap7_sram_density_thesis") / first(r"occupies (\d+) µm2", "asap7_sram_density_thesis")
    # TSMC N5、N7：寬是幾個 CGP，乘上 cell 的高。N7 的每個 cell 再加一個 CGP
    height, pitch = first(r"height of (\d+)nm", "tsmc_n5_nand2"), first(r"CGP of (\d+)nm", "tsmc_n5_nand2")
    height7, pitch7 = map(float, re.search(r"H(\d+)g(\d+)", quote("tsmc_n7_nand2")).groups())
    for cell, pattern in (("nand2", r"width of (\d+)x CGP"), ("dff", r"presented (\d+)x CGP")):
        out[f"tsmc_n5_{cell}"] = first(pattern, f"tsmc_n5_{cell}") * pitch * height / 1e6
        out[f"tsmc_n7_{cell}"] = (first(pattern, f"tsmc_n7_{cell}") + 1) * pitch7 * height7 / 1e6
    out["tsmc_n5_sram_density"] = first(r"([\d.]+) Mib", "tsmc_n5_sram_density") * 2 ** 20 / 1e6
    out["tsmc_n5_1rw_cell"] = first(r"^N5's ([\d.]+)", "tsmc_n5_1rw_cell")
    # Intel 14 nm：Fig. 11 的表依序是較早的設計、高速型、高密度型
    table = [float(x) for x in re.search(r"Density \(Mb/mm2\) \| ([\d.| ]+)", quote("intel14_1r1w_density_other_fast"))[1].split(" | ")]
    density = {"previous": table[0], "fast": table[1], "dense": first(r"density of ([\d.]+) Mb", "intel14_1r1w_density")}
    cell = {"dense": first(r"([\d.]+) μm2 in the proposed", "intel14_1r1w_cell_dense"), "previous": first(r"vs ([\d.]+) μm2", "intel14_1r1w_cell_previous"),
            "fast": first(r"(0\.112)", "intel14_1r1w_cell_fast", "location")}          # 這一個在圖片裡，原文欄沒有
    out["intel14_1r1w_density"] = density["dense"]
    out["intel14_1rw_density"], out["intel14_1rw_cell"] = first(r"([\d.]+) Mbits per", "intel14_1rw_density"), first(r"a ([\d.]+)µm", "intel14_1rw_cell")
    for kind in density:
        if kind != "dense":
            out[f"intel14_1r1w_density_other_{kind}"] = density[kind]
        out[f"intel14_1r1w_cell_{kind}"] = cell[kind]
        out[f"intel14_ratio_macro_{kind}"] = out["intel14_1rw_density"] / density[kind]
        out[f"intel14_ratio_cell_{kind}"] = cell[kind] / out["intel14_1rw_cell"]
    for i in ("stanford16_ratio_macro", "stanford16_ratio_macro_arxiv"):
        out[i] = first(r"around ([\d.]+)× larger", i)
    out["nvidia_patent_ratio"] = {"double": 2}[re.search(r"approximately (\w+) the area", quote("nvidia_patent_ratio"))[1]]
    out["tsmc_patent_ratio"] = first(r"may be ([\d.]+) times", "tsmc_patent_ratio")
    out["tsmc16_1r1w_cell"], out["tsmc16_1rw_cell"] = first(r"64kb \| ([\d.]+)", "tsmc16_1r1w_cell"), first(r"([\d.]+)um", "tsmc16_1rw_cell")
    out["tsmc16_ratio_cell"] = out["tsmc16_1r1w_cell"] / out["tsmc16_1rw_cell"]
    # TSMC 3 nm 與其他做法
    out["tsmc_n3_sram_density_hd"], out["tsmc_n3_sram_density_hc"] = first(r"([\d.]+)-Mbit", "tsmc_n3_sram_density_hd"), first(r"([\d.]+) Mbit", "tsmc_n3_sram_density_hc")
    out["alt_pump_n3_1r1w"], out["alt_pump_n3_2rw"] = first(r"([\d.]+) Mb/mm2", "alt_pump_n3_1r1w"), first(r"([\d.]+)Mbit", "alt_pump_n3_2rw")
    for kind in ("hc", "hd"):
        out[f"alt_pump_n3_ratio_{kind}"] = out[f"tsmc_n3_sram_density_{kind}"] / out["alt_pump_n3_1r1w"]
    compared = re.search(r"Bit density \.\.\. (.*?) \.\.\.", quote("renesas28_1r1w_density"))[1].split()        # Table III 依序是六種設計
    out["renesas28_1r1w_density"], out["alt_pump_16_1r1w"] = float(compared[3]), float(compared[4])
    out["alt_pump_nvidia"] = 1.0 if "with the area efficiency of a one-port SRAM" in quote("alt_pump_nvidia") else 0.0
    out["alt_wide_fetch_stanford16"] = 1 - first(r"(\d+)% smaller", "alt_wide_fetch_stanford16") / 100
    return out


def source_checks(add):
    """sources.csv 的 value 都由 quote 重算。原文有沒有抄錯，要對下載的檔案（.work/area/tools/make_sources.py，不進 git）。"""
    want = recalculated()
    add("sources.csv 每一筆都有由原文重算", sorted(set(sources()) ^ set(want)), [])
    digits = {i: len(r["value"].partition(".")[2]) for i, r in sources().items()}
    add("value 和由原文重算的不同（四捨五入到寫出來的位數）", [f"{i}：{value(i)}，重算 {want[i]:.5g}" for i in want if abs(value(i) - want[i]) > 0.5001 * 10 ** -digits[i]], [])
    # 量的種類對不對：cell 的名稱與數量要一致
    names = {"nand2_area": r"nand2", "dff_area": r"dff|dfxtp|dfrbpq|flipflop"}
    add("NAND2 與 DFF 的面積取自名稱相符的 cell", [i for i, r in sources().items() if r["quantity"] in names and not re.search(names[r["quantity"]], r["quote"], re.I)], [])


def area_checks(add):
    """換算成 um2 的部分。手算的例子、來源有沒有用對，再用 CSV 的列互相對。"""
    # 手算：NAND2 2 um2、DFF 10 um2、密度 4 Mb/mm2（每 um2 4 bits）、面積比 3
    toy = lambda **k: dict(gemmini_gates=100, gemmini_registers=20, gemmini_enable_reset_gates=15, gemmini_reset_gates=5, outside_gates=10, outside_registers=2,
                           outside_enable_reset_gates=6, outside_reset_gates=0, scratchpad_bits=800, accumulator_bits=400, scratchpad_1r1w=False, accumulator_1r1w=True) | k
    t = {"sp_n128": toy(), "dp_n128": toy(scratchpad_1r1w=True), "sp_n256": toy(gemmini_registers=24, outside_gates=30),
         "dp_n256": toy(scratchpad_1r1w=True, gemmini_registers=24, outside_gates=30)}
    cost = (2, 10, 4, True, False)
    # 200 + 200 + 30 + scratchpad 200 + accumulator 300 = 930；雙 port 多 400；N 內多 40、外多 40
    p = parts(t["sp_n128"], cost, 3)
    add("手算：單 port 版各項 um2", [p["gemmini", k] for k in ("gates", "registers", "enable_reset", "scratchpad", "accumulator")], [200, 200, 30, 200, 300])
    add("手算：DFF 已含 reset、不算 enable 與 reset", [parts(t["sp_n128"], (*cost[:3], *x), 3)["gemmini", "enable_reset"] for x in ((True, True), (False, False))], [20, 0])
    um2, percent = differences(t, cost, 3)
    add("手算：多出的 um2", um2, {"base": 930, "port": 400, "inside": 40, "outside": 40})
    add("手算：百分比", {k: round(v, 6) for k, v in percent.items()},
        {k: round(100 * a / b, 6) for k, (a, b) in dict(port=(400, 930), inside=(40, 930), outside=(40, 930), n=(80, 930), both=(480, 930),
                                                       port_vs_inside=(400, 40), port_vs_n=(400, 80), break_even=(80, 200), n_dp=(80, 1330)).items()})
    smaller = {c: {**v, "gemmini_gates": 50} for c, v in t.items()}      # 邏輯閘 100 變 50，分母 930 變 830
    add("手算：兩份 totals 的範圍取兩份合起來的最小與最大", [round(x, 6) for x in span([t, smaller], ["ASAP7"], 0, "base", [1])],
        [round(f(differences(x, c, 1)[0]["base"] for x in (t, smaller) for c in costs("ASAP7")), 6) for f in (min, max)])
    # 來源
    add("有寫製程的面積比：Stanford 2.5 與 Intel 三個", stated(), [2.5, 2.589, 2.843, 3.625])
    add("sources.csv 的面積比：最低與最高", (min(ratios()), max(ratios())), (1.5, 3.625))
    add("面積比至少 3 個獨立來源", len({i.split("_")[0] for ids in ratios().values() for i in ids}) >= 3, True)
    want = {"nand2": ("nand2_area", "um2"), "dff": ("dff_area", "um2"), "sram": ("macro_density_1rw", "Mb/mm2")}
    add("每個製程用的來源，製程、數量、單位都對", [i for x, ids in PROCESSES.items() for k, v in ids.items() for i in v
        if not sources()[i]["process"].startswith(x) or (sources()[i]["quantity"], sources()[i]["unit"]) != want[k]], [])
    add("每 bit 的巨集面積大於 bit cell", [x for x, i in BIT_CELL.items() if 1 / value(PROCESSES[x]["sram"][0]) <= value(i)], [])
    # CSV 的列互相對
    rows = {(r["group"], r["item"]): r for r in literature_rows()}
    add("引用的來源都在 sources.csv", sorted({i for r in rows.values() for i in r["sources"].split(";")} - set(sources())), [])
    add("low 不大於 high，而且和四種組合的欄位不會同時有值", [k for k, r in rows.items() if bool(r["low"]) == bool(r["sp_n128"]) or (r["low"] and float(r["low"]) > float(r["high"]))], [])
    for x, short in SHORT.items():
        get = lambda item: [int(rows["area", f"{short}：{item}"][c]) for c in CONFIGS]
        each = [get("4 個 Gemmini 的邏輯閘"), get("4 個 Gemmini 的暫存器"), get("4 個 Gemmini 的暫存器 enable 與 reset")]
        for r in (min(ratios()), max(ratios())):
            sp, acc, whole = get(f"scratchpad，面積比 {r:g}"), get(f"accumulator，面積比 {r:g}"), get(f"4 個 Gemmini 合計，面積比 {r:g}")
            add(f"{short}，面積比 {r:g}：各項相加等於合計（四捨五入差 3 以內）", all(abs(sum(v) - w) <= 3 for *v, w in zip(*each, sp, acc, whole)), True)
            add(f"{short}，面積比 {r:g}：雙 port 的 scratchpad 是單 port 的幾倍", round(sp[1] / sp[0], 4), r)
            add(f"{short}，面積比 {r:g}：四種組合的 accumulator 相同，是單 port scratchpad 的一半乘面積比", (len(set(acc)), round(acc[0] / sp[0], 4)), (1, r / 2))
            for name, got in (("port", whole[1] - whole[0]), ("inside", whole[2] - whole[0])):
                q = 100 * got / whole[0]
                low, high = (float(rows["compare", f"{short}：{COMPARE[name][0]}"][k]) for k in ("low", "high"))
                add(f"{short}，面積比 {r:g}：由合計列算出的 {name} 百分比 {q:.2f} 在範圍內", low - 0.01 <= q <= high + 0.01, True)
    # 上限由合計列直接算：面積比最大、PE_4096 有做資源共用、不算 enable 與 reset。每個製程的代表值剛好是密度最低的 SRAM 與最小的 NAND2
    biggest = max(ratios())
    for x, short in SHORT.items():
        get = lambda item, c="sp_n128": int(rows["area", f"{short}：{item}"][c])
        base = (get(f"4 個 Gemmini 合計，面積比 {biggest:g}") - get("4 個 Gemmini 的暫存器 enable 與 reset")
                - get("4 個 Gemmini 的邏輯閘") + get(f"4 個 Gemmini 的邏輯閘，{PE} 有做資源共用"))
        more = get(f"scratchpad，面積比 {biggest:g}", "dp_n128") - get(f"scratchpad，面積比 {biggest:g}")
        add(f"{short}：雙 port 的上限等於由合計列算的，含 {PE} 有做資源共用", abs(100 * more / base - float(rows["compare", f"{short}：{COMPARE['port'][0]}"]["high"])) < 0.01, True)
    for scope in SCOPES:
        get = lambda label, name: [float(rows["compare", f"{scope}{label}：{COMPARE[name][0]}"][k]) for k in ("low", "high")]
        for name in ("port", "inside", "outside", "n", "both"):
            new, old = get("", name), get(f"，{PE} 沒有做資源共用", name)
            add(f"{scope}：{name} 加進資源共用後，下限不變、上限變大", (new[0] == old[0], new[1] > old[1]), (True, True))
    # 只有 WS 的陣列沒有可以合併的，兩份要相同
    a, b = ({c: ws_only(v, kind) for c, v in x.items()} for kind, x in zip(("", "share"), assumptions()))
    add("換成只有 WS 的陣列後，和 PE_4096 有沒有做資源共用無關", a == b, True)
    low, high = zip(*[[float(rows["compare", f"{s}：{COMPARE['port'][0]}"][k]) for k in ("low", "high")] for s in SHORT.values()])
    r = rows["compare", f"4 個製程：{COMPARE['port'][0]}"]
    add("4 個製程的範圍等於各製程範圍的聯集", (float(r["low"]), float(r["high"])), (min(low), max(high)))


CHECKS = {        # 互不相依，selftest 平行執行
    "小模組": toy_checks, **{f"RTL {c}": partial(rtl_checks, combos=(c,)) for c in CONFIGS}, "RTL 整體": whole_checks, "攤平，不最佳化": flat_exact_checks,
    "攤平，最佳化": flat_near_checks, "主要模組的閘數": gate_checks, "資源共用": share_checks, "來源": source_checks, "換算": area_checks}


def run_checks(parts=tuple(CHECKS.values())):
    """[(名稱, 得到的, 應該的, 是否相同)]。中途停下來時，保留已經做完的檢查，停下來本身也算一項沒過。"""
    results = []
    for part in parts:
        try:
            part(lambda name, got, want: results.append((name, got, want, got == want)))
        except (KeyError, ValueError, TypeError, AssertionError, ArithmeticError, SystemExit) as e:
            results.append((f"檢查做到一半停下來：{type(e).__name__} {e}", False, True, False))
    return results


def clear():
    for f in (instances, verilog_counts, cells, tally, changed, changed_keys, declared_bits, sources):
        f.cache_clear()


def planted():
    """(說明, 要換掉的名稱, 錯的版本)。"""
    right = dict(globals())

    def one_missing(name):
        rows = list(right["instances"].__wrapped__(name))
        rows.remove(next(r for r in rows if r[0] == "XactTracker"))
        return rows

    def twice(name):
        rows = right["instances"].__wrapped__(name)
        return rows + [r for r in rows if r[0] == "XactTracker"]

    def wrong_width(name):
        return {m: (n, d, w + 8 * (m == "mem_ext"), p, g) for m, (n, d, w, p, g) in right["srams"](name).items()}

    def wrong_port(name):
        return {m: (n, d, w, "mrw", g) for m, (n, d, w, p, g) in right["srams"](name).items()}

    def lose_bits(path):
        g, b, e, r = right["read_cells"](path)
        return g, b - 1 if b else b, e, r

    def no_subtract(t, cost, ratio):
        return right["differences"]({c: v if c.endswith("n256") else {**v, **{k: 0 for k in v if k.startswith("outside")}} for c, v in t.items()}, cost, ratio)

    def edit(**values):
        """sources.csv 的 value 寫錯，原文沒有變。"""
        rows = {i: {**r, "value": values.get(i, r["value"])} for i, r in right["sources"].__wrapped__().items()}
        return lru_cache(None)(lambda: rows)

    def double_pe(k, sharing=""):
        g, *rest = right["cells"].__wrapped__(k, sharing)
        return (g * (2 if k == right["key"]("Quad64Dp", PE) else 1), *rest)

    def no_yanker(combo):
        return Counter({k: n for k, n in right["changed"].__wrapped__(combo).items() if k[0] != YANKER})

    def swapped(kind, folder):
        """c2 那一套的移位改成移 c1，再做資源共用。"""
        text = source("Quad64Dp", PE).read_text()
        assert text.count("$signed(c2) >>> _GEN_0") == 1
        (folder / "wrong.sv").write_text(text.replace("$signed(c2) >>> _GEN_0", "$signed(c1) >>> _GEN_0"))
        return right["share_pe"](kind, folder, folder / "wrong.sv")

    return [("漏一個實例", "instances", lru_cache(None)(one_missing), rtl_checks),
            ("同一個實例算兩次", "instances", lru_cache(None)(twice), rtl_checks),
            ("把模擬用的模組算進去", "SIM_ONLY", ("SimDRAM",), rtl_checks),
            ("暫存器每個模組少 1 bit", "read_cells", lose_bits, whole_checks),
            ("漏數宣告成陣列的暫存器", "REG", re.compile(r"^\s*reg\s+(?:\[(\d+):0\]\s*)?(\w+)()\s*;", re.M), whole_checks),
            ("scratchpad 寬度多 8 bits", "srams", wrong_width, rtl_checks),
            ("雙 port 看成單 port", "srams", wrong_port, rtl_checks),
            ("XOR 當成 AND 的大小", "NAND2", {**NAND2, "$_XOR_": 1.5}, toy_checks),
            ("沒有拿掉只給 assert 用的邏輯", "NO_ASSERT", "", toy_checks),
            ("accumulator 沒有乘面積比", "parts", lambda t, c, r: right["parts"]({**t, "accumulator_1r1w": False}, c, r), area_checks),
            ("單 port 的 scratchpad 也乘面積比", "parts", lambda t, c, r: right["parts"]({**t, "scratchpad_1r1w": True}, c, r), area_checks),
            ("漏算暫存器", "parts", lambda t, c, r: {k: v * (k[1] != "registers") for k, v in right["parts"](t, c, r).items()}, area_checks),
            ("面積比用成只有 bit cell 的", "RATIO", "cell_ratio_1r1w_vs_1rw", area_checks),
            ("把 sky130 的 NAND2 用在 IHP", "PROCESSES", {**PROCESSES, "IHP SG13G2 130 nm": {**PROCESSES["IHP SG13G2 130 nm"], "nand2": ["sky130_nand2"]}}, area_checks),
            ("把 bit cell 的倒數當成巨集密度", "value", lambda i: 1 / 0.021 if i == "tsmc_n5_sram_density" else right["value"](i), area_checks),
            ("N = 256 把 Gemmini 以外整個算進去，沒有減 N = 128", "differences", no_subtract, area_checks),
            ("範圍只取代表值，沒有取最小與最大", "span", lambda ts, x, w, n, only=None: (right["differences"](ts[0], costs(x[0])[0], 2.5)[w][n],) * 2, area_checks),
            ("ASAP7 的 SRAM 密度少一半", "sources", edit(asap7_sram_density="13.886"), source_checks),
            ("sky130 的 NAND2 少 10 倍", "sources", edit(sky130_nand2="0.37536"), source_checks),
            ("ASAP7 的 DFF 多 4 倍", "sources", edit(asap7_dff="1.1664"), source_checks),
            ("Stanford 的 2.5 寫成 3.5", "sources", edit(stanford16_ratio_macro="3.5", stanford16_ratio_macro_arxiv="3.5"), source_checks),
            ("PE_4096 的閘數加倍", "cells", lru_cache(None)(double_pe), gate_checks),
            ("漏掉 AXI4UserYanker", "changed", lru_cache(None)(no_yanker), gate_checks),
            ("資源共用後的功能和 RTL 不同", "share_pe", swapped, share_checks),
            ("資源共用的 PE_4096 沒有換進合計", "logic", lambda combo, sharing="": right["logic"](combo), gate_checks),
            ("範圍沒有含資源共用", "assumptions", lambda: [totals(), totals()], area_checks),
            ("換成只有 WS 時，沒有把整個陣列扣掉", "ws_only", lambda t, sharing="": right["ws_only"](t), area_checks)]


def one_check(name):
    return run_checks((CHECKS[name],))


def one_planted(i):
    """植入第 i 個錯誤，回傳 (說明, 抓到它的檢查)，做完改回來。"""
    name, target, wrong, part = planted()[i]
    keep = globals()[target]
    globals()[target] = wrong
    clear()
    try:
        return name, [r[0] for r in run_checks((part,)) if not r[-1]]
    finally:
        globals()[target] = keep
        clear()


def selftest():
    # 4 個行程加上主程式，同時 5 個。模組內容的雜湊（key）最花時間，每個行程只算一次
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        plants = [pool.submit(one_planted, i) for i in range(len(planted()))]
        checks = [pool.submit(one_check, name) for name in CHECKS]
        results = [r for x in checks for r in x.result()]
        caught = [x.result() for x in plants]
    for name, got, want, ok in results:
        if not ok or "-v" in sys.argv:
            print("PASS" if ok else "FAIL", name, "" if ok else f"：得到 {got}，應該是 {want}")
    bad = sum(not r[-1] for r in results)
    print(f"檢查 {len(results) - bad}/{len(results)} PASS")
    for name, found in caught:
        print("PASS" if found else "FAIL", f"植入錯誤「{name}」：{len(found)} 項檢查抓到" + (f"：{'；'.join(f[:60] for f in found[:3])}" if found else ""))
    missed = sum(not found for _, found in caught)
    print(f"植入錯誤 {len(caught) - missed}/{len(caught)} 抓到")
    return 1 if bad or missed else 0


def main():
    if sys.argv[1:2] == ["synth"]:
        return synth()
    if sys.argv[1:2] == ["selftest"]:
        return selftest()
    rows = all_rows()
    if sys.argv[1:2] == ["check"]:
        with (HERE / "area.csv").open(encoding="utf-8") as f:
            same = list(csv.DictReader(f)) == rows
        print("PASS：area.csv 等於重算的" if same else "FAIL：和 area.csv 不同")
        return 0 if same else 1
    if sys.argv[1:]:
        print(__doc__)
        return 2
    write_csv(HERE / "area.csv", FIELDS, rows)
    details()
    for r in rows:
        print(f"{r['group']:8}{r['unit']:14}" + (f"{r['low']:>28}{r['high']:>28}" if r["low"] else "".join(f"{r[c]:>14}" for c in CONFIGS)) + f"  {r['item']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
