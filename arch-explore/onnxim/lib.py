"""共用函式：產生 ONNXim 設定與模型、執行模擬、讀 log。

只有 write_model() 需要 onnx 套件（.work/onnxim/venv）。其餘只用標準函式庫。
"""
import hashlib, json, os, re, shutil, subprocess
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WORK = Path(os.environ.get("AE_ONNXIM_WORK", ROOT / ".work/onnxim"))
SRC = WORK / "ONNXim"
BIN = SRC / "build/bin"
VARIANTS = WORK / "variants"  # 換掉部分 patch 後編譯的 Simulator，見 build_variant()
HOME = WORK / "home"        # 給 ONNXim 的 $ONNXIM_HOME：configs/ 與 models/ 都在這裡
LOGS = WORK / "logs"

CH_BYTES = 32               # HBM2 每個 channel 每個 tCK 搬 32 bytes（128 bit、DDR）；也是 ramulator2 HBM2 一次讀取的大小
CH_PER_STACK = 8
DRAM_MHZ = 1000             # 2 Gb/s 的 HBM2：tCK 1 ns。必須和 HBM2_2Gbps.yaml 的 timing preset 一致
HBM2_YAML = "ramulator2_configs/HBM2_2Gbps.yaml"


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


@contextmanager
def patched(patch, reverse=False, repo=SRC, only=None):
    """暫時套用（reverse：拿掉）patch 並重編 Simulator、bw_test，離開時還原再重編。patch 相對於 patches/；可以給一串，依序處理，還原時順序相反。
    中途被強制中斷而沒有還原時，重跑 setup.sh 就會恢復正式的原始碼。"""
    patches = [patch] if isinstance(patch, str) else list(patch)

    def apply(back, order):
        for p in order:
            subprocess.run(["git", "-C", str(repo), "apply", *(["-R"] if back else []), *([f"--include={only}"] if only else []), str(HERE / "patches" / p)], check=True)
        subprocess.run(["cmake", "--build", str(SRC / "build"), "-j", "4", "--target", "Simulator", "bw_test"], check=True, capture_output=True)
    apply(reverse, patches)
    try:
        yield
    finally:
        apply(not reverse, patches[::-1])


def build_variant(name, patch, reverse=False, only=None):
    """編出換掉 patch 的 Simulator，留在 .work/onnxim/variants/<name>，可傳給 run_sim(simulator=...)。原始碼與正式的 Simulator 會還原。"""
    VARIANTS.mkdir(parents=True, exist_ok=True)
    with patched(patch, reverse, only=only):
        shutil.copy2(BIN / "Simulator", VARIANTS / name)
    return VARIANTS / name


def before_load_fix():
    """第一次載入 weight 仍是 2D - 1 cycles 的 Simulator（其他 patch 都有），供敏感度比較。"""
    return build_variant("load_2d-1", "onnxim-0002-weight-load.patch", reverse=True)


def fresh_variant(name, build, extra=()):
    """正式的 patches（或 extra 這些 patch）有變時才重編 variant。要在開始模擬之前呼叫。"""
    stamp = VARIANTS / f"{name}.sha"
    now = (WORK / "patched-ONNXim.sha").read_text() + "".join(hashlib.sha256((HERE / "patches" / p).read_bytes()).hexdigest() for p in ([extra] if isinstance(extra, str) else extra))
    if not (stamp.exists() and stamp.read_text() == now and (VARIANTS / name).exists()):
        build(); stamp.write_text(now)
    return VARIANTS / name


def make_config(dim, stacks=1, dma_bytes=256, spad_kib=256, acc_kib=64, cores=1, precision=1, **override):
    """回傳 ONNXim 設定（dict）。dma_bytes 是每個 core 每個 cycle 最多搬的 bytes：16，或 32 的倍數。
    ONNXim 一個 port 每個 interconnect cycle 送一個 32-byte 要求，所以 16 用「一個 port、interconnect 500 MHz」表示。"""
    assert dma_bytes == 16 or dma_bytes % CH_BYTES == 0, "dma_bytes 必須是 16 或 32 的倍數"
    core = dict(core_type="systolic_ws", core_width=dim, core_height=dim, spad_size=spad_kib, accum_spad_size=acc_kib,
                sram_width=dim, vector_process_bit=dim * 32, add_latency=1, mul_latency=1, mac_latency=1, exp_latency=1,
                gelu_latency=1, div_latency=1, add_tree_latency=1, scalar_sqrt_latency=1, scalar_add_latency=1, scalar_mul_latency=1)
    cfg = dict(num_cores=cores, core_freq=1000, core_print_interval=0,
               core_config={f"core_{i}": dict(core) for i in range(cores)},
               dram_type="ramulator2", dram_freq=DRAM_MHZ, dram_channels=CH_PER_STACK * stacks, dram_req_size=CH_BYTES,
               dram_latency=10, dram_size=8 * stacks, dram_nbl=1, dram_print_interval=1000000, dram_config_path=HBM2_YAML,
               icnt_type="simple", icnt_latency=1, icnt_freq=500 if dma_bytes == 16 else 1000, icnt_injection_ports_per_core=max(1, dma_bytes // CH_BYTES),
               precision=precision, layout="NHWC", scheduler="simple")
    for k, v in override.items():
        assert k in cfg, k
        cfg[k] = v
    return cfg


def config_name(dim, stacks=1, dma_bytes=256, spad_kib=256, acc_kib=64, cores=1):
    """設定檔名（不含副檔名），規則見 docs/data-structures.md §5.2。accumulator 不是 64 KiB 時才寫在檔名裡。"""
    return f"ws{dim}_c{cores}_hbm2x{stacks}_dma{dma_bytes}_sp{spad_kib}" + ("" if acc_kib == 64 else f"_acc{acc_kib}")


def preset_tck_ps(yaml_path):
    """從 YAML 指定的 preset 名稱，到 ramulator2 原始碼查 data rate，算出 tCK（ps）。算法和 HBM2.cpp 相同。"""
    t = Path(yaml_path).read_text()
    impl = re.search(r"DRAM:\s*\n\s*impl: (\S+)", t)[1]
    preset = re.search(r"timing:\s*\n\s*preset: (\S+)", t)[1]
    src = (WORK / f"ONNXim/extern/ramulator2/src/dram/impl/{impl}.cpp").read_text()
    m = re.search(r'\{"' + re.escape(preset) + r'",\s*\{(\d+),', src)
    return 1000000 // (int(m[1]) // 2) if m else None


def check_tck(cfg):
    """dram_freq 必須等於 timing preset 的 1/tCK；ONNXim 自己不檢查。"""
    tck = preset_tck_ps(HOME / "configs" / cfg["dram_config_path"])
    if tck != 1000000 // cfg["dram_freq"]:
        return [f"dram_freq {cfg['dram_freq']} MHz（{1000000 // cfg['dram_freq']} ps）與 timing preset 的 tCK {tck} ps 不一致"]
    return []


def peak_gbs(cfg):
    """ONNXim 設定實際代表的尖峰頻寬（GB/s）。period 照 Simulator.cc 取整數 ps。"""
    return cfg["dram_channels"] * cfg["dram_req_size"] / ((1000000 // cfg["dram_freq"]) / 1000)


def stage():
    """把 repo 的 configs 複製到 $ONNXIM_HOME/configs。"""
    shutil.copytree(HERE / "configs", HOME / "configs", dirs_exist_ok=True)
    (HOME / "models").mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)


def write_model(M, K, N, mapping=None, tag=""):
    """寫一個只有 MatMul 的 ONNX：C(MxN) = A(MxK) x B(KxN)，B 是 weight。回傳模型名稱。

    mapping：指定 (M,K,N) 的單塊大小；None 時由 ONNXim 自己切塊。
    ONNXim 的 mapping 檔用 N、C、M 表示本專案的 M、K、N。
    """
    from onnx import TensorProto, helper
    name = f"matmul_{M}x{K}x{N}{tag}"
    d = HOME / "models" / name
    d.mkdir(parents=True, exist_ok=True)
    w = TensorProto(name="B", data_type=TensorProto.INT8, dims=[K, N])  # 只需要形狀，ONNXim 不讀內容
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["A", "B"], ["C"], name="matmul")], name,
        [helper.make_tensor_value_info("A", TensorProto.INT8, [M, K])],
        [helper.make_tensor_value_info("C", TensorProto.INT8, [M, N])], initializer=[w])
    (d / f"{name}.onnx").write_bytes(helper.make_model(graph).SerializeToString())
    mp = d / f"{name}.mapping"
    if mapping:
        m, k, n = mapping
        up = lambda a, b: -(-a // b)
        mp.write_text(f"[T] N{M} C{K} M{N} P1 Q1 S1 R1 - [O] N{up(M, m)} C{up(K, k)} M{up(N, n)} P1 Q1 S1 R1 - [I] N{m} C{k} M{n} P1 Q1 S1 R1\n")
    else:
        mp.unlink(missing_ok=True)
    return name


def run_sim(cfg, model, log, level="info", timeout=3600, simulator=None, entry=None, args=()):
    """執行 ONNXim，設定存成 log 旁邊的 .config.json。回傳 (log 文字, 錯誤清單)。entry、args 給語言模型模式用（llm.py）。"""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    cj, mj = log.with_suffix(".config.json"), log.with_suffix(".models.json")
    cj.write_text(json.dumps(cfg, indent=1))
    mj.write_text(json.dumps({"models": [entry or {"name": model, "batch_size": 1}]}))
    r = subprocess.run([str(simulator or BIN / "Simulator"), "--config", str(cj), "--models_list", str(mj), "--log_level", level, *args],
                       capture_output=True, text=True, timeout=timeout, env={**os.environ, "ONNXIM_HOME": str(HOME)}, cwd=WORK)
    text = r.stdout + r.stderr
    log.write_text(text)
    return text, log_errors(text, r.returncode)


def log_errors(text, returncode=0):
    """從 log 認出錯誤。ONNXim 遇到不認得的運算只印警告、以 0 cycle 帶過，所以不能只看結束碼。"""
    e = []
    if returncode:
        e.append(f"結束碼 {returncode}")
    for pat, why in ((r"\[error\]", "log 有 [error]"), (r"returned dummy operator", "有不認得的運算，被當成空運算"),
                     (r"Group convolution", "有 group／depthwise 卷積，ONNXim 沒有實作它的運算"),
                     (r"Assertion failed", "assert 失敗"), (r"not configured operation", "有沒設定延遲的向量運算")):
        if re.search(pat, text):
            e.append(why)
    if "Simulation Finished at" not in text:
        e.append("沒有正常結束的訊息")
    return e


def parse(text):
    """讀 log 裡的數字。[OPENNPU] 開頭的行由 patches/onnxim-0001 加入，只記錄、不影響計時。"""
    r = {}
    m = re.search(r"Simulation Finished at (\d+) cycle", text)
    r["sim_cycles"] = int(m[1]) if m else None
    cores = [dict(zip(x.split()[::2], map(int, x.split()[1::2]))) for x in re.findall(r"\[OPENNPU\] CORE \d+ (.*)", text)]
    r["cores"] = cores
    m = re.search(r"\[OPENNPU\] DRAM (.*)", text)
    r["dram"] = dict(zip(m[1].split()[::2], map(int, m[1].split()[1::2]))) if m else {}
    r["operand"] = {}                     # {"act"｜"weight"｜"bias"｜"out": {"bytes", "unique_bytes"}}；unique_bytes 只在 debug 層級的 log 有值
    for i, b, u in re.findall(r"\[OPENNPU\] OPERAND core \d+ id (\d+) bytes (\d+) unique_bytes (\d+)", text):
        o = r["operand"].setdefault({"100": "act", "101": "weight", "102": "bias", "200": "out"}.get(i, i), dict(bytes=0, unique_bytes=0))
        o["bytes"] += int(b); o["unique_bytes"] += int(u)      # 多核心時 unique_bytes 是各核心的和
    # 依 op 分開的統計（patches/onnxim-0004）：name → tiles、start、finish、macs、gemm、preload、array_busy、vector_only、no_compute、bytes<operand_id>
    r["ops"], by_id = {}, {}
    for i, name, x in re.findall(r"\[OPENNPU\] LAYER id (\d+) name (\S+) (.*)", text):
        by_id[i] = r["ops"][name] = dict(zip(x.split()[::2], map(int, x.split()[1::2])))
    for i, x in re.findall(r"\[OPENNPU\] OP core \d+ id (\d+) (.*)", text):      # 多核心時相加
        for k, v in zip(x.split()[::2], map(int, x.split()[1::2])):
            by_id[i][k] = by_id[i].get(k, 0) + v
    r["gemm"] = [dict(zip(x.split()[::2], map(int, x.split()[1::2]))) for x in re.findall(r"\[OPENNPU\] GEMM (.*)", text)]
    return r


def up(a, b):
    return -(-a // b)


def mapping_in(text):
    """從 log 讀 ONNXim 實際使用的切塊。回傳 (每塊大小, 塊數)，順序是本專案的 (M,K,N)；用指定 mapping 時 log 沒有這一行。"""
    m = re.search(r"Used gemmini gemm mapping: .*Outer N:(\d+) C:(\d+) M:(\d+), Inner N:(\d+) C:(\d+) M:(\d+)", text)
    return (tuple(map(int, m.groups()[3:])), tuple(map(int, m.groups()[:3]))) if m else None


def expected_bytes(M, K, N, tile, dim, precision=1):
    """依切塊推算 ONNXim 該讀、寫多少 bytes。照 GemmWS.cc：每塊讀一次 A 與 B；C 只在最後一段 K 寫出。
    DRAM 要求以 32 bytes 為單位，一個指令最多搬 dim 列；同一個指令內重複的 32 bytes 只搬一次，不同指令之間不合併。"""
    def move(rows, width, c0, c1):        # rows 列、每列第 c0～c1 個元素；width 是整個矩陣的列寬
        if width * precision % CH_BYTES == 0:      # 每列都從 32-byte 邊界開始，各列不會共用同一個 32 bytes
            return (rows[1] - rows[0]) * (((c1 * precision - 1) // CH_BYTES) - c0 * precision // CH_BYTES + 1) * CH_BYTES
        total = 0
        for r0 in range(rows[0], rows[1], dim):
            lines = set()
            for r in range(r0, min(r0 + dim, rows[1])):
                lines.update(range((r * width + c0) * precision // CH_BYTES, ((r * width + c1) * precision - 1) // CH_BYTES + 1))
            total += len(lines) * CH_BYTES
        return total
    cut = lambda a, b, t: [(i, min(i + t, b)) for i in range(a, b, t)]
    rd = wr = 0
    for m in cut(0, M, tile[0]):
        for n in cut(0, N, tile[2]):
            for k in cut(0, K, tile[1]):
                rd += move(m, K, *k) + move(n, K, *k)
            wr += sum(move(m, N, *c) for c in cut(*n, dim))
    return rd, wr


def check_setup(text, cfg, dim, stacks, dma_bytes, spad_kib, acc_kib, cores=1):
    """核對實際執行的設定：容量、陣列、頻寬由 log 讀，DMA 寬度與 tCK 由送進去的設定讀。stacks 為 None 時不檢查 DRAM 與 DMA。"""
    e = []
    m = re.search(r"Spad size: (\d+) KB, Accumulator size: (\d+) KB", text)
    if (g := tuple(map(int, m.groups()))) != (spad_kib, acc_kib):
        e.append(f"scratchpad／accumulator 是 {g[0]}／{g[1]} KiB，應為 {spad_kib}／{acc_kib}")
    if stacks:
        # DMA 寬度沒有印在 log，只能核對送進去的設定
        if (g := cfg["icnt_injection_ports_per_core"] * CH_BYTES * cfg["icnt_freq"] // cfg["core_freq"]) != dma_bytes:
            e.append(f"DMA 寬度 {g} bytes/cycle，應為 {dma_bytes}")
        e += check_tck(cfg)
    got = lambda pat: float(re.search(pat, text)[1])
    want = 2 * dim * dim * cores          # 1 GHz；一個 MAC 算兩個運算
    if (g := got(r"Systolic Array Throughput: (\S+) GFLOPS")) != want:
        e.append(f"陣列尖峰 {g:g} GFLOPS，應為 {want}")
    if stacks and (g := got(r"DRAM Bandwidth (\S+) GB/s")) != 256 * stacks:
        e.append(f"DRAM 尖峰 {g:g} GB/s，應為 {256 * stacks}")
    return e


def check_run(text, errors, *, cfg, dim, M, K, N, tile, spad_kib, acc_kib, dma_bytes, stacks=None, precision=1, cores=1):
    """單次模擬的檢查。期望值由呼叫端給，不從 cfg 讀，所以設定檔寫錯時抓得到。cfg 是實際送進 ONNXim 的設定。回傳錯誤清單。

    stacks 為 None 表示刻意不用 HBM2 的頻寬（run_calibration.py 的 fast），不檢查 DRAM 與 DMA。
    """
    e = list(errors)
    if e:
        return e
    e += check_setup(text, cfg, dim, stacks, dma_bytes, spad_kib, acc_kib, cores)
    p = parse(text)
    macs, cnt = sum(c["macs"] for c in p["cores"]), sum(c["gemm_count"] for c in p["cores"])
    if macs != M * K * N:
        e.append(f"MAC 數 {macs}，應為 {M * K * N}")
    if cnt != (b := up(M, dim) * up(K, dim) * up(N, dim)):
        e.append(f"運算塊數 {cnt}，應為 {b}")
    rd, wr = expected_bytes(M, K, N, tile, dim, precision)
    if (p["dram"]["read_bytes"], p["dram"]["write_bytes"]) != (rd, wr):
        e.append(f"讀寫 {p['dram']['read_bytes']}／{p['dram']['write_bytes']} bytes，應為 {rd}／{wr}")
    # 物理下限：project-plan.md §3.1
    if p["sim_cycles"] < macs / (dim * dim * cores):
        e.append("總時間小於 MAC 數 ÷ 每 cycle MAC 數")
    if stacks and p["sim_cycles"] < (p["dram"]["read_bytes"] + p["dram"]["write_bytes"]) / (256 * stacks):
        e.append("總時間小於搬運量 ÷ 尖峰頻寬")
    return e
