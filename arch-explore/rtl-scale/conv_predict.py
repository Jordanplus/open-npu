#!/usr/bin/env python3
"""卷積「只算運算」的預測，在量測 RTL 之前固定。用法：.work/onnxim/venv/bin/python conv_predict.py [--check] [-j 平行數，預設 2]

輸出 conv_predictions.csv 與 conv_predictions.sha256。--check 不寫檔，只確認重算的結果和已寫下的檔案相同。
已有 conv_predictions.csv 時不會覆蓋；內容不同就結束碼 1。

每個案例 x 四種陣列：
  gemmini_estimate_cycles     通過條件用的（project-plan.md §3.2）：onnxim/resnet.py 的 gemmini_estimate() 改成單層。沒有算啟動時間
  onnxim_*_cycles             ONNXim 實際模擬。從第一個運算指令 issue 到最後一筆結果進 accumulator，記憶體設成運算途中不必等資料（4 個 HBM2 stack）
    native      kernel 的每個位置各載入一次 weight；flat：攤平 kernel 填滿陣列；*_row：上面兩種再套用「每個運算指令只算一列輸出」的實驗 patch
  estimate_with_startup_cycles、tag_queue_limited_cycles   不是通過條件，是事先寫下的推測，見 conv_cases.py 的 startup()、tag_limited()

每次執行都先檢查：
  1. 單層公式對 ResNet-50 的 53 層逐層相加，再加上 fc，和已 commit 的 gemmini_estimate() 在四種陣列上完全相同；故意改錯公式時這項檢查會 FAIL
  2. 每次 ONNXim 模擬只有一塊、MAC 數正確、cycle 數和手算的指令間隔相加完全相同（運算途中沒有等資料）
"""
import csv, hashlib, io, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys; sys.dont_write_bytecode = True  # noqa: E702
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "onnxim"))
import lib  # noqa: E402
import llm  # noqa: E402
import resnet  # noqa: E402
import tiling  # noqa: E402
from conv_cases import CASES, DIMS, commands, layer_estimate, startup, tag_limited, up  # noqa: E402
from llm import cached  # noqa: E402

WORK = lib.ROOT / ".work/p5a/conv"
WAYS = {"native": (0, False), "flat": (1, False), "native_row": (0, True), "flat_row": (1, True)}      # (攤平 kernel, 一個指令只算一列)
OUT, SHA = HERE / "conv_predictions.csv", HERE / "conv_predictions.sha256"


def check_formula(f=layer_estimate):
    """單層公式逐層相加 = 已 commit 的 gemmini_estimate()。resnet.py 必須和 git HEAD 相同。回傳錯誤清單。"""
    e = []
    if subprocess.run(["git", "-C", str(lib.ROOT), "diff", "--quiet", "HEAD", "--", "arch-explore/onnxim/resnet.py"]).returncode:
        e.append("resnet.py 和已 commit 的版本不同")
    for d in DIMS:
        fc = up(resnet.FC_IN, d) * up(resnet.FC_OUT, d) * d
        s = sum(f(d, resnet.out_of(l), resnet.out_of(l), l["k"], l["C"], l["M"]) for l in resnet.LAYERS) + fc
        if s != resnet.gemmini_estimate(d):
            e.append(f"{d}x{d}：逐層相加 {s}，gemmini_estimate() 是 {resnet.gemmini_estimate(d)}")
    return e


def simulators():
    """正式的 Simulator，與 onnxim/run_resnet50.py 編好的 row_commands。不重編，避免影響別人正在跑的模擬；版本不符就停止。"""
    row = lib.VARIANTS / "row_commands"
    want = (lib.WORK / "patched-ONNXim.sha").read_text() + hashlib.sha256((lib.HERE / "patches" / resnet.ROW_PATCH).read_bytes()).hexdigest()
    assert row.with_suffix(".sha").read_text() == want, "row_commands 和目前的 patches 不符，先重跑 onnxim/run_resnet50.py"
    return {False: lib.BIN / "Simulator", True: row}


def model(c, flat, real_stride=False):
    """單層卷積，回傳模型名稱。ONNXim 的實驗 patch 把一個指令的像素沿 ONNX 的 H 方向排，所以把影像轉置，讓一個指令算的是真實的一列。
    ONNXim 的內建切塊只支援正方形影像，切塊檔又不能寫 stride，所以用切塊檔指定「只有一塊」，stride 2 用輸出大小相同的 stride 1 代替：
    ConvWS.cc 的運算指令只由輸出大小、kernel 與 channel 決定。real_stride 是真的 stride 2，用正方形的案例驗證這個代替不影響 cycle 數。"""
    from onnx import TensorProto, helper
    name = f"p5a_{c.name}" + ("_flat" if flat else "") + ("_real" if real_stride else "")
    s, h, w = (c.s, c.Hc, c.Hr) if real_stride else (1, *(o + c.k - 1 - 2 * c.p for o in (c.W, c.R)))
    # ONNXim 只有 H = W 時才把 NCHW 轉成 NHWC；其他情況直接給 NHWC
    shape = [1, c.C, h, w] if h == w else [1, h, w, c.C]
    assert h == w or w != c.C
    init = [TensorProto(name="w", data_type=TensorProto.INT8, dims=[c.M, c.C, c.k, c.k]), TensorProto(name="b", data_type=TensorProto.INT32, dims=[c.M])]
    n = helper.make_node("Conv", ["in", "w", "b"], ["out"], name="conv", kernel_shape=[c.k] * 2, pads=[c.p] * 4, strides=[s] * 2, dilations=[1, 1], group=1,
                         **({"open_npu_flatten_kernel": 1} if flat else {}))
    g = helper.make_graph([n], name, [helper.make_tensor_value_info("in", TensorProto.INT8, shape)], [helper.make_tensor_value_info("out", TensorProto.INT8, [1, c.M, c.W, c.R])], initializer=init)
    d = lib.HOME / "models" / name; d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.onnx").write_bytes(helper.make_model(g).SerializeToString())
    if not real_stride:
        t = dict(C=c.C, M=c.M, P=c.R, Q=c.W, S=c.k, R=c.k)
        (d / f"{name}.mapping").write_text(tiling.mapping_line(t, t))
    return name


def expected(c, dim, flat, row):
    """手算 ONNXim 該有的 (cycles, 指令數)：第一次載入 D + 15，相鄰指令間隔 max(像素數, 4)，換 weight 前至少 D，最後一個指令 2D - 2 + max(像素數, 4)。"""
    if row: cmd = commands(dim, c.W, c.R)
    else: cmd = [a * b for a in commands(dim, c.W, 1) for b in commands(dim, c.R, 1)]
    blocks = up(c.M, dim) * (up(c.k ** 2 * c.C, dim) if flat else c.k ** 2 * up(c.C, dim))
    last = max(cmd[-1], 4)
    return dim + 15 + blocks * (sum(max(x, 4) for x in cmd[:-1]) + max(last, dim)) - max(last, dim) + 2 * dim - 2 + last, blocks * len(cmd)


def simulate(a, real_stride=False):
    c, dim, way = a
    flat, row = WAYS[way]
    spad, acc = 65536, 32768                 # KiB。只要大到不必切塊；容量不影響運算時間
    cfg = lib.make_config(dim, stacks=4, dma_bytes=1024, spad_kib=spad, acc_kib=acc)
    name = model(c, flat, True) if real_stride else f"p5a_{c.name}" + ("_flat" if flat else "")
    log, d = lib.LOGS / f"{name}_{dim}_{way}.log", lib.HOME / "models" / name
    what = [hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.iterdir())]
    text, err = cached(log, cfg, what, SIMS[row], lambda: lib.run_sim(cfg, name, log, "debug", simulator=SIMS[row]))
    assert not err, (a, err)
    p = lib.parse(text)
    assert not lib.check_setup(text, cfg, dim, 4, 1024, spad, acc), a
    assert p["ops"]["conv"]["tiles"] == 1, (a, p["ops"])
    g = p["gemm"]
    cyc = max(x["finish"] for x in g) - g[0]["issue"]
    assert p["cores"][0]["macs"] == c.macs, (a, p["cores"][0]["macs"], c.macs)
    assert (cyc, len(g)) == (want := expected(c, dim, flat, row)), (a, cyc, len(g), want)
    return cyc


if __name__ == "__main__":
    JOBS = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 2
    if e := check_formula(): sys.exit("FAIL：" + "；".join(e))
    wrong = {"漏掉每個指令至少 4 cycles 以外的下限（換 weight 前至少 D）": lambda d, R, W, k, C, M: up(M, d) * k * up(k, min(k, max(1, d // C))) * up(C, d) * R * W,
             "不合併同列像素": lambda d, R, W, k, C, M: layer_estimate(d, R, W, 1, C, M) * k * k}
    for n, f in wrong.items():
        if not check_formula(f): sys.exit(f"FAIL：植入的錯誤沒有被抓到：{n}")
    print("PASS  單層公式逐層相加和 gemmini_estimate() 相同；2 個植入的錯誤都抓得到")
    SIMS = simulators()
    lib.HOME, lib.LOGS = WORK / "onnxim_home", WORK / "onnxim_logs"        # 暫存檔不放進 .work/onnxim
    llm.HOME = lib.HOME
    lib.stage()
    for c in CASES:
        for flat in (0, 1): model(c, flat)
    keys = [(c, d, w) for c in CASES for d in DIMS for w in WAYS]
    with ThreadPoolExecutor(JOBS) as ex: cyc = dict(zip(keys, ex.map(simulate, keys)))          # 跑過的會沿用（.work/p5a/conv/onnxim_logs）
    sq = next(c for c in CASES if c.s == 2 and c.Hr == c.Hc)
    for d in DIMS:
        for w in WAYS:
            assert simulate((sq, d, w), real_stride=True) == cyc[sq, d, w], (sq.name, d, w)
    print(f"PASS  {sq.name} 用真的 stride 2 與用 stride 1 代替，cycle 數相同（4 種陣列 x 4 種算法）")
    print(f"PASS  ONNXim {len(cyc)} 次模擬都只有一塊，MAC 數正確，cycle 數和手算相同")
    rows = []
    for c in CASES:
        for d in DIMS:
            est = layer_estimate(d, c.R, c.W, c.k, c.C, c.M)
            rows.append(dict(case=c.name, array_dim=d, C=c.C, M=c.M, kernel=c.k, stride=c.s, pad=c.p, in_rows=c.Hr, in_cols=c.Hc, out_rows=c.R, out_cols=c.W, macs=c.macs,
                             pixels_per_weight_load=c.pixels(d), gemmini_estimate_cycles=est, **{f"onnxim_{w}_cycles": cyc[c, d, w] for w in WAYS},
                             estimate_with_startup_cycles=est + startup(d, c.W), tag_queue_limited_cycles=tag_limited(c, d)))
    f = io.StringIO(); w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    data, h = f.getvalue().encode(), hashlib.sha256(f.getvalue().encode()).hexdigest()
    if OUT.exists() or "--check" in sys.argv:
        same = OUT.exists() and OUT.read_bytes() == data and SHA.read_text().split()[0] == h
        print("PASS  和已寫下的預測相同" if same else "FAIL  和已寫下的預測不同，沒有覆蓋"); sys.exit(not same)
    OUT.write_bytes(data); SHA.write_text(f"{h}  {OUT.name}\n")
    print(h)
