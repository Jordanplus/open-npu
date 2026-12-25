#!/usr/bin/env python3
"""寫下 MatMul T1 的預測：WS，P3 的 9 個案例 x 16x16、32x32、64x64、128x128。要在量新的 RTL 之前執行。

用法（在 repo 根目錄）：.work/onnxim/venv/bin/python arch-explore/rtl-scale/predict_matmul.py
輸出：matmul_predictions.csv，並印出 SHA-256。檔案已存在時不覆寫，只確認重算的內容完全相同（結束碼 0 = 相同）。

兩種預測都用既有的程式，這裡沒有重寫公式：
  公式    ../bandwidth/model.py 的 t1()：B*D + r + 2D + 25。B 是塊數；r 是最後一塊 A 的列數，至少 4
  ONNXim  正式的 Simulator，設定由 ../onnxim/lib.py 的 make_config() 產生，只算運算的量法用 ../onnxim/run_calibration.py 的 window() 與 FAST
          （記憶體設得極快，並確認運算途中沒有等資料）。容量和 RTL 相同：scratchpad 1 MiB、accumulator 512 KiB
16x16、32x32 的 ONNXim 結果必須和 ../onnxim/calibration.csv 相同，用來確認 Simulator 是正式版本。
"""
import csv, hashlib, io, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "onnxim"), str(HERE.parent / "bandwidth")]
import lib, model
from run_calibration import CASES, FAST, window

DIMS, SPAD, ACC = (16, 32, 64, 128), 1024, 512
OUT = HERE / "matmul_predictions.csv"
WORK = lib.ROOT / ".work/p5a"


def onnxim(a):
    dim, case = a
    M, K, N = case
    cfg = lib.make_config(dim, spad_kib=SPAD, acc_kib=ACC, **FAST)
    log = WORK / f"onnxim/ws{dim}_{M}x{K}x{N}.log"
    text, err = lib.run_sim(cfg, f"matmul_{M}x{K}x{N}", log, "debug")
    m = None if err else lib.mapping_in(text)
    err = lib.check_run(text, err, cfg=cfg, dim=dim, M=M, K=K, N=N, tile=m and m[0], spad_kib=SPAD, acc_kib=ACC, dma_bytes=256)
    if err:
        sys.exit(f"FAIL：ONNXim {dim}x{dim} {M}x{K}x{N}：{'；'.join(err)}")
    cyc, gap = window(lib.parse(text)["gemm"], dim)
    if gap:
        sys.exit(f"FAIL：ONNXim {dim}x{dim} {M}x{K}x{N} 運算途中等了 {gap} cycles，不是只算運算")
    return cyc


def main():
    lib.HOME = WORK / "onnxim_home"          # 模型與設定寫在自己的目錄，不動 P4b 的
    lib.stage()
    for c in CASES:
        lib.write_model(*c)
    keys = [(d, c) for d in DIMS for c in CASES]
    with ThreadPoolExecutor(2) as ex:
        sim = dict(zip(keys, ex.map(onnxim, keys)))
    ref = {(int(r["array"].split("x")[0]), (int(r["M"]), int(r["K"]), int(r["N"]))): int(r["onnxim_cycles"])
           for r in csv.DictReader((HERE.parent / "onnxim/calibration.csv").open())}
    bad = [k for k in ref if sim[k] != ref[k]]
    if bad or len(ref) != 18:
        sys.exit(f"FAIL：和 calibration.csv 不同，Simulator 可能不是正式版本：{bad}")
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow("array M K N blocks last_block_rows formula_t1_cycles onnxim_cycles first_load_cycles".split())
    for d, (M, K, N) in keys:
        w.writerow([f"{d}x{d}", M, K, N, model.blocks(d, M, K, N), max(M - (model.up(M, d) - 1) * d, 4),
                    model.t1(d, M, K, N), sim[d, (M, K, N)], d + 15])
    new = f.getvalue()
    if OUT.exists():
        same = OUT.read_text() == new
        print("PASS：重算結果和已固定的預測相同" if same else "FAIL：重算結果和已固定的預測不同，沒有覆寫")
    else:
        OUT.write_text(new); same = True
    print("SHA-256", hashlib.sha256(OUT.read_bytes()).hexdigest())
    sys.exit(not same)


if __name__ == "__main__":
    main()
