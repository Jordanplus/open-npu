#!/usr/bin/env python3
"""HBM2 頻寬校正。用法：.work/onnxim/venv/bin/python run_bandwidth.py；輸出 bandwidth.csv。

兩種量法：
  dram_only  bw_test 直接對 DRAM 模型連續讀取，不經過 NPU（tools/bw_test.cc）
  system     ONNXim 完整模擬 1x8192x8192 的 MatMul，量載入第一塊 weight 的速率（經過 DMA 與 interconnect）
通過條件（project-plan.md §3.1）：實測不可超過尖峰。尖峰由 HBM2 規格算（每個 stack 8 x 128 bit x 2 Gb/s ÷ 8 = 256 GB/s），
不從設定檔讀；另外檢查設定檔換算出來的尖峰與 ramulator2 的 tCK 是否一致。
variant 不是 base 的列只是敏感度測試，說明哪些設定會改變達到的比例。
"""
import csv, sys
from concurrent.futures import ThreadPoolExecutor
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *

SPEC_PEAK = lambda stacks: stacks * 8 * 128 * 2.0 / 8     # GB/s
MIB = 64


def check_dram(cfg, stacks, measured=None):
    """回傳錯誤清單。期望值由呼叫端的 stacks 決定，不從設定檔讀。"""
    e, peak = [], SPEC_PEAK(stacks)
    if peak_gbs(cfg) != peak:
        e.append(f"設定檔換算的尖峰 {peak_gbs(cfg):.1f} GB/s，應為 {peak:.0f}")
    e += check_tck(cfg)
    if measured is not None and measured > peak:
        e.append(f"實測 {measured:.1f} GB/s 超過尖峰 {peak:.0f}")
    return e


def bw_test(cfg, log, mib=MIB, pattern="seq", wr=0):
    log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    cj = log.with_suffix(".config.json"); cj.write_text(json.dumps(cfg, indent=1))
    r = subprocess.run([str(BIN / "bw_test"), str(cj), str(mib), pattern, str(wr)], capture_output=True, text=True, env={**os.environ, "ONNXIM_HOME": str(HOME)}, cwd=WORK)
    log.write_text(r.stdout + r.stderr)
    m = re.search(r"BW_TEST .*", r.stdout)
    if r.returncode or not m:
        return None
    d = dict(x.split("=") for x in m[0].split()[1:])
    ns = int(d["steady_cycles"]) * (1000000 // cfg["dram_freq"]) / 1000      # 穩態區間（完成 10%～90%）
    return dict(bytes=int(d["steady_bytes"]), ns=ns, gbs=int(d["steady_bytes"]) / ns, total_cycles=int(d["cycles"]))


def row(method, variant, stacks, dma, pattern, r, cfg, log, limit=None):
    e = check_dram(cfg, stacks, r["gbs"]) if r else ["沒有結果"]
    if r and limit and r["gbs"] > limit:
        e.append(f"實測 {r['gbs']:.1f} GB/s 超過 DMA 寬度 {limit}")
    return dict(method=method, variant=variant, stacks=stacks, dma_bytes_per_cycle=dma, pattern=pattern, peak_gbs=f"{SPEC_PEAK(stacks):.0f}",
                bytes=r and r["bytes"], time_ns=r and f"{r['ns']:.0f}", measured_gbs=r and f"{r['gbs']:.1f}",
                fraction_of_peak=r and f"{r['gbs'] / SPEC_PEAK(stacks):.3f}", checker="PASS" if not e else "FAIL: " + "；".join(e), log=rel(log))


def dram_job(a):
    stacks, variant, pattern, wr = a
    cfg = make_config(16, stacks, 256 * stacks)
    if variant != "base":
        cfg["dram_config_path"] = f"ramulator2_configs/variant_{variant}.yaml"
    log = LOGS / f"bandwidth/dram_hbm2x{stacks}_{variant}_{pattern}_w{wr}.log"
    return row("dram_only", variant, stacks, "", pattern if not wr else f"{pattern}_write{wr}", bw_test(cfg, log, pattern=pattern, wr=wr), cfg, log)


SYS_CASE, SYS_DIM = (1, 8192, 8192), 1024


def system_job(a):
    stacks, dma = a
    # 陣列取 1024x1024，第一塊 weight 才夠大（8 MiB），開頭的延遲可忽略
    cfg = make_config(SYS_DIM, stacks, dma, spad_kib=65536, acc_kib=65536)
    log = LOGS / f"bandwidth/system_hbm2x{stacks}_dma{dma}.log"
    text, err = run_sim(cfg, "matmul_1x8192x8192", log)
    err = err or check_run(text, err, cfg=cfg, dim=SYS_DIM, M=SYS_CASE[0], K=SYS_CASE[1], N=SYS_CASE[2], tile=mapping_in(text)[0], stacks=stacks,
                           spad_kib=65536, acc_kib=65536, dma_bytes=dma)
    if err:
        r = row("system", "base", stacks, dma, "weight_load_1024x8192", None, cfg, log); r["checker"] = "FAIL: " + "；".join(err); return r
    p = parse(text)
    # 從第一個 DRAM 要求到第一個運算指令：這段時間只在載入第一塊 weight（SYS_DIM x K）與整個 A（1 x K）
    b = (SYS_DIM + 1) * SYS_CASE[1]
    ns = p["cores"][0]["first_issue"] - p["dram"]["first_push"]      # core 與 DRAM 都是 1 GHz
    return row("system", "base", stacks, dma, "weight_load_1024x8192", dict(bytes=b, ns=ns, gbs=b / ns), cfg, log, limit=dma)


def make_variants():
    """敏感度測試用的 YAML，只放在 .work。page1k：把一列改成 1 KB；m2ndp：另一種位址對應。"""
    t = (HERE / "configs" / HBM2_YAML).read_text()
    d = HOME / "configs/ramulator2_configs"
    (d / "variant_page1k.yaml").write_text(t.replace("preset: HBM2_8Gb", "preset: HBM2_8Gb\n      dq: 64\n      column: 128"))
    (d / "variant_m2ndp.yaml").write_text(t.replace("impl: RoBaRaCoCh", "impl: M2NDP"))


def command_count():
    """用 ramulator2 的 CommandCounter 數一個 channel 連續讀 16 MiB 發出的命令，確認換列次數與有沒有 refresh。"""
    out = LOGS / "bandwidth/commands.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    t = (HERE / "configs" / HBM2_YAML).read_text()
    (HOME / "configs/ramulator2_configs/variant_count.yaml").write_text(t.replace("    plugins:\n", f"""    plugins:
      - ControllerPlugin:
          impl: CommandCounter
          path: {out}
          commands_to_count: [ACT, PRE, PREA, RD, WR, REFab, REFsb]
"""))
    os.environ["BW_TEST_STATS"] = "1"
    r = bw_test(make_config(16, dram_channels=1, dram_config_path="ramulator2_configs/variant_count.yaml"), LOGS / "bandwidth/commands.log", mib=16)
    del os.environ["BW_TEST_STATS"]
    n = {k: int(v) for k, v in (x.split(", ") for x in out.read_text().split("\n") if x)}
    return n, r["total_cycles"]


if __name__ == "__main__":
    stage(); make_variants()
    write_model(*SYS_CASE)
    jobs = [(dram_job, (s, "base", p, w)) for s in (1, 2, 4) for p, w in (("seq", 0), ("seq", 100), ("rand", 0))]
    jobs += [(dram_job, (1, v, "seq", 0)) for v in ("page1k", "m2ndp")]
    jobs += [(system_job, (s, 256 * s)) for s in (1, 2, 4)] + [(system_job, (1, d)) for d in (64, 128)]
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(lambda j: j[0](j[1]), jobs))
    with (HERE / "bandwidth.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(*(r[k] for k in ("method", "variant", "stacks", "dma_bytes_per_cycle", "pattern", "peak_gbs", "measured_gbs", "fraction_of_peak", "checker")))
    n, cyc = command_count()
    with (HERE / "dram_commands.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["command", "count"]); w.writerows(sorted(n.items()))
        w.writerow(["bytes_per_ACT", 16 * 1024 * 1024 // n["ACT"]]); w.writerow(["dram_cycles", cyc])
    print("一個 channel 讀 16 MiB 的命令數：", n, f"共 {cyc} cycles；nREFI 是 3900 cycles，應有 {cyc // 3900} 次 refresh")
    bad = [r for r in rows if r["checker"] != "PASS"]
    print(f"{len(rows) - len(bad)}/{len(rows)} PASS")
    sys.exit(bool(bad))
