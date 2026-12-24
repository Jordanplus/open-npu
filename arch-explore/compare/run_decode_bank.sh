#!/usr/bin/env bash
# decode（1x256x256，WS）的 bank 配置測試，結果寫到 decode_bank_measurements.csv。約 5 分鐘。
# 用法：run_decode_bank.sh      前置條件：../gemmini 的 build_sim.sh 16、32；build_dma_variants.sh
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../gemmini/env.sh"
w="$GW/compare" data="$GW/measure/data/1x256x256"; mkdir -p "$w/elf"
python3 "$here/../gemmini/measure/gen_data.py" 1 256 256 "$data" || exit 1
# 檔名沿用 run_point.sh 的規則：dataflow 欄填 DECBANK
for d in 16 32; do for i in 0 1; do
  s=""; [ $i = 0 ] || s=_inj$i
  "$here/../gemmini/build_test.sh" $d "$here/decode_bank_bench.c" "$w/elf/dim${d}_1x256x256_DECBANK$s" -- -DCASE_M=1 -DCASE_K=256 -DCASE_N=256 \
    -DDF_WS=1 -DINJECT=$i -DDATA_DIR="\"$data\"" >/dev/null || exit 1
done; done
printf '%s\n' "16base 1 256 256 DECBANK" "32base 1 256 256 DECBANK" "32dma32 1 256 256 DECBANK" "16base 1 256 256 DECBANK 1" "32base 1 256 256 DECBANK 1" \
  | xargs -P 5 -L 1 "$here/run_point.sh"
python3 - "$w/logs" "$here/decode_bank_measurements.csv" <<'PY'
import csv, re, sys
from pathlib import Path
from statistics import median_low
REP = 6; NAMES = [f"{l}_{s}" for s in "DL" for l in ("ONE", "ROT2", "ROT3")]
read = lambda conf, s="": Path(sys.argv[1], conf, f"1x256x256_DECBANK{s}.log").read_text(errors="replace")
rows, ok = [], True
for conf in ("16base", "32base", "32dma32"):
    t = read(conf)
    if "AE result PASS" not in t or "FAIL" in t or " rc=0 " not in t.splitlines()[-1]: sys.exit(f"{conf}：結果比對沒有 PASS，不輸出數字")
    for v in NAMES:      # rep 0 是暖機，不列入
        r = [(int(a), int(b.split(",")[7])) for a, b in re.findall(rf"AE rec {v} rep=[1-9] PASS cycles=(\d+) .*?cnt=([\d,]+)", t)]
        assert len(r) == REP - 1, (conf, v, len(r))
        c = [x[0] for x in r]
        rows.append(dict(array=f"{conf[:2]}x{conf[:2]}", config=conf[2:], operands="DRAM" if v[-1] == "D" else "L2", layout=v[:-2],
                         cycles=median_low(c), min=min(c), max=max(c), ex_active=median_low(x[1] for x in r)))
for d in (16, 32):
    n = len(re.findall(r"AE rec \w+ rep=\d FAIL", read(f"{d}base", "_inj1")))
    if n != REP * len(NAMES): ok = False
    print(f"negative test {d}x{d}：{'PASS（checker 抓到植入的錯誤）' if n == REP * len(NAMES) else 'FAIL'} {n}/{REP * len(NAMES)}")
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
print(f"decode_bank_measurements.csv：{len(rows)} 列全部通過結果比對"); sys.exit(not ok)
PY
