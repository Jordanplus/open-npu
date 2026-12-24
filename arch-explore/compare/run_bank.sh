#!/usr/bin/env bash
# 測試 scratchpad bank 衝突的影響，結果寫到 bank_measurements.csv。約 5～10 分鐘。
# 用法：run_bank.sh        前置條件與 run_extra.sh 相同（資料 128x128x128 也由那裡產生）
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../gemmini/env.sh"
w="$GW/compare"; mkdir -p "$w/elf"
python3 "$here/../gemmini/measure/gen_data.py" 128 128 128 "$GW/measure/data/128x128x128" || exit 1
# 檔名沿用 run_point.sh 的規則：dataflow 欄填 BANK
for d in 16 32; do for i in 0 1; do
  s=""; [ $i = 0 ] || s=_inj$i
  "$here/../gemmini/build_test.sh" $d "$here/bank_bench.c" "$w/elf/dim${d}_128x128x128_BANK$s" -- -DCASE_M=128 -DCASE_K=128 -DCASE_N=128 \
    -DDF_WS=1 -DINJECT=$i -DDATA_DIR="\"$GW/measure/data/128x128x128\"" >/dev/null || exit 1
  echo "${d}base 128 128 128 BANK $i"
done; done | xargs -P 4 -L 1 "$here/run_point.sh"
python3 - "$w/logs" "$here/bank_measurements.csv" <<'PY'
import csv, re, sys
from pathlib import Path
from statistics import median_low
rows, ok = [], True
for d in (16, 32):
    get = lambda s: Path(sys.argv[1], f"{d}base", f"128x128x128_BANK{s}.log").read_text(errors="replace")
    t = get("")
    if "AE result PASS" not in t or "FAIL" in t: sys.exit(f"{d}x{d}：結果比對沒有 PASS，不輸出數字")
    if (n := len(re.findall(r"AE rec BNK\d rep=\d FAIL", get("_inj1")))) != 16: ok = False; print(f"negative test {d}x{d} FAIL：{n}/16")
    for v in range(4):
        r = [(int(a), int(b)) for a, b in re.findall(rf"AE rec BNK{v} rep=[1-3] PASS cycles=(\d+) .*?cnt=\d+,(\d+)", t)]
        assert len(r) == 3
        rows.append(dict(array=f"{d}x{d}", variant=f"BNK{v}", cycles=median_low(x[0] for x in r), min=min(x[0] for x in r), max=max(x[0] for x in r), ex_active=median_low(x[1] for x in r)))
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, rows[0], lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("bank_measurements.csv：8/8 點 PASS；negative test " + ("PASS（checker 抓到植入的錯誤）" if ok else "FAIL")); sys.exit(not ok)
PY
