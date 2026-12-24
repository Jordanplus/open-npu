#!/usr/bin/env bash
# 重新產生 measurements.csv：產生資料、編譯、跑 RTL 模擬、比對結果、彙整。
# 用法：run_measurements.sh              全部重跑
#       run_measurements.sh collect      只從現有 log 重新彙整
# 環境變數：JOBS（同時跑幾個模擬，預設 6）、RUNS（整個程式重跑幾次，預設 2，用來確認數字可重現）、
#           TIMEOUT_S（每個模擬的牆鐘上限，預設 5400 秒）
# 前置條件：setup.sh、build_sim.sh 16、build_sim.sh 32 已完成。log 在 .work/gemmini/measure/logs/。
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
here="$AE_GEMMINI_DIR"; work="$GW/measure"
JOBS=${JOBS:-6} RUNS=${RUNS:-2}
WS_CASES="16,16,16 32,32,32 64,64,64 128,128,128 256,64,64 64,256,64 64,64,256 1,256,256 128,1024,64"
OS_CASES="16,16,16 32,32,32 64,64,64 128,128,128"
points=()
# 大的先跑，尾端才不會剩一個長工作
for c in $(printf '%s\n' $WS_CASES | awk -F, '{print $1*$2*$3, $0}' | sort -rn | cut -d' ' -f2); do for d in 32 16; do
  points+=("$d ${c//,/ } WS")
  [[ " $OS_CASES " == *" $c "* ]] && points+=("$d ${c//,/ } OS")
done; done

if [ "${1:-}" != collect ]; then
  for c in $WS_CASES; do python3 "$here/measure/gen_data.py" ${c//,/ } "$work/data/${c//,/x}" || exit 1; done
  {
    for r in $(seq 1 "$RUNS"); do for p in "${points[@]}"; do echo "$p run$r"; done; done
    # negative test：checker 必須抓到 (1) 期望值改錯 (2) T1 漏發一個 block (3) T2 的運算元改錯
    for d in 16 32; do for f in WS OS; do for i in 1 2 3; do echo "$d 32 32 32 $f neg $i"; done; done; done
  } | xargs -P "$JOBS" -L 1 "$here/measure/run_one.sh"
fi
python3 "$here/measure/collect.py" --logs "$work/logs" --runs "$RUNS" --out "$here/measurements.csv" -- "${points[@]}"
