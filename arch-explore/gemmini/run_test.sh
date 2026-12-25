#!/usr/bin/env bash
# 在 Verilator RTL 模擬器上執行一支測試，有時間與 cycle 雙重上限。
# 用法：run_test.sh <16|32> <ELF> [log 檔]
# 環境變數：TIMEOUT_S（牆鐘秒數，預設 1800）、MAX_CYCLES（預設 100000000）
# 結束碼：0 = 程式以 exit(0) 結束；其他 = 測試 FAIL、逾時或模擬器錯誤。
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ $# -ge 2 ] || { sed -n '2,5p' "$0"; exit 2; }
dim=$1 elf=$2
sim="$CHIPYARD_DIR/sims/verilator/simulator-chipyard.harness-${AE_CONFIG_PREFIX}${dim}Config"
[ -x "$sim" ] || { echo "錯誤：找不到模擬器，請先執行 build_sim.sh $dim"; exit 2; }
[ -f "$elf" ] || { echo "錯誤：找不到 ELF $elf"; exit 2; }
log=${3:-$GW/logs/run/$AE_TAG$dim/$(basename "$elf").log}
mkdir -p "$(dirname "$log")"
start=$(date +%s)
timeout "${TIMEOUT_S:-1800}" "$sim" +permissive +dramsim \
  +dramsim_ini_dir="$CHIPYARD_DIR/generators/testchipip/src/main/resources/dramsim2_ini" \
  +max-cycles="${MAX_CYCLES:-100000000}" +loadmem="$elf" +permissive-off "$elf" </dev/null >"$log" 2>&1
rc=$?
cat "$log"
[ $rc -eq 124 ] && echo "逾時：超過 ${TIMEOUT_S:-1800} 秒" | tee -a "$log"
if [ $rc -eq 0 ]; then verdict=PASS; else verdict=FAIL; fi
echo "[run_test] $verdict dim=$dim rc=$rc wall=$(( $(date +%s) - start ))s log=$log" | tee -a "$log"
exit $rc
