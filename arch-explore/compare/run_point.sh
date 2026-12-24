#!/usr/bin/env bash
# 執行一個加測點。由 run_extra.sh 呼叫，也可單獨使用。
# 用法：run_point.sh <組態> <M> <K> <N> <WS|OS> [INJECT]
# 組態：16base 32base        原本的 RTL 與 DRAMSim2
#       16magic 32magic      原本的 RTL，DRAM 換成沒有延遲的模型（mm_magic）；memory bus 仍是 8 bytes/cycle
#       16dma15 32dma31 32dma32   改 max_in_flight_mem_reqs 的 RTL，DRAMSim2
# 同一個陣列大小的所有組態執行同一個 ELF。
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../gemmini/env.sh"
[ $# -ge 5 ] || { sed -n '2,7p' "$0"; exit 2; }
conf=$1 M=$2 K=$3 N=$4 df=$5 inj=${6:-0}
dim=${conf:0:2} kind=${conf:2}
w="$GW/compare" name="${M}x${K}x${N}_${df}$([ "$inj" = 0 ] || echo "_inj$inj")"
elf="$w/elf/dim${dim}_$name" log="$w/logs/$conf/$name.log"
mkdir -p "$(dirname "$log")"; rm -f "$log"
[ -f "$elf" ] || { echo "錯誤：沒有 ${elf}，請用 run_extra.sh 編譯"; exit 2; }
sim="$CHIPYARD_DIR/sims/verilator/simulator-chipyard.harness-ArchExploreGemmini${dim}Config"
mem=(+dramsim "+dramsim_ini_dir=$CHIPYARD_DIR/generators/testchipip/src/main/resources/dramsim2_ini")
case $kind in
  base) ;;
  magic) mem=() ;;
  dma*) sim="$GW/chipyard-dma/sims/verilator/simulator-chipyard.harness-ArchExploreGemmini${dim}Dma${kind#dma}Config" ;;
  *) echo "錯誤：不認得組態 $conf"; exit 2 ;;
esac
s=$(date +%s)
timeout "${TIMEOUT_S:-3600}" "$sim" +permissive ${mem[@]+"${mem[@]}"} +max-cycles=400000000 +loadmem="$elf" +permissive-off "$elf" </dev/null >"$log" 2>&1
rc=$?
echo "[run_point] conf=$conf rc=$rc wall=$(( $(date +%s) - s ))s" >>"$log"
echo "$conf $name rc=$rc wall=$(( $(date +%s) - s ))s"
[ "$inj" != 0 ] || exit $rc
