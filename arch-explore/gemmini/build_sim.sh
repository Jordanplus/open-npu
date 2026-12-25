#!/usr/bin/env bash
# 產生 RTL 並建 Verilator 模擬器。用法：build_sim.sh <16|32> [平行數，預設 4]；P5a 的 16～128 加上 AE_SET=scale（見 env.sh）
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ $# -ge 1 ] || { sed -n '2p' "$0"; exit 2; }
dim=$1 jobs=${2:-4}
[[ " $AE_DIMS " == *" $dim "* ]] || { echo "錯誤：AE_SET=${AE_SET:-p3} 的陣列大小只支援 $AE_DIMS"; exit 2; }
"$AE_GEMMINI_DIR/install_configs.sh"
cfg=${AE_CONFIG_PREFIX}${dim}Config
log="$GW/logs/build_sim${AE_TAG#dim}$dim.log"
echo "建置中，log：$log"
start=$(date +%s)
make -C "$CHIPYARD_DIR/sims/verilator" CONFIG=$cfg -j"$jobs" >"$log" 2>&1 \
  || { tail -20 "$log"; echo "建置 FAIL"; exit 1; }
gen="$CHIPYARD_DIR/sims/verilator/generated-src/chipyard.harness.TestHarness.$cfg/gen-collateral"
# 檢查 RTL 與標頭檔都是指定的大小
tiles=$(grep -cE '^  Tile(_[0-9]+)? mesh_' "$gen/Mesh.sv")
[ "$tiles" -eq $((dim * dim)) ] || { echo "錯誤：Mesh.sv 有 $tiles 個 PE tile，應為 $((dim * dim))"; exit 1; }
grep -qx "#define DIM $dim" "$GEMMINI_TESTS_DIR/include/gemmini_params_$AE_TAG$dim.h" || { echo "錯誤：標頭檔 DIM 不符"; exit 1; }
echo "PASS：${cfg}，$tiles 個 PE tile，$(( $(date +%s) - start )) 秒"
