#!/usr/bin/env bash
# 產生 RTL 並建 Verilator 模擬器。用法：build_sim.sh <16|32> [平行數，預設 4]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ $# -ge 1 ] || { sed -n '2p' "$0"; exit 2; }
dim=$1 jobs=${2:-4}
case $dim in 16|32) ;; *) echo "錯誤：陣列大小只支援 16 或 32"; exit 2;; esac
"$AE_GEMMINI_DIR/install_configs.sh"
cfg=ArchExploreGemmini${dim}Config
log="$GW/logs/build_sim$dim.log"
echo "建置中，log：$log"
start=$(date +%s)
make -C "$CHIPYARD_DIR/sims/verilator" CONFIG=$cfg -j"$jobs" >"$log" 2>&1 \
  || { tail -20 "$log"; echo "建置 FAIL"; exit 1; }
gen="$CHIPYARD_DIR/sims/verilator/generated-src/chipyard.harness.TestHarness.$cfg/gen-collateral"
# 檢查 RTL 與標頭檔都是指定的大小
tiles=$(grep -cE '^  Tile(_[0-9]+)? mesh_' "$gen/Mesh.sv")
[ "$tiles" -eq $((dim * dim)) ] || { echo "錯誤：Mesh.sv 有 $tiles 個 PE tile，應為 $((dim * dim))"; exit 1; }
grep -qx "#define DIM $dim" "$GEMMINI_TESTS_DIR/include/gemmini_params_dim$dim.h" || { echo "錯誤：標頭檔 DIM 不符"; exit 1; }
echo "PASS：${cfg}，$tiles 個 PE tile，$(( $(date +%s) - start )) 秒"
