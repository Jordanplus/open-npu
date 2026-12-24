#!/usr/bin/env bash
# 建三個只改 max_in_flight_mem_reqs 的 RTL 模擬器（16x16 取 15；32x32 取 31 與 32）。
# 在 chipyard 的副本 .work/gemmini/chipyard-dma 裡建置（APFS clone，不佔額外空間），不動原本量測用的 RTL。
# 用法：build_dma_variants.sh     前置條件：../gemmini/setup.sh 與 build_sim.sh 16、32 已完成
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../gemmini/env.sh"
base="$CHIPYARD_DIR" cy="$GW/chipyard-dma"
[ -d "$cy" ] || { echo "複製 chipyard ..."; /bin/cp -cR "$base" "$cy.tmp"; mv "$cy.tmp" "$cy"; }
dst="$cy/generators/chipyard/src/main/scala/config/ArchExploreDmaConfigs.scala"
cmp -s "$here/ArchExploreDmaConfigs.scala" "$dst" 2>/dev/null || cp "$here/ArchExploreDmaConfigs.scala" "$dst"
[ -z "$(git -C "$cy/generators/gemmini" status --porcelain -- src chipyard)" ] || { echo "錯誤：Gemmini 原始碼有未預期的修改"; exit 1; }
for v in 16:15:1 32:31:1 32:32:2; do
  IFS=: read -r dim n want <<<"$v"
  cfg=ArchExploreGemmini${dim}Dma${n}Config log="$GW/logs/build_dma_${dim}_$n.log"
  echo "建置 ${cfg}，log：$log"
  make -C "$cy/sims/verilator" CONFIG=$cfg -j4 >"$log" 2>&1 || { tail -20 "$log"; echo "建置 FAIL"; exit 1; }
  gen="$cy/sims/verilator/generated-src/chipyard.harness.TestHarness.$cfg/gen-collateral"
  # 檢查 RTL：PE 數與 load controller 的 command tracker 項目數
  tiles=$(grep -cE '^  Tile(_[0-9]+)? mesh_' "$gen/Mesh.sv")
  [ "$tiles" -eq $((dim * dim)) ] || { echo "錯誤：PE tile 數 ${tiles}"; exit 1; }
  for f in "$gen"/DMACommandTracker*.sv; do
    got=$(grep -oE 'reg +cmds_[0-9]+_valid' "$f" | sort -u | wc -l | tr -d ' ')
    [ "$got" -eq "$want" ] || { echo "錯誤：$(basename "$f") 有 $got 個 command 項目，應為 ${want}"; exit 1; }
  done
  # 軟體標頭檔必須與原本的相同，才能用同一個 ELF
  t=generators/gemmini/software/gemmini-rocc-tests/include
  cmp "$cy/$t/gemmini_params_dim${dim}_dma$n.h" "$base/$t/gemmini_params_dim$dim.h" || { echo "錯誤：標頭檔不同，不能共用 ELF"; exit 1; }
  echo "PASS：${cfg}（max_in_flight_mem_reqs=${n}，nCmds=${want}，標頭檔與原 config 相同）"
done
