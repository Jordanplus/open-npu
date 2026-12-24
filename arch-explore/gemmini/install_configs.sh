#!/usr/bin/env bash
# 把本目錄的 16x16 / 32x32 SoC config 複製進 Chipyard；不改動 Chipyard 或 Gemmini 的任何既有檔案。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
dst="$CHIPYARD_DIR/generators/chipyard/src/main/scala/config/ArchExploreGemminiConfigs.scala"
cmp -s "$AE_GEMMINI_DIR/ArchExploreGemminiConfigs.scala" "$dst" 2>/dev/null \
  || cp "$AE_GEMMINI_DIR/ArchExploreGemminiConfigs.scala" "$dst"
echo "config 已安裝：$dst"
# Gemmini 的 Scala 原始碼必須與釘住的 commit 完全相同
if [ -n "$(git -C "$CHIPYARD_DIR/generators/gemmini" status --porcelain -- src chipyard)" ]; then
  echo "錯誤：Gemmini 的 src/ 或 chipyard/ 有未預期的修改"; exit 1
fi
