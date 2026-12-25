#!/usr/bin/env bash
# 把本目錄的 16x16 / 32x32 SoC config 複製進 Chipyard；不改動 Chipyard 或 Gemmini 的任何既有檔案。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# AE_SET=scale 用 chipyard 的副本；還沒有時由 setup.sh 建好的那份複製（APFS clone，不佔額外空間）
if [ ! -d "$CHIPYARD_DIR" ]; then
  echo "複製 chipyard 到 $CHIPYARD_DIR ..."
  /bin/cp -cR "$GW/chipyard" "$CHIPYARD_DIR.tmp" && mv "$CHIPYARD_DIR.tmp" "$CHIPYARD_DIR"
fi
dst="$CHIPYARD_DIR/generators/chipyard/src/main/scala/config/ArchExploreGemminiConfigs.scala"
cmp -s "$AE_GEMMINI_DIR/ArchExploreGemminiConfigs.scala" "$dst" 2>/dev/null \
  || cp "$AE_GEMMINI_DIR/ArchExploreGemminiConfigs.scala" "$dst"
if [ "${AE_SET:-p3}" = scale ]; then     # P5a 的 config 以上面那份為底
  src="$AE_GEMMINI_DIR/../rtl-scale/ArchExploreScaleConfigs.scala"
  cmp -s "$src" "$(dirname "$dst")/ArchExploreScaleConfigs.scala" 2>/dev/null || cp "$src" "$(dirname "$dst")/"
fi
echo "config 已安裝：$dst"
# Gemmini 的 Scala 原始碼必須與釘住的 commit 完全相同
if [ -n "$(git -C "$CHIPYARD_DIR/generators/gemmini" status --porcelain -- src chipyard)" ]; then
  echo "錯誤：Gemmini 的 src/ 或 chipyard/ 有未預期的修改"; exit 1
fi
