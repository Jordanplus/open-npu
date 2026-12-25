#!/usr/bin/env bash
# 建 P4d 用的 ONNXim 副本（.work/p4d/onnxim）與四個加了新 patch 的 Simulator。可重複執行；P4b、P5a 用的 .work/onnxim 不會被修改。
# 有 .work/onnxim 時先複製原始碼、相依套件與 venv，省去下載；沒有就由 ../onnxim/setup.sh 下載固定版本。大多是編譯，機器忙碌時量到 17 分鐘。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
export AE_ONNXIM_WORK="$ROOT/.work/p4d/onnxim"
if [ ! -d "$AE_ONNXIM_WORK/ONNXim" ] && [ -d "$ROOT/.work/onnxim/ONNXim" ]; then
  mkdir -p "$AE_ONNXIM_WORK"
  for d in deps venv ONNXim; do cp -Rc "$ROOT/.work/onnxim/$d" "$AE_ONNXIM_WORK/"; done
  rm -rf "$AE_ONNXIM_WORK/ONNXim/build"      # CMake 的快取記著原本的路徑；原始碼由下面的 setup.sh 還原後重新套用 patch
fi
"$HERE/../onnxim/setup.sh"
"$AE_ONNXIM_WORK/venv/bin/python" "$HERE/p4d.py" build
