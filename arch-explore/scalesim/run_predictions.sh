#!/usr/bin/env bash
# 一個指令重建 predictions.csv：抓固定 commit 的 SCALE-Sim、建 venv、手算核對、跑全部案例。
#   ./run_predictions.sh          沿用 .work/scalesim/runs 裡已完成的結果
#   ./run_predictions.sh --fresh  全部重跑
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(cd "$HERE/../.." && pwd)/.work/scalesim"
COMMIT=5d56644a6170931508621eafc68a1c8e641821b0
PY="${PYTHON:-/opt/homebrew/bin/python3.13}"
mkdir -p "$WORK/logs"
if [ ! -d "$WORK/SCALE-Sim/.git" ]; then
  echo "下載 SCALE-Sim ..."
  git clone -q https://github.com/scalesim-project/SCALE-Sim.git "$WORK/SCALE-Sim"
  git -C "$WORK/SCALE-Sim" checkout -q "$COMMIT"
fi
HEAD="$(git -C "$WORK/SCALE-Sim" rev-parse HEAD)"
[ "$HEAD" = "$COMMIT" ] || { echo "錯誤：SCALE-Sim commit 是 $HEAD，應為 $COMMIT" >&2; exit 1; }
[ -z "$(git -C "$WORK/SCALE-Sim" status --porcelain --untracked-files=no)" ] || { echo "錯誤：SCALE-Sim 原始碼被改過" >&2; exit 1; }
if [ ! -x "$WORK/venv/bin/python" ]; then
  echo "建立 venv ..."
  "$PY" -m venv "$WORK/venv"
fi
"$WORK/venv/bin/python" -c 'import numba, pandas, absl, tqdm, matplotlib' 2>/dev/null || \
  "$WORK/venv/bin/pip" install -q -r "$HERE/requirements.lock.txt" > "$WORK/logs/pip.log" 2>&1
exec "$WORK/venv/bin/python" "$HERE/predict.py" --work "$WORK" --commit "$COMMIT" --out "$HERE/predictions.csv" "$@"
