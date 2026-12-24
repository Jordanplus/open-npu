#!/usr/bin/env bash
# 編譯並執行一個量測點。由 run_measurements.sh 呼叫，也可單獨使用。
# 用法：run_one.sh <16|32> <M> <K> <N> <WS|OS> <標籤> [INJECT]
#   標籤只用在 log 檔名（例如 run1、run2）；INJECT=1/2/3 為 negative test。
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../env.sh"
[ $# -ge 6 ] || { sed -n '2,5p' "$0"; exit 2; }
dim=$1 M=$2 K=$3 N=$4 df=$5 tag=$6 inj=${7:-0}
work="$GW/measure"; name="dim${dim}_${M}x${K}x${N}_${df}"
data="$work/data/${M}x${K}x${N}"; elf="$work/elf/${name}_inj${inj}_${tag}"; log="$work/logs/$tag/$name$([ "$inj" = 0 ] || echo "_inj$inj").log"
mkdir -p "$work/elf" "$(dirname "$log")"; rm -f "$log"
[ $df = WS ] && ws=1 || ws=0
"$here/../build_test.sh" "$dim" "$here/matmul_bench.c" "$elf" -- -DCASE_M=$M -DCASE_K=$K -DCASE_N=$N \
  -DDF_WS=$ws -DINJECT=$inj -DDATA_DIR="\"$data\"" >"$log.build" 2>&1 || { echo "FAIL  ${name} ${tag}：編譯失敗，見 ${log}.build"; exit 1; }
TIMEOUT_S=${TIMEOUT_S:-5400} MAX_CYCLES=${MAX_CYCLES:-400000000} "$here/../run_test.sh" "$dim" "$elf" "$log" >/dev/null
rc=$?
echo "$(tail -1 "$log")"
exit $rc
