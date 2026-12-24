#!/usr/bin/env bash
# 執行全部加測（找差異原因）並彙整成 extra_measurements.csv。
# 用法：run_extra.sh           全部重跑
#       run_extra.sh collect   只從現有 log 重新彙整
# 環境變數：JOBS（預設 6）、TIMEOUT_S（每個模擬的上限，預設 3600 秒）
# 前置條件：../gemmini 的 setup.sh、build_sim.sh 16、32；build_dma_variants.sh
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../gemmini/env.sh"
w="$GW/compare" data="$GW/measure/data"
WS="128,1024,64 128,128,128 64,256,256 96,192,160 256,64,64 64,256,64 64,64,256 32,256,256 1,256,256 16,256,256 8,256,256 64,64,64 32,32,32 16,16,16"
OS="128,128,128 96,128,64 64,64,64 32,32,32 16,16,16"
# DMA 組態與無延遲 DRAM 只跑 T2 有意義的 WS case
WS_MEM="128,1024,64 128,128,128 256,64,64 64,256,64 64,64,256 1,256,256 64,256,256 64,64,64 32,32,32 16,16,16"
points=()
for c in $WS; do for d in 32 16; do points+=("${d}base ${c//,/ } WS"); done; done
for c in $OS; do for d in 32 16; do points+=("${d}base ${c//,/ } OS"); done; done
for c in $WS_MEM; do for g in 32magic 16magic 32dma31 32dma32 16dma15; do points+=("$g ${c//,/ } WS"); done; done
# 32x32x32 OS 也是「SCALE-Sim 說 32x32 較快、RTL 較慢」的 case，補上可追蹤指令數相同的比較
for g in 32dma32 16dma15; do points+=("$g 32 32 32 OS"); done
neg=(); for d in 16 32; do for f in WS OS; do for i in 1 2; do neg+=("${d}base 32 32 32 $f $i"); done; done; done

if [ "${1:-}" != collect ]; then
  rm -rf "$w/elf" "$w/logs"; mkdir -p "$w/elf" "$w/logs"
  build() { # dim M K N df inj
    local s=""; [ "$6" = 0 ] || s="_inj$6"; local ws=0; [ "$5" = WS ] && ws=1
    local e="$w/elf/dim$1_$2x$3x$4_$5$s"
    [ -f "$e" ] || "$here/../gemmini/build_test.sh" "$1" "$here/extra_bench.c" "$e" -- -DCASE_M=$2 -DCASE_K=$3 -DCASE_N=$4 \
      -DDF_WS=$ws -DINJECT=$6 -DDATA_DIR="\"$data/$2x$3x$4\"" >"$e.build" 2>&1 || { echo "編譯失敗，見 $e.build"; exit 1; }
  }
  for c in $WS $OS; do python3 "$here/../gemmini/measure/gen_data.py" ${c//,/ } "$data/${c//,/x}" || exit 1; done
  for p in "${points[@]}" "${neg[@]}"; do set -- $p; build "${1:0:2}" "$2" "$3" "$4" "$5" "${6:-0}"; done
  printf '%s\n' "${points[@]}" "${neg[@]}" | awk '{print $2*$3*$4, $0}' | sort -rn | cut -d' ' -f2- \
    | TIMEOUT_S=${TIMEOUT_S:-3600} xargs -P "${JOBS:-6}" -L 1 "$here/run_point.sh"
fi
python3 "$here/collect_extra.py" --logs "$w/logs" --out "$here/extra_measurements.csv" -- "${points[@]}"
