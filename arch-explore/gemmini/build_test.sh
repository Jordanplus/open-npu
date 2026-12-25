#!/usr/bin/env bash
# 編譯一支 bare-metal C 測試，給指定陣列大小的 Gemmini 使用。
# 用法：build_test.sh <16|32> <test.c> [輸出檔] [-- 額外的 gcc 參數...]
#   <test.c> 可以是完整路徑，或 gemmini-rocc-tests/bareMetalC 裡的檔名（例如 tiled_matmul_ws_full_C）
# xPack GCC 沒有原生 TLS，而 TLS 只用在 putchar 的緩衝區；程式只有一個 hart，所以用 -D__thread= 改成一般 static。
# 其餘編譯選項與 gemmini-rocc-tests/bareMetalC/Makefile 的 CFLAGS_BAREMETAL 相同。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ $# -ge 2 ] || { sed -n '2,6p' "$0"; exit 2; }
dim=$1 src=$2; shift 2
[[ " $AE_DIMS " == *" $dim "* ]] || { echo "錯誤：AE_SET=${AE_SET:-p3} 的陣列大小只支援 $AE_DIMS"; exit 2; }
out=""
if [ $# -gt 0 ] && [ "$1" != "--" ]; then out=$1; shift; fi
[ "${1:-}" = "--" ] && shift
[ -f "$src" ] || src="$GEMMINI_TESTS_DIR/bareMetalC/${src%.c}.c"
[ -f "$src" ] || { echo "錯誤：找不到測試原始碼 $src"; exit 2; }
out=${out:-$GW/tests/$AE_TAG$dim/$(basename "${src%.c}")}
hdr="$GEMMINI_TESTS_DIR/include/gemmini_params_$AE_TAG$dim.h"   # 由 Gemmini 產生 RTL 時一併寫出
[ -f "$hdr" ] || { echo "錯誤：找不到 ${hdr}，請先執行 build_sim.sh $dim"; exit 2; }

# overlay/include/gemmini_params.h 排在 -I 最前面，蓋過 repo 內建的（16x16）那一份
overlay="$GW/tests/$AE_TAG$dim/overlay"
mkdir -p "$overlay/include" "$(dirname "$out")"
cmp -s "$hdr" "$overlay/include/gemmini_params.h" || cp "$hdr" "$overlay/include/gemmini_params.h"

common="$GEMMINI_TESTS_DIR/riscv-tests/benchmarks/common"
riscv64-unknown-elf-gcc \
  -I"$overlay" -I"$AE_GEMMINI_DIR" -DAE_DIM="$dim" -DAE_SPAD_KIB="$AE_SPAD_KIB" -DAE_ACC_KIB="$AE_ACC_KIB" -include "$AE_GEMMINI_DIR/include/ae_check_params.h" \
  -DPREALLOCATE=1 -DMULTITHREAD=1 -mcmodel=medany -std=gnu99 -O2 -ffast-math -fno-common \
  -fno-builtin-printf -fno-tree-loop-distribute-patterns \
  -march=rv64gc_zicsr_zifencei -mabi=lp64d \
  -D__thread= -Wl,--no-warn-rwx-segments -Wno-implicit-int -Wno-implicit-function-declaration \
  -I"$GEMMINI_TESTS_DIR/riscv-tests" -I"$GEMMINI_TESTS_DIR/riscv-tests/env" -I"$GEMMINI_TESTS_DIR" -I"$common" \
  -DID_STRING= -DPRINT_TILE=0 -nostdlib -nostartfiles -static -T "$common/test.ld" -DBAREMETAL=1 \
  "$@" "$src" -o "$out" "$common"/*.c "$common"/*.S -lm -lgcc
echo "$out"
