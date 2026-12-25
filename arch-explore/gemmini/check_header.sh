#!/usr/bin/env bash
# 檢查 include/ae_check_params.h 抓得到錯誤的 gemmini_params.h。只編譯，不跑模擬，數秒完成。
# 每個陣列大小：原本的標頭檔必須通過；每次改錯一個欄位，編譯必須失敗，而且錯誤訊息是對應的那一條。
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
t="$GW/tests/check_header"; mkdir -p "$t/include"; bad=0
try() { riscv64-unknown-elf-gcc -fsyntax-only -march=rv64gc -mabi=lp64d -I"$t" -DAE_DIM="$1" -DAE_SPAD_KIB="$AE_SPAD_KIB" -DAE_ACC_KIB="$AE_ACC_KIB" -include "$AE_GEMMINI_DIR/include/ae_check_params.h" -x c /dev/null 2>&1; }
for dim in $AE_DIMS; do
  src="$GEMMINI_TESTS_DIR/include/gemmini_params_$AE_TAG$dim.h"
  cp "$src" "$t/include/gemmini_params.h"
  if out=$(try $dim); then echo "PASS  dim$dim 原本的標頭檔"; else echo "FAIL  dim$dim 原本的標頭檔被判錯：$out"; bad=1; fi
  while IFS='|' read -r edit want; do
    sed "$edit" "$src" >"$t/include/gemmini_params.h"
    cmp -s "$src" "$t/include/gemmini_params.h" && { echo "FAIL  dim$dim ${edit}：沒有改到標頭檔"; bad=1; continue; }
    if out=$(try $dim); then echo "FAIL  dim$dim ${edit}：錯誤的標頭檔沒有被抓到"; bad=1
    elif grep -qF "$want" <<<"$out"; then echo "PASS  dim$dim ${edit}：編譯失敗（${want}）"
    else echo "FAIL  dim$dim ${edit}：編譯失敗，但不是預期的原因：$out"; bad=1; fi
  done <<X
s/^#define DIM .*/#define DIM 8/|does not match the selected Gemmini config
s/^#define MAX_BYTES 64/#define MAX_BYTES 32/|MAX_BYTES is not 64
s/^#define BANK_NUM 4/#define BANK_NUM 8/|BANK_NUM is not 4
s/^\\(#define BANK_ROWS .*\\)/\\1\\/2/|scratchpad is not $AE_SPAD_KIB KiB
s/^\\(#define ACC_ROWS .*\\)/\\1\\/2/|accumulator is not $AE_ACC_KIB KiB
s/^#define MAX_BLOCK_LEN .*/#define MAX_BLOCK_LEN 3/|MAX_BLOCK_LEN is wrong
s/^#define MAX_BLOCK_LEN_ACC .*/#define MAX_BLOCK_LEN_ACC 2/|MAX_BLOCK_LEN_ACC is wrong
s/^typedef int8_t elem_t/typedef int16_t elem_t/|elem_t is not int8
s/^typedef int32_t acc_t/typedef int64_t acc_t/|acc_t is not int32
X
done
exit $bad
