#!/usr/bin/env bash
# 編譯測試程式。用法：build.sh <組，見 cases.py> <案例|all> [gcc 參數]     先執行 cases.py build <組>
# 輸出 .work/p5b/elf/<組>/<案例>.elf，再由 cases.py verify 核對資料區、符號的位址與內容。其餘的 gcc 參數和 ../../gemmini/build_test.sh 相同。
# 同樣的原始碼與資料重編，ELF 的 SHA-256 不變：crt.S 先編成固定檔名的 crt.o。直接交給 gcc 時，它用的暫存檔名（每次不同）會留在 ELF 的符號表。
set -euo pipefail
sw=$(cd "$(dirname "$0")" && pwd); root=$(cd "$sw/../../.." && pwd); W=$root/.work/p5b
source "$root/arch-explore/gemmini/env.sh"; export PYTHONDONTWRITEBYTECODE=1
[ $# -ge 2 ] || { sed -n '2,3p' "$0"; exit 2; }
group=$1 only=$2; shift 2
case $group in q16|q16_pad|q16_ch[ab]) dim=16 harts=4 hdr=quad16_dp;; o64|o64_pad|o64_ch[ab]) dim=64 harts=1 hdr=one64_dp;; q64|q64_pad|q64_ch[ab]) dim=64 harts=4 hdr=quad64_dp;; *) echo "不認得的組：$group"; exit 2;; esac
T=$W/soc/chipyard/generators/gemmini/software/gemmini-rocc-tests common=$T/riscv-tests/benchmarks/common; out=${P5B_ELF_DIR:-$W/elf}/$group d=${P5B_CASES_DIR:-$W/cases}/$group
h=$T/include/gemmini_params_multi_$hdr.h                      # 由 Gemmini 產生 RTL 時一併寫出
[ ! -f "${h/_dp/_sp}" ] || cmp "$h" "${h/_dp/_sp}"             # 雙 port 與單 port 共用同一個 ELF，標頭檔必須相同
mkdir -p "$out/include"; cp "$h" "$out/include/gemmini_params.h"
[ "$only" != all ] || only=$(cd "$d" && ls *.h | sed 's/\.h$//')
obj=$(mktemp -d); trap 'rm -rf "$obj"' EXIT
for c in $only; do
  src=$sw/p5b.c def=(-DCASE_H="\"$d/$c.h\"" -DCASE_BIN="\"$d/$c.bin\"" -DCASE_LAST="\"$d/$c.last.bin\"")
  if [[ $c == T_* ]]; then IFS=x read -r M K N <<<"${c#T_}"; src=$sw/t1.c def=(-DCASE_M="$M" -DCASE_K="$K" -DCASE_N="$N" -DDATA_DIR="\"$d/$c\""); fi
  cc=(riscv64-unknown-elf-gcc -I"$out" -I"$AE_GEMMINI_DIR" -DAE_DIM=$dim -DAE_SPAD_KIB=$((dim * dim / 8)) -DAE_ACC_KIB=$((dim * dim / 16)) -include "$AE_GEMMINI_DIR/include/ae_check_params.h" \
    -DNHARTS=$harts "${def[@]}" -DPREALLOCATE=1 -DMULTITHREAD=1 -mcmodel=medany -std=gnu99 -O2 -ffast-math -fno-common -fno-builtin-printf -fno-tree-loop-distribute-patterns \
    -march=rv64gc_zicsr_zifencei -mabi=lp64d -D__thread= -Wl,--no-warn-rwx-segments -Wno-implicit-int -Wno-implicit-function-declaration \
    -I"$T/riscv-tests" -I"$T/riscv-tests/env" -I"$T" -I"$common" -DID_STRING= -DPRINT_TILE=0 -nostdlib -nostartfiles -static -T "$sw/p5b.ld" -DBAREMETAL=1 \
    "$@")
  "${cc[@]}" -c "$sw/crt.S" -o "$obj/crt.o"
  "${cc[@]}" "$src" "$obj/crt.o" "$common/syscalls.c" -o "$out/$c.elf" -lm -lgcc
done
"$root/.work/p4d/onnxim/venv/bin/python" "$sw/../cases.py" verify "$group" $only
