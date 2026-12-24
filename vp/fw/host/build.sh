#!/bin/sh
# 編譯 A53 主機韌體。用法：build.sh <輸出目錄> [npu_symbols.h 所在目錄] [額外的 -D 參數...]
# 部分編譯選項取自 arvinsa-virtual-sim/examples/canfd-demo/fw/build.sh
# 沒有給 npu_symbols.h 目錄時只編 hello 與 reg_test（npu_demo 需要它）。
set -eu
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "用法：build.sh <輸出目錄> [npu_symbols.h 所在目錄] [-D...]" >&2; exit 2; }
out=$1; shift
CC=${CC:-aarch64-elf-gcc}
# -mstrict-align：MMU 關閉時全部是 Device memory，未對齊存取會產生 alignment fault
# -mgeneral-regs-only：例外處理不必保存 FP/SIMD 暫存器
CFLAGS="-O2 -Wall -Wextra -Werror -mcpu=cortex-a53 -mstrict-align -mgeneral-regs-only -ffreestanding -fno-tree-loop-distribute-patterns -nostdlib -static -T $here/host.ld -Wl,--build-id=none -Wl,-n -Wl,--no-warn-rwx-segments"
mkdir -p "$out"
$CC $CFLAGS -o "$out/hello.elf" "$here/start.S" "$here/platform.c" "$here/hello.c"
$CC $CFLAGS -o "$out/reg_test.elf" "$here/start.S" "$here/platform.c" "$here/npu.c" "$here/reg_test.c"
echo "已編譯：$out/hello.elf $out/reg_test.elf"
if [ $# -ge 1 ]; then
    sym=$1; shift
    [ -f "$sym/npu_symbols.h" ] || { echo "找不到 $sym/npu_symbols.h" >&2; exit 1; }
    $CC $CFLAGS "$@" -I "$sym" -o "$out/npu_demo.elf" \
        "$here/start.S" "$here/platform.c" "$here/npu.c" "$here/npu_demo.c"
    echo "已編譯：$out/npu_demo.elf（$sym/npu_symbols.h）"
fi
