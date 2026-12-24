#!/bin/sh
# 編譯 A53 主機韌體。
# 用法：build.sh <輸出目錄> [npu_symbols.h 所在目錄] [額外的 -D 參數...]
#   只給輸出目錄時，編 hello.elf 與 reg_test.elf；
#   加上 npu_symbols.h 所在目錄時，再編 npu_demo.elf，額外的 -D 參數只用在這一個。
# 環境變數 CC：編譯器，預設 aarch64-elf-gcc。
set -eu
src=$(cd "$(dirname "$0")" && pwd)
if [ $# -lt 1 ]; then
    sed -n '3,6s/^# //p' "$0" >&2
    exit 2
fi
outdir=$1
shift
mkdir -p "$outdir"

# build_elf <名稱> <gcc 參數與 C 檔...>：每個韌體都包含 start.S 與 platform.c
build_elf() {
    name=$1
    shift
    set -- "$@" "$src/start.S" "$src/platform.c"
    # 裸機程式，不用標準函式庫，也不讓 gcc 把迴圈換成 memset/memcpy 呼叫
    set -- -ffreestanding -nostdlib -static -fno-tree-loop-distribute-patterns "$@"
    # MMU 關閉時，所有記憶體都是 Device memory，未對齊存取會產生 alignment fault
    set -- -mcpu=cortex-a53 -mstrict-align "$@"
    # 不用 FP/SIMD 暫存器，例外處理就不必保存它們
    set -- -mgeneral-regs-only "$@"
    "${CC:-aarch64-elf-gcc}" -O2 -Wall -Wextra -Werror "$@" \
        -T "$src/host.ld" -Wl,--build-id=none -o "$outdir/$name.elf"
    echo "已編譯：$outdir/$name.elf"
}

build_elf hello "$src/hello.c"
build_elf reg_test "$src/npu.c" "$src/reg_test.c"

if [ $# -ge 1 ]; then
    symdir=$1
    shift
    if [ ! -f "$symdir/npu_symbols.h" ]; then
        echo "找不到 $symdir/npu_symbols.h" >&2
        exit 1
    fi
    build_elf npu_demo "$@" -I "$symdir" "$src/npu.c" "$src/npu_demo.c"
fi
