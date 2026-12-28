#!/bin/bash
# Copyright (c) 2026 Arvinsa. Released under the MIT License.
# 把模型和一個測試主程式編成執行檔。輸出檔名是 .o 時，只編譯那個測試主程式，不連結模型。
# 用法：build.sh <輸出執行檔或 .o> <測試.cpp 或 .o> [其他編譯參數...]
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,3p' "$0" >&2; exit 2; }
model=$(cd "$(dirname "$0")" && pwd)
sysc=${SYSTEMC_HOME:-/opt/homebrew/opt/systemc}
out=$1; shift
cxx=("${CXX:-clang++}" -std=c++17 -O2 -Wall -Wextra -I"$model" -isystem "$sysc/include")
case $out in *.o) exec "${cxx[@]}" -c "$@" -o "$out" ;; esac
exec "${cxx[@]}" "$model/npu_core_vp.cpp" "$@" -L"$sysc/lib" -Wl,-rpath,"$sysc/lib" -lsystemc -o "$out"
