#!/usr/bin/env bash
# 把記憶體模型編成 <輸出目錄>/libp5bmem.a。Mac 與 Linux 都能用；JOBS 是平行數（預設 2）。
#   ldflags.txt    連結時加的參數。要放在 -lriscv -lfesvr 前面（用到 fesvr 的 load_elf）
#   memory.sha256  原始碼的雜湊，兩個平台相同
# 來源：P5B_ONNXIM 是 ONNXim 的目錄（預設 .work/p5b/onnxim/ONNXim，由 onnxim_rtl.py build 準備），只用其中的 ramulator2、yaml-cpp、spdlog；
# RISCV 是 fesvr 標頭檔所在的安裝目錄；VERILATOR_ROOT 沒設時問 verilator。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ROOT="$(cd "$HERE/../../.." && pwd)"
[ $# -eq 1 ] || { echo "用法：build.sh <輸出目錄>" >&2; exit 2; }
mkdir -p "$1/obj"; OUT="$(cd "$1" && pwd)"
SRC="${P5B_ONNXIM:-$ROOT/.work/p5b/onnxim/ONNXim}"; RISCV="${RISCV:-$ROOT/.work/gemmini/riscv}"; CXX="${CXX:-clang++}"
VR="${VERILATOR_ROOT:-$(verilator --getenv VERILATOR_ROOT)}/include"
# 上游 commit 加上 ../../onnxim/patches/ramulator2-0001-clang.patch 之後的雜湊：判斷用的 ONNXim 與這裡必須是同一份
WANT=407a06c50a402cf98542856e8d715061c61aa5769b6c5af4953b74437a9c15f6
SHA="$(command -v sha256sum || echo "shasum -a 256")"
cd "$SRC"
R=extern/ramulator2; E=build/ext
files() { find $R/src $R/resources/ndp_wrappers $E/yaml-cpp/src $E/yaml-cpp/include $E/spdlog/src $E/spdlog/include -type f \( -name '*.cpp' -o -name '*.cc' -o -name '*.h' -o -name '*.hh' \) | LC_ALL=C sort; }
have=$(files | xargs $SHA | $SHA | cut -d' ' -f1)
[ "$have" = "$WANT" ] || { echo "錯誤：ramulator2、yaml-cpp、spdlog 的內容不是預期的版本（${have}）" >&2; exit 1; }
# 編譯參數同 ONNXim：不加 -DNDEBUG，保留 assert
FLAGS="-O3 -std=c++20 -fPIC -w -DSPDLOG_COMPILED_LIB -DFMT_CONSTEVAL= -I$R/src -I$R/resources/ndp_wrappers -I$E/yaml-cpp/include -I$E/spdlog/include"
key="$have $FLAGS $($CXX --version | head -1)"
if [ "$key" != "$(cat "$OUT/obj/key" 2>/dev/null)" ]; then
  rm -f "$OUT"/obj/*
  # 不編 main、測試，以及上游 CMakeLists 沒有列的 trr.cpp、GDDR6.cpp
  { find $R/src -name '*.cpp' ! -name main.cpp ! -name trr.cpp ! -name GDDR6.cpp ! -path '*/test/*' ! -path '*/example/*'; echo $R/resources/ndp_wrappers/ramulator2.cc; ls $E/yaml-cpp/src/*.cpp $E/spdlog/src/*.cpp; } |
    while read -r f; do echo "$f $OUT/obj/$(tr / _ <<<"$f").o"; done | xargs -P "${JOBS:-2}" -L 1 sh -c "$CXX $FLAGS -c \"\$0\" -o \"\$1\""
  echo "$key" >"$OUT/obj/key"
fi
$CXX $FLAGS -Wno-c++11-narrowing -I"$VR" -I"$VR/vltstd" -I"$RISCV/include" -c "$HERE/p5b_mem.cc" -o "$OUT/obj/p5b_mem.o"
rm -f "$OUT/libp5bmem.a"; ar rcs "$OUT/libp5bmem.a" "$OUT"/obj/*.o
# ramulator2 靠靜態物件註冊各種實作，連結時要整包載入，否則找不到 "HBM2"
if [ "$(uname)" = Darwin ]; then echo "-Wl,-force_load,$OUT/libp5bmem.a"; else echo "-Wl,--whole-archive $OUT/libp5bmem.a -Wl,--no-whole-archive"; fi >"$OUT/ldflags.txt"
(cd "$HERE" && { echo "$have"; $SHA p5b_mem.cc p5b_simdram.v; } | $SHA | cut -d' ' -f1) >"$OUT/memory.sha256"
