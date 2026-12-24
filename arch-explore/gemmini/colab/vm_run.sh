#!/usr/bin/env bash
# 在 Linux 主機（Colab VM）上重建兩個 Verilator 模擬器，並跑完 elf/ 裡的全部測試。
# 用法：vm_run.sh          在 bundle 目錄執行；進度寫到 progress.log，結果在 logs/
# 環境變數：JOBS（同時跑幾個模擬，預設等於 vCPU 數）、VERILATOR_TAG（預設 v5.022，Chipyard 1.15.0 指定的版本）
set -euo pipefail
cd "$(dirname "$0")"; B=$PWD; P=$B/prefix; n=$(nproc)
JOBS=${JOBS:-$n} TAG=${VERILATOR_TAG:-v5.022}
say() { echo "$(date +%T) $*" | tee -a "$B/progress.log"; }
trap 'say "失敗：第 $LINENO 行，結束碼 $?"' ERR
mkdir -p logs "$P"
say "開始：$n vCPU，Verilator $TAG"
{ apt-get update -q; apt-get install -yq git g++ make autoconf flex bison libfl-dev help2man device-tree-compiler; } >logs/_apt.log 2>&1

( [ -x "$P/bin/verilator" ] || { git clone -q --depth 1 -b "$TAG" https://github.com/verilator/verilator.git vsrc
  cd vsrc; autoconf; ./configure --prefix="$P"; make -j$((n / 2)); make install; } ) >logs/_verilator.log 2>&1 & a=$!
( mkdir -p riscv-isa-sim/build; cd riscv-isa-sim/build
  ../configure --prefix="$P" --with-boost=no --with-boost-asio=no --with-boost-regex=no
  make -j$((n / 2)); make install; make libfesvr.a; cp libfesvr.a "$P/lib/" ) >logs/_spike.log 2>&1 & b=$!
( cd DRAMSim2; make -j4 libdramsim.a ) >logs/_dramsim.log 2>&1 & c=$!
wait $a; wait $b; wait $c
export PATH=$P/bin:$PATH
say "工具完成：$(verilator --version)"

build() {
  cd "$B/rtl$1"
  # 參數與 Chipyard 1.15.0 的 sims/verilator 相同（取自 macOS 上的建置 log）
  verilator --main --timing --cc --exe --build -j $((n / 2)) \
    -CFLAGS "-O3 -std=c++17 -I$P/include -I$B/DRAMSim2 -I$PWD/gen-collateral -DVERILATOR" \
    -LDFLAGS "-L$P/lib -Wl,-rpath,$P/lib -L$B/DRAMSim2 -lriscv -lfesvr -ldramsim" \
    --threads 1 --threads-dpi all -O3 --x-assign fast --x-initial fast --output-split 10000 --output-split-cfuncs 100 \
    --assert -Wno-fatal --timescale 1ns/1ps --max-num-width 1048576 \
    +define+CLOCK_PERIOD=1.0 +define+RESET_DELAY=777.7 +define+PRINTF_COND=TestDriver.printf_cond \
    '+define+STOP_COND=!TestDriver.reset' +define+MODEL=TestHarness +define+RANDOMIZE_MEM_INIT +define+RANDOMIZE_REG_INIT \
    +define+RANDOMIZE_GARBAGE_ASSIGN +define+RANDOMIZE_INVALID_ASSIGN +define+VERILATOR --top-module TestDriver --vpi \
    -f files.f -o "$B/sim$1" -Mdir obj >"$B/logs/_sim$1.log" 2>&1
}
(build 16) & a=$!; (build 32) & b=$!; wait $a; wait $b
say "模擬器完成"

run_one() {
  e=$1; name=$(basename "$e"); d=${name:3:2}; s=$(date +%s)
  timeout 5400 "./sim$d" +permissive +dramsim +dramsim_ini_dir="$PWD/dramsim2_ini" +max-cycles=400000000 \
    +loadmem="$e" +permissive-off "$e" </dev/null >"logs/$name.log" 2>&1; rc=$?
  echo "$(date +%T) $([ $rc = 0 ] && echo PASS || echo FAIL) $name rc=$rc wall=$(($(date +%s) - s))s" | tee -a progress.log
}
export -f run_one
# 檔案大的案例先跑
ls -S elf/* | xargs -P "$JOBS" -I{} bash -c 'run_one {}'
tar -czf results.tgz logs progress.log matmul_bench.sha256
say "全部完成"
