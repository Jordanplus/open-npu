# 用法：source arch-explore/gemmini/env.sh   （bash 與 zsh 皆可）
# 設定 Chipyard + Gemmini（macOS arm64 原生）所需的環境變數；所有工具都在 .work/gemmini 底下。
if [ -n "${BASH_SOURCE:-}" ]; then _ae_self="${BASH_SOURCE[0]}"; else _ae_self="${(%):-%x}"; fi
export AE_GEMMINI_DIR="$(cd "$(dirname "$_ae_self")" && pwd)"
export OPEN_NPU_ROOT="$(cd "$AE_GEMMINI_DIR/../.." && pwd)"
unset _ae_self
# 要裝到別處時先設 AE_GEMMINI_WORK
export GW="${AE_GEMMINI_WORK:-$OPEN_NPU_ROOT/.work/gemmini}"
# AE_SET 選擇哪一組 RTL：p3（預設）是 16x16、32x32，容量 256／64 KiB；
# scale 是 P5a 的 16～128，容量 1024／512 KiB（../rtl-scale/），在 chipyard 的副本裡建，不動 P3 的模擬器。
case "${AE_SET:-p3}" in
  p3)    export CHIPYARD_DIR="$GW/chipyard" AE_DIMS="16 32" AE_SPAD_KIB=256 AE_ACC_KIB=64
         export AE_CONFIG_PREFIX=ArchExploreGemmini AE_TAG=dim ;;
  scale) export CHIPYARD_DIR="$GW/chipyard-big" AE_DIMS="16 32 64 128" AE_SPAD_KIB=1024 AE_ACC_KIB=512
         export AE_CONFIG_PREFIX=ArchExploreScale AE_TAG=scale_dim ;;
  *) echo "錯誤：AE_SET 只能是 p3 或 scale" >&2; return 2 ;;
esac
export RISCV="$GW/riscv"
export RISCV_XPACK="$OPEN_NPU_ROOT/.work/npu_fw/toolchain"
export JAVA_HOME="$GW/tools/conda/envs/cy/lib/jvm"
export GEMMINI_TESTS_DIR="$CHIPYARD_DIR/generators/gemmini/software/gemmini-rocc-tests"
# conda env 只提供 GNU make / bash / sed / jq / JDK 等；C++ 編譯用 Apple clang，Verilator 用 /opt/homebrew。
export PATH="$RISCV/bin:$GW/tools/circt/firtool-1.75.0/bin:$JAVA_HOME/bin:$GW/tools/conda/envs/cy/bin:$PATH"
# JVM 快取全部導到 .work，避免寫進使用者家目錄。
export COURSIER_CACHE="$GW/home/coursier"
export JAVA_HEAP_SIZE=8G
export JAVA_TOOL_OPTIONS="-Xmx$JAVA_HEAP_SIZE -Xss8M -Duser.home=$GW/home -Djava.io.tmpdir=$GW/t -Dswoval.tmpdir=$GW/t"
# sbt 會在這裡開 Unix domain socket；macOS 的 socket 路徑上限是 104 bytes，超過時 JVM 會直接 SIGTRAP。
# 用相對路徑（sbt 的工作目錄是 chipyard/，其 .sbt/ 已被 .gitignore），就不受安裝路徑長度影響。
export XDG_RUNTIME_DIR=.
export CC=/usr/bin/clang CXX=/usr/bin/clang++
