#!/usr/bin/env bash
# 一次性安裝：下載工具與 Chipyard 1.15.0、建 Spike 函式庫、安裝 config。可重複執行，已完成的步驟會略過。
# 只寫入 ${GW}（預設 .work/gemmini）；不使用 brew、不寫系統目錄。
# 前置條件：Apple Silicon macOS（需 Rosetta 2，因為 firtool 1.75.0 只有 x86_64 版）、Xcode CLT、
#           /opt/homebrew 的 verilator 與 dtc、$RISCV_XPACK 的 xPack RISC-V 工具鏈。
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
CHIPYARD_TAG=1.15.0
CHIPYARD_SHA=157dd69e49b9866be2bf8db390ee78bc38cd4438
FIRTOOL_VER=1.75.0
FIRTOOL_SHA=e910d9b1da091c01f10ee7a2dc413cd4b24ed001bc357408967e306f4d037fb8
MM_VER=2.10.0-1
MM_SHA=9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f
ROCC_SW_SHA=fddb795a0b52e82f8f4ce9ead9b1428440a62ab0
mkdir -p "$GW"/{dl,tools,logs,home,t,riscv/bin}
step() { echo "== $*"; }

# micromamba 會在 HOME 寫 .mamba、.conda、.cache，所以執行它時把 HOME 指到 $GW/home
step "1/6 micromamba 與 conda env（make、bash、sed、jq、JDK 20、sbt）"
mm="$GW/tools/mm/bin/micromamba"
if [ ! -x "$mm" ]; then
  mkdir -p "$GW/tools/mm"
  curl -fsSL "https://conda.anaconda.org/conda-forge/osx-arm64/micromamba-$MM_VER.tar.bz2" -o "$GW/dl/mm.tar.bz2"
  echo "$MM_SHA  $GW/dl/mm.tar.bz2" | shasum -a 256 -c -
  tar xjf "$GW/dl/mm.tar.bz2" -C "$GW/tools/mm" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$GW/tools/conda" CONDA_PKGS_DIRS="$GW/tools/conda/pkgs"
[ -x "$GW/tools/conda/envs/cy/bin/make" ] \
  || HOME="$GW/home" "$mm" create -y --no-rc -n cy --file "$AE_GEMMINI_DIR/conda-osx-arm64.lock" >"$GW/logs/conda_env.log" 2>&1
hash -r

step "2/6 firtool $FIRTOOL_VER"
if [ ! -x "$GW/tools/circt/firtool-$FIRTOOL_VER/bin/firtool" ]; then
  f="$GW/dl/firrtl-bin-macos-x64.tar.gz"
  curl -fsSL "https://github.com/llvm/circt/releases/download/firtool-$FIRTOOL_VER/firrtl-bin-macos-x64.tar.gz" -o "$f"
  echo "$FIRTOOL_SHA  $f" | shasum -a 256 -c -
  mkdir -p "$GW/tools/circt" && tar xzf "$f" -C "$GW/tools/circt"
fi

step "3/6 Chipyard $CHIPYARD_TAG 與必要的 submodule"
[ -d "$CHIPYARD_DIR/.git" ] \
  || git clone -q --depth 1 -b "$CHIPYARD_TAG" https://github.com/ucb-bar/chipyard.git "$CHIPYARD_DIR"
[ "$(git -C "$CHIPYARD_DIR" rev-parse HEAD)" = "$CHIPYARD_SHA" ] || { echo "錯誤：Chipyard commit 不符"; exit 1; }
cd "$CHIPYARD_DIR"
# sims/firesim 只取原始碼：build.sbt 的 hardfloat 需要其中的 midas targetutils；不安裝 FireSim 本身。
if [ ! -e "$RISCV/lib/libfesvr.a" ]; then
git submodule update --init --depth 1 --jobs 6 \
  fpga/fpga-shells generators/{bar-fetchers,boom,constellation,diplomacy,gemmini,hardfloat,icenet,pmu,rerocc} \
  generators/{rocc-acc-utils,rocket-chip,rocket-chip-blocks,rocket-chip-inclusive-cache,shuttle,testchipip} \
  sims/firesim toolchains/riscv-tools/riscv-isa-sim \
  tools/{DRAMSim2,axe,cde,dsptools,firrtl2,fixedpoint,rocket-dsp-utils,torture} >"$GW/logs/submodules.log" 2>&1
git -C generators/gemmini submodule update --init software/gemmini-rocc-tests >>"$GW/logs/submodules.log" 2>&1
git -C "$GEMMINI_TESTS_DIR" submodule update --init riscv-tests >>"$GW/logs/submodules.log" 2>&1
git -C "$GEMMINI_TESTS_DIR/riscv-tests" submodule update --init env >>"$GW/logs/submodules.log" 2>&1
fi
# 原本的 github.com/ibm/rocc-software 已不存在；從 fork 取回同一個 commit（SHA 相同即內容相同）。
rs="$GEMMINI_TESTS_DIR/rocc-software"
if [ "$(git -C "$rs" rev-parse HEAD 2>/dev/null)" != "$ROCC_SW_SHA" ]; then
  rm -rf "$rs"; git init -q "$rs"
  git -C "$rs" fetch -q --depth 1 https://github.com/HaFred/rocc-software.git "$ROCC_SW_SHA"
  git -C "$rs" checkout -q FETCH_HEAD
fi

step "4/6 Spike（只為了 libfesvr / libriscv）"
isa="$CHIPYARD_DIR/toolchains/riscv-tools/riscv-isa-sim"
patch="$AE_GEMMINI_DIR/patches/riscv-isa-sim-tsi-empty-deque.patch"
git -C "$isa" apply --reverse --check "$patch" 2>/dev/null || git -C "$isa" apply "$patch"
if [ ! -e "$RISCV/lib/libfesvr.a" ]; then
  mkdir -p "$isa/build"; cd "$isa/build"
  { ../configure --prefix="$RISCV" --with-boost=no --with-boost-asio=no --with-boost-regex=no \
    && make -j4 && make install && make libfesvr.a && cp -p libfesvr.a "$RISCV/lib/"; } >"$GW/logs/spike_build.log" 2>&1
fi

step "5/6 RISC-V 編譯器名稱（riscv64-unknown-elf-* 連到 xPack）"
for t in gcc objdump objcopy readelf nm size ar; do
  ln -sf "$RISCV_XPACK/bin/riscv-none-elf-$t" "$RISCV/bin/riscv64-unknown-elf-$t"
done

step "6/6 安裝 config"
"$AE_GEMMINI_DIR/install_configs.sh"
echo "完成。接著執行 build_sim.sh 16 與 build_sim.sh 32"
