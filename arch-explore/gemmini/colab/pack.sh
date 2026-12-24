#!/usr/bin/env bash
# 打包在 Colab（x86_64 Linux）重建模擬器並重跑量測所需的檔案。
# 用法：colab/pack.sh          產生 .work/gemmini/colab/bundle.tgz
# 內容：兩種陣列的 RTL、Spike 與 DRAMSim2 原始碼、已編好的 RISC-V 測試程式（與 macOS 上執行的來源相同）。
# 前置條件：setup.sh、build_sim.sh 16、build_sim.sh 32 已完成。
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/../env.sh"
out="$GW/colab"; b="$out/bundle"
rm -rf "$b"; mkdir -p "$b/elf" "$b/data"
WS="16,16,16 32,32,32 64,64,64 128,128,128 256,64,64 64,256,64 64,64,256 1,256,256 128,1024,64"
OS="16,16,16 32,32,32 64,64,64 128,128,128"

for d in 16 32; do
  g="$CHIPYARD_DIR/sims/verilator/generated-src/chipyard.harness.TestHarness.ArchExploreGemmini${d}Config"
  mkdir -p "$b/rtl$d"; cp -R "$g/gen-collateral" "$b/rtl$d/"
  sed "s#^.*/gen-collateral/#gen-collateral/#" "$g/sim_files.common.f" >"$b/rtl$d/files.f"
  grep -qv '^gen-collateral/' "$b/rtl$d/files.f" && { echo "錯誤：檔案清單有 gen-collateral 以外的路徑"; exit 1; }
done
tar -C "$CHIPYARD_DIR/toolchains/riscv-tools" --exclude .git --exclude build -cf - riscv-isa-sim | tar -C "$b" -xf -
tar -C "$CHIPYARD_DIR/tools" --exclude .git --exclude '*.o' --exclude '*.a' --exclude '*.dep*' -cf - DRAMSim2 | tar -C "$b" -xf -
cp -R "$CHIPYARD_DIR/generators/testchipip/src/main/resources/dramsim2_ini" "$b/"
cp "$here/vm_run.sh" "$b/"

build() {  # <陣列> <M,K,N> <dataflow> <INJECT>
  local d=$1 M K N f=$3 inj=$4; IFS=, read -r M K N <<<"$2"
  local name="dim${d}_${M}x${K}x${N}_${f}"; [ "$inj" = 0 ] || name+="_inj$inj"
  "$here/../build_test.sh" "$d" "$here/../measure/matmul_bench.c" "$b/elf/$name" -- -DCASE_M="$M" -DCASE_K="$K" -DCASE_N="$N" \
    -DDF_WS=$([ "$f" = WS ] && echo 1 || echo 0) -DINJECT="$inj" -DDATA_DIR="\"$b/data/${M}x${K}x${N}\"" >/dev/null
}
for c in $WS; do python3 "$here/../measure/gen_data.py" ${c//,/ } "$b/data/${c//,/x}"; done
for d in 16 32; do
  for c in $WS; do build $d $c WS 0; done
  for c in $OS; do build $d $c OS 0; done
  for f in WS OS; do for i in 1 2 3; do build $d 32,32,32 $f $i; done; done
done
rm -r "$b/data"
shasum -a 256 "$here/../measure/matmul_bench.c" | cut -d' ' -f1 >"$b/matmul_bench.sha256"
# 不把本機使用者名稱帶出去
if grep -rlF "$HOME" "$b"; then echo "錯誤：上面的檔案含有本機路徑"; exit 1; fi
COPYFILE_DISABLE=1 tar -C "$out" -czf "$out/bundle.tgz" bundle
echo "$(ls "$b/elf" | wc -l | tr -d ' ') 個測試程式；$(du -h "$out/bundle.tgz" | cut -f1) $out/bundle.tgz"
