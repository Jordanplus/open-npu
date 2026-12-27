#!/usr/bin/env bash
# 產生 Verilog、核對參數、編譯模擬器。用法：build_rtl.sh <短名> <verilog|check|sim>
#   短名     第一版 quad16_dp、quad16_sp、one64_dp、quad64_dp、quad64_sp、quad16_dp_q12、quad64_dp_q12；第二版（N = 256，D21）quad16_dp_n256、one64_dp_n256、quad64_dp_n256、quad64_sp_n256、quad64_dp_n256_q12
#   verilog  套用 patches/tltoaxi4-b-delay.patch（D20）與 patches/tag-queue-entries.patch（D19；Q = 6 的 Verilog 不受影響），在 chipyard 的副本產生 Verilog，再做 check。同時只能跑一個（sbt 的限制）；約 2～5 分鐘，記憶體尖峰最多約 11 GB
#   check    由 Verilog 核對 §3.6、§3.7 的每個參數（check_rtl.py），通過才寫 .work/p5b/rtl/<短名>.sha256
#   sim      先 check，再加上 monitor 與記憶體模型編譯成 .work/p5b/sim/<短名>/sim。16x16 隨時可以；64x64 先問 run.py gate <短名> build：
#            第一版已經結束，一律拒絕；第二版的 4 個 64x64 要預測已固定並公開、步驟 4 已通過；one64_dp_n256 編好就不可以重編（雜湊不同就不採計）
# 只改記憶體模型的 C++ 時，sim 只重新連結；Verilog、monitor 或 p5b_simdram.v 改了才全部重編。
# 環境變數：JOBS 編譯的平行數（預設 3）；P5B_MEM_V、P5B_MEM_LIB 換成別的記憶體模型（預設 memory/p5b_simdram.v、.work/p5b/memlib/mac）；P5B_SIM_OUT 換輸出目錄
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$R/../gemmini/env.sh"                    # 工具鏈沿用 P3，chipyard 與暫存改到 P5b 自己的副本
W="$OPEN_NPU_ROOT/.work/p5b"; S="$W/soc"
export CHIPYARD_DIR="$S/chipyard" COURSIER_CACHE="$S/home/coursier" PYTHONDONTWRITEBYTECODE=1
export JAVA_TOOL_OPTIONS="-Xmx8G -Xss8M -XX:ActiveProcessorCount=2 -Duser.home=$S/home -Djava.io.tmpdir=$S/t -Dswoval.tmpdir=$S/t"
short=${1:-} step=${2:-}
case "$short" in
  quad16_dp) cfg=Quad16Dp ;; quad16_sp) cfg=Quad16Sp ;; one64_dp) cfg=One64Dp ;; quad64_dp) cfg=Quad64Dp ;; quad64_sp) cfg=Quad64Sp ;;
  quad16_dp_q12) cfg=Quad16DpQ12 ;; quad64_dp_q12) cfg=Quad64DpQ12 ;;
  quad16_dp_n256) cfg=Quad16DpN256 ;; one64_dp_n256) cfg=One64DpN256 ;; quad64_dp_n256) cfg=Quad64DpN256 ;; quad64_sp_n256) cfg=Quad64SpN256 ;;
  quad64_dp_n256_q12) cfg=Quad64DpN256Q12 ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
cfg=ArchExploreMulti${cfg}Config
gen="$CHIPYARD_DIR/sims/verilator/generated-src/chipyard.harness.TestHarness.$cfg"
py="$OPEN_NPU_ROOT/.work/p4d/onnxim/venv/bin/python"
sha() { shasum -a 256 "$@" | cut -d' ' -f1; }

# 改過的上游原始碼：repo、commit、patch、檢查範圍。每個 repo 只准是「上游加這一個 patch」，多改任何一個檔都停止
sources() {
  "$1" "$CHIPYARD_DIR/generators/rocket-chip" ece7b9ad544b07df39cd13b6fd7236562a26355d "$R/patches/tltoaxi4-b-delay.patch" . &&
  "$1" "$CHIPYARD_DIR/generators/gemmini" 8c3f9923a44a2fe2c7930587be297d6d4f8c09ca "$R/patches/tag-queue-entries.patch" src chipyard      # software/ 有產生的標頭檔，不看
}
files_in() { sed -n 's#^+++ b/##p' "$1"; }
# 把套用 patch 之後該有的內容寫到 $4
patched() {
  local f; [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { echo "錯誤：${1##*/} 不是 $2"; return 1; }
  for f in $(files_in "$3"); do mkdir -p "$4/$(dirname "$f")"; git -C "$1" show "HEAD:$f" >"$4/$f" || return 1; done
  patch -s -p1 -d "$4" <"$3"
}
source_ok() {
  local repo=$1 commit=$2 p=$3 want f ok=1; shift 3; want=$(mktemp -d)
  patched "$repo" "$commit" "$p" "$want" || ok=0
  for f in $(files_in "$p"); do cmp -s "$want/$f" "$repo/$f" || ok=0; done; rm -rf "$want"
  [ "$(git -C "$repo" status --porcelain -- "$@" | LC_ALL=C sort)" = "$(files_in "$p" | sed 's/^/ M /' | LC_ALL=C sort)" ] || ok=0
  [ $ok = 1 ] || { echo "錯誤：${repo##*/} 的原始碼不是「上游加 patches/${p##*/}」，先執行 verilog"; return 1; }
}
apply_patch() {
  local repo=$1 p=$3 want f; want=$(mktemp -d); patched "$1" "$2" "$3" "$want" || return 1
  for f in $(files_in "$p"); do                 # 現在的內容要是上游原檔才蓋掉，不丟掉別人的修改
    cmp -s "$want/$f" "$repo/$f" && continue
    git -C "$repo" diff --quiet -- "$f" || { echo "錯誤：${repo##*/} 的 $f 有其他修改"; return 1; }
    cat "$want/$f" >"$repo/$f"
  done
  rm -rf "$want"
}

verilog() {
  local dst="$CHIPYARD_DIR/generators/chipyard/src/main/scala/config/ArchExploreMultiConfigs.scala" log="$S/logs/$cfg.verilog.log"
  # 內容相同就不複製，否則 make 會以為有改而重新產生
  cmp -s "$R/ArchExploreMultiConfigs.scala" "$dst" || cp "$R/ArchExploreMultiConfigs.scala" "$dst"
  sources apply_patch && sources source_ok || exit 1
  make -C "$CHIPYARD_DIR/sims/verilator" CONFIG=$cfg -j2 verilog >"$log" 2>&1 || { tail -20 "$log"; echo "產生 Verilog 失敗"; exit 1; }
}

check() {
  sources source_ok || exit 1
  "$py" "$R/check_rtl.py" "$short"
  mkdir -p "$W/rtl"
  (cd "$gen/gen-collateral" && find . -type f | LC_ALL=C sort | sed 's#^\./##' | tr '\n' '\0' | xargs -0 shasum -a 256) >"$W/rtl/$short.sha256"
}

sim() {
  local mem_v="${P5B_MEM_V:-$R/memory/p5b_simdram.v}" lib="${P5B_MEM_LIB:-$W/memlib/mac}" out="${P5B_SIM_OUT:-$W/sim/$short}" key f
  for f in "$mem_v" "$lib/libp5bmem.a" "$lib/ldflags.txt" "$lib/memory.sha256"; do [ -f "$f" ] || { echo "錯誤：沒有 ${f#"$OPEN_NPU_ROOT"/}，先執行 memory/build.sh"; exit 1; }; done
  mkdir -p "$out"
  # 參數和 chipyard 的 make 相同，見 .work/modal/rtl/modal_rtl.py 的 FLAGS；不用 DRAMSim2，所以拿掉上游的 SimDRAM
  local flags=(--main --timing --cc --exe --threads 1 --threads-dpi all -O3 --x-assign fast --x-initial fast --output-split 10000 --output-split-cfuncs 100
    --assert -Wno-fatal --timescale 1ns/1ps --max-num-width 1048576 +define+CLOCK_PERIOD=1.0 +define+RESET_DELAY=777.7 +define+PRINTF_COND=TestDriver.printf_cond
    '+define+STOP_COND=!TestDriver.reset' +define+MODEL=TestHarness +define+RANDOMIZE_MEM_INIT +define+RANDOMIZE_REG_INIT +define+RANDOMIZE_GARBAGE_ASSIGN
    +define+RANDOMIZE_INVALID_ASSIGN +define+VERILATOR --top-module TestDriver --vpi)
  key=$( (cat "$W/rtl/$short.sha256" "$R/dma_monitor.sv" "$mem_v"; echo "${flags[@]}" "$out"; verilator --version; $CXX --version) | sha)
  if [ "$(cat "$out/obj/key" 2>/dev/null)" != "$key" ]; then
    rm -rf "$out/obj"; mkdir -p "$out/obj"
    grep -vE '/(SimDRAM\.v|SimDRAM\.cc|mm\.cc|mm_dramsim2\.cc)$' "$gen/sim_files.common.f" >"$out/files.f"
    [ $(($(wc -l <"$gen/sim_files.common.f") - $(wc -l <"$out/files.f"))) -eq 4 ] || { echo "錯誤：檔案清單裡的上游記憶體模型不是 4 個檔"; exit 1; }
    # 連結參數放在檔案裡（@），記憶體模型換了不必重新轉譯
    verilator "${flags[@]}" -CFLAGS "-O3 -std=c++17 -I$RISCV/include -I$gen/gen-collateral -DVERILATOR" -LDFLAGS "@$out/ldflags.txt" \
      -f "$out/files.f" "$mem_v" "$R/dma_monitor.sv" -o "$out/obj/sim" -Mdir "$out/obj" >"$out/verilate.log" 2>&1 || { grep -A5 %Error "$out/verilate.log" | head -40; exit 1; }
    ! grep -E '%Warning.*(dma_monitor\.sv|p5b_simdram\.v)' "$out/verilate.log" || echo "注意：上面是 monitor 或記憶體模型的 Verilator 警告"
  fi
  { cat "$lib/ldflags.txt"; echo "-L$RISCV/lib -Wl,-rpath,$RISCV/lib -lriscv -lfesvr"; } >"$out/ldflags.txt"
  rm -f "$out/obj/sim"                         # 一定重新連結；舊的 sim 留到新的編好才換掉
  make -j"${JOBS:-3}" -C "$out/obj" -f VTestDriver.mk >"$out/make.log" 2>&1 || { grep -iE 'error|undefined' -A5 "$out/make.log" | head -40; exit 1; }
  echo "$key" >"$out/obj/key"                  # C++ 編完才記，中途停掉時下次會重來
  mv -f "$out/obj/sim" "$out/sim"
  jq -n --arg config "$short" --arg rtl "$(sha "$W/rtl/$short.sha256")" --arg mon "$(sha "$R/dma_monitor.sv")" --arg mem "$(cat "$lib/memory.sha256")" \
    --arg sim "$(sha "$out/sim")" --arg v "$(verilator --version)" --arg c "$($CXX --version | head -1)" \
    '{config: $config, rtl_sha256: $rtl, monitor_sha256: $mon, memory_sha256: $mem, sim_sha256: $sim, verilator: $v, compiler: $c}' >"$out/sim.json"
}

start=$(date +%s)
case "$step" in
  verilog) verilog; check ;;
  check) check ;;
  sim) case "$short" in quad16_*) ;; *) "$py" "$R/run.py" gate "$short" build || exit 1 ;; esac; check; sim ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
echo "$short $step 完成，$(($(date +%s) - start)) 秒"
