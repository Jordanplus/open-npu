#!/bin/bash
# 編譯 demo 與 regression test 需要的東西；已經有而且沒過期的部分會略過。
# 由 vp/run_demo.sh 與 vp/run_regression.sh 呼叫，也可以單獨執行。
#
# 環境變數 QBOX_DIR：已編譯的 qbox，預設 <repo>/../qbox。本腳本只讀取它，不會寫入。
# 產物全部在 <repo>/.work/，各步驟的 log 在 <repo>/.work/logs/build_*.log。
set -euo pipefail
vp=$(cd "$(dirname "$0")/.." && pwd)
root=$(cd "$vp/.." && pwd)
work=$root/.work
export QBOX_DIR=${QBOX_DIR:-$root/../qbox}
logs=$work/logs
mkdir -p "$logs" "$work/integration"
die() { echo "錯誤：$*" >&2; exit 2; }

[ "$(uname -sm)" = "Darwin arm64" ] || die "目前只支援 macOS arm64"
for t in cmake ninja clang++ aarch64-elf-gcc python3 git curl timeout; do
    command -v "$t" >/dev/null || die "找不到指令 $t"
done
[ -x "$QBOX_DIR/build/hello-qbox-vp" ] || die "找不到 $QBOX_DIR/build/hello-qbox-vp；請先編譯 qbox，或用 QBOX_DIR 指定路徑"

step() {  # step <log 名稱> <說明> <指令...>
    local log=$logs/build_$1.log; shift
    echo "[build] $1"; shift
    "$@" >"$log" 2>&1 || { tail -30 "$log" >&2; die "這個步驟失敗，完整 log：$log"; }
}

mpact=$work/mpact
if [ ! -f "$mpact/lib/libcoral_mpact.dylib" ] || [ ! -f "$mpact/include/coralnpu_simulator.h" ]; then
    step mpact "Coral NPU 指令集模擬器（第一次要下載，約 3 分鐘以上）" "$vp/tools/build_mpact_macos.sh" "$mpact"
fi

build_npu_run() {  # 先寫新檔再 mv：直接覆寫已簽章的執行檔，macOS 會中止正在執行它的行程
    clang++ -std=c++17 -O2 -Wall -Wextra -I "$mpact/include" "$vp/tools/npu_run.cc" -o "$mpact/bin/npu_run.new"
    mv "$mpact/bin/npu_run.new" "$mpact/bin/npu_run"
}
if [ ! -x "$mpact/bin/npu_run" ] || [ "$vp/tools/npu_run.cc" -nt "$mpact/bin/npu_run" ]; then
    step npu_run "npu_run（不經過 QEMU，直接執行 NPU 程式的工具）" build_npu_run
fi

npu=$work/npu_fw
missing=0
for f in npu_resnet8.elf itcm.bin dtcm.bin npu_symbols.h resnet8_int8.tflite host_ref dl/cifar-10-binary.tar.gz \
         images_10.bin images_100.bin golden_10.bin golden_100.bin golden_tflm_10.bin golden_tflm_100.bin; do
    [ -s "$npu/$f" ] || missing=1
done
if [ $missing = 1 ]; then
    step npu_fw "NPU 韌體、模型、影像與 golden reference（第一次要下載約 1 GB，展開後約 4 GB，數分鐘）" "$vp/fw/npu/build.sh"
elif [ -n "$(find "$vp/fw/npu" -maxdepth 1 \( -name '*.cc' -o -name '*.h' -o -name '*.S' -o -name build.sh -o -name make_images.py \) \
             ! -name host_ref.cc -newer "$npu/npu_resnet8.elf")" ]; then
    step npu_fw "NPU 韌體（原始碼有更新，只重編韌體）" "$vp/fw/npu/build.sh" --fw-only
fi

mod=$work/qbox_side/build
[ -f "$mod/build.ninja" ] || step module_cfg "coral_npu TLM 模組：cmake 設定" cmake -G Ninja -S "$vp/qbox-module" -B "$mod" -DQBOX_DIR="$QBOX_DIR"
step module "coral_npu TLM 模組" cmake --build "$mod" -j 6

fw=$work/integration/fw
if [ ! -f "$fw/npu_demo.elf" ] || [ -n "$(find "$vp/fw/host" "$npu/npu_symbols.h" -type f -newer "$fw/npu_demo.elf")" ]; then
    step host_fw "A53 主機韌體" "$vp/fw/host/build.sh" "$fw" "$npu"
fi
echo "[build] 完成"
