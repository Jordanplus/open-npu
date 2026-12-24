#!/bin/bash
# 執行 open-npu 虛擬平台（qbox 既有的 hello-qbox-vp + 本 repo 的 platform.lua）。
#
# 用法：run.sh [選項] <A53 韌體 ELF>
#   -b <dylib>  模擬後端，預設 .work/mpact/lib/libcoral_mpact.dylib（正式後端）
#   -m <目錄>   coral_npu.dylib 所在目錄，預設 .work/qbox_side/build
#   -n <目錄>   itcm.bin 與 dtcm.bin 所在目錄（npu_demo 需要）
#   -i <檔案>   影像包（npu_demo 需要）
#   -t <秒>     整個模擬的時間上限，預設 600
#   -c <ns>     NPU clock period，預設 10
#   -l <檔案>   log，預設只輸出到終端機
#   -p <檔案>   平台 lua，預設本目錄的 platform.lua（negative test 用 platform_no_irq.lua）
#
# UART 在 stdout，模組與後端訊息在 stderr；給 -l 時兩者都寫進同一個 log。
# 結束碼：0 = 韌體印出 PASS 結論；1 = FAIL 或沒有結論；2 = 參數或環境錯誤；124 = 逾時。
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
QBOX_DIR=${QBOX_DIR:-$root/../qbox}
backend=$root/.work/mpact/lib/libcoral_mpact.dylib
moddir=$root/.work/qbox_side/build
npudir= images= limit=600 clk=10 log= platform=$here/platform.lua
die() { echo "錯誤：$*" >&2; exit 2; }
while getopts b:m:n:i:t:c:l:p: o; do
    case $o in
        b) backend=$OPTARG ;; m) moddir=$OPTARG ;; n) npudir=$OPTARG ;; i) images=$OPTARG ;;
        t) limit=$OPTARG ;; c) clk=$OPTARG ;; l) log=$OPTARG ;; p) platform=$OPTARG ;; *) exit 2 ;;
    esac
done
shift $((OPTIND - 1))
[ $# -eq 1 ] || die "需要一個 A53 韌體 ELF"
abs() { echo "$(cd "$(dirname "$1")" 2>/dev/null && pwd)/$(basename "$1")"; }
elf=$(abs "$1"); backend=$(abs "$backend"); moddir=$(abs "$moddir"); platform=$(abs "$platform")
vp=$QBOX_DIR/build/hello-qbox-vp
[ -x "$vp" ] || die "找不到 ${vp}（用 QBOX_DIR 指定 qbox 路徑）"
[ -f "$platform" ] || die "找不到平台檔 $platform"
[ -f "$elf" ] || die "找不到韌體 $elf"
[ -f "$backend" ] || die "找不到模擬後端 $backend"
[ -f "$moddir/coral_npu.dylib" ] || die "找不到 $moddir/coral_npu.dylib"
command -v timeout >/dev/null || die "找不到 timeout 指令"
export VP_HOST_ELF=$elf VP_NPU_BACKEND=$backend VP_MODULE_DIR=$moddir VP_NPU_CLK_NS=$clk
unset VP_NPU_DIR VP_IMAGE_PACK
if [ -n "$npudir" ]; then
    [ -f "$npudir/itcm.bin" ] && [ -f "$npudir/dtcm.bin" ] || die "$npudir 沒有 itcm.bin 或 dtcm.bin"
    [ -f "$images" ] || die "用了 -n 就必須用 -i 指定影像包"
    export VP_NPU_DIR=$(abs "$npudir") VP_IMAGE_PACK=$(abs "$images")
fi
if [ -n "$log" ]; then log=$(abs "$log"); keep=1; else log=$(mktemp -t open-npu-vp); keep=0; fi

# 工作目錄放在 .work，避免執行檔在別處留下檔案
mkdir -p "$root/.work/qbox_side/run" && cd "$root/.work/qbox_side/run" || exit 2
start=$(date +%s)
timeout -k 5 "$limit" "$vp" -l "$platform" </dev/null 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
echo "模擬結束：結束碼 ${rc}，主機時間 $(($(date +%s) - start)) 秒"
if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    echo "FAIL：超過時間上限 $limit 秒"; result=124
elif [ "$rc" -eq 0 ] && grep -aqE '^(NPU_DEMO|REG_TEST): PASS' "$log" && ! grep -aqE '^(NPU_DEMO|REG_TEST): FAIL|^FAIL' "$log"; then
    result=0
else
    echo "FAIL：結束碼不是 0，或 UART 沒有 PASS 結論"; result=1
fi
[ "$keep" = 1 ] && echo "log：$log" || rm -f "$log"
exit $result
