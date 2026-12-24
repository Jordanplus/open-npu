#!/bin/bash
# 影像辨識 demo：QEMU Cortex-A53 裸機韌體 → qbox router → Coral NPU → 中斷 → UART。
#
# 用法：
#   run_demo.sh                            10 張 CIFAR-10 test set 影像（每個類別一張）
#   run_demo.sh cifar:25 cifar:300         指定 CIFAR-10 test set 的第幾張
#   run_demo.sh ~/cat.jpg=cat ~/dog.png    自己的圖檔，「=類別」可省略
#   run_demo.sh -v [...]                   直接顯示 UART 與模組的原始輸出，不整理成表格
#
# 缺少的部分會自動編譯。完整 log 在 .work/logs/demo_<時間>.log。
# 結束碼：0 = 模擬正常，且每張影像的 10 個輸出 byte 都與 golden 相同；其他 = 有問題。
# 分類答錯不算失敗，那是模型本身的結果；但內建的 10 張必須剛好答對 9 張，多或少都表示有東西變了。
set -euo pipefail
vp=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$vp/.." && pwd)/.work
verbose=0
case "${1:-}" in -h|--help) sed -n '2,12p' "$0"; exit 0 ;; -v) verbose=1; shift ;; esac

"$vp/tools/build_missing.sh"
npu=$work/npu_fw
stamp=$(date +%Y%m%d_%H%M%S)
log=$work/logs/demo_$stamp.log
pack=$npu/images_10.bin
golden=$npu/golden_tflm_10.bin
expect=(--expect-correct 9)    # 內建 10 張的答對張數是固定的，與桌面版 TFLite 相同
if [ $# -gt 0 ]; then
    expect=()
    pack=$work/logs/demo_$stamp.pack.bin
    golden=$work/logs/demo_$stamp.golden.bin
    python3 -I "$vp/tools/make_pack.py" "$pack" "$@"
    # golden：同一個模型在 macOS 上用 TFLite Micro reference kernel 計算，不經過 NPU 模擬器
    "$npu/host_ref" "$npu/resnet8_int8.tflite" "$pack" "$golden"
else
    # 正確類別與像素先與 CIFAR-10 原始檔核對，否則影像包錯了也不會被發現
    python3 -I "$vp/tools/check_pack.py" --first-of-class "$pack" ||
        { echo "DEMO：FAIL（影像包內容不對；刪除 $pack 後重跑會重新產生）"; exit 1; }
fi
if [ $verbose = 1 ]; then view=(cat); else view=(python3 -I "$vp/tools/demo_log.py" show); fi

echo
echo "=== Coral NPU 影像辨識 demo：ResNet-8（int8，CIFAR-10），QEMU A53 + qbox + MPACT ==="
backend=$work/mpact/lib/libcoral_mpact.dylib
rc=0
"$vp/platform/run.sh" -t 900 -b "$backend" -n "$npu" -i "$pack" -l "$log" "$work/integration/fw/npu_demo.elf" \
    | "${view[@]}" || rc=${PIPESTATUS[0]}
echo
crc=0
python3 -I "$vp/tools/demo_log.py" check "$log" --pack "$pack" --golden "$golden" --backend "$backend" ${expect[@]+"${expect[@]}"} || crc=$?
if [ "$rc" != 0 ] || [ "$crc" != 0 ]; then
    echo "DEMO：FAIL（模擬結束碼 ${rc}，checker 結束碼 ${crc}），log：$log"
    exit 1
fi
echo "DEMO：PASS，log：$log"
