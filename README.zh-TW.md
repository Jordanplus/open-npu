# open-npu

[English](README.md) | 繁體中文

動手研究開源 NPU：盤點現有專案、用虛擬平台在其中一顆上跑影像辨識，再拿真正的 RTL 檢驗 cycle 估算工具準不準。

| 部分 | 內容 | 狀態 |
|---|---|---|
| [`docs/survey/`](docs/survey/) | 盤點 157 個開源 NPU 專案的優缺點、授權與適用場景，其中 28 個有詳細說明 | 完成 |
| [`vp/`](vp/) | 虛擬平台：Arm Cortex-A53（QEMU）＋ Google Coral NPU（指令集模擬器），以 qbox 在 SystemC/TLM-2.0 中連接，用 ResNet-8 辨識 CIFAR-10 影像 | 完成 |
| [`arch-explore/`](arch-explore/) | 16×16 與 32×32 的 Gemmini RTL，對照 SCALE-Sim 的估算 | 進行中；估算已完成，還沒有 RTL cycle 數 |

## 盤點報告

下載 [HTML 報告](docs/survey/2026-12-24_open_source_npu_survey.html)後用瀏覽器開啟。報告是單一檔案，內容是 2026-12-24 的快照。盤點時沒有編譯或模擬任何 RTL。

## 影像辨識 demo

```sh
QBOX_DIR=/path/to/qbox vp/run_demo.sh         # 10 張影像，編譯完成後約 10 秒
QBOX_DIR=/path/to/qbox vp/run_regression.sh   # regression test，約 1.5 分鐘
vp/run_demo.sh ~/cat.jpg=cat                  # 用自己的圖
```

A53 韌體把影像載入 NPU，NPU 執行編譯好的 RISC-V 程式，完成後發中斷，A53 再讀回結果。

**結果：** regression test 14 項全部 PASS（含 `--full` 的元件測試）。CIFAR-10 test set 前 100 張影像的輸出，每個 byte 都和 TensorFlow Lite Micro 的參考值相同，其中 88 張辨識正確。10 張影像的 demo 答對 9 張是正常結果。

**需要的環境**

- macOS 15 以上、Apple Silicon，不支援其他系統。
- Xcode Command Line Tools、`cmake`、`ninja`、`aarch64-elf-gcc`、`timeout`，以及產生參考值用的 Python 3.11～3.13。
- 已編譯好的 [qbox](https://github.com/qualcomm/qbox)，放在 `../qbox` 或用 `QBOX_DIR` 指定。我們測試的是 v7.3.0 加上本機修改；沒有測過未修改的上游版本。
- 第一次執行約下載 1 GB、占用 4.6 GB，全部放在 `.work/`。

**這是功能模型，不是 RTL。** 畫面上的 `cycles` 是指令數，不能用來推論真實 Coral NPU 的速度。memory map、測試項目與限制請看 [`vp/README.md`](vp/README.md)。

## 架構探討

要回答的問題：比較不同陣列大小時，SCALE-Sim 的估算可以信到什麼程度？以下估算在量測 RTL 之前就先固定：

| 矩陣（M×K×N），weight-stationary，只算運算 | 16×16 | 32×32 | 估算加速 |
|---|---|---|---|
| 128×128×128 | 11,136 cycles | 3,552 cycles | 3.14 倍 |
| 1×256×256（類似 LLM decode 一個 token） | 12,032 cycles | 6,080 cycles | 1.98 倍 |

這些是 SCALE-Sim 的估算，不是量測值。估算方法見 [`arch-explore/scalesim/README.md`](arch-explore/scalesim/README.md)，RTL 環境見 [`arch-explore/gemmini/README.md`](arch-explore/gemmini/README.md)。

## 專案文件

| 文件 | 內容 |
|---|---|
| [`project-plan.md`](project-plan.md) | 目標、決策、階段、目錄結構 |
| [`status.md`](status.md) | 目前進度與下一步 |
| [`toolchain.md`](toolchain.md) | 工具與版本 |
| [`docs/data-structures.md`](docs/data-structures.md) | 各階段之間的檔案格式 |

## 授權

本專案自己寫的程式碼採用 [MIT License](LICENSE)。取自或改寫自其他專案的檔案維持原授權，標示在檔頭，例如 `vp/fw/npu/npu_resnet8.cc` 與 `vp/qbox-module/include/coralnpu_simulator.h` 是 Apache-2.0，`vp/platform/base.lua` 是 BSD-3-Clause。上游版本與授權清單見 [`vp/README.md`](vp/README.md)。
