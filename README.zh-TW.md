# open-npu

[English](README.md) | 繁體中文

動手研究開源 NPU：盤點現有專案、用虛擬平台在其中一顆上跑影像辨識，再拿真正的 RTL 檢驗 cycle 估算工具準不準。

| 部分 | 內容 | 狀態 |
|---|---|---|
| [`docs/survey/`](docs/survey/) | 盤點 157 個開源 NPU 專案的優缺點、授權與適用場景，其中 28 個有詳細說明 | 完成 |
| [`vp/`](vp/) | 虛擬平台：Arm Cortex-A53（QEMU）＋ Google Coral NPU（指令集模擬器），以 qbox 在 SystemC/TLM-2.0 中連接，用 ResNet-8 辨識 CIFAR-10 影像 | 完成 |
| [`arch-explore/`](arch-explore/) | 16×16 與 32×32 的 Gemmini RTL，對照 SCALE-Sim 的估算 | RTL 對照與頻寬估算完成；HBM2 模擬進行中 |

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

要回答的問題：比較不同陣列大小時，SCALE-Sim 的估算可以信到什麼程度？我們先固定估算，再用 Gemmini RTL（Verilator）量同一組矩陣乘法。每個 RTL 數字都通過逐元素的結果比對。

| 矩陣（M×K×N），weight-stationary，由 16×16 換成 32×32 的加速比 | RTL | SCALE-Sim |
|---|---|---|
| 128×128×128，只算運算 | 3.81 倍 | 3.14 倍 |
| 128×128×128，端到端，資料從 DRAM 來 | 1.24 倍 | 1.77 倍 |
| 1×256×256（類似 LLM decode 一個 token），只算運算 | 1.94 倍 | 1.98 倍 |
| 1×256×256，端到端，資料從 DRAM 來 | 0.85 倍（變慢） | 1.43 倍 |

- **SCALE-Sim 的原始數字不能直接拿來比較陣列大小。** 13 個案例中，運算時間的加速比只有 5 個誤差在 10% 以內；端到端有 3 個連方向都錯。加速比接近也不代表準：1×256×256 的運算時間，兩個陣列都被高估成 RTL 的 2.8～2.9 倍，只是互相抵銷。
- **運算時間的差異可以修正。** Gemmini 會把載入下一塊 weight 和計算目前這塊重疊，SCALE-Sim 不會。加上重疊的公式，在 26 個主實驗點的誤差不超過 8 cycles；另外 12 個先寫預測再量的點不超過 4 cycles。
- **端到端的好處取決於資料搬運。** 這裡的 memory bus 只有 8 bytes/cycle（500 MHz 時 4 GB/s），32×32 主要卡在搬運。1×256×256 變慢是因為 Gemmini 的一個 DMA 設定讓 32×32 一次只能處理一個載入指令；兩邊設成相同後，速度一樣。

**記憶體頻寬（公式估算，假設 1 GHz、INT8）：** Llama 3 8B 的 decode 在 batch 1 時，每個 cycle 需要的 bytes 約等於陣列邊長：16×16 要 16 GB/s，128×128 要 127 GB/s。所以一個 HBM2 stack（尖峰 256 GB/s）夠一個 128×128 陣列使用，但瓶頸變成把 weight 載入陣列的速度：陣列每加大一級，PE 變 4 倍，decode 只快約 2 倍。詳見 [`arch-explore/bandwidth/README.md`](arch-explore/bandwidth/README.md)。

**HBM2 模擬：** 正在用同一份 RTL 校正 ONNXim。有一項條件還沒通過（最小的兩個案例，16×16 → 32×32 的加速比差約 13%），所以還沒有 HBM2 的模擬結果。詳見 [`arch-explore/onnxim/README.md`](arch-explore/onnxim/README.md)。

**限制：** RTL 只測了 16×16 與 32×32，更大的陣列都還沒有驗證；端到端數字不能套用到 HBM 等高頻寬設計。完整結果與原因見 [`arch-explore/README.md`](arch-explore/README.md)。

## 專案文件

| 文件 | 內容 |
|---|---|
| [`project-plan.md`](project-plan.md) | 目標、決策、階段、目錄結構 |
| [`status.md`](status.md) | 目前進度與下一步 |
| [`toolchain.md`](toolchain.md) | 工具與版本 |
| [`docs/data-structures.md`](docs/data-structures.md) | 各階段之間的檔案格式 |

## 授權

本專案自己寫的程式碼採用 [MIT License](LICENSE)。取自或改寫自其他專案的檔案維持原授權，標示在檔頭，例如 `vp/fw/npu/npu_resnet8.cc` 與 `vp/qbox-module/include/coralnpu_simulator.h` 是 Apache-2.0，`vp/platform/base.lua` 是 BSD-3-Clause。上游版本與授權清單見 [`vp/README.md`](vp/README.md)。
