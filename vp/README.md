# Coral NPU 虛擬平台：QEMU + qbox 上的影像辨識 demo

在 Mac 上用純軟體模擬一顆「Cortex-A53 主機 + Google Coral NPU」的 SoC。
A53 裸機韌體把 32x32 的影像送進 NPU，NPU 執行 ResNet-8 推論，完成後以中斷通知 A53，結果從 UART 印出。

- 主機端：QEMU 的 Cortex-A53、GICv3，加上 qbox 的 SystemC/TLM-2.0 router、PL011 與 DDR。
- NPU 端：Google 開源的 Coral NPU 指令集模擬器（MPACT）。NPU 真的逐道指令執行編譯好的 RISC-V 程式，不是查表或假資料。
- 模型：MLPerf Tiny 的 ResNet-8，int8 量化，已訓練，辨識 CIFAR-10 的 10 個類別。

**這是功能模型，不是 RTL。** 可以用來驗證軟體流程、暫存器介面與運算結果，**不能**用來估計真實 NPU 的速度（見「限制」）。

## 執行

```sh
vp/run_demo.sh          # 10 張影像，約 10 秒
vp/run_regression.sh    # regression test，約 1.5 分鐘；--full 再加元件測試，約 1.5～2.5 分鐘
```

兩支腳本都會先編譯缺少的部分。第一次從零開始要下載約 1 GB，展開後約 4.6 GB，全部放在 `.work/`，不會安裝任何東西到系統。

需要：macOS 15 以上（Apple Silicon）、Xcode Command Line Tools、`cmake`、`ninja`、`aarch64-elf-gcc`、`timeout`、
Python 3.11～3.13（產生 golden reference 用，TensorFlow 2.22 沒有更新版本的套件），`--full` 另需 `riscv64-elf-gcc`。
還需要**已編譯好的 qbox**，預設在 `../qbox`，可用環境變數 `QBOX_DIR` 指定。腳本只讀取 qbox，不會寫入。

腳本結束碼 0 代表全部正常；其他代表有問題，畫面會印出原因與 log 路徑。log 在 `.work/logs/`。

## 換影像

```sh
vp/run_demo.sh cifar:25 cifar:300           # CIFAR-10 test set 的第 25、300 張（0..9999）
vp/run_demo.sh ~/cat.jpg=cat ~/photo.png    # 自己的圖檔；「=類別」可省略
vp/run_demo.sh -v                           # 顯示 UART 與模組的原始輸出
```

- 圖檔會取中央正方形，再縮成 32x32。主體要置中、占滿畫面，否則很容易辨識錯誤。
- 模型只認得：airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck。其他東西也會被歸到其中一類。
- 自訂影像的 golden 由 `host_ref` 當場計算：同一個模型在 macOS 上用 TFLite Micro reference kernel 執行，不經過 NPU 模擬器。

## 架構

```
 hello-qbox-vp（單一 macOS 行程，SystemC 3.0.2）
┌───────────────────────────────────────────────────────────────────┐
│  QEMU                                                             │
│  ┌──────────────┐  FIQ   ┌─────────┐        SPI 40（level）        │
│  │ Cortex-A53   │◄───────│ GICv3   │◄──────────────────────┐      │
│  │ npu_demo.elf │        └────▲────┘                       │      │
│  └──────┬───────┘             │                            │      │
│         │ TLM-2.0             │                            │      │
│  ┌──────▼─────────────────────┴──────────────────┐         │      │
│  │                 qbox router                   │         │      │
│  └──┬──────────────┬─────────────────────┬───────┘         │      │
│     │              │                     │                 │      │
│  ┌──▼───┐   ┌──────▼───────┐   ┌─────────▼─────────────────┴───┐  │
│  │PL011 │   │ DDR 256 MB   │   │ coral_npu（TLM 模組）          │  │
│  │UART  │   │ 韌體、NPU 映像│   │  CSR、ITCM 1 MB、DTCM 1 MB     │  │
│  └──────┘   │ 影像包        │   │  └► MPACT 後端（獨立 thread）   │  │
│             └──────────────┘   │     執行 npu_resnet8.elf       │  │
│                                └───────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
```

每張影像的流程：
A53 把 NPU 保持在重置 → 寫入 DTCM 映像與影像 → 寫 `PC_START` → `RESET_CONTROL` 寫 1 再寫 0 → A53 進入 WFI →
NPU 跑完執行 `mpause`，`STATUS.HALTED=1`，中斷線拉高 → A53 的中斷處理讀 `STATUS`，把 NPU 拉回重置 → 讀出 10 個輸出 byte，印到 UART。

## Memory map

| 主機位址 | 大小 | 內容 |
|---|---|---|
| `0x08000000` / `0x080A0000` | 64 KB / 128 KB | GICv3 GICD / GICR |
| `0x09000000` | 4 KB | PL011 UART（SPI 1） |
| `0x70000000` | 1 MB | NPU ITCM（NPU 位址 `0x00000000`） |
| `0x70100000` | 1 MB | NPU DTCM（NPU 位址 `0x00100000`） |
| `0x70200000` | 4 KB | NPU CSR（NPU 位址 `0x00200000`） |
| `0x80000000` | 256 MB | DDR，A53 韌體入口 |
| `0x88000000` / `0x88200000` | | `itcm.bin` / `dtcm.bin`（由 qbox loader 放入） |
| `0x89000000` | | 影像包：u32 張數，之後每張 u32 正確類別 + 3072 bytes 模型輸入 |

NPU CSR（組態 `RvvCoreMiniHighmemAxi`；出處：coralnpu `Parameters.scala`、`CoreTlulCSR.scala`、`doc/integration_guide.md`）：

| 位移 | 名稱 | 說明 |
|---|---|---|
| `0x000` | `RESET_CONTROL` | bit0 RESET、bit1 CLOCK_GATE，重置值 3 |
| `0x004` | `PC_START` | 起始位址 |
| `0x008` | `STATUS` | bit0 HALTED、bit1 FAULT，唯讀 |
| `0x100`–`0x120` | 核心 CSR | pc、mepc、mtval、mcause、mcycle、minstret，停止後才有效 |

位址 `0x70000000` 與 SPI 40 是本平台的選擇，不是 Coral NPU 的規定。

## 數字的意思

| 欄位 | 意思 |
|---|---|
| `prob`、`score` | softmax 最大值。`score` 是 int8，機率 = (score + 128) / 256，所以最高只到 99.6% |
| `instructions`、`cycles` | MPACT 的 `GetCycleCount`。它**每執行一道指令加 1**，是指令數，不是 RTL cycle |
| `host` | 這台 Mac 跑完一次 NPU 執行所花的時間，與真實硬體的速度無關 |
| 模擬時間 `t=` | 只有「開始執行」到「停止」這一段等於指令數 × clock period（預設 10 ns，是平台的假設值）。兩次執行之間的 `t` 跟著 Mac 的實際時間走，會隨主機負載改變，**不可用來比較整個 SoC 的時間** |
| `raw` | 10 個類別的 int8 輸出，regression test 逐 byte 比對的就是這個 |

**demo 會看到 9/10，這是正常的。** 第 0 張（飛機）被模型認成船，桌面版 TensorFlow Lite 跑同一張也得到一樣的答案。
10 張影像是每個類別在 test set 中第一次出現的那一張，沒有挑過；每次執行前會先與 CIFAR-10 原始檔核對正確類別與像素。
模型在完整 10000 張 test set 的正確率是 87.07%。

**golden reference 有兩份。** PASS/FAIL 用的是 TFLite Micro reference kernel 在 macOS 上的結果（`golden_tflm_*.bin`），
因為 NPU 程式用的就是 TFLite Micro。桌面版 TFLite（`golden_*.bin`）在 fully-connected 層少做一次取整，
100 張中有 2 張（第 32、47 張）的輸出不同，預測類別都相同。regression test 會另外列出這個差異。

## Regression test 檢查什麼

| 項目 | 內容 |
|---|---|
| `pack`、`neg_pack` | 兩個影像包的正確類別與像素要與 CIFAR-10 原始檔（SHA-256 固定）相同；改一個正確類別或一個像素，必須 FAIL |
| `reg_test` | 52 項：重置值、讀寫、錯誤存取、開機順序、中斷線、FAULT、執行中拉回重置 |
| `images_100` | test set 前 100 張，每張 10 個 byte 都要與 golden 相同，類別名稱與 score 要與這 10 個 byte 相符，剛好答對 88 張，中斷次數剛好 100 |
| `tcm_range` | NPU 程式只讀取 ITCM/DTCM、只寫入 DTCM（10 張，直接執行，不經過 QEMU） |
| `neg_weight` | 改壞一個權重 byte，checker 必須 FAIL |
| `neg_no_irq`、`no_irq_control` | 中斷沒接時必須 TIMEOUT 並 FAIL；同一份韌體接上中斷必須 PASS |
| `neg_fault` | NPU 執行到非法指令，必須回報 FAULT 與正確的 `mepc` |
| `neg_stub`、`neg_silent`、`neg_checker` | 用到 STUB 後端、沒有輸出、log 被改過，都必須 FAIL |
| `backend`、`module` | 只在 `--full`：後端單獨測試（含寫入 ITCM 必須被抓到）；TLM 模組的測試與 11 個植入的錯誤 |

STUB 後端是只用來測 TLM 模組的假模擬器，輸出會標明 `[STUB 後端]`；demo 與 regression 的 checker 看到它就會 FAIL。

## 限制

**時間**
- 沒有 pipeline、4-wide 發射、向量單元延遲或記憶體延遲。約 1950 萬道指令、195 ms 都**不能**當成 Coral NPU 的效能。
  要 cycle 數必須跑 RTL（coralnpu repo 提供 Verilator 環境），本平台沒有做，也還沒有與 RTL 對照過。

**運算單元**
- **沒有用到 matrix unit。** 這個組態只有純量、浮點與 RVV 向量單元（VLEN=128）；matrix engine（VME）是上游另一個實驗性組態 `VmeCoreMini` 才有。
  反組譯確認 NPU 程式裡沒有 matrix 指令。
- 卷積以本專案寫的 RVV kernel（`fw/npu/conv_rvv.cc`）執行，因為上游的 RVV 路徑只支援 4x4 filter，而 ResNet-8 是 3x3 與 1x1。
  fully-connected、pooling、add、softmax 用 TFLite Micro reference kernel。
- MPACT 的解碼器支援的指令比這個組態多，RTL 不支援的指令在這裡可能不會報錯。

**記憶體行為與 RTL 不同**
- MPACT 內部是 4 GB、全部可讀寫執行的平坦記憶體。NPU 存取 TCM 以外的位址會直接成功；RTL 會送到 AXI master port，而本平台沒有接那個 port。
- RTL 不允許 NPU 核心寫 ITCM（會回錯誤；coralnpu `CoreAxi.scala` 的 `masterRouteFn`），MPACT 允許，而且真的會改到內容。
- 以上兩點在平台執行時都不檢查，由 `tcm_range` 這項測試補上。換了 NPU 程式要重跑它。
- TCM 內容在 NPU 啟動時交給後端，停止時取回。NPU 執行中，A53 讀到的是啟動當時的內容，寫入的值核心也看不到（會印警告）。
- 執行中被拉回重置時，TCM 保留啟動前的內容；RTL 會留下執行到一半的內容。
- TCM 初值為 0；真實 SRAM 上電後內容不定。

**其他**
- 沒有實作：Debug Module 暫存器、NPU 的中斷輸入（執行 `wfi` 後不會醒）。
- 後端沒有中止功能。NPU 程式若進入無窮迴圈，韌體會逾時並回報 FAIL，但那個 thread 會占用一顆 CPU 直到模擬結束。
- A53 的 timer 跟著 Mac 的實際時間走，不是模擬時間，所以韌體的逾時（預設每張 120 秒）要以實際時間設定。
- 暫存器行為依 Chisel 原始碼撰寫，沒有與 RTL 模擬比對。
- `ebreak` 之後的 `mtval`：RTL 是 0（`Bru.scala`），MPACT 是 `ebreak` 的位址。`coral_npu` 模組依 RTL 改回 0，主機讀 `0x108` 得到 0；
  直接使用 MPACT 的 `npu_run` 仍顯示 MPACT 的值。
- 編譯後端時不要同時執行模擬。

## 目錄

| 路徑 | 內容 |
|---|---|
| `platform/` | qbox 平台設定（lua）與 `run.sh`；`platform_no_irq.lua` 供 negative test 使用 |
| `qbox-module/` | `coral_npu` TLM 模組；`stub/` 是假後端與模組測試 |
| `fw/host/` | A53 裸機韌體：`npu_demo.c`、`reg_test.c` |
| `fw/npu/` | NPU 推論程式、RVV 卷積 kernel、影像包與 golden 的產生工具 |
| `tools/` | 後端編譯腳本、`npu_run`、`make_pack.py`、`demo_log.py`（checker）、`check_pack.py`（影像包核對） |
| `patches/` | 讓 MPACT 能在 macOS 編譯的 patch |

## 上游版本與授權

| 項目 | 版本 | 授權 |
|---|---|---|
| google-coral/coralnpu | `4fbfcb1f989645206d99d3b6af012f85695eeab7` | Apache-2.0 |
| google-coral/coralnpu-mpact | `c78da7a8511dd2e1578673a548fbe6ab40558e4a`（coralnpu 指定的版本，加上它的 patch，但略過 `0010`：hunk 標頭有誤，且只改本平台用不到的 `sim/cosim`；另加 `patches/` 的 2 個） | Apache-2.0 |
| google/mpact-riscv | `3351913edacf2d1d0255190b00b9902a9552debe`，加上 coralnpu 的 9 個 patch | Apache-2.0 |
| google/mpact-sim | `11dfe5a8e841358b41e012bab1fc2fe18a229728`，加上 coralnpu 的 1 個 patch | Apache-2.0 |
| abseil-cpp（在後端 dylib 內） | 20240722.0 | Apache-2.0 |
| protobuf（在後端 dylib 內） | 29.0 | BSD-3-Clause |
| re2、zlib（編譯後端時連結；dylib 的符號表裡沒有找到它們的符號） | 2023-11-01、1.3.1 | BSD-3-Clause、zlib |
| ELFIO（編譯後端時下載；同上，沒有找到符號） | 3.12 | MIT |
| ANTLR4 工具與 C++ runtime（編譯後端時產生指令解碼器；同上，沒有找到符號） | 4.13.1 | BSD-3-Clause |
| Bazel（只用來編譯後端） | 8.6.0 | Apache-2.0 |
| Eclipse Temurin JRE（只用來執行 ANTLR） | 21.0.13.1+2 | GPL-2.0，附 Classpath Exception |
| TensorFlow（只用來產生 golden reference；連同 pip 相依套件裝在 `.work` 的 venv） | 2.22.1 | Apache-2.0；相依套件各有授權，沒有逐一整理 |
| mlcommons/tiny（模型） | `4addd0fa08d216e20637637874e084895f289da4` | Apache-2.0 |
| tensorflow/tflite-micro | `b75c6ff4e2270047f2b48fa01f833c8101c31f43` | Apache-2.0 |
| google/gemmlowp | `fda83bdc38b118cc6b56753bd540caa49e570745` | Apache-2.0 |
| google/ruy | `54774a7a2cf85963777289193629d4bd42de4a59` | Apache-2.0 |
| google/flatbuffers | 23.5.26 | Apache-2.0 |
| qbox（含本機修改） | 7.3.0，`dcd3471d87e5e7365a56b33839f98961be21b26d` | BSD-3-Clause（`LICENSE`，Qualcomm Innovation Center） |
| SystemC（qbox 編譯時使用） | 3.0.2 | Apache-2.0 |
| QEMU（qbox 內的 libqemu） | 10.2.92（隨 qbox） | GPL-2.0；若要散布包含 QEMU 的執行檔，需遵守其條款 |
| xPack RISC-V GCC（編譯器） | 15.2.0-1 | GPL-3.0 |
| ├ libgcc（部分連結進 `npu_resnet8.elf`） | 同上 | GPL-3.0，附 GCC Runtime Library Exception |
| └ newlib 的 libc、libm（部分連結進 `npu_resnet8.elf`） | 4.5.0.20241231 | 多份 BSD 類授權，見工具鏈的 `distro-info/licenses/newlib-*/COPYING.NEWLIB`；散布該 ELF 時要附上聲明 |
| CIFAR-10 影像 | binary version，SHA-256 寫在 `fw/npu/build.sh` | 沒有標準授權條款；作者要求引用 Krizhevsky 2009 技術報告。本專案只下載使用，不放進 repo |

本專案自己寫的程式碼採用 MIT License（repo 根目錄的 `LICENSE`）。
`platform/base.lua`、`fw/host/start.S`、`fw/host/host.ld`、`fw/host/build.sh` 的部分寫法取自 ARVINSA 的 `canfd-demo`
（其平台檔又源自 qbox 的範例），由專案擁有者確認後一併公開。

`fw/npu/npu_resnet8.cc` 改寫自 coralnpu 的範例，原版權聲明保留在檔頭。
