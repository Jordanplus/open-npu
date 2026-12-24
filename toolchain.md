# 工具與版本

> 「本機工具」是 2026-12-24 在這台機器（Apple M4、macOS 27.2.1）實際執行版本指令查到的值，不是需求下限。
> 開始依賴新工具時，同一次修改就更新本檔。
> 上游原始碼的完整 commit 與授權，以 [`vp/README.md`](vp/README.md)、[`arch-explore/gemmini/README.md`](arch-explore/gemmini/README.md)、
> [`arch-explore/scalesim/README.md`](arch-explore/scalesim/README.md) 為準，這裡只列工具。

## 1. 本機工具（系統已安裝）

| 工具 | 版本 | 用途 | 階段 |
|---|---|---|---|
| Apple clang | 21.0.0 | 編譯 TLM 模組、MPACT、Verilator 模擬器 | P2、P3 |
| CMake / Ninja | 4.2.3 / 1.13.2 | 編譯 `coral_npu` TLM 模組 | P2 |
| aarch64-elf-gcc | 16.1.0 | A53 裸機韌體 | P2 |
| riscv64-elf-gcc | 16.1.0 | 只用在 `run_regression.sh --full` 的後端測試 | P2 |
| Python | 3.15.2 | checker、影像包、量測資料（只用標準函式庫） | P2、P3 |
| Verilator | 5.054 | Gemmini RTL 模擬；Chipyard 指定的是 5.022，差異見 gemmini 的 README | P3 |
| dtc（Homebrew） | 1.8.1 | Chipyard 產生 device tree | P3 |
| qbox | `v7.3.0-2-gdcd3471`，含本機修改（`~/claude_prjs/qbox`，只讀） | QEMU + SystemC 平台 | P2 |

`timeout` 也必須存在（版本未查）。qbox 內含的 SystemC 是 3.0.2，QEMU 是 10.2.92。

## 2. 裝在 `.work/` 的工具（腳本自動下載，不動系統）

| 工具 | 版本 | 用途 | 位置 |
|---|---|---|---|
| xPack RISC-V GCC | 15.2.0-1 | NPU 程式、Gemmini 測試程式 | `.work/npu_fw/toolchain/` |
| Bazel | 8.6.0 | 編譯 MPACT | `.work/mpact/` |
| Eclipse Temurin JRE | 21.0.13.1+2 | 執行 ANTLR | `.work/mpact/jre/` |
| Python venv + TensorFlow | 3.13.12 + 2.22.1 | 產生 golden reference | `.work/npu_fw/venv/` |
| Chipyard | 1.15.0 | 產生 Gemmini SoC 的 RTL | `.work/gemmini/chipyard/` |
| firtool | 1.75.0（x86_64，經 Rosetta 2 執行） | FIRRTL 轉 Verilog | `.work/gemmini/tools/circt/` |
| JDK / sbt / Scala | 20.0.2 / 1.8.2 / 2.13.16 | 編譯 Chisel | `.work/gemmini/`（conda env `cy`） |
| SCALE-Sim | commit `5d56644a6170` | systolic array cycle 估算 | `.work/scalesim/SCALE-Sim/` |
| Python venv（SCALE-Sim 用） | 3.13.12；套件版本在 `arch-explore/scalesim/requirements.lock.txt` | 執行 SCALE-Sim | `.work/scalesim/venv/` |

## 3. 考慮過、尚未安裝

| 工具 | 用途 | 什麼時候才需要 |
|---|---|---|
| ONNXim（commit `8599bee46b31`，原始碼已下載） | 多核心、LLM 與 HBM2 頻寬的模擬 | P4b；上游只測過 Ubuntu 20.04，macOS 沒試過 |
| DRAMSys | SystemC/TLM-2.0 的 DRAM 模型，開源版支援到 HBM2 | P4c，未核准 |
| Ramulator 2.1 | HBM3、HBM4 | 需要探討 HBM3/4 時 |

## 4. 不採用

| 工具 | 理由 |
|---|---|
| Gemmini master（MxGemmini） | 比 Chipyard 1.15.0 指定的版本新，兩者沒有一起測過 |
| MPACT 的 `GetCycleCount` 當效能數字 | 它是指令數 |
| 新的 Linux VM | macOS 原生可以跑，沒有需要 |

## 5. 環境變數

| 變數 | 預設 | 說明 |
|---|---|---|
| `QBOX_DIR` | `../qbox` | 已編譯好的 qbox |
| `VP_NPU_CLK_NS` | 10 | NPU clock period，是平台的假設值，不是 Coral NPU 規格 |
| `AE_GEMMINI_WORK` | `.work/gemmini` | Chipyard 與模擬器的位置 |
| `JOBS`、`RUNS`、`TIMEOUT_S` | 見 `run_measurements.sh` 檔頭 | RTL 量測的平行數、重跑次數、時間上限 |
