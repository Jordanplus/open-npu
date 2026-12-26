# 工具與版本

> 「本機工具」是 2026-12-24 在這台機器（Apple M4、macOS 27.2.1）實際執行版本指令查到的值，不是需求下限。
> 開始依賴新工具時，同一次修改就更新本檔。
> 上游原始碼的完整 commit 與授權，以 [`vp/README.md`](vp/README.md)、[`arch-explore/gemmini/README.md`](arch-explore/gemmini/README.md)、
> [`arch-explore/scalesim/README.md`](arch-explore/scalesim/README.md) 為準，這裡只列工具。

## 1. 本機工具（系統已安裝）

| 工具 | 版本 | 用途 | 階段 |
|---|---|---|---|
| Apple clang | 21.0.0 | 編譯 TLM 模組、MPACT、Verilator 模擬器、ONNXim | P2～P5 |
| CMake / Ninja | 4.2.3 / 1.13.2 | 編譯 `coral_npu` TLM 模組、ONNXim | P2、P4 |
| aarch64-elf-gcc | 16.1.0 | A53 裸機韌體 | P2 |
| riscv64-elf-gcc | 16.1.0 | 只用在 `run_regression.sh --full` 的後端測試 | P2 |
| Python | 3.15.2 | checker、影像包、量測資料、頻寬掃描（只用標準函式庫） | P2～P5 |
| uv | 0.11.21 | 建立 ONNXim 的 venv | P4 |
| Verilator | 5.054 | Gemmini RTL 模擬；Chipyard 指定的是 5.022，差異見 gemmini 的 README。128×128 的模擬器建置最多用約 9 GB 記憶體、55 分鐘（P5a） | P3～P5 |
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
| ONNXim | commit `8599bee46b31`，加上 `arch-explore/onnxim/patches/`；macOS arm64 用 Apple clang 原生編譯與執行，不需要 VM 或 conan（上游只測過 Ubuntu 20.04）。DRAM 最多 64 個 channel（HBM2 8 個 stack），再多會停止 | NPU 與 HBM2 的 cycle 等級模擬 | `.work/onnxim/ONNXim/`；P4d 另有一份加了 `arch-explore/arch-params/patches/` 的副本，在 `.work/p4d/onnxim/` |
| boost / nlohmann_json / robin-hood-hashing | 1.79.0 / 3.11.2 / 3.11.5 | 編譯 ONNXim（取代 conan，檢查 SHA-256） | `.work/onnxim/deps/` |
| spdlog / yaml-cpp / argparse | 1.11.0 / 0.7.0 / 2.9 | 編譯 ONNXim 內含的 ramulator2（檢查 commit） | `.work/onnxim/ONNXim/build/ext/` |
| Python venv（ONNXim 用） | 3.13.12；套件版本在 `arch-explore/onnxim/requirements.lock.txt` | 寫 ONNX 檔；P5a 的卷積資料與結果比對用其中的 numpy | `.work/onnxim/venv/` |
| 公開的 ResNet-50 ONNX 檔 | `onnx-community/resnet-50-ONNX` commit `b6ef686fe842`（檢查 SHA-256） | 核對模型形狀，不執行 | `.work/onnxim/public_model/` |

## 2a. 遠端執行（Modal）

使用者帳號下的付費雲端容器，用來編譯與執行大型 RTL 模擬（D17）。2026-12-26 驗證：16×16 與 128×128 的 RTL 共 31 個模擬、ONNXim 8 點，cycle 數與 Mac 完全相同，執行結果的 log 也相同。**64×64 在 2026-12-26 補驗**：重跑 P5a 已公開的 6 點（矩陣乘法 3、卷積 3），cycle 數完全相同，log 除了路徑、執行時間等執行資訊外也相同。第一次驗證花費 1.36 美元。

| 工具 | 版本 | 用途 |
|---|---|---|
| Modal client（本機，uv 安裝） | 1.7.1 | 送工作、取回 log |
| Verilator（容器內，由原始碼編譯） | 5.054，和本機相同 | 編譯 RTL 模擬器 |
| clang（容器內，Debian） | 19.1.7 | 編譯模擬器的 C++ |

P5b 步驟 1 沒有用到其他新工具。HBM2 記憶體模型是 ONNXim 已經有的 ramulator2 另外包裝（`arch-explore/rtl-multi/memory/`）。4 個 16×16 的模擬器在 Mac 與 Modal 各編一份，比對過的 7 個案例原始輸出都相同，修正 `TLToAXI4` 之後重做一次也相同。
步驟 2 也沒有用到新工具。1 個 64×64 的模擬器只在 Modal 編譯：Verilator 900 秒（2 核心、12 GiB）、C++ 860 秒（8 核心、16 GiB）、記憶體模型與連結 80 秒。這一份 RTL 沒有在 Mac 編譯，所以沒有 Mac 對 Modal 的比對。

P5b 的 Modal 花費（帳單可能還會更新）：步驟 1 第一次約 2.2 美元；修正 `TLToAXI4`、重跑步驟 1、步驟 2 合計約 1.9 美元，其中步驟 2（含 P5a 的 64×64 重跑）約 0.5 美元。合計約 4.1 美元。

## 3. 考慮過、尚未安裝

| 工具 | 用途 | 什麼時候才需要 |
|---|---|---|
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
| `AE_ONNXIM_WORK` | `.work/onnxim` | ONNXim 與執行結果的位置 |
| `AE_GEMMINI_WORK` | `.work/gemmini` | Chipyard 與模擬器的位置 |
| `AE_SET` | `p3` | 選擇 Gemmini 的 RTL：`p3` 是 16×16、32×32；`scale` 是 P5a 的 16×16～128×128 |
| `JOBS`、`RUNS`、`TIMEOUT_S` | 見 `run_measurements.sh` 檔頭 | RTL 量測的平行數、重跑次數、時間上限 |
