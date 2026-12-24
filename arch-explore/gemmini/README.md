# Gemmini 環境：Rocket + Gemmini RTL（16x16 與 32x32），Verilator 模擬

在 macOS arm64 原生執行，沒有用 VM。bare-metal C 程式跑在 Rocket core 上，透過 RoCC 指令驅動 Gemmini RTL。

## 使用方式

```sh
cd arch-explore/gemmini
./setup.sh             # 一次性安裝，約 3 分鐘，只寫入 .work/gemmini
./build_sim.sh 16      # 產生 RTL 並建模擬器；第一次含 Scala 編譯
./build_sim.sh 32
./check_env.sh         # 驗收：4 支 positive test 必須 PASS，2 支 negative test 必須被 checker 判 FAIL

./build_test.sh 16 my_test.c [輸出檔] [-- 額外 gcc 參數]
TIMEOUT_S=1800 ./run_test.sh 16 <ELF> [log 檔]     # 結束碼 0 = 程式以 exit(0) 結束
```

## 檔案

| 檔案 | 用途 |
|---|---|
| `ArchExploreGemminiConfigs.scala` | `ArchExploreGemmini16Config`、`ArchExploreGemmini32Config` 兩個 SoC config |
| `install_configs.sh` | 把 config 複製進 Chipyard，並確認 Gemmini 原始碼沒有被改動 |
| `include/ae_check_params.h` | 編譯時檢查 `gemmini_params.h` 的 DIM 與記憶體容量 |
| `tests/smoke_int8_ws_os.c` | 64x64x64、完整 int8 範圍、int32 結果，WS 與 OS 各跑一次 |
| `tests/neg_tiled_matmul_ws_full_C.c` | negative test：期望值改錯一個元素 |
| `tests/limit_os_20bit.c` | 說明性測試：找出 WS 與 OS 的累加上限（只印結果，不判 PASS／FAIL） |
| `patches/` | Spike `fesvr` 的一行修正（見「已知限制」） |
| `conda-osx-arm64.lock` | make、bash、JDK 20、sbt 等工具的固定版本 |

**標頭檔與 RTL 的對應**：Gemmini 產生 RTL 時會寫出 C 標頭檔。兩個 config 用不同的 `headerFileName`
（`gemmini_params_dim16.h`、`gemmini_params_dim32.h`），所以不會互相覆蓋。`build_test.sh` 依陣列大小選用，
並以 `_Static_assert` 檢查；`build_sim.sh` 另外檢查 `Mesh.sv` 的 PE tile 數是 256 或 1024。

## 兩個 config 的條件

| 項目 | 16x16 | 32x32 |
|---|---|---|
| Dataflow | WS 與 OS（同一份 RTL，以指令切換） | 同左 |
| Scratchpad 256 KiB，4 banks | 每 bank 4096 x 128 bit | 每 bank 2048 x 256 bit |
| Accumulator 64 KiB，2 banks | 每 bank 512 x 512 bit | 每 bank 256 x 1024 bit |
| DMA | bus 128 bit，單筆最大 64 bytes，最多 16 筆 in flight | 同左 |
| L2 | 512 KiB，64-byte line | 同左 |
| System bus | 128 bit（每 cycle 16 bytes） | 同左 |
| DRAM port | AXI 64 bit（每 cycle 8 bytes），DRAMSim2 DDR3，tCK 1.5 ns | 同左 |
| 時脈 | 全部 500 MHz | 同左 |

容量不變時，陣列變寬會讓每個 bank 的寬度加倍、深度減半，這是 Gemmini 的 SRAM 組織方式決定的。

## 版本

| 元件 | 版本 / commit |
|---|---|
| Chipyard | 1.15.0，`157dd69e49b9866be2bf8db390ee78bc38cd4438` |
| Gemmini（Chipyard 釘住的版本，不是較新的 master／MxGemmini） | `8c3f9923a44a2fe2c7930587be297d6d4f8c09ca` |
| gemmini-rocc-tests | `7c540b3adf1b86ad93d07f893abe3a73489b568e` |
| rocc-software | `fddb795a0b52e82f8f4ce9ead9b1428440a62ab0`（IBM 原 repo 已消失，從 fork 取回同一 commit） |
| rocket-chip | `ece7b9ad544b07df39cd13b6fd7236562a26355d` |
| riscv-isa-sim（Spike） | `9c190a07c6838f6392bafa4ad83acea462c7f759` + `patches/` |
| Chisel / Scala / sbt / JDK | 6.7.0 / 2.13.16 / 1.8.2 / 20.0.2 |
| firtool | 1.75.0（x86_64 版，經 Rosetta 2 執行） |
| Verilator | 5.054（Homebrew）；Chipyard 釘的是 5.022 |
| C++ 編譯器 | Apple clang 21.0.0 |
| RISC-V 編譯器 | xPack GCC 15.2.0 |

## 建置時間與模擬速度（M4）

| 步驟 | 時間 |
|---|---|
| `setup.sh`（從空目錄開始） | 2 分 47 秒 |
| 16x16 產生 Verilog（含第一次 Scala 編譯） | 2 分 4 秒 |
| 16x16 建 Verilator 模擬器 | 34 秒 |
| 32x32 產生 Verilog / 建模擬器 | 31 秒 / 38 秒 |

模擬速度（同時跑 2 個模擬）：16x16 約 28,900 cycles/s，32x32 約 22,300 cycles/s；同時跑 6 個時約慢 20～40%。
換算方式：Verilator 回報的 57.8 與 44.7 µs/s 乘以 500 MHz。
Rocket 用軟體算期望值時每個 MAC 約 11.5 cycles，大矩陣會很慢；建議在 host 端先算好期望值再編進 ELF。

## 已知限制

- **Verilator 版本與 Chipyard 釘的不同**：5.022 需要的 `<experimental/coroutine>` 已不在目前的 Apple libc++。
  已另外修改 5.022 並做對照：兩個陣列大小、兩支測試（WS 與 OS）的 cycle 數與 5.054 完全相同。
- **Spike `fesvr` 修正一行**：`tsi_t::in_bits()` 在佇列為空時讀取 `front()`，macOS 上會 segmentation fault。
  只影響 host 端的 test bench 程式，而且此時 `in_valid` 為 0，RTL 不會使用這個值。
- **PE 陣列內的累加只有 20 bit，超出時直接 wrap，不會飽和**（`spatialArrayOutputType`，Gemmini 預設，兩個 config 相同）。
  已用 `tests/limit_os_20bit.c`（A、B 全為 -128）在 RTL 上確認：
  - WS：每次最多在陣列內累加 DIM 個乘積，之後在 32-bit accumulator 累加。16x16 不會溢位；
    32x32 只有在 32 個乘積全是 (-128)x(-128) 時溢位（524,288，上限 524,287）。
  - OS：上游的 tiled matmul 把整個 K 維度都累加在 PE 內，所以上限是**整個內積**不得超出 -524,288～524,287。
    K >= 32 的極端資料會出錯。隨機的完整範圍 int8 資料通常不會碰到（64x64x64 實測最大 181,259），
    但每個 OS 案例仍須逐元素比對期望值。
- 上游 `tiled_matmul_*` 測試的運算元只有 0/1，抓不到位寬或符號錯誤，所以另外加了 `smoke_int8_ws_os.c`。
- 上述測試印出的 cycles 是環境驗收時的輸出，不是正式量測值。
