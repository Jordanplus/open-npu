# Gemmini 環境：Rocket + Gemmini RTL（16x16 與 32x32），Verilator 模擬

在 macOS arm64 原生執行，沒有用 VM。bare-metal C 程式跑在 Rocket core 上，透過 RoCC 指令驅動 Gemmini RTL。

## 使用方式

```sh
cd arch-explore/gemmini
./setup.sh             # 一次性安裝，約 3 分鐘，只寫入 .work/gemmini
./build_sim.sh 16      # 產生 RTL 並建模擬器；第一次含 Scala 編譯
./build_sim.sh 32
./check_env.sh         # 驗收：標頭檔檢查；4 支 positive test 必須 PASS，2 支 negative test 必須被 checker 判 FAIL
./check_header.sh      # 只做標頭檔檢查，數秒完成：每次改錯一個欄位，編譯必須失敗

./build_test.sh 16 my_test.c [輸出檔] [-- 額外 gcc 參數]
TIMEOUT_S=1800 ./run_test.sh 16 <ELF> [log 檔]     # 結束碼 0 = 程式以 exit(0) 結束
```

環境變數 `AE_SET` 選擇哪一組 RTL，`build_sim.sh`、`build_test.sh`、`run_test.sh`、`check_header.sh` 都適用：
不設（或 `p3`）是本檔說明的 16x16、32x32；`AE_SET=scale` 是 P5a 的 16x16～128x128（scratchpad 1 MiB、accumulator 512 KiB），
在 chipyard 的副本 `.work/gemmini/chipyard-big` 裡建置，不動 P3 的模擬器，說明見 [`../rtl-scale/README.md`](../rtl-scale/README.md)。

## 檔案

| 檔案 | 用途 |
|---|---|
| `ArchExploreGemminiConfigs.scala` | `ArchExploreGemmini16Config`、`ArchExploreGemmini32Config` 兩個 SoC config |
| `install_configs.sh` | 把 config 複製進 Chipyard，並確認 Gemmini 原始碼沒有被改動 |
| `include/ae_check_params.h` | 編譯時檢查 `gemmini_params.h` 的 DIM、記憶體容量、bank 數、DMA 單筆大小、mvin 寬度與資料型別 |
| `check_header.sh` | 上一項的 negative test |
| `tests/smoke_int8_ws_os.c` | 64x64x64、完整 int8 範圍、int32 結果，WS 與 OS 各跑一次 |
| `tests/neg_tiled_matmul_ws_full_C.c` | negative test：期望值改錯一個元素 |
| `tests/limit_os_20bit.c` | 說明性測試：找出 WS 與 OS 的累加上限（只印結果，不判 PASS／FAIL） |
| `patches/` | Spike `fesvr` 的一行修正（見「已知限制」） |
| `conda-osx-arm64.lock` | make、bash、JDK 20、sbt 等工具的固定版本 |

**標頭檔與 RTL 的對應**：Gemmini 產生 RTL 時會寫出 C 標頭檔。兩個 config 用不同的 `headerFileName`
（`gemmini_params_dim16.h`、`gemmini_params_dim32.h`），所以不會互相覆蓋。`build_test.sh` 依陣列大小選用，
並以 `_Static_assert` 檢查。DMA 單筆大小這類欄位錯了，結果矩陣仍然正確、只有 cycle 數會錯，所以必須在編譯時擋下；`build_sim.sh` 另外檢查 `Mesh.sv` 的 PE tile 數是 256 或 1024。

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
- 上述驗收測試印出的 cycles 不是正式量測值；正式量測見下一節與 `measurements.csv`。

## 量測：T1 與 T2（`measurements.csv`）

```sh
./run_measurements.sh           # 全部重跑：6 個模擬並行，約 70 分鐘
./run_measurements.sh collect   # 只從現有 log 重新彙整 CSV
measure/run_one.sh 16 64 64 64 WS mytest    # 單獨跑一個量測點
```

| 檔案 | 用途 |
|---|---|
| `measure/matmul_bench.c` | 量測程式（bare-metal C，自己寫的） |
| `measure/gen_data.py` | 固定亂數 int8 資料，期望結果在 host CPU 上算 |
| `measure/run_one.sh`、`run_measurements.sh` | 編譯並執行一個量測點／全部量測點 |
| `measure/collect.py` | 從 log 彙整 CSV，檢查 negative test 與兩次執行是否相同 |

### 定義

- **T1（只算計算）**：A、B 已在 scratchpad。從第一個 preload 指令之前，到 fence 結束（最後一列結果已寫入 accumulator）。
  T1 含 CPU 發第一個指令與 fence 的時間；在 6 個點上用 RTL monitor 比對，約多 4～15 cycles，只有最小的 case 需要在意。
  WS 的迴圈順序是 k、j、i（同一塊 weight 連續用完），OS 是 i、j、k。A 放 bank 0-1、B 放 bank 2-3，避免搶同一個 bank。
- **T2（端到端）**：A、B、C 都不在 L2，呼叫 Gemmini 的 `tiled_matmul_outer()`，tile 大小事先用
  `tiled_matmul_auto()` 的同一套規則算好。包含 CPU 上的迴圈設定。**結果寫進 L2 就算完成，沒有等它寫回 DRAM。**
- 每次量測後都逐元素比對整個結果矩陣；比對前先把 accumulator 與 C 填成錯誤值。任何一次比對失敗，該列就沒有 cycle 數。
- 每個數字取同一程式內多次重複的中位數（T1 三次、T2 八次，另有一次暖機不計），`_min`、`_max` 是範圍；
  整個程式再重跑一遍，`runs_identical` 表示兩遍的所有數字是否完全相同。

### CSV 欄位

| 欄位 | 意義 |
|---|---|
| `T1`、`T2`、`checker`、`log` | 主要結果（cycles，500 MHz 單一時脈）；`log` 是相對於 repo 根目錄的路徑 |
| `T1_ex_busy` | Gemmini counter `MAIN_EX_CYCLES`：只有 execute controller 在忙的 cycles，不受 CPU 計時影響，用來交叉確認 T1 |
| `T1_ideal` | block 數 x DIM，也就是陣列每個 cycle 都吃進一列時的 cycles |
| `T1_utilization`、`T2_utilization` | M*K*N / (DIM*DIM*cycles) |
| `T1_minus_ideal` | 第一塊 weight 的載入、陣列 pipeline 延遲、指令與 fence 的延遲 |
| `T1_issue` | CPU 發完所有指令的時間。比 T1 早很多，表示 CPU 是被 Gemmini 的 queue 擋住，不是瓶頸 |
| `T1_nop4`、`T1_nop16` | 每個 block 故意多塞 4 或 16 個 nop 後的 T1，用來看 CPU 發指令的餘裕 |
| `T2_AB_in_L2`、`T2_ABC_in_L2` | 同 T2，但 A、B（以及 C）的 line 已在 L2 |
| `T2_auto` | 同 T2，改呼叫 `tiled_matmul_auto()`，多了 CPU 搜尋 tile 的時間 |
| `T2_setup_only` | M=0 時的 `tiled_matmul_outer()`：只剩除法與設定指令 |
| `T2_gemmini_idle` | T2 期間 reservation station 沒有任何指令的 cycles，主要是 CPU 軟體時間 |
| `T2_ld` … `T2_ld_st_ex` | load／store／execute controller 各種忙碌組合的 cycles，互斥。例如 `T2_ld` 是只有 load 在忙 |
| `T2_ex_active` | `EXE_ACTIVE_CYCLE`：execute controller 在 compute 狀態的 cycles，**包含**在該狀態內等 scratchpad 的時間 |
| `load_bytes`、`load_from_DRAM`、`load_from_L2` | 只載入 A、B 的 bytes 與 cycles，可換算實際讀取頻寬 |
| `overhead_empty` | 空的量測區間（fence + rdcycle）的 cycles，數字沒有扣掉它 |
| `gold_recheck` | M*K*N <= 65536 時，Rocket 另外重算一次期望值 |

### Counter 的陷阱（讀 RTL 原始碼確認）

- `RDMA_BYTES_REC` 會高估：每個 16-byte beat 都加上整筆 request 的大小（`DMA.scala` 第 319-320 行），64-byte request 會算成 4 倍。
  所以 CSV 不放這個值，只拿來確認兩種 T2 讀取量相同。
- `RESERVATION_STATION_FULL_CYCLES` 不是「滿了」：接的是 `!io.alloc.ready`（`ReservationStation.scala` 第 611 行），沒有指令進來時也會加。
- `SCRATCHPAD_*_WAIT_CYCLE` 沒有檢查控制訊號是否有效（`ExecuteController.scala` 第 1021-1026 行），閒置時可能誤加，沒有採用。

### 比較兩個陣列時必須知道的事

- **兩個 config 的 DMA 參數相同，但 RTL 能同時處理的 mvin／mvout 指令數不同。**
  `nCmds = max_in_flight_mem_reqs / block_rows + 1`（`LoadController.scala` 第 84 行、`StoreController.scala` 第 146 行）：
  16x16 是 2 個，32x32 只有 1 個（產生的 `DMACommandTracker.sv` 也是如此）。32x32 必須等前一個 mvin 的資料全部回來，
  才能送下一個。實測同樣的 bytes，32x32 載入比較慢（見 `load_from_DRAM`、`load_from_L2`）。
  **因果已經用「只改這個數量」的 RTL 驗證**（`../compare/build_dma_variants.sh`）：32x32 改成 2 個後，載入速率追上 16x16；
  16x16 改成 1 個就變慢；只增加在途 request 而仍是 1 個時沒有變化。數字見 [`../README.md`](../README.md)「T2 為什麼不同」。
- T1 在 16x16 上 CPU 的餘裕有限：每個 block 多 4 個指令沒有影響，多 16 個就會變慢（只有一個 block 的 case 除外）；32x32 兩者都沒有影響。
