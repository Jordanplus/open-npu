# 交接檔格式

> 改格式的順序：先改這份，再改寫檔與讀檔的程式。
> 狀態：**使用中**＝程式已照此讀寫；**待產生**＝格式已約定，檔案還沒出現；**未定**＝用到時再定。

## 0. 共通原則

1. **三種「cycles」不能混用。** 表格與報告都要寫明是哪一種：

   | 來源 | 欄位 | 真正的意思 |
   |---|---|---|
   | MPACT（`vp/`） | UART 的 `cycles` | **指令數**，不是時間 |
   | SCALE-Sim | `scalesim_*_cycles` | 公式與模擬估算 |
   | Gemmini RTL | T1、T2 | Verilator 跑 RTL 量到的 clock cycle |

2. **結果比對不通過，就沒有 cycle 數。** 不留數字，也不用估計值代替。
3. **預測和量測分開存。** `predictions.csv` 在量 RTL 之前就固定，不因為看到量測結果而修改。
4. 矩陣一律是 `C(M×N) = A(M×K) × B(K×N)`，B 是 weight；順序寫 M、K、N。
5. binary 一律 little-endian；CSV 是 UTF-8、逗號分隔、第一列是欄名。
6. 能重建的 binary 與 log 放 `.work/`；結果 CSV 放在產生它的腳本旁邊。

## 1. 資料流

```
P2 虛擬平台
  CIFAR-10 / 照片 ─► 影像包 ──┬─► 桌面 TFLite、TFLite Micro ─► golden_*.bin ─┐
                              │                                              ▼
  ResNet-8 ─► itcm.bin、dtcm.bin ─► qbox + MPACT ─► UART log ────────► demo_log.py check ─► PASS/FAIL

P3 架構探討
  案例 (M,K,N) ─┬─► SCALE-Sim ─► predictions.csv ─────────────┐
                └─► A、B、gold ─► Gemmini RTL ─► log ─► measurements.csv ─┴─► 對照表 ─► arch-explore/README.md
```

## 2. P1：盤點報告（使用中）

| 檔案（`docs/survey/`） | 寫 | 讀 | 內容 |
|---|---|---|---|
| `entries.json` | 盤點與查核流程 | `build_report.py` | `F`：28 個重點專案；`B`：129 個簡列專案。key 是 repo 路徑（小寫） |
| `checked_repos.json` | 同上 | `build_report.py` | 159 筆 repo 查證資料：星數、授權、最後 commit、來源網址。比報告的 157 個專案多 |
| `2026-12-24_open_source_npu_survey.html` | `build_report.py` | 人 | 單一檔案，不連外部資源 |

重建：`python3 docs/survey/build_report.py docs/survey <輸出 HTML>`。資料是 2026-12-24 的快照，不會自動更新。

## 3. P2：虛擬平台（使用中）

### 3.1 影像包 `images_*.bin`

寫：`vp/fw/npu/make_golden.py`、`vp/tools/make_pack.py`。讀：A53 韌體、`demo_log.py`、`check_pack.py`。

| 位移 | 型別 | 內容 |
|---|---|---|
| 0 | u32 | 張數 n |
| 4 + 3076·i | u32 | 第 i 張的正確類別 0–9；未提供時 `0xFFFFFFFF` |
| 8 + 3076·i | int8 × 3072 | 32×32、HWC、RGB，值 = 像素 − 128 |

檔案大小必須剛好是 `4 + 3076·n`。DDR 從 `0x89000000` 到 `0x90000000` 放得下 38,179 張，超過時韌體會回報 FAIL。

### 3.2 golden reference

每張 10 個 int8（10 個類別的輸出），依影像包順序排列，檔案大小 = `10·n`。

| 檔案 | 產生方式 | 用途 |
|---|---|---|
| `golden_tflm_<n>.bin` | TFLite Micro reference kernel | **PASS/FAIL 的依據** |
| `golden_<n>.bin`、`.csv` | 桌面版 TFLite | 只列出差異，不影響 PASS/FAIL |

### 3.3 NPU 映像

`itcm.bin`、`dtcm.bin` 由 `vp/fw/npu/make_images.py` 從 ELF 產生，各自上限 1 MB。同時產生的 `npu_symbols.h` 給 A53 韌體使用。
memory map 與暫存器以 `vp/README.md` 為準。

### 3.4 UART log

寫：A53 韌體與 `coral_npu` 模組。讀：`vp/tools/demo_log.py`。每張影像一行，總結一行：

```
NPU_RESULT img=<n> label=<n> pred=<n> name=<類別> score=<int8> result=<OK 或原因> npu_status=<n> inf_status=<n> cycles=<指令數> raw=<10 個 int8，逗號分隔>
NPU_SUMMARY total=<n> correct=<n> wrong=<n> failed=<n> irqs=<n>
NPU_DEMO: PASS 或 FAIL
```

`demo_log.py check` 結束碼 0 是 PASS，非 0 是 FAIL 並列出原因。辨識答錯不等於 FAIL：PASS 看的是輸出和 golden 是否逐 byte 相同。

## 4. P3：架構探討

### 4.1 案例

9 組 (M,K,N)：16,16,16；32,32,32；64,64,64；128,128,128；256,64,64；64,256,64；64,64,256；1,256,256；128,1024,64。
陣列 16×16 與 32×32。WS 跑全部，OS 只跑 4 組正方形案例，所以共 26 列。

### 4.2 `arch-explore/scalesim/predictions.csv`（使用中，已固定）

寫：`run_predictions.sh`。讀：對照腳本。一列一個（陣列、dataflow、案例），key 是 `array, dataflow, M, K, N`。

| 欄位 | 內容 |
|---|---|
| `array` | `16x16` 或 `32x32` |
| `dataflow` | `WS` 或 `OS` |
| `scalesim_compute_cycles` | 只算運算，對照 T1 |
| `scalesim_total_cycles_bw8` | 含記憶體，對照 T2 的主要欄位；`bw4`、`bw16` 是範圍 |
| `own_overlap_total_cycles` | **不是 SCALE-Sim**，是讀 Gemmini 原始碼推導的估算 |

其餘欄位見 `arch-explore/scalesim/README.md`。

### 4.3 量測輸入（使用中）

寫：`arch-explore/gemmini/measure/gen_data.py`。讀：`matmul_bench.c`（編譯時嵌入）。放在 `.work/gemmini/measure/data/<M>x<K>x<N>/`。

| 檔案 | 格式 |
|---|---|
| `A.bin`、`B.bin` | int8，row-major，M×K 與 K×N |
| `gold.bin` | int32，row-major，M×N，在 Mac 上用整數算出 |
| `info.txt` | 期望值的最大絕對值、是否落在 PE 的 20 bit 範圍內 |

亂數種子只由 (M,K,N) 決定，所以兩種陣列、兩種 dataflow 用同一份資料。

### 4.4 `arch-explore/gemmini/measurements.csv`（使用中）

寫：`arch-explore/gemmini/measure/collect.py`（由 `run_measurements.sh` 呼叫）。讀：`compare.py`。一列一個（案例、陣列、dataflow），共 26 列。
key 是 `case, array, dataflow`；`case` 寫成 `<M>x<K>x<N>`，和 `predictions.csv` 分開的 M、K、N 欄對應。

| 欄位 | 內容 |
|---|---|
| `T1` | 只算運算：運算元已在 scratchpad，從第一個 preload 指令到最後一筆結果進 accumulator |
| `T2` | 端到端：運算元在主記憶體，用 Gemmini 自己的 tiled matmul，到結果寫進 L2 為止 |
| `T2_AB_in_L2`、`T2_ABC_in_L2` | 同 T2，但資料已在 L2 |
| `checker` | 不是 `PASS` 時，T1、T2 必須留空 |
| `log` | 原始 log，相對於 repo 根目錄 |
| `runs`、`runs_identical` | 整個程式跑幾遍、每遍的數字是否完全相同 |

其餘欄位見 `arch-explore/gemmini/README.md`。

### 4.5 `arch-explore/compare/`（使用中）

| 檔案 | 寫 | 內容 |
|---|---|---|
| `comparison.csv` | `compare.py` | 26 列，key 同 4.4。`T1_rtl`、`T1_scalesim`、`T1_ratio`、`T1_corrected`（修正公式），T2 同理；另有利用率。`ratio` = SCALE-Sim ÷ RTL |
| `extra_measurements.csv` | `collect_extra.py` | 90 列加測，key 是 `case, array, dataflow, config`；`config` 是 `base`、`magic`（DRAM 無延遲）、`dma15`／`dma31`／`dma32`（改可追蹤的 mvin 數） |
| `extra_predictions.csv` | `preregister.py` | 加測前寫下的 T1 預測，**不會被覆蓋** |
| `extra_scalesim.csv` | `scalesim_extra.py` | 加測案例的 SCALE-Sim 數字 |
| `scalesim_sensitivity.csv` | `scalesim_sensitivity.py` | 改變 A、B 的 SRAM 容量後的 SCALE-Sim 數字 |
| `bank_measurements.csv` | `run_bank.sh` | bank 衝突測試 |
| `decode_bank_measurements.csv` | `run_decode_bank.sh` | 1x256x256 改變 weight 來源與 bank 配置 |

`arch-explore/README.md` 中 `<!-- table:名稱 -->` 之間的表格由 `compare.py` 產生，不要手動修改；`compare.py --check` 檢查表格與資料是否一致，結束碼 0 是 PASS。

## 5. P4：頻寬與 HBM

共通單位：頻寬在公式中用 bytes/cycle，在報告中用 GB/s，並一律寫出 NPU 時脈；時間欄位名稱要帶單位（`_cycles`、`_ns`）。
容量用 KiB／MiB（1024），搬運量的 GB 是 10^9 bytes。

### 5.1 `arch-explore/bandwidth/`（使用中）

寫：`sweep.py`。讀：`check.py`、`README.md` 的表格。`sweep.csv` 一列一個設定，共 5600 列，key 是前 5 欄。

| 欄位 | 內容 |
|---|---|
| `workload` | `llama3-8b-prefill-b1`、`llama3-8b-decode-b1`、`-b8`、`-b32`、`resnet50`。LLM 的 batch 寫在後綴，key 才不會重複 |
| `array_dim` | 16、32、64、128 |
| `mem_bytes_per_cycle` | 記憶體尖峰頻寬 |
| `dma_bytes_per_cycle` | DMA 寬度；實際可用頻寬取兩者較小的 |
| `spad_kib` | scratchpad 容量 |
| `compute_cycles` | 只算運算 |
| `transfer_bytes` | 記憶體搬運量 |
| `total_cycles_lower`、`total_cycles_upper` | 運算與搬運完全重疊、完全不重疊。上限不是保證，見該目錄的 `README.md` |
| `limited_by` | `compute` 或 `bandwidth` |
| `batch`、`acc_kib`、`mac_ops` | 序列數、accumulator 容量、總 MAC 數 |
| `read_bytes`、`write_bytes` | `transfer_bytes` 的組成 |
| `total_cycles_op_overlap` | 只允許同一個 op 之內重疊 |
| `one_bank_cycles` | weight 全部放在同一個 bank 時，該 bank 被佔用的 cycles |
| `tokens_per_s_at_lower`、`tokens_per_s_at_upper` | 只有 decode 填寫，所有序列合計，NPU 1 GHz |
| `rtl_verified_array` | 運算時間的公式有沒有對過 RTL：LLM 是 `yes`（矩陣乘法，四種陣列都量過），`resnet50` 是 `no`（RTL 上的卷積做法不同，見第 6 節） |

| 其他檔案 | key | 內容 |
|---|---|---|
| `workloads.csv` | `workload, op` | 每個 op 的 M、K、N、`repeat`、`count`、`mac_ops`、`weight_bytes`、KV cache 讀寫、activation 大小 |
| `p3_t1.csv` | `case, array_dim, source, config` | 公式與 P3 的 T1 逐點比較，96 次量測；不同的（案例、陣列）只有 28 個 |
| `p3_t2.csv` | `case, array_dim, source, operands, c_bytes_per_element` | P3 端到端的上下限。`operands` 是 A、B 的來源（`dram`、`l2`）；`ab_bytes`、`c_bytes` 與各自的 `_per_cycle` 分開列，因為 C 只寫到 L2；`verdict` 是 `inside`、`above_upper`、`below_lower`（出現就是 checker FAIL）；`reason` 是超過上限的原因 |

`check.py` 結束碼 0 是 PASS；`check.py --negative-test` 植入錯誤，全部抓到才是 0。

### 5.2 `arch-explore/onnxim/configs/*.json`

（使用中）ONNXim 原生格式，由 `gen_configs.py` 產生，不手動改。檔名：`ws<dim>_c<核心數>_hbm2x<stack 數>_dma<bytes>_sp<KiB>[_acc<KiB>].json`。
accumulator 不是 64 KiB 時才加 `_acc`。DMA 是 16 或 32 的倍數。

### 5.3 `arch-explore/onnxim/calibration.csv`（使用中）

一列一個 P3 案例：`array, dataflow, M, K, N, rtl_t1_cycles, onnxim_cycles, error_pct, checker, rtl_same_def_cycles, error_same_def_pct`。
`rtl_t1_cycles` 由腳本從 `measurements.csv` 讀取。`checker` 依 `project-plan.md` §3.1 的條件填 PASS 或 FAIL。
`checker` 是單一個點的 T1 誤差（10%）；加速比條件要比較兩個陣列，由 `run_calibration.py` 判斷並反映在結束碼。
`rtl_same_def_cycles` 是第一個 preload 到最後一次寫 accumulator，和 ONNXim 的量法相同（RTL 的 T1 還含 CPU 發指令與 fence 的時間）；只供找原因，不影響 `checker`。

同目錄的其他結果檔（都由 `arch-explore/onnxim/` 的腳本產生，欄位說明見該目錄的 `README.md`）：

| 檔案 | 寫 | 內容 |
|---|---|---|
| `calibration_detail.csv` | `run_calibration.py` | 同一批案例，改變記憶體速度與切塊方式 |
| `rtl_monitor.csv` | `rtl_monitor/run_monitor.py` | 在 P3 的 RTL 上直接量「第一個 preload 到最後一次寫 accumulator」，8 個點 |
| `bandwidth.csv`、`dram_commands.csv` | `run_bandwidth.py` | HBM2 實測頻寬；DRAM 命令數 |
| `negative_tests.csv` | `run_negative.py` | 植入的錯誤與檢查結果 |
| `conv_bytes.csv` | `check_conv_bytes.py` | 一列一個單層 Conv，key 是 `array, H, k, stride, pad, C, M, spad_kib`。`weight_bytes` 是手算值；`*_expected` 是依切塊算的期望值，`*_read`、`out_written` 是模擬值；`upstream_*` 是上游原版（有錯）的值 |
| `conv_model.csv` | `check_conv_bytes.py` | 整個 ResNet-50 的 weight 是否剛好全部讀到。檢查用，`sim_cycles` 不是正式結果 |
| `conv_negative.csv` | `check_conv_bytes.py` | Conv 的 negative test，欄位同 `negative_tests.csv` |
| `exp_weight_load.csv` | `run_experiments.py` | 第一次載入 weight 的時間：`original_*` 是上游的 2D−1，`modified_*` 是正式版的 D+15 |
| `exp_command_bus.csv` | `run_experiments.py` | 暫時修改 DRAM 模型來找原因的實驗，不是正式結果 |

### 5.4 `arch-explore/onnxim/results.csv`（使用中）

一列一個（設定、工作負載），key 是 `config, workload`。欄位順序定義在 `results.py`。
每個工作負載的腳本只更新自己的列：LLM 是 `run_llm.py`，`workload` 以 `llama3-` 開頭；ResNet-50 是 `run_resnet50.py`，以 `resnet50` 開頭。
`resnet50` 是 kernel 的每個位置各載入一次 weight（ONNXim 原本的做法），`resnet50-flat` 是把 kernel 攤平填滿陣列（P4a 的假設）；兩者的讀寫量相同，都和 P4a 的 `resnet50` 比較。

| 欄位 | 內容 |
|---|---|
| `config`、`workload` | 設定檔名（不含副檔名）、同 5.1。縮短 prompt 的工作負載在名稱裡寫明，例如 `llama3-8b-prefill-p512-b1` |
| `sim_cycles` | ONNXim 直接輸出的 cycle 數（LLM 是一層） |
| `simulated_layers`、`model_layers` | 實際模擬幾層、整個模型幾層。ResNet-50 都是 54（53 個卷積加 fc），一次模擬完 |
| `output_layer_cycles` | 另外模擬的輸出層；沒有分開模擬時填 0 |
| `model_cycles` | 整個模型：`sim_cycles` × `model_layers` ÷ `simulated_layers` + `output_layer_cycles` |
| `dram_bytes`、`read_bytes`、`write_bytes` | 整個模型的搬運量，用同樣的方式換算 |
| `dram_utilization` | 搬運量佔 HBM2 尖峰頻寬的比例（不是佔 DMA 寬度） |
| `array_utilization` | `mac_ops` ÷（`model_cycles` × 陣列的 PE 數） |
| `tokens_per_s` | 只有 decode 填寫，所有序列合計，NPU 1 GHz |
| `no_compute_fraction`、`vector_only_fraction` | 陣列與向量單元都閒置、只有向量單元在工作的時間比例，由 log 計數 |
| `array_dim`、`stacks`、`dma_bytes_per_cycle`、`spad_kib`、`acc_kib` | 設定，必須和 `config` 一致 |
| `batch`、`new_tokens`、`context_tokens`、`mac_ops` | 序列數（ResNet-50 是影像數）、每個序列算幾個 token、KV cache 已有幾個 token、手算的總 MAC。ResNet-50 的兩個 token 欄留空 |
| `p4a_compute_cycles`、`p4a_transfer_bytes`、`p4a_lower_cycles`、`p4a_upper_cycles`、`p4a_limited_by` | 用 `bandwidth/model.py` 在相同條件（含 accumulator 容量）重算的預測 |
| `position` | `model_cycles` 相對於 P4a 上下限：`inside`、`above_upper`、`below_lower`。`below_lower` 不是檢查失敗：P4a 的運算公式不是物理下限，ResNet-50 有一些點比它快 |
| `checker` | 單次模擬的檢查或物理下限沒通過時為 `FAIL: 原因`，結果欄位與 `position` 留空 |
| `log`、`output_layer_log` | 原始 log，相對於 repo 根目錄 |

同目錄的 LLM 結果檔：

| 檔案 | 寫 | 內容 |
|---|---|---|
| `llm_ops.csv` | `run_llm.py` | 一列一個 op，key 是 `config, workload, op`。`lm_head` 是整個輸出層，其他是一層的量；attention 是所有序列合計。`array_min_cycles` 是陣列最少需要的 cycles（由切塊算）；`array_busy`、`vector_only`、`no_compute` 由 log 計數，把每個 cycle 分成「陣列在工作、只有向量單元在工作、都閒置」；`vector_busy` 是向量單元工作的 cycles，含陣列同時在工作的 |
| `llm_scaling.csv` | 同上 | 直接模擬多層，和「1 層 × 層數」比較 |
| `llm_sensitivity.csv` | 同上 | `variant`：`load_2d-1`（第一次載入 weight 改回 2D−1）、`vector_x4`、`vector_x16`（向量單元加寬 4、16 倍）、`no_mem_limit`（記憶體與 DMA 極快）、`searched_tiling`（容量不變，改用 `tiling.py` 搜尋的切塊）、`searched_bytes`（第一版搜尋：只求搬運量最少，沒有考慮讀取不連續會變慢）、`packed_weights`（切塊不變，MatMul 的 weight 依切塊連續存放）、`searched_packed`（搜尋的切塊加上連續存放）、`kv_addresses`（context 切塊時每塊讀各自的 KV 位址）。2048 tokens 的 prefill 配 scratchpad 1 MiB、accumulator 512 KiB 只跑搜尋的切塊，沒有正式結果可比，`base_model_cycles` 與 `difference_pct` 留空 |
| `llm_tiling.csv` | 同上 | 實驗用的切塊，key 是 `config, workload, op`。`builtin` 是 ONNXim 內建規則、`searched` 是 `searched_tiling` 用的、`searched_packed` 是 `searched_packed` 與 `searched_bytes` 用的（沒有跑的設定留空），寫成 M x K x N；attention 是 query 數 x context 長度 |
| `llm_negative.csv` | `run_llm_negative.py` | 欄位同 `negative_tests.csv` |

同目錄的 ResNet-50 結果檔：

| 檔案 | 寫 | 內容 |
|---|---|---|
| `resnet50_model.csv` | `check_resnet50_model.py` | 一列一層，key 是 `op`：形狀、輸入與殘差相加接自哪一層、手算的 MAC 與各種 bytes（每個 tensor 搬一次） |
| `resnet50_ops.csv` | `run_resnet50.py` | 一列一層，key 是 `config, workload, op`。讀取分成 `act_read_bytes`、`weight_read_bytes`、`skip_read_bytes`（殘差相加的另一個輸入）；其他欄位同 `llm_ops.csv` |
| `resnet50_sensitivity.csv` | 同上 | `variant`：`load_2d-1`、`no_mem_limit` 同 LLM；`row_commands` 是每個運算指令只算一列輸出；`searched_tiling` 同 LLM。scratchpad 512 KiB 沒有正式結果可比，`base_model_cycles` 與 `difference_pct` 留空 |
| `resnet50_tiling.csv` | 同上 | 同 `llm_tiling.csv`，寫成輸入 channel x 輸出 channel x 輸出兩邊 x kernel 兩邊 |
| `resnet50_negative.csv` | `run_resnet50_negative.py` | 欄位同 `negative_tests.csv` |

`check_results.py` 只用標準函式庫，不看 log：由矩陣形狀與切塊規則重算每個 op 的讀寫量、MAC、陣列與向量單元的 cycles，再重算換算、下限、利用率、閒置比例與預測；結束碼 0 是 PASS。
內建切塊規則的重算在 `tiling.py`，每次模擬都和 log 印出的切塊核對。

## 6. P5a：大陣列與卷積的 RTL 對照（`arch-explore/rtl-scale/`）

RTL 是 Gemmini 16×16、32×32、64×64、128×128，全部用 scratchpad 1 MiB、accumulator 512 KiB。只有 WS。
陣列欄位 `array` 寫成 `64x64`；T1、checker 的定義同 4.4。log、ELF 與輸入資料在 `.work/p5a/`。

### 6.0 工作與 log

一個工作 = 一個（案例、陣列、第幾遍）= 一個 ELF = 一份 log。`run_all.py` 共 280 個工作，每種陣列 70 個：卷積功能測試 24、MatMul 24、卷積 22。

| 工作 | log（`.work/p5a/` 之下） | 最後一行 |
|---|---|---|
| MatMul | `logs/<run1、run2、neg、monitor>/scale<陣列>_<M>x<K>x<N>[_inj<編號>][_mon].log` | `[run_matmul] rc=… wall=…s src=…` |
| 卷積 | `conv/logs/<functional、run1、run2>/scale<陣列>_<案例>_host[_inj<編號>].log` | `[conv_run] rc=… … src=…` |

`src` 是識別碼：量測程式、輸入資料、期望值、Gemmini 標頭檔、編譯腳本（卷積另含 monitor）與案例參數的 SHA-256 前 12 碼。
**彙整時 `src` 和現在的程式不同，或沒有 `src`，就不採計**，避免把舊版程式的結果當成現在的。

### 6.1 MatMul（`matmul_*.csv`）

key 都是 `array, M, K, N`。案例是 4.1 的 9 組，輸入資料由 P3 的 `gen_data.py` 產生，內容和 P3 相同。

| 檔案 | 狀態 | 寫 | 內容 |
|---|---|---|---|
| `matmul_predictions.csv` | 使用中，**已固定** | `predict_matmul.py` | 36 列。`blocks`（塊數）、`last_block_rows`（公式的 r）、`formula_t1_cycles`（P3 公式）、`onnxim_cycles`（只算運算）、`first_load_cycles`（D + 15）。SHA-256 記在該目錄的 `README.md`，不同就不能開始量測 |
| `matmul_measurements.csv` | 使用中 | `run_matmul.py` | 36 列，沒跑的也列出（`checker` 是 `INCOMPLETE`）。另有 `dataflow` 欄，固定是 `WS`。`t1_cycles` 是三次重複的中位數，另有 `t1_min`、`t1_max`；`ex_busy_cycles`、`issue_cycles` 同 4.4 的 `T1_ex_busy`、`T1_issue`；`runs_identical` 是兩遍的所有數字是否相同。`checker` 不是 `PASS` 時，cycle 欄位留空 |
| `matmul_first_load.csv` | 使用中 | `run_matmul.py` | 16 列（每種陣列 4 個案例）。另有 `dataflow` 欄，固定是 `WS`。`first_load_cycles` 由 `pre_to_lastacc_cycles` 扣掉其餘部分得到，定義見該目錄的 `README.md`；`weight_in_cycles`、`a_in_cycles` 是陣列開始收 weight、開始收 A 的時間，只供找原因。`checker` 是 `PASS` 還要求 monitor 沒有看到任何載入、寫回或對外讀寫，而且 T1 和沒有 monitor 時相同 |
| `matmul_negative.csv` | 使用中 | `run_matmul.py` | 8 列。`injected` 是植入的錯誤、`failed_reps` 是四次重複中 checker 判 FAIL 的次數、`mismatches` 是不符的元素數。`checker` 是 `PASS` 表示有抓到 |
| `matmul_comparison.csv` | 使用中 | `check_matmul.py` | 36 列。預測與量測的差、誤差百分比、相對於小一級陣列的加速比。誤差一律是「預測 ÷ RTL − 1」 |

`check_matmul.py` 結束碼 0 表示 `project-plan.md` §3.2 的 MatMul 條件全部通過；`--negative-test` 植入錯誤，全部抓到才是 0。

### 6.2 卷積（`conv_*`）

一列一個（案例、陣列），key 是 `case, array_dim`。案例定義在 `conv_cases.py`；`r50_` 開頭對應 ResNet-50 的層，`syn_` 不在 ResNet-50，`fn_` 只給功能測試用。
四種陣列用同一組案例與同一份資料，RTL 是 `AE_SET=scale`（scratchpad 1 MiB、accumulator 512 KiB）。

#### 輸入資料：`.work/p5a/conv/data/<案例>/`

寫：`conv_data.py`。讀：`conv_bench.c`（編譯時嵌入）、`conv_run.py`（期望值）。亂數種子只由案例名稱決定。

| 檔案 | 格式 |
|---|---|
| `in.bin` | int8，[列][行][輸入 channel]，不含 padding |
| `w.bin` | int8，[kernel 列][kernel 行][輸入 channel][輸出 channel] |
| `bias.bin` | int32，[輸出 channel]；每次量測前填進 accumulator，運算結果累加上去 |
| `gold.bin` | int32，[輸出列][輸出行][輸出 channel]，在 host 上算 |
| `info.txt` | 案例參數、PE 內部分和的最大值（上限 524,287）；最後才寫，存在就代表其他檔案完整 |

#### log 與 accumulator 內容：`.work/p5a/conv/logs/<標籤>/<組><陣列>_<案例>_<比對方式>[_inj<編號>].log`、`.acc`

寫：`conv_run.py`（`run_all.py` 也是呼叫它）。標籤是 `functional`、`run1`、`run2`。

| 行 | 內容 |
|---|---|
| `AE …` | 量測程式印的：`idle` = 1 表示量測期間 load、store controller（含和運算重疊的部分）與讀取 DMA 忙碌的 cycles 都是 0；`T1`、`ex` 是 cycles |
| `CONV …` | `conv_monitor.sv` 印的：`loop_to_lastacc`、`req_to_lastacc`（cycles）、`computes`（compute 指令數）、`reqs`（送進陣列的要求數）、`tagq_full`（cycles） |
| `[conv_run] …` | 最後一行：結束碼、案例、比對方式、不符的元素數／比對的元素數、`src`（見 6.0） |

- `functional` 的 log 把所有 cycle 數換成 `hidden`。
- `.acc` 是量測結束時 accumulator SRAM 的內容，由 monitor 寫出：每行一列，十六進位，最左邊是最後一個元素；先 bank 0 再 bank 1。
  輸出 channel 每「陣列邊長」個為一組，第 b 組第 px 個像素在第 b × 像素數 + px 列。比對相符後就刪除，不符時留下。

#### `conv_predictions.csv`、`conv_predictions.sha256`

44 列（11 個案例 x 4 種陣列）。寫：`conv_predict.py`，在量測之前固定，**不會被覆蓋**。讀：`conv_run.py`，讀之前先核對 `conv_predictions.sha256`，不同就不能量測。

| 欄位 | 內容 |
|---|---|
| `C, M, kernel, stride, pad, in_rows, in_cols, out_rows, out_cols, macs` | 案例的形狀；`in_*` 不含 padding |
| `pixels_per_weight_load` | kernel 同一列有幾個像素一起填進陣列（Gemmini 的 `max_pixels_per_row`） |
| `gemmini_estimate_cycles` | **通過條件用的預測**（`project-plan.md` §3.2）：`onnxim/resnet.py` 的 `gemmini_estimate()` 改成單層，沒有算啟動時間 |
| `onnxim_native_cycles`、`onnxim_flat_cycles` | ONNXim 只算運算：kernel 的每個位置各載入一次 weight、攤平 kernel 填滿陣列 |
| `onnxim_native_row_cycles`、`onnxim_flat_row_cycles` | 上面兩種，再套用「每個運算指令只算一列輸出」的實驗 patch |
| `estimate_with_startup_cycles` | 不是通過條件：`gemmini_estimate_cycles` 加上 P3 公式的啟動時間 r + 2D + 25 |
| `tag_queue_limited_cycles` | 不是通過條件，是量測前寫下的推測：陣列內同時進行的運算指令最多約 5 個時的時間，見 `conv_cases.py` 的 `tag_limited()`。量測後證實，誤差在 2% 以內 |

#### `conv_functional.csv`

寫：`conv_run.py functional`。只有比對結果，**沒有任何 cycle 數**。key 是 `case, array_dim, rtl, compared_by, injected_error`。

| 欄位 | 內容 |
|---|---|
| `rtl` | `p3`（256／64 KiB）或 `scale`（1024／512 KiB） |
| `compared_by` | `cpu`（mvout 後由 Rocket 逐元素比對）或 `host`（monitor 交出 accumulator 內容，由 Python 逐元素比對；正式量測用這種） |
| `injected_error` | 植入的錯誤；空白是正常的測試，「對照組」開頭的必須 PASS |
| `result` | 正常的測試與對照組是 `PASS`；negative test 是 `caught`，表示因為元素比對不符而 FAIL（編譯失敗、逾時不算抓到）；「夾帶寫回」的結果是對的，要因為 `idle` = 0 而 FAIL |
| `checker` | `result` 是否符合預期 |
| `log` | 相對於 repo 根目錄 |

#### `conv_measurements.csv`（使用中）

寫：`conv_run.py measure`（量測）或 `collect`（只彙整 log）；`run_all.py collect` 也會呼叫。44 列，沒跑的也列出，`checker` 是 `FAIL`。

| 欄位 | 內容 |
|---|---|
| `T1_cycles` | 只算運算：activation、weight 已在 scratchpad、bias 已在 accumulator。從 CPU 發第一個 LoopConv 設定指令之前，到 fence 結束。`checker` 不是 `PASS` 時留空，下面四欄也是 |
| `T1_ex_busy_cycles` | Gemmini counter `MAIN_EX_CYCLES`，不受 CPU 計時影響，用來交叉確認 |
| `loop_to_lastacc_cycles` | monitor 量的：LoopConv 的執行指令送進 Gemmini，到最後一次寫 accumulator |
| `split_requests` | monitor 量的：下一個指令來不及送到，「計算」和「載入 weight」被分成兩次送進陣列的次數，只供找原因 |
| `tagq_full_cycles` | monitor 量的：陣列的 tag queue 滿了的 cycles，只供找原因 |
| `runs_identical` | 同一份程式跑兩遍，上面五個數字是否完全相同 |
| `checker` | 兩遍都逐元素比對正確、運算指令數和手算相同、量測期間沒有記憶體搬移，而且兩遍相同 |
| `gemmini_estimate_cycles`、`estimate_error_pct`、`estimate_check` | 預測、預測 ÷ 量測 − 1、是否在 10% 以內 |
| `log` | 第一份 log，相對於 repo 根目錄 |

#### `conv_wide_rows.csv`（使用中）

寫：`conv_wide_rows.py`。8 列，key 是 `case, array_dim`。找原因的加做量測：1x1 卷積原本的影像（`r50_`，取自正式量測）與改成一長列（`wide_`），兩列一對。log 的位置與格式和正式量測相同。

| 欄位 | 內容 |
|---|---|
| `out_rows, out_cols, macs` | 形狀；同一對的 `macs` 相同 |
| `T1_cycles`、`tagq_full_cycles`、`checker`、`log` | 同 `conv_measurements.csv` |
| `estimate_with_startup_cycles`、`tag_queue_limited_cycles` | 同 `conv_predictions.csv` 的算法，沒有調整 |
| `limited_error_pct` | `tag_queue_limited_cycles` ÷ 量測 − 1 |

#### `resnet50_compute.csv`（使用中）

寫：`resnet50_compute.py`。讀：同一支程式（產生該目錄 `README.md` 的表格）、`onnxim/report_resnet50.py`。216 列（53 個卷積加 fc，四種陣列），key 是 `op, array_dim`。全部只算運算，不含等資料與切塊。

| 欄位 | 內容 |
|---|---|
| `op, kernel, C, M, out_rows, out_cols` | 層名同 `onnxim/resnet50_ops.csv`；形狀 |
| `gemmini_estimate_cycles` | 沒有算同時進行的指令數上限；合計等於 `onnxim/resnet.py` 的 `gemmini_estimate()` |
| `tag_queue_limited_cycles` | 有算上限，不含啟動時間。`conv_predictions.csv` 的同名欄位含啟動時間 |
| `upstream_call` | 上游 ResNet-50 程式（`imagenet/resnet50.c`）怎麼執行這一層：`loopconv`；`matmul`：矩陣乘法；`matmul_per_row`：每列輸出一次矩陣乘法 |
| `upstream_cycles` | 照 `upstream_call` 執行的 cycles，有算上限，不含啟動時間 |
| `startup_cycles` | 每層一次的啟動時間 r + 2D + 25，以全部用 LoopConv 計算 |
| `onnxim_native_cycles`、`onnxim_flat_cycles` | `onnxim/resnet50_ops.csv` 的 `array_min_cycles` |
| `rtl_basis` | `full`：RTL 量過完整的一層；`cropped`：量過 kernel、輸入 channel、寬度相同，但列數或輸出 channel 不同的一層；`formula_only`：只有公式；`matmul_formula`：fc |
| `rtl_case` | 對應的案例名稱 |

## 7. P4d：架構參數探討（`arch-explore/arch-params/`）

校正、negative test、新案例、掃描與規格的檔案都**使用中**。

條件與每一點的理由見 `project-plan.md` §3.4。ONNXim 副本與它的 log 在 `.work/p4d/onnxim/`，新案例的 RTL log、ELF 與輸入資料在 `.work/p4d/rtl/`（格式同 6.0、6.2，標籤是 `functional`、`run1`、`run2`）。
`cycles` 一律是 ONNXim 的模擬值，`t1_cycles` 一律是 Gemmini RTL 量到的 T1（定義同 6.2）。誤差一律是「模型 ÷ RTL − 1」。

### 7.1 ONNXim 新增的設定與節點屬性

| 名稱 | 位置 | 值 |
|---|---|---|
| `tag_queue_entries` | 設定檔的 `core_config.core_<i>` | Q：tag queue 筆數，同時進行的運算指令最多 Q − 1 個。0 或不寫：不限（P4b 的行為） |
| `merge_rows` | 同上 | 1：一個運算指令可以合併幾列輸出或幾個 query head，總列數不超過陣列邊長。0 或不寫：不合併。有設 `tag_queue_entries` 時，attention 的指令不論合併與否都不超過陣列邊長 |
| （沒有另外的設定） | 上面兩項有寫任何一個時 | attention 的 softmax 乘 V 不再等前一塊 weight 算完；兩塊 attention 都能送出指令時先選較早的一塊；不同序列的 attention 可以重疊。要模擬「不限 Q」但保留這三項，把 `tag_queue_entries` 設成 1000 |
| `open_npu_conv_mode` | ONNX 的 Conv、FusedConv 節點，整數 | 1：LoopConv 的指令順序；2：1x1 當成一長列的矩陣乘法。不寫：P4b 的算法 |

設定檔名沿用 5.2，後面加 `_q<Q>`（不限時不加）與 `_merge`（`merge_rows` = 1 時才加），例如 `ws64_c4_hbm2x1_dma64_sp2048_acc256_q6_merge`。`dma`、`sp`、`acc` 都是**每個陣列**的值。

ONNXim 的 log 另外多印（`[OPENNPU]` 開頭，每個陣列一行，只記錄、不影響計時）：

| 行 | 內容 |
|---|---|
| `LIMIT core <i> …` | `tag_queue_entries`、`merge_rows`：實際生效的值；`max_in_flight`：同時進行的運算指令最多幾個；`limit_wait`：因上限而等待的 cycles 合計 |
| `OP core <i> id <op> …` | P4b 原有的欄位之外，加上 `max_rows`：這個陣列在這一層，一個運算指令最多算幾列。不同序列的 attention 會重疊，這時 `array_busy`、`vector_busy`、`vector_only`、`no_compute` 記在最後開始的那個 op，只有所有 attention op 的合計有意義；`macs`、`gemm` 與讀寫量仍然各自正確 |

### 7.2 校正與新案例

| 檔案 | 狀態 | 寫 | 內容 |
|---|---|---|---|
| `calibration.csv` | 使用中 | `calibrate.py` | 108 列，欄位見下 |
| `unchanged.csv` | 使用中 | 同上 | 新欄位都不寫時和既有結果比較，218 列。key 是 `source_file, key`；`old_cycles`、`new_cycles`、`checker`（完全相同才是 PASS） |
| `negative_tests.csv` | 使用中 | `run_negative.py` | 58 列，欄位同 5.3 的 `negative_tests.csv` |
| `holdout_predictions.csv`、`.sha256` | 使用中 | `holdout.py predict` | 12 列，key 是 `case, array_dim`。案例形狀同 6.2 的 `conv_predictions.csv`；`tag_queue_entries`、`cycles`、`max_in_flight`、`speedup_from_64`（64x64 的列留空）、`patch_sha256`（產生 Simulator 的 patch）。**量測前固定，不會被覆蓋**。這是第一次檢驗（FAIL），由修正前的模型產生，所以 `patch_sha256` 和現在的 patch 不同；判斷由 `holdout.py report` 重現 |
| `holdout_measurements.csv` | 使用中 | `holdout.py measure` | 12 列，key 同上。`t1_cycles`、`loop_to_lastacc_cycles`、`tagq_full_cycles`、`runs_identical`、`checker`、`log`，定義同 6.2 的 `conv_measurements.csv`。核對 SHA-256 之後才開始量 |
| `holdout2_predictions.csv`、`.sha256` | 使用中 | `holdout.py predict 2` | 第二次檢驗，24 列（12 個 `p4d2_*` 案例 × 64x64、128x128），欄位同 `holdout_predictions.csv`。2026-12-26 固定並先 push，才量測；**不可以改**，`sweep.py run` 會核對。`measure 2` 只檢查這個檔案有沒有 commit、patch 有沒有改過；其他要人工確認的項目見 `arch-params/README.md` 的「量測前要確認」 |
| `holdout2_measurements.csv` | 使用中 | `holdout.py measure 2` | 24 列，欄位同 `holdout_measurements.csv`。預測檔的 SHA-256 相符、已經 commit 而且內容和 commit 相同，才開始量 |

`calibration.csv` 的 key 是 `source, case, array_dim`：

| 欄位 | 內容 |
|---|---|
| `source` | `conv`、`wide`、`matmul`：P5a 的 RTL 結果；`seen`：第一次檢驗的 12 點，用目前的模型重算，已經看過，只能當校正；`arrays`：4 個 64x64 各算一個 `conv` 的卷積，每個陣列都要等於 1 個 64x64 的公式，不是 RTL，`case` 前面加 `4x `，`t1_cycles` 與誤差留空，`cycles` 是最慢的陣列；`p4b`：§3.4 的 L4，和 P4b 沒有上限的結果比較，不是 RTL，`t1_cycles` 留空 |
| `tag_queue_entries`、`merge_rows` | 模型的設定 |
| `cycles`、`t1_cycles`、`error_pct` | 模型、RTL、誤差。`p4b` 的誤差是對 `onnxim/results.csv` 的 `sim_cycles` |
| `limit_pct` | 這一點的門檻，不適用時留空 |
| `speedup_error_pct` | 由小一級陣列換到這個陣列的加速比，模型 ÷ RTL − 1；沒有小一級的點時留空。卷積只有 64 換 128 是通過條件，MatMul 每一級都是 |
| `max_in_flight` | 同時進行的指令數最大值。`p4b` 以外都由 log 的每個指令重算過；`arrays` 取各陣列的最大值 |
| `offset_cycles` | RTL 的 `loop_to_lastacc_cycles` 減公式；只有 `conv` 與 `seen` 有。用來看差距是否隨 weight 塊數增加 |
| `checker`、`log` | 模擬的檢查、門檻都通過才是 PASS；log 相對於 repo 根目錄 |

### 7.3 `sweep.csv`、`sweep_ops.csv`、`array_choice.csv`

前兩個由 `sweep.py` 寫，`array_choice.csv` 由 `check.py` 寫。讀：`check.py`、`README.md` 的表格。`sweep.csv` 一列一個模擬點，key 是 `point`（`R1`～`R13`、`L1`～`L21`、對照 `U1`～`U4` 與 `S1`～`S8`、補點 `C1`～`C8`、最後才跑的 `O1`～`O4`）；沒跑的也列出，`checker` 是 `INCOMPLETE`。每跑完一點就重寫一次，所以掃描中斷時，檔案是到那時為止的結果。

| 欄位 | 內容 |
|---|---|
| `point`、`question` | 編號、回答 §3.3 的第幾題（多題以 `;` 分隔）；不直接回答問題的寫 `基準`、`換算`、`對照` 或 `只列出` |
| `config`、`workload` | 設定檔名；`resnet50-upstream`（照上游程式的分配）、`resnet50-fastest`（layer2、layer3 的 downsample 也用 LoopConv）、5.1 與 5.4 的 LLM 名稱，或 `lm_head-b1`、`lm_head-b32`。`config` 是不含副檔名的設定檔名；實際送進 ONNXim 的設定存在 log 旁邊的 `.config.json` |
| `attention_overlap` | `yes`：不同序列的 attention 可以重疊；`no`：前一個序列算完才開始下一個（只有 `S1`～`S8`）。ResNet-50 與輸出層留空 |
| `arrays`、`array_dim`、`tag_queue_entries`、`merge_rows`、`tiling` | 陣列數、邊長、Q（ResNet-50 不限時是 0；LLM 不限時是 1000，理由見 7.1）、0 或 1；切塊與 weight 存放：`builtin`（內建切塊，一列一列）、`searched`（考慮陣列數的搜尋切塊，一列一列，只有 ResNet-50）、`searched_packed`（同上，weight 依切塊連續存放，只有 LLM） |
| `spad_kib_total`、`acc_kib_total`、`dma_bytes_per_cycle_total`、`stacks` | 整顆晶片的合計，不是每個陣列 |
| `cycles`、`model_cycles` | 這次模擬、整個模型（換算同 5.4）。輸出層的點 `model_cycles` 留空 |
| `output_layer_cycles`、`output_layer_source` | 換算時用的輸出層 cycles，以及它的來源：4 個陣列是這次掃描的 `point`（`L10`、`L11`、`L20`、`L21`、`C5`、`C6`），1 個陣列是 `onnxim/results.csv:<config>,<workload>`。ResNet-50 與輸出層的點留空 |
| （補點） | `C1`～`C6`：4 個 64x64，合計 scratchpad 2 MiB、accumulator 1 MiB（§3.4 的補點 (b)）；依序是 prefill 512 的 A、B，decode batch 32 的 A、B，輸出層 batch 1、32。`C7`、`C8`：起點的 scratchpad、每個陣列 accumulator 1 MiB，prefill 512 的 A、B（補點 (a)）；只比較一層，沒有跑輸出層，所以 `model_cycles` 與輸出層的兩欄留空 |
| `read_bytes`、`write_bytes` | 這次模擬的 DRAM 讀寫量 |
| `max_in_flight`、`limit_wait_cycles` | 同時進行指令數的最大值；因上限而等待的 cycles（各陣列合計） |
| `worst_imbalance`、`worst_imbalance_op` | 各層「最忙陣列的 MAC ÷ 各陣列平均」中最大的值，以及是哪一層；1 個陣列時是 1。超過 1.15 時要在報告標明，不算 FAIL |
| `checker`、`log` | 同 5.4；沒通過時結果欄位留空。log 在 `.work/p4d/onnxim/logs/p4d-sweep/<workload>/`，和校正、negative test 的 log 分開，不會互相覆蓋 |

`sweep_ops.csv` 一列一個（點、層或 op），key 是 `point, op`。各序列的 attention 合成一列 `attn.Attention`：`cycles` 由第一個開始到最後一個結束，其他數量相加。欄位：`cycles`、`array_min_cycles`（手算，含上限，多陣列時是最忙的陣列）、`read_bytes`、`write_bytes`、`macs`、`max_array_macs`、`min_array_macs`（各陣列在**這一層**分到的 MAC 數的最大與最小）、`tile`（每塊大小：矩陣乘法是 M x K x N，attention 是 query 數 x context 長度，逐 token 的運算是 token 數，卷積是 C x M x P x Q x S x R，P、Q 是輸出的兩邊，S、R 是 kernel 的兩邊）、`max_rows_per_command`；`call` 只有 ResNet-50 填寫（`loopconv`、`matmul`、`matmul_per_row`）。

`array_choice.csv` 是第 3 題的比較，key 是 `capacity, output_tokens, attention_overlap`。`attention_overlap` 是 `no` 的列，decode 用 `S1`～`S8`，只列出、不參與選擇。`capacity` 是 `large` 或 `start`；`output_tokens` 是 §3.4 的 N（64、256、1024）：

| 欄位 | 內容 |
|---|---|
| `cycles_1x128`、`cycles_4x64` | T(N)，算法見 `project-plan.md` §3.4 |
| `ratio` | `cycles_4x64` ÷ `cycles_1x128` |
| `prefill_points`、`decode_points` | 兩種硬體各採用的 `point`（A、B 兩種切塊中較快的），以 `;` 分隔 |
| `breakeven_tokens` | 兩種硬體時間相等的 N（同一個容量的三列相同）；沒有正的解時留空 |
| `used_for_choice` | `yes`：判斷用的 N，而且 `attention_overlap` 是 `yes`；其他是 `no` |

`check.py` 只用標準函式庫，不使用 `sweep.py` 的程式或解析結果。全部通過才下結論並寫 `array_choice.csv`、`arch_spec.csv`；`check.py --check` 不寫檔，只確認兩個檔案和重算的相同。結束碼 0 是 PASS。檢查：

- 點的清單照 §3.4 另外寫一份，和 `sweep.csv` 的設定欄位、log 旁邊的 `.config.json`、log 印出的 Q 與 `merge_rows` 核對；`.config.json` 的其他欄位要和 `p4d.py` 產生的完全相同，`.models.json` 的模型名稱要和工作負載、分配或切塊相符；兩種切法的合計資源相同。
- 由 log 重算兩個 CSV 的每個結果欄位，再由公式重算讀寫量、MAC 數、指令數、各陣列的分工、陣列最少需要的 cycles，兩者都要相同。
- 總時間不早於最後一層結束、各 op 依序執行不重疊（各序列的 attention 合成一個）、物理下限、同時進行的指令數、不同序列的 attention 有沒有重疊（`S1`～`S8` 必須沒有）、整個模型的換算。

百分比一律是「較慢 ÷ 較快 − 1」；剛好等於門檻算在門檻以內。log 的 cycle 數本身無法重算，只能核對上下限與先後順序。

### 7.4 `arch_spec.csv`

寫：`check.py` 依 §3.4 的規則產生。`value` 留空有三種情況，原因都寫在 `note`：規則說要由使用者決定；還要補跑才能決定；正式規則只在 1 個 128x128 掃過，同一條規則用在選出的 4 個 64x64（7.5 的 `F1`～`F10`）答案不同。讀：人，以及之後的 P5b。一列一個欄位，key 是 `field`：

| 欄位 | 內容 |
|---|---|
| `field`、`value`、`unit` | 名稱用小寫英文加底線，例如 `arrays`、`array_dim`、`tag_queue_entries`、`max_rows_per_command`、`spad_kib_per_array`、`pe_accumulator_bits` |
| `basis` | `rtl`、`model`、`formula`、`assumed` |
| `evidence` | 依據的 `point`、檔案或規則 |
| `note` | 限制，例如「需要一併加大指令佇列，沒有驗證」 |

### 7.5 `followup.csv`（事後對照）

寫：`followup.py run`。讀：`followup.py report`（印出 `README.md` 引用的比較）、`check.py`（只用 `F1`～`F10` 判斷規格要不要留空）。31 列，key 是 `point`（`F1`～`F31`）。
這些點是獨立複查看過正式結果之後才提出的，**不是 §3.4 的正式點，不用來選陣列切法與容量**，所以不放進 `sweep.csv`。每一點都經過 `p4d.py` 的檢查，但沒有由 `check.py` 獨立重算。

| 欄位 | 內容 |
|---|---|
| `point`、`topic` | 編號與用途。`queue`：4 個 64x64 的 ResNet-50，Q = 6、12、24 一列與多列；`same_capacity`：1 個 128x128 用 2 MiB／1 MiB；`two_stacks`：2 個 HBM2 stack；`context`：decode 的 context 改成 640；`no_overlap`：不同序列的 attention 不重疊；`activation`：activation 的讀取也依切塊連續存放（`followup-activation-packed.patch`） |
| `config`、`workload` | 同 7.3；`llama3-8b-decode-c640-b32` 是 context 640、batch 32 的 decode |
| `change` | 和正式點不同的地方；留空時，做法和正式點相同，只有設定不同。LLM 都用 B 切塊，ResNet-50 用每個設定自己的搜尋切塊 |
| `cycles`、`read_bytes`、`write_bytes`、`limit_wait_cycles`、`checker`、`log` | 同 7.3。LLM 是一層，不含輸出層。log 在 `.work/p4d/onnxim/logs/p4d-followup/` |

### 7.6 `wide*.csv`、`wide_frozen.sha256`（每 cycle 載入兩列 weight）

條件與點的清單見 `project-plan.md` §3.5。寫：`wide.py`。讀：`wide.py check`、`wide.py report`、`README.md` 的表格。**W = 2 沒有 RTL 對照**（只有陣列本身，見 7.7）；模型假設 1 個 128x128 每 cycle 能寫兩列進 scratchpad，現有的 Gemmini 做不到。

設定檔的 `core_config.core_<i>` 多一個欄位 `weight_rows_per_cycle`（由 `patches/wide-weight-load.patch` 加入）：

| 值 | 意思 |
|---|---|
| 不寫或 1 | 每 cycle 載入一列 weight，同 7.1 |
| 2 | 每 cycle 載入兩列，載入一塊是 D/2 cycles。必須整除陣列邊長，否則停止 |

- 設定檔名在 7.1 的規則後面加 `_w2`，例如 `ws128_c1_hbm2x1_dma256_sp2048_acc1024_q6_merge_w2`。`_w1` 只出現在測試的 log。
- ONNXim 的 log 在 `LIMIT core <i> …` 這一行最後加上 `weight_rows_per_cycle`：每個陣列實際生效的值。

| 檔案 | 狀態 | 內容 |
|---|---|---|
| `wide_tests.csv` | 使用中 | `wide.py selftest` 寫。模型的通過條件與 negative test，一列一項 |
| `wide_frozen.sha256` | 使用中 | `wide.py selftest` 全部 PASS 才寫，一行一個 `<SHA-256>  <路徑>`，路徑相對於 repo 根目錄。內容是程式、patch、對照用的 CSV 與 Simulator；最後一行的路徑寫成 `project-plan.md#3.5`，是 §3.5 由標題到 §4 之前的文字，所以不能直接用 `shasum -c`。`wide.py run` 開始前逐一核對，有一個不同就停止；`.work/` 以外的檔案、`project-plan.md` 與這個檔案本身，還要和目前分支的遠端分支（本機記錄的位置）相同，也就是已經 commit 並 push |
| `wide.csv` | 使用中 | `wide.py run` 寫，126 點都已跑完。一列一個模擬點，key 是 `point`（`W1`～`W126`）；每跑完一點就重寫，沒跑的 `checker` 是 `INCOMPLETE` |
| `wide_ops.csv` | 使用中 | 同上。欄位與意思同 7.3 的 `sweep_ops.csv`；`array_min_cycles` 用 W 對應的公式 |

`wide_tests.csv`：`group`（第幾項條件）、`injected`（測什麼；對照組會註明）、`expected`、`checker`、`as_expected`、`reason`，後五欄同 `negative_tests.csv`。

`wide.csv` 的欄位和 7.3 的 `sweep.csv` 相同，除了沒有 `question`，另外多三個：

| 欄位 | 內容 |
|---|---|
| `topic` | 用途：`llm`、`output_layer`、`resnet`（1 個 128x128）；`four_llm`、`four_output_layer`、`four_two_stacks`（4 個 64x64）；`two_stacks`、`context`、`no_overlap`、`batch1`、`activation`（1 個 128x128 的對照）；`one_row`、`one_row_output`（同上，scratchpad 每 cycle 只能寫一列，用 DMA 128 代替） |
| `weight_rows_per_cycle` | W，都是 2 |
| `activation_packed` | `yes`：activation 的讀取也依切塊連續存放（只有 `activation`）；其他是 `no` |

- `model_cycles` 的算法同 7.3。`output_layer_source` 是同樣陣列、容量、DMA 寬度、Q、batch 的輸出層點（`W25`～`W36`、`W63`～`W66`、`W115`～`W126`）。2 個 stack 的點沒有輸出層，這三欄留空。
- ResNet-50 都用每個設定自己的搜尋切塊。
- log 在 `.work/p4d/wide/logs/formal/<workload>/`；`activation` 的在 `formal-activation-packed/`。測試用的 log 在同一個目錄的其他子目錄，不會覆蓋 P4d 的 log。

`wide.py check` 用 `check.py` 的函式由 log 重算每一欄，再由 W = 2 的公式核對讀寫量、MAC 數、指令數、時間下限與換算；點的清單另外寫一份比對。

`wide.py report` 的「對照」把每個對照分成「4 個 64x64 快 10% 以上」「1 個 128x128 快 10% 以上」「相當」，和規則二不同的列在最後一行。Q = 12 的等待超過 1% 時（`llm`、`output_layer`）印 FAIL，不下結論，結束碼 1。

### 7.7 `split_load.csv`（每 cycle 載入兩列 weight 的陣列行為）

寫：`split_load_model.py`；`--check` 只核對，不寫檔。讀：人。一列一個測試，共 381 列。這是 numpy 的行為模型，不是 RTL。

| 欄位 | 內容 |
|---|---|
| `test` | `rtl_timing`：W = 1 和 `rtl-scale/matmul_first_load.csv` 的 16 個 RTL 量測點對照；`interval`：掃過每塊 weight 的間隔；`latency`：一列 activation 進去到結果出來的 cycles；`bubbles`：輸入隨機中斷；`first_load_short`：第一次載入少給 1 cycle；`second_delay`：掃過第二個入口的延遲；`negative`：植入錯誤 |
| `array_dim`、`rows_per_cycle` | D、W |
| `layout` | `single`：只有一個入口；`halves`：上下兩半各一個；`evenodd`：奇數列、偶數列各一條鏈 |
| `interval` | 每塊 weight 幾個 cycles |
| `second_input_delay` | 第二個入口另外延後幾個 cycles；不適用時留空 |
| `expected`、`result` | `correct` 或 `wrong` |
| `wrong_elements` | 和正確的矩陣乘積不同的元素數 |
| `note` | 說明 |
| `checker` | `expected` 等於 `result` 才是 PASS |

預期算錯的有 184 列：80 列是植入錯誤（延遲錯、接反、第一次載入不足、期望值改錯等）；另外 104 列是間隔短於 D/W，weight 本來就載不完，只用來確認最短間隔，**不能當成 checker 抓得到錯誤的證據**。

`split_load_model.py rtl` 不寫 CSV，只印 PASS／FAIL（約 15 秒，需要 Icarus Verilog 與 P5a 產生的 16x16 Verilog）：
W = 1 用原本的 `Mesh.sv` 逐 cycle 比對；W = 2 把 `Mesh.sv` 複製到 `.work/p4d/wide/split_load/`，只把第 8 列的 weight 輸入改接新的入口，比對矩陣乘積。只有陣列；`ExecuteController`、scratchpad、DMA 與 128x128 的 W = 2 都沒有 RTL。

### 7.8 `hw_cost.csv`（硬體成本粗估）

寫：`hw_cost.py`，要先執行 `hw_cost.py synth` 用 yosys 產生 `.work/p4d/wide/hw_cost/`（約 3 分鐘）。`--check` 只核對，`negative` 植入錯誤，確認自我檢查抓得到。讀：人。key 是 `group, item, unit`。
只有位元數與閘數，**不是面積或功耗**；SRAM、暫存器、邏輯閘三種數字不能直接相加。

| 欄位 | 內容 |
|---|---|
| `group` | 哪一部分的硬體。`wide_load`：每 cycle 載入兩列 weight 才需要的；`dma_upper`：只算進「DMA 做法二」；`total`：合計；`compare`：和 `a_4x64` 差幾 % |
| `item` | 項目 |
| `unit` | `register_bits`、`nand2_gates`（換算成 2 輸入 NAND 的個數）、`sram_bits`、`shape`（個數x深度x寬度）、`bits_per_cycle`、`bytes_per_cycle`、`count`、`bits`、`percent` |
| `a_4x64` | 4 個 64x64，合計 2 MiB／1 MiB |
| `b_1x128_w1`、`c_1x128_w2` | 1 個 128x128，每 cycle 載入 1、2 列 weight，容量同上 |
| `c1_1x128_w2_half_memory` | 同 `c_1x128_w2`，容量 1 MiB／512 KiB |
| `basis` | `rtl`：由產生的 Verilog 數，再乘份數；`formula`；`assumed`：假設 |
| `note` | 依據或限制 |

- 四個數值欄都是整顆晶片合計。沒有估的留空，合計時當成 0，`total` 的 `note` 會列出來。
- 現有 RTL 沒辦法讓 1 個 128x128 每 cycle 收 256 bytes，要多少硬體取決於做法，所以合計有兩種：「DMA 做法一」多 1 份 BeatMerger 與 1 條寫入路徑；「DMA 做法二」改成 4 條各 64 bytes/cycle 的讀取通道。兩種都是假設，不是真正的上下限。引用時兩種都要寫。

## 8. P5b：4 個 64x64 的 RTL（`arch-explore/rtl-multi/`）

條件與工作負載的編號見 `project-plan.md` §3.6，第二版設定見 §3.7，第三版見 §3.9。

**64x64 有三版（D21、D22），結果放同一份 CSV，用 `config` 分。** 第三版列在表格後面：

| | 第一版 | 第二版 |
|---|---|---|
| 設定名稱 | `one64_dp`、`quad64_dp`、`quad64_sp`、`quad64_dp_q12` | 同名加 `_n256`：`one64_dp_n256`、`quad64_dp_n256`、`quad64_sp_n256`、`quad64_dp_n256_q12` |
| N（`max_in_flight_mem_reqs`） | 128 | 256 |
| B、C 的輸入矩陣 A，相鄰兩列的間隔 | K bytes，組 `o64`、`q64` | K + 64 bytes，組 `o64_pad`、`q64_pad` |
| 預測、固定清單 | `predictions.csv`、`frozen.sha256` | `predictions2.csv`、`frozen2.sha256` |
| 預測的 log、整支重跑 | `predict/formal/`、`predict/rerun/` | `predict/formal2/`、`predict/rerun2/` |
| negative test 的輸出 | `negative/one64/` | `negative/one64-v2/`、`negative/quad64-v2/` |
| 狀態 | 停在步驟 4（B1 沒過），已經結束。不再編譯、執行，產物與 CSV 的列都不可以改 | 步驟 5 沒有達到，已經結束，規定同第一版 |

**第三版（已量完，除了 A4 從 HBM2 載入以外全部通過）**只改 B 的位址，RTL 與模擬器都用第二版的，不另外編譯：

| | 第三版 |
|---|---|
| 設定名稱 | `one64_dp_n256_ch`、`quad64_dp_n256_ch`、`quad64_sp_n256_ch`；只在 Mac 比較用的 `quad16_dp_n256_cha`、`quad16_dp_n256_chb`。去掉 `_ch`、`_cha`、`_chb` 就是 RTL 與模擬器的名稱 |
| 案例 | B 與只載入的 AS、ASCHK 用 `o64_<候選>`、`q64_<候選>`，`<候選>` 是 `check.py` 的 `CANDIDATE`（`chb`，即 §3.9 的乙）；C、D、A、T 和第二版是同一份檔案 |
| 預測、固定清單 | `predictions3.csv`、`frozen3.sha256` |
| 預測的 log、整支重跑 | `predict/formal3/`、`predict/rerun3/` |
| 原始輸出 | `runs-v3/func/`、`runs-v3/measure/`，不可以放進 `runs/` |
| negative test 的輸出 | `negative/quad16-v3-<候選>/`、`negative/one64-v3/`、`negative/quad64-v3/` |
| 找原因的模型的預測 | `cause_model.csv` |
| 換算的整體時間 | `overall3.csv` |

16x16 的 `quad16_dp`、`quad16_sp`、`quad16_dp_q12` 是步驟 1 的，N = 128；`quad16_dp_n256` 是第二版的，只在 Mac 做功能測試，沒有條件。

**狀態：** 8.2、8.4、8.5、8.6 使用中；步驟 1 的結果是用修正過 `TLToAXI4` 的 RTL 重跑的，修正前的在 8.7；`overall.csv` 只有第二版的列，因為第一版沒有量 4 個 64x64；第三版的寫在 `overall3.csv`，已產生。`q12.csv` 目前只有 16x16。

### 8.1 資料流

```
fit.py（切塊搜尋、ONNXim）─► fit.csv、fit_ops.csv ──────────────────────────────────────────────────────┐
cases.py ─► A、B、期望值 ─► ELF ─┐                                                                     │
                                 ├─► RTL 模擬（Mac 或 Modal）─► .log、.rd、.wr、.stall、.dram ─► check.py ─► functional.csv、measurements.csv、
Verilog + 記憶體模型 ─► 模擬器 ──┘                                                              ▲          supply.csv、overall.csv
predict.py（公式、ONNXim）─► predictions2.csv ─► frozen2.sha256（先 commit 並 push）────────────┘
```

第一版的 `predictions.csv`、`frozen.sha256` 走同一條路，前兩版都已經固定。第三版也走同一條路，多兩個來源：B1、B4 的比較對象由 `predictions2.csv` 來，找原因的模型的預測由 `cause_model.csv` 來。

### 8.2 原始輸出：`.work/p5b/runs/<階段>/<設定>_<案例>_<記憶體>_run<遍>.*`

`<設定>` 是上面表格裡的名稱；`dp`、`sp` 是 scratchpad 雙 port、單 port，`_n256` 是 N = 256。Q = 12 的只有 `quad16_dp_q12`、`quad64_dp_q12`、`quad64_dp_n256_q12` 三個（D19），輸出放 `.work/p5b/runs-q12/`，不可以放進 `runs/`，正式的 CSV 才不會混在一起。`<記憶體>` 是 `m1_l50`、`m1_l100`、`m1_l200`、`m2`。
另有兩個只列出、不判斷的對照（§3.7），只量 B1、C1（M2），不另外產生 RTL 或編譯：`one64_dp_pad` 用 `one64_dp` 的 RTL 與模擬器加多留的案例，`one64_dp_n256_nopad` 用 `one64_dp_n256` 的加原本的案例。
第三版（名稱有 `_ch`、`_cha`、`_chb`）格式相同，放 `.work/p5b/runs-v3/<階段>/`。案例多了 `AS`、`ASCHK`；16x16 另有載入 int32 的 `AIS`、`AISCHK`、`AIW`、`AIWCHK`（見 8.6）。
cycle 都是 reset 之後的同一個計數。`<階段>` 是 `func`（功能測試）或 `measure`（正式量測）。

| 檔案 | 寫 | 內容 |
|---|---|---|
| `.log` | 測試程式、執行腳本 | 第一行：RTL、ELF、資料、模擬器的 SHA-256，實際生效的記憶體設定，預測的 commit、固定清單（第一版 `frozen.sha256`，第二版 `frozen2.sha256`，第三版 `frozen3.sha256`）的雜湊、UTC 開始時間。每次重複、每個陣列一行 `P5B rep=<n> hart=<h> start=<c> issued=<c> end=<c> barrier=<c>`。另有一行 `P5B sync hart=<h> cpu=<c>`，和 monitor 核對時間起點 |
| `.rd` | `dma_monitor.sv` | 一筆讀取一行：`<陣列> <發出的 cycle> <完整位址，十六進位> <bytes> <最後一個 beat 收到的 cycle>` |
| `.wr` | 同上 | 一個寫入 beat 一行：`<陣列> <cycle> <完整位址，十六進位> <byte 遮罩> <資料>`；寫入回覆另一行 `<陣列> ack <cycle>`。位址不可截成 32 bits，否則看不出有沒有走 L2 別名 |
| `.stall` | 同上 | 每 256 cycles、每個陣列一行：`<陣列> <第幾個區間> <各 bank 要讀但被寫入擋住的 cycles，4 個> <沒有運算也沒有搬資料的 cycles>` |
| `.dram` | 記憶體模型 | 模擬結束時輸出區的內容，binary；起點與長度取自 ELF 的符號 |

- 每次重複的界線：用 `.log` 的 `start`、`end` 切開 `.rd`、`.wr`。資料供應、第一筆讀取與最後一筆寫入回覆的先後、位址範圍、換一次運算的代價，都由這兩個檔的精確 cycle 算出，不用固定區間的平均。
- **功能測試（`func`）不可以有任何 cycle 數：** `.log` 的 cycle 欄位、`.rd` 與 `.wr` 的 cycle 欄位都寫 `-`，不寫 `.stall` 與 `.trace`；Verilator 結尾印的模擬時間與速度在存檔前刪掉。64x64 的輸出只要有一處 cycle 數，全部的檔案都刪掉，`.log` 只留第一行與 `P5B-END rc=97`；執行時間也不印，檔案的修改時間一律改成同一個固定值，才不會由它減開始時間得到執行時間。
- `<案例>` 沒有陣列數的（`D2`、`D1`、`D0`、`ACHK`、`AICHK`、`AS`、`ASCHK`、`AIS`、`AISCHK`、`AIW`、`AIWCHK`）固定是 4 個陣列；`ACHK1` 是 1 個 64x64 用的 1 個陣列版本。
- `.rd` 的每一筆都要是 64 bytes，不是就判 FAIL，因為搬運量是用筆數乘 64 算的。
- `<陣列>`、cycle 與位址的格式兩版相同；讀寫的編號（N = 256 是 8 bits）只在 monitor 內部用，不寫進檔案。

大小：一筆讀取約 40 bytes，B4 三次重複約 15 MB（推測）。每個檔的上限 200 MB，超過就停止並判 FAIL；`.log` 上限 10 MB。都不進版控。

### 8.3 `predictions.csv`、`frozen.sha256`（第一版）；`predictions2.csv`、`frozen2.sha256`（第二版）；`predictions3.csv`、`frozen3.sha256`（第三版）

寫：`predict.py`（預測由 `make`，固定清單由 `freeze`），量測前固定，之後不修改。前兩版的檔案已經固定，`predict.py` 只會產生第三版的；`predict.py check` 三版都檢查。讀：`check.py`、`run.py`。key 是 `config, case, memory, active_arrays`，前兩版的欄位相同，第三版多三個 `listed_` 開頭的欄位。
`predictions.csv` 有 17 點：`one64_dp` 9 點、`quad64_dp` 8 點。`predictions2.csv` 有 21 點：`one64_dp_n256` 9 點、`quad64_dp_n256` 8 點，加上兩個只列出的對照的 B1、C1 共 4 點。`predictions3.csv` 有 18 點：`one64_dp_n256_ch` 9 點、`quad64_dp_n256_ch` 8 點，加上只列出的 `AS`（HBM2）。

| 欄位 | 內容 |
|---|---|
| `config`、`case`、`memory` | 同 8.2；`case` 是 §3.6 的編號，`T` 後面加形狀，例如 `T_64x64x64` |
| `active_arrays` | 1 或 4：同時工作的陣列數 |
| `array_min_cycles`、`dma_min_cycles` | 物理下限，公式 |
| `model_cycles`、`model` | 預期值與來源：`onnxim`、`formula`、`p5a_rtl`；第三版的 B1、B4 是 `predictions2`，值直接取自 `predictions2.csv`（D23）。`onnxim` 用和 RTL 相同的通道、位址與每一塊的讀取先後。D2、D1 是模型原本的值，不含 S 寫回再讀的 1,024 cycles。A 類沒有 `model_cycles`，D0 沒有 `model_cycles` 與 `model` |
| `model_cycles_hash` | 只有 `onnxim`：用 ONNXim 原本的通道雜湊的值，只列出 |
| `supply_bytes_per_cycle` | 只有 A 類：每個陣列的預期值，公式用那個設定自己的 N |
| `read_bytes`、`write_bytes` | 每個陣列的搬運量，手算 |
| `tile`、`tile_ok` | 切塊 M x K x N（attention 兩段各一個，用 `;` 分開）；是否符合 §3.6 的容量與 bank 規則 |
| `listed_new_address`、`listed_new_address_hash` | 只有 `predictions3.csv` 有，只有 B1、B4 有值。原本的 ONNXim 用第三版的位址算的 cycles：和 RTL 相同的通道、ONNXim 原本的雜湊。**只列出，不可以當成比較對象** |
| `listed_cause_model` | 同上：找原因的模型的 cycles，取 `cause_model.csv` 三組 RTL 開始時間（`rtl1`～`rtl3`）的中位數。只列出 |

**第三版的比較對象（D23）**，`check.py` 的 `reference_errors()` 逐點核對，不符就不能固定、不能量，雜湊相符也一樣：每一點的 `model_cycles`、`model_cycles_hash`、`supply_bytes_per_cycle`、兩個下限與搬運量，都要等於 `predictions2.csv` 同一點的值（`AS` 第二版沒有，不比）；B1、B4 的 `model` 要是 `predictions2`，三個 `listed_` 欄位都要有值；其他點的 `listed_` 欄位要是空的。

**`cause_model.csv`**（第三版）：找原因的模型（每個通道一條回覆線）對兩種候選的 B1、B4 的預測。由 `.work/p5b/v3/layout/model_table.py` 產生，人工複製過來，算進 `frozen3.sha256`。讀：`check.py`、`predict.py`。key 是 `candidate, case, start`：`candidate` 是 `cha`（甲）或 `chb`（乙），`case` 是 `B1` 或 `B4`，`start` 是 4 個陣列開始時間的名稱（`rtl1`～`rtl3` 是第二版 RTL 量到的三組，選候選時取中位數；`same` 是同時開始；`rand60_*`、`rand500_*` 是 0～60、0～500 cycles 的亂數，只列出），`cycles` 由最早開始的陣列起算。兩種候選的開始時間要相同。

`onnxim` 的每一格都可以由 `.work/p5b/predict/formal/`（第二版 `formal2/`）的 `<案例>_64_<rtl|hash>_predict.log` 重算（`predict.py check`；第三版在 `formal3/`，B1、B4 的 log 對的是 `listed_new_address` 兩欄）；A 每列多留 64 bytes 的 B、C 用另外的 Simulator，檔名是 `<案例>_64_<rtl_stride|hash_stride>_predict.log`，weight 也分開放的（第三版的 B）是 `<rtl_wstride|hash_wstride>`；旁邊的 `.config.json`、`.models.json`、`.layout.json`、`.simulator.json` 是當次的設定、模型、位址與 Simulator 的 SHA-256，要和現在的程式產生的相同。`predict.py rerun` 把第二版整支重跑一遍，寫到 `predict/rerun2/`（第一版的在 `predict/rerun/`，第三版的在 `predict/rerun3/`，現在的 `rerun` 只跑第三版）。N 不影響模型，所以 `one64_dp_n256` 與 `one64_dp_pad` 的 B1、C1 用同一份 log。

`frozen.sha256`、`frozen2.sha256` 一行一個 `<SHA-256>  <路徑>`，內容是預測、`fit.csv`、`fit_ops.csv`、程式、測試程式的 ELF、64x64 案例的資料（`.bin`、`.out.bin`、`.layout.json`）、RTL 清單與模擬器（`sim.json`），以及 `rtl-multi/` 以外會影響預測的檔案：ONNXim 的 patch 與設定、`lib.py`、`tiling.py`、`setup.sh`、ONNXim 的 Simulator（第一版四種，第二版六種，多了 `rtl_stride`、`hash_stride`）、預測的 log（第一版 12 份，第二版 16 份）、P5a 的 `matmul_measurements.csv`；最後是條件文字：`project-plan.md#3.6`（由標題到下一個同級或更高級標題之前的文字）與 `arch-explore/rtl-multi/README.md#量測前已經看過的數字`，第二版另加 `project-plan.md#3.7` 與 `arch-explore/rtl-multi/README.md#第二版量測前已經看過的數字`。`frozen2.sha256` 還要列第一版的 `predictions.csv` 與 `frozen.sha256` 本身。`frozen3.sha256` 格式相同，另加前兩版的預測與清單、`cause_model.csv`、`project-plan.md#3.9`、`README.md#第三版量測前已經看過的數字`；ONNXim 的 Simulator 是八種，預測的 log 12 份，三個 64x64 模擬器的 `sim.json` 都要列，因為第三版不編譯。

**能不能編譯、執行 64x64**，條件只寫在 `run.py` 的 `gate()`。`build_rtl.sh` 與 Modal 的打包、編譯、執行都用 `run.py gate <設定> <build|func|measure>` 問，被拒絕就不做。16x16 隨時可以。

| 設定 | 編譯（`build`） | 功能測試（`func`） | 量測（`measure`） |
|---|---|---|---|
| 第一、二版的全部 64x64，含 Q = 12 與兩種對照 | 一律拒絕，已經結束 | 同左 | 同左 |
| `one64_dp_n256_ch` | 拒絕，用 `one64_dp_n256` 的模擬器 | 1～4 | 1～4、6 |
| `quad64_dp_n256_ch` | 拒絕，用 `quad64_dp_n256` 的 | 1～5 | 1～7 |
| `quad64_sp_n256_ch` | 拒絕，用 `quad64_sp_n256` 的 | 1～5 | 1～7 |

1. `predictions3.csv` 的 18 點都有列，而且有數字，比較對象也符合上面的規定。A 與 `AS` 是 `supply_bytes_per_cycle`，其餘是 `model_cycles`（D0 沒有模型值，有那一列就好）。單 port 用雙 port 的預測。每一版的預測檔只能有那一版要量的點，多了就報錯。
2. `frozen3.sha256` 至少列了 `check.py` 的 `must_freeze()`，而且每一項的 SHA-256 都和現在相同。設了環境變數 `P5B_SIM_DIR`、`P5B_CASES_DIR`、`P5B_ELF_DIR` 也拒絕，那三個只給 16x16 用。
3. 已經 commit，而且遠端的 main 看得到那個 commit；清單裡不在 `.work/` 的檔案，在遠端的 main 都是固定的那一份。
4. §3.9 的步驟 1 通過（`check.py choice`）：兩種候選的 4 個 16x16 功能測試（`FUNC_16`）全部 PASS，B4 都有可採計的結果，`CANDIDATE` 就是照規則該選的那一種，選中的那一種 negative test 做完。
5. 步驟 3（1 個 64x64）的條件 0～3 全部通過，10 個量測都有可採計的結果，C、A、T 的 cycle 數和第二版完全相同，由 log 重算。
6. 功能測試全部 PASS，由原始輸出重新檢查：1 個 64x64 是 `FUNC_1`，4 個是 `FUNC_4`（雙 port 多 `AS`、`ASCHK`）。C、D、A、T 沒有自己的功能測試時沿用第二版的，但那一次用的 RTL、ELF、資料、模擬器都要等於第三版現在要用的。
7. `negative.py --quad64` 做完，而且都符合預期。

模擬器還要是用現在的 RTL、monitor、記憶體模型編的，否則 `run.py` 不執行。64x64 只認在 Modal 編的那一份（`sim/<設定>_modal/sim.json`）。第一版的 `one64_dp` 不重編，monitor 要等於 `frozen.sha256` 記的那一份；第一版的 16x16 可以是那一份或現在的。

**`check.py` 採計 64x64 的 log 時**，第一行的 RTL、ELF、資料都要等於固定清單裡的值，1 個 64x64 的模擬器要是固定的 `sim.json` 記的那一個，開始時間要晚於預測的 commit；第一行少了任何一個欄位就判 FAIL。其餘依版本不同：

- 第三版：再檢查一次上面的 1、2、3，而且第一行的 commit 與 `frozen3.sha256` 的雜湊要等於現在的。
- 第一、二版（含兩個對照）：已經結束，程式後來改過，所以不要求程式和固定時相同。改成檢查：第一行的雜湊等於那一版的固定清單；第一行的 commit 在現在的歷史裡，而且那個 commit 裡的清單就是現在這一份；那一版的預測、條件文字、`matmul_measurements.csv`、HBM2 的設定檔，以及這次用到的 RTL 清單、ELF、輸入、期望值、位址表、模擬器的 `sim.json` 都還是固定時的那一份。

### 8.4 `functional.csv`、`measurements.csv`、`supply.csv`、`overall.csv`、`overall3.csv`、`q12.csv`、`negative_tests.csv`

第三版的列接在前兩版之後，前兩版的列原樣保留、順序不變。寫：`check.py`（前六個；`q12.csv` 由 `check.py q12` 寫，其餘由 `functional`、`measure` 寫）、`negative.py`。`checker` 不是 PASS 的列，cycle 與頻寬欄位留空（§0 第 2 條）。key 同 8.3 再加 `run`。

| 檔案 | 欄位 |
|---|---|
| `functional.csv` | key、`compared_bytes`、`wrong_bytes`、`missing_bytes`、`outside_bytes`、`dram_match`（`yes`／`no`）、`checker`、`log`。沒有 cycle 數 |
| `measurements.csv` | key、`cycles`（第 2 次重複，正式值；**T 例外**，是第 1～3 次的中位數，第 0 次暖機不算，因為它的比較對象 P5a 就是這樣取的，三次的值都在 log 裡）、`cycles_rep3`、`model_cycles`、`error_pct`（RTL ÷ 預期 − 1）、`last_array`（最晚結束的陣列）、`issue_cycles`（CPU 發完指令）、`barrier_cycles`、`switch_cycles`（換一次運算的代價，兩個空檔取大的）、`idle_cycles`、`bank_stall_cycles`（後兩個由 `.stall` 加總，取有工作的陣列裡最大的；雙 port 時 `bank_stall_cycles` 依定義是 0）、`id_order_cycles`（M2 為了照 ID 順序多等的 cycles）、`read_bytes`、`write_bytes`、`runs_identical`、`condition`（§3.6 通過條件的編號，兩版相同；只列出的留空，§3.7 的兩個對照與第三版的 `AS` 也是）、`checker`、`log` |
| `supply.csv` | 一個陣列一列：key、`array`、`latency_cycles`（單獨一筆的延遲）、`window_cycles`（計算用的區間長度；4 個陣列時不到 12,000 就是 FAIL）、`bytes_per_cycle`（去掉頭尾各 1,024 cycles）、`min_window`（最低的 256-cycle 區間）、`formula_bytes_per_cycle`（用那個設定自己的 N）、`condition`、`checker`、`log` |
| `overall.csv`（第二版）、`overall3.csv`（第三版） | 換算成整體時間，一種 scratchpad 一列（`dp` 判斷、`sp` 只列出）：`scratchpad`、`ratio_b`、`ratio_c`、`ratio_d`、`switch_cycles`、`t256_before`、`t256_after`、`t256_one128`（步驟 0 的 1 個 128x128）、`ratio_before`、`ratio_after`（`t256_before`、`t256_after` ÷ `t256_one128`）、`t256_one128_d18`、`ratio_before_d18`、`ratio_after_d18`（分母的兩種層改用 D18 的 cycle 數，只列出）、`result`（只看 `ratio_after`。`keep`：不超過 1.10；`ask_user`） |
| `q12.csv` | `runs-q12/` 的一個模擬一列：key、`stage`（`func` 或 `measure`）、`functional.csv` 的五個檢查欄位、`cycles`、`cycles_rep3`、`cycles_q6`（Q = 6 同一點的 cycles）、`diff_pct`、`checker`、`log`。功能測試的 cycle 欄位留空 |
| `negative_tests.csv` | 欄位同 5.3 的 `negative_tests.csv`。`injected` 以「1 個 64x64，第二版：」與「4 個 64x64，第二版：」開頭的是第二版的，「1 個 64x64：」是第一版的，都只保留，不再產生。第三版的是「4 個 16x16，第三版 <候選>：」（`negative.py --quad16 <候選>`）、「1 個 64x64，第三版：」（`--one64`）、「4 個 64x64，第三版：」（`--quad64`），其餘由不加參數的 `negative.py` 寫，各自只換自己的列。**要保留第一版的列，就不要執行不加參數的 `negative.py`**：它會重寫 16x16 與不需要模擬器的列，項目和第一版已經不同；只想確認時用 `--quick`，不寫檔 |
| 只印出來，沒有寫進 CSV | `check.py judge`：每個 64x64 量測的讀取延遲最大值（三次重複裡，發出到收完）、單 port 比雙 port 慢幾 %、依 §3.6（第三版是 §3.9）「結論怎麼寫」得到的結論（還有要量的點沒有結果時，只印「還沒有做完」與少了哪些）。三版各印一次；第二版另外印 B1、C1 的對照（N = 128／256 × 有沒有多留 64 bytes）；第三版另外印和第二版 cycle 數是否相同、4 個陣列開始的時間差多少、新位址的 ONNXim 與找原因的模型各差多少。**結束碼：** 只看有 64x64 結果的最新一版，沒有時看步驟 1；前兩版的 64x64 log 只要有一個不採計，也算失敗。`check.py choice`：§3.9 選甲或乙的比較 |

### 8.5 `fit.csv`、`fit_ops.csv`

寫：`fit.py`（步驟 0，不需要 RTL）。讀：`predict.py`、`check.py`。

- `fit.csv` 一列一個點：`point`（key）、`array`（`4x64` 或 `1x128w2`）、`workload`、`tile_rule`（`capacity_bank` 或 `capacity`）、`role`（`decide` 或 `listed`）、`cycles`、`checker`、`log`。T(256) 與比值由 `fit.py report` 印出，不另存。
- `fit_ops.csv` 一列一個（點、op），key 是 `point, op`：`cycles`、`tile`、`spad_blocks`、`acc_blocks`、`act_blocks`、`weight_blocks`（一塊各佔幾個方塊）、`read_bytes`、`write_bytes`。各序列的 attention 合成一列，算法同 7.3。
  attention 在 Gemmini 上是兩次矩陣乘法，四個方塊欄位寫成「第一段;第二段」（第一段 M×K×N 是 4q×128×s，第二段是 4q×s×128；`tile` 是 q x s，q 是 query 數、s 是 context 長度）。normalization 與 SiLU 不是矩陣乘法，方塊欄位留空。
  各運算的 `cycles` 算到它最後一個指令完成，不含還在排隊的寫回，寫回的時間落在下一個運算或整層結束之前。所以 normalization 與 SiLU 單看自己會低於「讀加寫 ÷ 256」；各運算相加也比 `fit.csv` 的整層少：prefill 少 3,558～4,111 cycles，decode 少 495～512，輸出層少 5～68。
  步驟 6 換算時要把這個差額加回去：decode 算進「其餘不變」；prefill 的「全部的時間」用 `fit.csv` 的整層 cycles。
- 沒跑或沒通過的點，`cycles` 留空，`checker` 是 `INCOMPLETE` 或 `FAIL: 原因`，`fit_ops.csv` 沒有它的列。log、模型與切塊檔在 `.work/p5b/step0/`。設了環境變數 `P5B_STEP0_DIR` 時，產物與兩個 CSV 都改放那裡，給複查者重跑用。

### 8.6 步驟 1 的交接檔

都在 `.work/p5b/`，不進版控。`<組>` 是 `q16`、`o64`、`q64`（4 個 16x16、1 個 64x64、4 個 64x64；scratchpad 雙 port 與單 port、N = 128 與 256 共用），以及 `q16_pad`、`o64_pad`、`q64_pad`（只有 B、C，A 每列多留 64 bytes；第二版的 A、ACHK、AI、T、D 仍用沒有 `_pad` 的組），第三版的 `q16_cha`、`o64_cha`、`q64_cha`（甲）與 `q16_chb`、`o64_chb`、`q64_chb`（乙；只有 B，4 個陣列的組另有 `AS`、`ASCHK`，`q16` 再加 `AIS`、`AISCHK`、`AIW`、`AIWCHK`；排法見 README「第三版」），`<base>` 是不含陣列數的案例名稱（`B1`、`B4` 都用 `B`）。

| 檔案 | 寫 | 讀 | 內容 |
|---|---|---|---|
| `cases/<組>/<base>.bin` | `cases.py` | `sw/build.sh` | 資料區的初始內容，載入到 `0x8100_0000`；輸出區先填滿 `0xA5` |
| `cases/<組>/<base>.out.bin` | `cases.py` | `check.py` | 做完後輸出區應有的內容，長度和 `.dram` 相同，空隙是 `0xA5` |
| `cases/<組>/<base>.layout.json` | `cases.py` | `run.py`、`check.py`、ONNXim | 形狀、切塊、下限、每個 tensor 的位置、每個陣列每次重複讀寫的範圍與 bytes、ONNXim 各運算元的位址。位址都是相對於 `0x8000_0000` 的整數。讀寫範圍的一筆是 `off`、`bytes`、`times`（每次重複讀幾遍），不連續時多 `rows`、`stride`：共 `rows` 列，每列 `bytes ÷ rows`，相鄰兩列隔 `stride`。`_pad` 組另有：A 的 tensor 是 `stride` = K + 64、`bytes` = M × (K + 64)，含最後一列後面的 64，間隙填 `0xA5`；A 的那一筆讀取是 `bytes` = M × K、`rows` = M、`stride` = K + 64，不含間隙；`onnxim.h<n>` 多一個 `100_stride` = K + 64。沒有 `_pad` 的組沒有這個 key。第三版的組 A 的寫法同 `_pad`；weight 與 `AS` 這類分開放的 tensor 多一個 `width`（每列真正有資料的 bytes），它的 `bytes` 是第一個到最後一個 byte 的距離，讀取範圍同樣用 `rows`、`stride` 表示，只算真的讀的 bytes；`onnxim.h<n>` 再多一個 `101_stride`（weight 每列的間隔，1,024） |
| `cases/<組>/<base>.h` | `cases.py` | `sw/build.sh` | 測試程式用的形狀、切塊、位址。`_pad` 組多一個 `#define A_STRIDE`（K + 64）；沒有定義時 `p5b.c` 用 K。第三版的 B 再多 `W_STRIDE`（1,024），載入案例多 `IN_STRIDE`（每列的間隔）與 `IN_COLS`（一列並排幾個載入指令）；都沒有定義時和原本相同 |
| `cases/<組>/<base>.last.bin` | `cases.py` | `sw/build.sh` | 最後一塊輸出的正確值，只給植入錯誤「輸出由 CPU 寫」用（B、C、D 才有） |
| `elf/<組>/<base>.elf` | `sw/build.sh` | 模擬器 | N 不在 Gemmini 的標頭檔裡，所以 N = 256 的 RTL 用同一批 ELF（`check_rtl.py` 會核對標頭檔和第一版同名設定的完全相同）。功能測試、量測與 negative test 用同一個 ELF，差別由執行參數寫進符號 `p5b_args`。同樣的原始碼與資料重編，SHA-256 不變 |
| `sim/<設定>/sim`、`sim.json` | `build_rtl.sh` | `run.py` | 模擬器，以及 RTL、monitor、記憶體模型、模擬器的 SHA-256 與工具版本。在 Modal 編的放 `sim/<設定>_modal/`，只有 `sim.json`；除了 `sim_sha256`、編譯器版本以外，雜湊要和 Mac 的相同 |
| `m2/measure/<檔名>.trace`、`RAND.*` | 記憶體模型、`memory/accept_m2.py` | `memory/accept_m2.py`、`onnxim_rtl.py replay` | M2 驗收用的請求紀錄。`RAND` 是隨機位址的讀寫，不是 §3.6 的案例，只有 `.log`、`.rd`、`.wr`、`.stall`、`.trace` |
| `runs-mac/measure/` | `run.py` | `check.py compare` | 和 `runs/measure/` 同名的案例在 Mac 上再跑一次，原始輸出要逐 byte 相同（第一行除外，因為模擬器的 SHA-256 與開始時間不同） |
| `predict/predictions_q16.csv` | `predict.py` | `check.py` | 欄位同 8.3，16x16 縮小版的下限與模型值，只用來找問題，不是正式的預測。內容是步驟 1 當時的模型算的，和公開的 `measurements.csv` 一致；步驟 3 改了模型的讀取先後，所以已經有這個檔時 `predict.py small` 會拒絕 |
| `predict/formal/`、`predict/rerun/`；第二版 `predict/formal2/`、`predict/rerun2/`；第三版 `predict/formal3/`、`predict/rerun3/` | `predict.py make`、`rerun` | `predict.py check`、`freeze` | 64x64 正式預測的 ONNXim log 與當次的設定，見 8.3；`rerun/`、`rerun2/` 是整支重跑的，另有一份預測的 CSV |
| `rtl/<設定>.sha256` | `build_rtl.sh`（`check_rtl.py` 通過才寫） | `run.py`、`check.py`、`pack.sh` | 這份 Verilog 每個檔的 SHA-256。清單自己的 SHA-256 就是 log 第一行的 `rtl` |
| `onnxim/bin/<種類>/Simulator` | `onnxim_rtl.py build` | `predict.py` | 八種：`rtl`、`hash` 是兩種通道對應；加 `_apart` 的給 D1；加 `_stride` 的多套 `rtl-act-stride.patch`，只有 layout 有 `100_stride` 時才用；加 `_wstride` 的再套 `rtl-weight-stride.patch`，只有 layout 有 `101_stride` 時才用 |
| `step1/busdiag/<名稱>/` | `step1/busdiag/build.py`、`run.sh` | 人 | 找匯流排等待原因的對照，不參與判定：`diag.txt` 是讀寫回覆等匯流排的統計，`log.txt`、`out.*` 的格式同 8.2。用另外連結的模擬器，不可以放進 `runs/` |
| `negative/` | `negative.py` | 同左 | 植入錯誤後的原始輸出，格式同 8.2，不可以和 `runs/` 放在一起。`negative/one64/` 是第一版 1 個 64x64 的，第二版在 `one64-v2/`、`quad64-v2/`，第三版在 `quad16-v3-<候選>/`、`one64-v3/`、`quad64-v3/`，都只有功能測試 |
| `runs-q12/func/`、`runs-q12/measure/` | `run.py` | `check.py q12` | Q = 12 的原始輸出，格式同 8.2 |
| `tagq/` | `tagq_test.py` | 同左 | 確認 tag queue 的 patch 有作用的程式與兩個設定的 log |
| `.trace` 的格式 | 記憶體模型 | 重播工具 | 每筆 32 bytes 一行：`<送進 DRAM 的 cycle> <通道> <R 或 W> <位址，十六進位> <完成的 cycle>` |

`.log` 除了 8.2 列的幾行，還有 `P5B args`、`P5B done`、記憶體模型的 `MEM` 行，最後一行是 `P5B-END rc=<n>`。

### 8.7 修正 TLToAXI4 之前的步驟 1：`arch-explore/rtl-multi/step1_before_fix/`

D20 決定五份 RTL 都改用修正過 `TLToAXI4` 的版本，步驟 1 全部重跑。修正前的結果保留在這裡，**不可以修改或刪除，也不再產生**；重跑後的判斷要拿 B1（9,565）、B4（9,604）和它比。

| 檔案 | 內容 |
|---|---|
| `functional.csv`（52 列）、`measurements.csv`（36 列）、`supply.csv`（36 列） | 欄位同 8.4。和原本公開的只差 `log` 欄：路徑由 `.work/p5b/runs/` 改成 `.work/p5b/runs-before-fix/` |
| `negative_tests.csv`（32 列） | 和原本公開的相同，沒有 log 路徑 |

對應的原始輸出與產物，都在 `.work/p5b/`，不進版控，不可刪：

| 目錄 | 內容 |
|---|---|
| `runs-before-fix/func/`、`runs-before-fix/measure/` | 正式的 88 個模擬，格式同 8.2；內容和搬移前相同（`before-fix/runs.sha256`） |
| `before-fix/verilog/<設定>/` | 修正前的五份 Verilog（`gen-collateral/`、`sim_files.common.f`），`check_rtl.py selftest` 與 `tltoaxi4_test.py` 會讀 |
| `before-fix/rtl/`、`elf/`、`cases/`、`sim/`、`predict/` | 當時的 RTL 清單、ELF、案例、模擬器、模型值，log 第一行的 SHA-256 要用它們核對 |
| `before-fix/runs-mac/`、`m2/`、`negative/` | 當時的 Mac 對照、M2 驗收、negative test 的 log，原本在 `.work/p5b/` 下的同名目錄 |

`before-fix/verify.py` 由這些 log 重算，確認三個 CSV 的每一格相同、每個 log 路徑都存在。

## 9. 交給 TPU 規格的參數（未定）

P4d 的 `arch_spec.csv`（7.4）已產生。留空的欄位，以及陣列切法（§3.5 的結論是速度不能決定），由使用者決定後，再決定用什麼格式把陣列大小、記憶體容量與頻寬等參數交給 `tpu-uarch-spec.yaml` 或自家 RTL 產生器。
寫入那個 repo 之前要先取得使用者同意。

## 10. 面積粗估（`arch-explore/area/`）

方法見 `project-plan.md` §3.8。寫：`area.py`。讀：人。log 與 yosys 輸出在 `.work/area/`，每個 CSV 上限 1 MB。

**`area.csv`**，key 是 `group, item, unit`，一列一項：

| 欄位 | 內容 |
|---|---|
| `group` | `logic`（邏輯與暫存器）、`sram`（位元與 port）、`area`（換算成 µm²）、`compare`（多幾 %） |
| `item`、`unit` | 項目；`register_bits`、`nand2_gates`、`sram_bits`、`um2`、`percent` |
| `sp_n128`、`dp_n128`、`sp_n256`、`dp_n256` | 四種組合，都是 4 個 64x64 合計。沒有 Verilog 的組合由實測的差相加，`basis` 寫 `derived` |
| `low`、`high` | 只有用到文獻的列：用最低、最高的面積比或密度算出的值 |
| `basis` | `rtl`、`derived`、`literature`、`assumed` |
| `sources` | `sources.csv` 的 `id`，多個用 `;` 分開 |
| `note` | 依據或限制 |

**`sources.csv`**，key 是 `id`：`id`、`title`、`year`、`url`、`process`（製程）、`quantity`（這個來源給的是什麼）、`value`、`unit`、`quote`（原文，不翻譯）、`location`（頁碼、表或圖號）、`note`。讀不到原文的不可以列。

`area.py synth` 產生 yosys 輸出；不加參數時由輸出與 `sources.csv`（人工整理）算出並寫 `area.csv`；`check` 不寫檔，核對 CSV 等於重算的；`selftest` 含植入錯誤。輸出格式照 §0。
