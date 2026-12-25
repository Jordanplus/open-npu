# P5a：用 RTL 對照大陣列與卷積的推估

P4 的 64x64、128x128 運算時間與卷積時間來自公式和 ONNXim，當時沒有 RTL 可以對照。這裡用 Gemmini 產生 16x16～128x128 的 RTL 量一次，回答「P4 的推估對不對」。
只比**運算時間（T1：資料已在 scratchpad）**，沒有修改 Gemmini。端到端時間受 8 bytes/cycle 的記憶體匯流排限制，不能推論到 HBM，所以沒有量。
通過條件在量測之前就寫在 [`project-plan.md`](../../project-plan.md) §3.2，不因為結果而放寬。檔案格式見 [`docs/data-structures.md`](../../docs/data-structures.md) §6。

## 結論

D 是陣列邊長（128x128 的 D 是 128）。

1. **矩陣乘法：P4 的公式與 ONNXim 在 64x64、128x128 都對，LLM 的運算時間站得住。** 36 個點都通過結果比對；64x64、128x128 的公式誤差最大 3.6%，ONNXim 誤差最大 1.9%，每加大一級陣列的加速比誤差最大 2.8%。
   第一次載入 weight 的時間在四種陣列都剛好是 D + 15，這個假設（D10）得到證實。
2. **卷積：P4b 依 Gemmini 原始碼寫的推估公式 `gemmini_estimate()`，在大陣列上嚴重低估，44 個點有 17 個沒通過 10% 的條件**，最多低估 61%（128x128、輸出寬 14 的層）。
3. **原因是 Gemmini 陣列內同時進行的運算指令最多約 5 個（tag queue 記錄陣列裡還沒算完的指令，只有 6 筆），而 LoopConv 一個指令只算一列輸出。** LoopConv 是 Gemmini 內把一個卷積展開成多個運算指令的硬體。影像窄、陣列大時，陣列大部分時間空著等。
   量測前就固定的受限公式把這個上限算進去，44 個點的誤差都在 2% 以內。只把 1x1 的層從 14x14 改成 1x196 給 LoopConv，RTL 與 MAC 數都不變，128x128 就快 2.8 倍，證實是這個原因。
4. **整個 ResNet-50 只算運算，照上游程式的做法，128x128 約 877 千 cycles，不是 P4b 說的 572 千；64x64 換成 128x128 約快 2.09 倍，不是 2.44 倍。**
   上游的 ResNet-50 程式把 33 個 stride 1 的 1x1 層當成矩陣乘法，不受這個上限影響；如果 53 層全部交給 LoopConv，是 1,055 千 cycles、1.96 倍。
   這些都是用 RTL 校正過的公式逐層相加，沒有用 RTL 跑過整個模型。
5. **這不是 128x128 陣列本身的物理限制**，是 Gemmini 現有的 tag queue 筆數，加上 LoopConv 的指令切法造成的，兩者都可以改。怎麼改留給 P4d，這裡不下結論。
6. **decode 與 prefill 的一般矩陣乘法不受影響。** 矩陣乘法一個指令最多算 D 列，換 weight 又至少要 D cycles，所以同時進行的指令不超過約 3 個。1x256x256（一次一列）在 128x128 的公式誤差只有 0.8%。
   attention 不包含在內：ONNXim 對每塊 weight 發 4 個很短的指令，會受上限影響，公式推估 128x128 的 decode batch 32 約慢 24%，由 P4d 模擬（`project-plan.md` §3.4）。

### 和 §3.2 的條件對照

| 檢查 | 結果 |
|---|---|
| 功能：每次量測都逐元素比對 | PASS，MatMul 36／36、卷積 44／44 |
| MatMul 公式 T1，每個案例誤差 5% 以內 | **FAIL**：16x16x16 在 16x16（+9.9%）、32x32（+6.2%），32x32x32 在 32x32（+5.5%）。64x64、128x128 全部 PASS |
| ONNXim，64x64x64 以上誤差 10% 以內 | PASS |
| ONNXim，加速比誤差 5% 以內，9 個案例、三次加大 | PASS |
| 第一次載入 weight 和 D + 15 相差 2 cycles 以內 | PASS，16 個點都剛好相等 |
| 卷積：`gemmini_estimate()` 每個案例誤差 10% 以內 | **FAIL**：27／44。16x16 有 11／11、32x32 有 9／11、64x64 有 6／11、128x128 有 1／11 |
| 可重現：重跑的 cycle 數完全相同 | PASS |
| negative test | PASS，MatMul 8 個、卷積 108 個植入的錯誤都抓得到 |
| 加大 scratchpad 與 accumulator 不影響 T1 | PASS，16x16、32x32 的 9 個案例都和 P3 完全相同 |

- MatMul 沒通過的 3 個案例在量測前就知道：總共只有 81～145 cycles，公式固定多算 8 cycles。對整個模型沒有影響。條件沒有放寬。
- 卷積的條件用 `gemmini_estimate()`，所以判 FAIL。受限公式雖然準，但它在 §3.2 不是通過條件，不拿來改判。

### P4 的結論哪些成立、哪些更正

| P4 的結論 | 現在 | 依據 |
|---|---|---|
| LLM prefill 由 64x64 換成 128x128 快 3.7 倍、decode 約 2 倍 | **成立**（運算的部分） | 矩陣乘法的公式與 ONNXim 都通過 RTL 對照。端到端、attention 與 softmax 仍沒有 RTL |
| Gemmini 做 ResNet-50，運算時間在 ONNXim 兩種卷積算法之間，64x64 換 128x128 快 2.44 倍 | **更正** | 照上游程式的做法快約 2.09 倍。128x128 約 877 千 cycles，仍在兩種算法（1,028 與 401 千）之間，但比原本推估的 572 千長；64x64 約 1,838 千，比兩種算法（1,669 與 1,092 千）都慢 |
| ResNet-50 在 128x128 一張 0.51～1.14 ms（HBM2 端到端） | **只適用於沒有這個上限的硬體** | ONNXim 沒有模擬這個上限。Gemmini 照上游程式的做法，只算運算在 128x128 約 0.88 ms、64x64 約 1.84 ms；後者已經和 ONNXim 不攤平 kernel 的端到端時間（1.76 ms）差不多 |
| 一個 HBM2 stack、DMA 256 就夠 | **成立** | LLM 的部分不變。ResNet-50 在 ONNXim 攤平 kernel 時運算最快、最需要頻寬，那時一個 stack 已經夠；Gemmini 的運算比它慢，所需頻寬不會更高（推論，沒有模擬） |
| scratchpad 1 MiB、accumulator 512 KiB 夠用 | **成立** | 搬運量由容量與切塊決定，和這個上限無關（推論）。scratchpad bank 衝突仍沒有模擬 |
| 128x128 是合理的起點 | **LLM 成立；ResNet-50 還無法判斷** | 同時進行的指令數、每個指令的列數、4 個 64x64 對 1 個 128x128 要一起比較（P4d） |

ms 的算法：時脈 1 GHz（假設值）、一個陣列、batch 1。沒有算等資料、切塊與啟動時間，這些都只會讓時間變長。
這個時間**不能**直接加到 ONNXim 的端到端時間上，因為 ONNXim 每塊 weight 對應的運算指令和 LoopConv 不同。有這個上限時的端到端時間與加速比，要等 P4d 把上限加進模型才知道。

## 使用方式

```sh
cd arch-explore/rtl-scale
for d in 16 32 64 128; do AE_SET=scale ../gemmini/build_sim.sh $d 3; done   # 建模擬器；第一次會複製一份 chipyard
AE_SET=scale ../gemmini/check_header.sh        # 標頭檔檢查與它的 negative test，數秒
python3 run_matmul.py selftest                 # 在 P3 的 RTL 上確認這支量測程式得到和 P3 相同的數字
python3 run_matmul.py functional               # 只確認結果正確、checker 抓得到錯誤；log 裡不會有 cycle 數
python3 run_matmul.py checktest                # 確認讀 log 的檢查抓得到錯誤，用假的 log，數秒
python3 check_matmul.py --negative-test        # 確認依 §3.2 判斷的程式抓得到錯誤，不需要量測結果

PY=../../.work/onnxim/venv/bin/python          # 需要 numpy
$PY run_all.py list                            # 列出 280 個工作與狀態
$PY run_all.py run --jobs 2                    # 卷積功能測試，通過後做 MatMul 與卷積的正式量測；中斷後重跑會接著做
$PY run_all.py run --dims 128 --stage formal   # 也可以分陣列、分階段
$PY run_all.py collect                         # 由 log 產生全部結果 CSV，並依 §3.2 判斷。有條件沒通過，所以結束碼是 1
$PY conv_wide_rows.py -j 2                     # 找原因的加做量測：1x1 卷積改成一長列；--check 只由 log 重算
$PY resnet50_compute.py                        # 重算整個 ResNet-50 只算運算的時間，更新本檔的表格；--check 只檢查，不需要模擬器
../../.work/onnxim/venv/bin/python predict_matmul.py   # 重算預測，確認和已固定的檔案相同；不會覆寫
```

`run_all.py` 把每個（案例、陣列、第幾遍）當成獨立的工作，各有自己的 ELF 與 log。只想跑其中一種運算時，用 `run_matmul.py measure` 或 `conv_run.py measure`。

前置條件：`../gemmini/setup.sh`；`selftest` 需要 P3 的兩個模擬器，`predict_matmul.py` 需要 `../onnxim/setup.sh`。

| 檔案 | 用途 |
|---|---|
| `ArchExploreScaleConfigs.scala` | 四個 SoC config，由 `../gemmini/install_configs.sh` 複製進 chipyard 的副本 |
| `matmul_t1.c` | 量測程式：只量 T1，逐元素比對結果 |
| `matmul_lib_check.c` | 功能測試：用上游函式庫的 `tiled_matmul_auto()` 算同樣的矩陣，確認標頭檔與硬體迴圈在大陣列上能配合；不量時間 |
| `matmul_monitor.sv` | 接在 RTL 上的 monitor，記錄陣列何時開始收 weight 與 A；和 `../onnxim/rtl_monitor/ae_monitor.sv` 一起用 |
| `run_all.py` | 平行執行全部工作與彙整，呼叫 `run_matmul.py`、`conv_run.py` |
| `run_matmul.py` | MatMul 的編譯、執行、彙整 |
| `predict_matmul.py`、`matmul_predictions.csv` | 量測前固定的預測 |
| `check_matmul.py` | 對照預測與量測的 checker |
| `conv_cases.py`、`conv_data.py` | 卷積的案例、容量檢查、推估公式；輸入資料與期望值 |
| `conv_bench.c`、`conv_monitor.sv` | 卷積的量測程式與 RTL monitor |
| `conv_run.py`、`conv_functional.csv` | 卷積的編譯、執行、比對、彙整；功能測試結果 |
| `conv_predict.py`、`conv_predictions.csv`、`conv_predictions.sha256` | 量測前固定的卷積預測 |
| `matmul_measurements.csv`、`matmul_first_load.csv`、`matmul_negative.csv`、`matmul_comparison.csv` | MatMul 的結果與對照 |
| `conv_measurements.csv` | 卷積的結果與對照 |
| `conv_wide_rows.py`、`conv_wide_rows.csv` | 找原因的加做量測 |
| `resnet50_compute.py`、`resnet50_compute.csv` | 整個 ResNet-50 只算運算，逐層列出，並註明有沒有 RTL；也產生本檔標記之間的表格，不要手動修改 |

其他腳本要用這裡的 RTL 時，設 `AE_SET=scale` 再呼叫 `../gemmini/` 的 `build_test.sh`、`run_test.sh`；不設就是 P3 的 16x16、32x32，用法不變。

## RTL 設定

| 項目 | 16x16 | 32x32 | 64x64 | 128x128 |
|---|---|---|---|---|
| Scratchpad 1 MiB，4 banks | 每 bank 16384 x 128 bit | 8192 x 256 | 4096 x 512 | 2048 x 1024 |
| Accumulator 512 KiB，2 banks | 每 bank 4096 x 512 bit | 2048 x 1024 | 1024 x 2048 | 512 x 4096 |

其他參數（bus、DMA、L2、DRAM、時脈、PE 位寬、WS 與 OS 都支援）和 P3 相同，見 [`../gemmini/README.md`](../gemmini/README.md)。Gemmini 原始碼沒有修改。
比較過產生的 RTL：四種陣列之間，內容不同的檔案都是 Gemmini 內寬度或位址隨陣列大小改變的模組；Rocket、L2、bus 完全相同，指令佇列（load 8、運算 16、store 4 筆）與陣列的 tag queue（6 筆）也相同。

- **為什麼加大容量**：Gemmini 要求每個 accumulator bank 的列數是陣列邊長的倍數，P3 的 64 KiB 放不下 128x128。四種陣列用同一組容量，比較時才只剩陣列大小一個變因。
  容量會不會影響 T1，由 16x16、32x32 的 T1 是否和 P3 完全相同來確認（`check_matmul.py` 的 `capacity` 檢查）。
- **為什麼 `dma_maxbytes` 維持 64**：128x128 的一列是 128 bytes，超過一筆 DMA 的上限，Gemmini 會自己拆成兩筆。
  產生的標頭檔把 `MAX_BLOCK_LEN` 寫成 1，不是 0（`GemminiConfigs.scala` 第 353～357 行有處理這種情況），所以上游 C 函式庫的迴圈不受影響，不必改參數。
  而且標頭檔的 `MAX_BYTES` 固定寫 64，不會跟著 `dma_maxbytes` 變，改了反而會讓軟體和 RTL 不一致。T1 的運算元已經在 scratchpad 內，本來就不受 DMA 影響。
- **64x64 以上，陣列內的 20-bit 累加更容易溢位**：WS 一次在陣列內加總 D 個乘積。64x64 只要平均絕對值超過 8,191（最大可能 16,384）就會溢位，128x128 是 4,095。
  這裡的亂數資料已在 host 上確認每一個部分和都放得下（`run_matmul.py` 的 `data()`），真實模型不保證。要用大陣列時，必須先加寬這個欄位。

## MatMul：預測（量測前固定）

`matmul_predictions.csv`：WS，P3 的 9 個案例 x 4 種陣列，共 36 列。2026-12-25 寫定，當時還沒有跑過任何一個案例的新 RTL。

```
SHA-256  4c10eadab115bbdb076cf79430c08e3f87c814e83d5930248386d61125dc8000
```

- 公式：`../bandwidth/model.py` 的 `t1()`，`B*D + r + 2D + 25`。B 是塊數，r 是最後一塊 A 的列數、至少 4。
- ONNXim：正式的 Simulator，只算運算的量法和 `../onnxim/run_calibration.py` 相同，容量改成和這裡的 RTL 一樣。16x16、32x32 的結果和 `../onnxim/calibration.csv` 完全相同。
- 這 36 個案例中，ONNXim 都剛好比公式少 12 cycles，因為 RTL 的 T1 還含 CPU 發第一個指令與 fence 的時間。

**量測前就知道的事：** P3 已經量過 16x16、32x32，其中只有一塊的小案例，公式多算 8 cycles：16x16x16 在 16x16 是 89 對 81（+9.9%）、在 32x32 是 137 對 129（+6.2%），32x32x32 在 32x32 是 153 對 145（+5.5%）。
§3.2 的條件是「每個案例誤差 5% 以內」，所以只要加大容量不影響 T1，這 3 個案例在 16x16、32x32 就會超過 5%。條件不改，`check_matmul.py` 會照實列為 FAIL，並把 64x64、128x128 分開列。

## MatMul：量法

- **T1**：定義、計時點與指令順序和 P3 完全相同（`../gemmini/README.md`「定義」）。A、B 已在 scratchpad，從第一個 preload 指令之前，到 fence 結束。
  每次量測後逐元素比對整個結果，比對前先填錯誤值。一次暖機不計，取三次的中位數；整個程式再跑一遍，兩遍必須相同。
- **第一次載入 weight 的時間**：用 monitor 量「第一個 preload 指令到最後一次寫 accumulator」，再扣掉其餘部分：
  `(B-1)*D + 2D - 2 + 最後一塊 A 的實際列數`。這和 P4 定出 D + 15 的算法相同。另外直接記錄陣列開始收 weight 與開始收 A 的時間，只供找原因。
  在 P3 的 16x16、32x32 RTL 上，8 個點都是 D + 15；直接看到的「開始收 A」都是 D + 10，所以 15 可以拆成：指令送進 Gemmini 到開始收 weight 約 10 cycles，加上結果離開陣列到寫進 accumulator 約 5 cycles，兩者都和 D 無關。
- **negative test**：期望值改錯 1 bit、漏發最後一個 block，都必須由結果比對判 FAIL。

- **沒有夾帶記憶體搬移**：計時區間的機器碼只有 preload 與 compute 指令。monitor 版另外檢查四個區間都沒有 mvin、mvout、對外讀寫，load、store controller 也沒有忙碌，否則 FAIL。
- **這支程式和 P3 的量測程式等價**：`run_matmul.py selftest` 在 P3 的兩個模擬器上跑 9 個案例，T1 與 execute controller 忙碌的 cycles 都必須和 `../gemmini/measurements.csv` 完全相同，monitor 的數字必須和 `../onnxim/rtl_monitor.csv` 完全相同。

### 功能確認

`run_matmul.py functional` 用不屬於 9 個案例的小矩陣，cycle 數在寫進 log 之前就遮掉。每種陣列檢查：

- D x 2D x D（K 方向要在 accumulator 累加兩塊；128x128 為了模擬時間改用 128x256x16）與 8 x D/2 x 2D（M、K 都不滿一塊）的結果逐元素比對。
- 改錯 1 個期望值、漏發最後一個 block，四次重複都必須判 FAIL。
- 上游 `tiled_matmul_auto()` 的結果逐元素比對，以及改錯 1 個期望值必須判 FAIL。
- 加了 monitor 的模擬器結果仍正確，兩個 monitor 都印出 4 個區間。

2026-12-25 的結果：四種陣列全部 PASS，改錯期望值時每次都剛好 1 個元素不符。
128x128 漏發最後一個 block 時是 2,047 個元素不符，不是全部 2,048 個，因為有一個元素在那一塊的貢獻剛好是 0（已在 host 上核對）。

## MatMul：結果

T1 的 cycles，括號是公式的誤差。後三欄是加大一級陣列的加速比，RTL／ONNXim。`matmul_comparison.csv` 有全部欄位。

<!-- table:matmul -->
| 案例 MxKxN | 16x16 | 32x32 | 64x64 | 128x128 | 16 換 32 | 32 換 64 | 64 換 128 |
|---|---|---|---|---|---|---|---|
| 16x16x16 | 81（+9.9%） | 129（+6.2%） | 225（+3.6%） | 417（+1.9%） | 0.63／0.62 | 0.57／0.57 | 0.54／0.54 |
| 32x32x32 | 200（+0.5%） | 145（+5.5%） | 241（+3.3%） | 433（+1.9%） | 1.38／1.34 | 0.60／0.59 | 0.56／0.55 |
| 64x64x64 | 1097（+0.0%） | 376（+0.3%） | 273（+2.9%） | 465（+1.7%） | 2.92／2.97 | 1.38／1.36 | 0.59／0.58 |
| 128x128x128 | 8265（+0.0%） | 2169（+0.0%） | 728（+0.1%） | 529（+1.5%） | 3.81／3.83 | 2.98／3.01 | 1.38／1.37 |
| 256x64x64 | 4170（-0.0%） | 1145（+0.0%） | 465（+1.7%） | 657（+1.2%） | 3.64／3.67 | 2.46／2.46 | 0.71／0.71 |
| 64x256x64 | 4169（+0.0%） | 1144（+0.1%） | 470（+0.6%） | 593（+1.4%） | 3.64／3.67 | 2.43／2.46 | 0.79／0.78 |
| 64x64x256 | 4169（+0.0%） | 1144（+0.1%） | 469（+0.8%） | 593（+1.4%） | 3.64／3.67 | 2.44／2.46 | 0.79／0.78 |
| 1x256x256 | 4157（+0.0%） | 2140（+0.1%） | 1179（+0.2%） | 791（+0.8%） | 1.94／1.95 | 1.81／1.82 | 1.49／1.49 |
| 128x1024x64 | 32847（-0.0%） | 8316（-0.0%） | 2262（+0.1%） | 1430（+0.2%） | 3.95／3.96 | 3.68／3.68 | 1.58／1.59 |
<!-- /table:matmul -->

- **公式的誤差是固定的幾個 cycles，不隨陣列或矩陣變大。** 36 個點都在 -6～+8 cycles 以內，多算 8 cycles 的都是只有一兩塊 weight 的小案例，所以案例越大誤差越小。
- **小矩陣用大陣列會變慢**：64x64x64 在 128x128 要 465 cycles，在 64x64 只要 273 cycles，因為資料要走過更大的陣列。這和 P4 的公式相同。
- **1x256x256 由 64x64 換成 128x128 只快 1.49 倍**，不是 2 倍，是因為矩陣小，固定的 2D + 25 佔得多。Llama 3 8B 的 weight 矩陣大得多，這一項可以忽略，才會接近 2 倍。
- **第一次載入 weight**：四種陣列各 4 個案例，全部剛好是 D + 15（31、47、79、143 cycles）。陣列開始收 A 的時間都是 D + 10，和 16x16、32x32 時的拆解相同。

## 卷積

### 卷積：使用方式

```sh
PY=../../.work/onnxim/venv/bin/python                # 需要 numpy；conv_predict.py 還需要 ../onnxim/setup.sh
python3 conv_cases.py                                # 列出案例，檢查容量與啟動時間佔比
$PY conv_run.py selftest                             # 測試比對與彙整本身，不需要模擬器
$PY conv_run.py functional p3:16:cpu scale:64:host   # 功能測試與 negative test；cycle 數不會出現在 log
$PY conv_predict.py --check                          # 重算預測，確認和已固定的檔案相同
$PY conv_run.py measure -j 2 16 32 64 128            # 只量卷積；和 MatMul 一起量用 run_all.py。需要時會自動建加了 monitor 的模擬器
```

### 卷積：量法

- **由 Gemmini 自己的 LoopConv 展開指令**，不是由 CPU 逐個發。主記憶體位址是 0 時 LoopConv 會略過載入與寫回（`LoopConv.scala` 的 `LoopConvLdBias`、`LoopConvLdInput`、`LoopConvLdWeight`、`LoopConvSt`）。
  所以先帶位址呼叫一次，把資料載入 scratchpad；再用位址 0 呼叫，量到的就只有運算。計時函式的機器碼只有 7 個 LoopConv 指令，沒有 CPU 自己發的 preload 或 compute。
  每次量測都確認 load、store controller 與讀取 DMA 忙碌的 cycles 是 0，而且運算指令數和手算相同。
- **T1**：從 CPU 發第一個 LoopConv 設定指令之前，到 fence 結束。和 MatMul 的 T1 相同，差別是第一個運算指令之前多了 7 個設定指令。
  monitor 另外記錄「LoopConv 開始執行到最後一次寫 accumulator」，不含 CPU 的時間。
- **逐元素比對在 host 端做**：`conv_monitor.sv` 鏡射 accumulator SRAM 的每次寫入，量測結束時交給 `conv_run.py`，和 host 事先算好的期望值比對全部元素。
  由 Rocket 比對時每個元素約 8 cycles，11 個案例約 58 萬個元素，大陣列要跑好幾小時。兩種比對方式都跑過同一套功能測試與 negative test（`conv_functional.csv`）。
- **`MAIN_LD_CYCLES`、`MAIN_ST_CYCLES` 只算單獨忙碌的 cycles**（`Controller.scala` 第 450～458 行），和運算重疊的要看另外四個 counter。
  第一版只看前兩個與讀取 DMA，植入一筆和運算重疊的寫回時沒有抓到（重疊 72～155 cycles）；現在六個都看，並把這個錯誤加進 negative test。
- 資料是完整範圍的亂數 int8，每次量測前 accumulator 都重新填成亂數 bias。陣列內的 20-bit 部分和已確認四種陣列都放得下。

### 卷積：功能確認

用 7 個不屬於正式案例的小卷積（`fn_` 開頭），結果在 `conv_functional.csv`，log 裡的 cycle 數都已遮掉。2026-12-25 的結果：188 項全部符合預期。

- P5a 的四種陣列各 24 項，用正式量測的比對方式（host）；P3 的 16x16、32x32 另外用兩種比對方式各跑一套。
- 正常的卷積 56 項、對照組 24 項都 PASS。negative test 108 項全部判 FAIL：期望值改錯 1 bit、stride 給錯、padding 給錯、漏算一個 kernel 位置、漏發運算、量測期間夾帶寫回。

### 卷積：案例

- 影像裁小時**保留真實的寬度，只裁列數**：一個運算指令算一列輸出中的最多 D 個像素，寬度改了，指令長度就和真實的層不同。
- activation 與 weight 放在不同的 scratchpad bank，和 MatMul 的 T1 相同。
- 啟動時間（r + 2D + 25）不超過推估值的 7%。`gemmini_estimate()` 是整層的估算，沒有算啟動時間。
  因此 conv1 的輸出 channel 由 64 加到 192；寬 56 的 1x1（layer1）在 128x128 上，容量允許的最大案例仍太短，沒有放進來。
- 兩個不在 ResNet-50 的案例（`syn_`）用來涵蓋輸入 channel 等於 16、32 的情況，以及 kernel 寬度除不盡的合併方式。

### 卷積：預測（量測前固定）

`conv_predictions.csv`，44 列，2026-12-25 寫定；當時沒有看過任何卷積的 RTL cycle 數（功能測試的 log 都已遮掉）。

```
SHA-256  064146904790b41cc9867260577b69cdefb5ced1608be3599760249e25648260
```

- 通過條件用 `gemmini_estimate_cycles`。逐層相加後和已 commit 的 `gemmini_estimate()` 在四種陣列上完全相同，`conv_predict.py` 每次執行都檢查。
- **量測前讀 RTL 原始碼得到的推測：這個公式在大陣列上會低估（量測後證實，見「卷積：結果」）。** 陣列內同時進行的運算指令數有固定上限：`MeshWithDelays.scala` 的 tag queue 是 6 筆，和陣列大小無關。
  一個指令約要 2D cycles 才流完，所以一列輸出少於約 D/2 個像素時，陣列會空著等。ResNet-50 的寬度是 112、56、28、14、7，在 128x128 上除了 conv1 都會碰到，14x14 的層約慢 2.5 倍。
  這個推測寫在 `tag_queue_limited_cycles` 欄，不是通過條件。

### 卷積：結果

誤差是「公式 ÷ RTL − 1」，負的表示公式低估。「受限公式」是量測前固定的 `tag_queue_limited_cycles`。

<!-- table:conv -->
| 案例 | 輸出 | 陣列 | RTL T1 | gemmini_estimate 誤差 | 10% 以內 | 受限公式誤差 | tag queue 滿的時間 | 指令來不及送到的次數 |
|---|---|---|---|---|---|---|---|---|
| r50_conv1 | 4x112 | 16x16 | 75,401 | -0.2% | PASS | -0.1% | 0% | 0 |
| r50_conv1 | 4x112 | 32x32 | 19,657 | -0.9% | PASS | -0.3% | 0% | 0 |
| r50_conv1 | 4x112 | 64x64 | 10,065 | -3.2% | PASS | -1.2% | 0% | 0 |
| r50_conv1 | 4x112 | 128x128 | 7,013 | -7.4% | PASS | -1.8% | 0% | 0 |
| r50_l1_3x3 | 18x56 | 16x16 | 146,422 | -0.1% | PASS | -0.0% | 0% | 0 |
| r50_l1_3x3 | 18x56 | 32x32 | 36,742 | -0.5% | PASS | -0.1% | 0% | 0 |
| r50_l1_3x3 | 18x56 | 64x64 | 9,406 | -2.8% | PASS | -0.6% | 0% | 0 |
| r50_l1_3x3 | 18x56 | 128x128 | 7,528 | -13.9% | FAIL | -1.8% | 76% | 0 |
| r50_l2_3x3s2 | 18x28 | 16x16 | 292,730 | -0.0% | PASS | -0.0% | 0% | 0 |
| r50_l2_3x3s2 | 18x28 | 32x32 | 73,321 | -0.2% | PASS | -0.1% | 0% | 0 |
| r50_l2_3x3s2 | 18x28 | 64x64 | 21,559 | -9.8% | PASS | -1.0% | 80% | 0 |
| r50_l2_3x3s2 | 18x28 | 128x128 | 9,894 | -45.1% | FAIL | -0.9% | 87% | 0 |
| r50_l2_3x3 | 18x28 | 16x16 | 292,730 | -0.0% | PASS | -0.0% | 0% | 0 |
| r50_l2_3x3 | 18x28 | 32x32 | 73,322 | -0.2% | PASS | -0.1% | 0% | 0 |
| r50_l2_3x3 | 18x28 | 64x64 | 21,560 | -9.8% | PASS | -1.0% | 80% | 0 |
| r50_l2_3x3 | 18x28 | 128x128 | 9,893 | -45.1% | FAIL | -0.8% | 87% | 0 |
| r50_l3_3x3s2 | 14x14 | 16x16 | 456,317 | -0.0% | PASS | -0.0% | 0% | 0 |
| r50_l3_3x3s2 | 14x14 | 32x32 | 133,788 | -7.9% | PASS | -0.9% | 78% | 0 |
| r50_l3_3x3s2 | 14x14 | 64x64 | 59,314 | -40.3% | FAIL | -1.0% | 96% | 0 |
| r50_l3_3x3s2 | 14x14 | 128x128 | 28,418 | -60.7% | FAIL | -0.8% | 97% | 0 |
| r50_l4_3x3 | 7x7 | 16x16 | 145,270 | -8.0% | PASS | -1.6% | 52% | 0 |
| r50_l4_3x3 | 7x7 | 32x32 | 64,086 | -33.5% | FAIL | -1.0% | 76% | 0 |
| r50_l4_3x3 | 7x7 | 64x64 | 30,022 | -49.2% | FAIL | -0.7% | 87% | 0 |
| r50_l4_3x3 | 7x7 | 128x128 | 14,707 | -58.4% | FAIL | -0.6% | 90% | 0 |
| r50_l3_1x1 | 14x14 | 16x16 | 202,872 | -0.1% | PASS | -0.0% | 0% | 0 |
| r50_l3_1x1 | 14x14 | 32x32 | 59,543 | -8.0% | PASS | -0.9% | 78% | 0 |
| r50_l3_1x1 | 14x14 | 64x64 | 26,477 | -40.5% | FAIL | -1.1% | 96% | 0 |
| r50_l3_1x1 | 14x14 | 128x128 | 12,780 | -61.2% | FAIL | -0.7% | 96% | 0 |
| r50_l4_1x1 | 7x7 | 16x16 | 193,649 | -8.0% | PASS | -1.6% | 52% | 0 |
| r50_l4_1x1 | 7x7 | 32x32 | 85,443 | -33.5% | FAIL | -1.0% | 76% | 0 |
| r50_l4_1x1 | 7x7 | 64x64 | 39,953 | -49.1% | FAIL | -0.6% | 87% | 0 |
| r50_l4_1x1 | 7x7 | 128x128 | 19,489 | -58.1% | FAIL | -0.5% | 91% | 0 |
| r50_l3_down | 4x14 | 16x16 | 118,903 | -0.1% | PASS | -0.0% | 0% | 0 |
| r50_l3_down | 4x14 | 32x32 | 38,087 | -0.5% | PASS | -0.3% | 46% | 0 |
| r50_l3_down | 4x14 | 64x64 | 16,129 | -15.9% | FAIL | -1.7% | 95% | 0 |
| r50_l3_down | 4x14 | 128x128 | 7,958 | -31.6% | FAIL | -2.0% | 94% | 0 |
| syn_5x5 | 16x56 | 16x16 | 180,918 | -0.1% | PASS | -0.0% | 0% | 0 |
| syn_5x5 | 16x56 | 32x32 | 45,414 | -0.5% | PASS | -0.2% | 0% | 0 |
| syn_5x5 | 16x56 | 64x64 | 13,854 | -2.1% | PASS | -0.6% | 0% | 0 |
| syn_5x5 | 16x56 | 128x128 | 11,156 | -13.2% | FAIL | -1.6% | 74% | 0 |
| syn_7x7 | 18x56 | 16x16 | 199,253 | -0.1% | PASS | -0.0% | 0% | 0 |
| syn_7x7 | 18x56 | 32x32 | 57,077 | -0.3% | PASS | -0.1% | 0% | 0 |
| syn_7x7 | 18x56 | 64x64 | 14,501 | -1.9% | PASS | -0.5% | 0% | 0 |
| syn_7x7 | 18x56 | 128x128 | 8,658 | -12.7% | FAIL | -1.0% | 77% | 0 |
<!-- /table:conv -->

64x64 換成 128x128 快幾倍（只算運算，PE 是 4 倍）：

<!-- table:convspeed -->
| 案例 | 輸出寬度 | RTL | 受限公式 | gemmini_estimate | ONNXim，逐一載入 kernel 位置 | ONNXim，攤平 kernel |
|---|---|---|---|---|---|---|
| r50_conv1 | 112 | 1.44 | 1.44 | 1.50 | 1.49 | 1.94 |
| r50_l1_3x3 | 56 | 1.25 | 1.27 | 1.41 | 0.98 | 1.71 |
| r50_l2_3x3s2 | 28 | 2.18 | 2.18 | 3.58 | 3.72 | 3.72 |
| r50_l2_3x3 | 28 | 2.18 | 2.18 | 3.58 | 3.72 | 3.72 |
| r50_l3_3x3s2 | 14 | 2.09 | 2.08 | 3.17 | 3.81 | 3.81 |
| r50_l4_3x3 | 7 | 2.04 | 2.04 | 2.49 | 1.91 | 1.91 |
| r50_l3_1x1 | 14 | 2.07 | 2.06 | 3.17 | 3.61 | 3.61 |
| r50_l4_1x1 | 7 | 2.05 | 2.05 | 2.49 | 1.93 | 1.93 |
| r50_l3_down | 14 | 2.03 | 2.03 | 2.49 | 1.90 | 1.90 |
| syn_5x5 | 56 | 1.24 | 1.25 | 1.40 | 0.99 | 1.78 |
| syn_7x7 | 56 | 1.67 | 1.68 | 1.88 | 1.00 | 1.79 |
<!-- /table:convspeed -->

輸出寬度 7～28 的層，RTL 都是約 2.0～2.2 倍；寬 56 以上的層還有別的限制（輸入 channel 比陣列少），只有 1.2～1.7 倍。

### 卷積：為什麼 `gemmini_estimate()` 低估

一個運算指令從第一列進陣列到最後一列出來，約要 2D + 像素數 cycles。陣列同時只能有約 5 個指令，所以指令算的像素少於約 D/2 個時，前面的還沒算完，後面的就進不去。
128x128、輸出寬 14 時，一個指令約 270 cycles，5 個指令平均每 54 cycles 才能送一個，但每個只需要 14 cycles 的輸入。

<!-- table:convcause -->
- 受限公式對 44 個點的誤差是 -2.0%～-0.0%，全部是公式偏短。公式假設同時進行 5 個指令；改成 4 個或 6 個，最大誤差變成 23% 與 20%，和 RTL 相符的只有 5 個。
- 沒有通過 10% 條件的 17 個點，tag queue 滿的時間都佔 74% 以上。
- 反例：tag queue 從來沒滿的 20 個點，`gemmini_estimate()` 只要補上啟動時間，誤差就在 1.8% 以內。
- tag queue 滿不代表一定變慢：`r50_l3_down` 在 32x32 有 46% 的時間是滿的，補上啟動時間後只差 0.3%。要看的是陣列有沒有因此空著。
<!-- /table:convcause -->

**排除其他原因：**

- **不是 CPU 發指令慢**：計時區間內 CPU 只發 7 個設定指令，其餘由 LoopConv 展開。T1 和「LoopConv 開始執行到最後一次寫 accumulator」只差 55～110 cycles，也就是 CPU 的部分。
- **不是 LoopConv 來不及送**：下一個指令來不及時，「計算」和「載入 weight」會分成兩次送進陣列。44 個點的這個次數都是 0，送進陣列的要求數剛好是運算指令數加 1。
- **不是等記憶體**：每次量測都確認 load、store controller 與讀取 DMA 沒有忙碌。

**加做量測：只改一個指令算幾個像素。** 1x1 卷積的像素互不相關，14x14 的影像可以當成 1x196 給 LoopConv，MAC 數、weight 塊數與佔用的容量都不變。
原本一個指令 14 個像素，改完最多 128 個。如果原因是別的，時間不會這樣變：

<!-- table:wide -->
| 案例 | 陣列 | 原本的 T1（tag queue 滿的時間） | 改成一長列 | 快幾倍 | 受限公式對改後的預測 |
|---|---|---|---|---|---|
| r50_l3_1x1 | 64x64 | 14x14：26,477（96%） | 1x196：16,589（0%） | 1.60 | 16,541（-0.3%） |
| r50_l3_1x1 | 128x128 | 14x14：12,780（96%） | 1x196：4,493（0%） | 2.84 | 4,445（-1.1%） |
| r50_l4_1x1 | 64x64 | 7x7：39,953（87%） | 1x49：12,540（0%） | 3.19 | 12,490（-0.4%） |
| r50_l4_1x1 | 128x128 | 7x7：19,489（91%） | 1x49：6,524（0%） | 2.99 | 6,474（-0.8%） |
<!-- /table:wide -->

改完後 tag queue 從來沒有滿，時間和公式相符。所以 stride 1 的 1x1 層由軟體就能避開這個上限，**而且上游的 ResNet-50 程式已經這樣做**：它把這些層當成矩陣乘法，一個指令最多算 D 個像素，效果和排成一長列相同。
3x3 的層直接交給 LoopConv 時避不開，因為列與列之間有 padding 與相鄰像素的關係。先把 activation 展開成矩陣（im2col）再做矩陣乘法就可以，上游程式的 `matmul` 選項就是這樣做，代價是展開的時間與較多的 activation 搬運，這裡沒有量過。

**給 P4d 的參考（看過結果才得到，上面的數字都沒有用）：** 把一個指令的時間由 2D + 像素數改成多 1 cycle，44 個點就只剩固定的 48～215 cycles 差距，不再隨指令數增加。

## 整個 ResNet-50（只算運算）

用量測前固定的受限公式，對 53 個卷積層逐層計算再相加，fc 用矩陣乘法的公式。**全部是公式，沒有用 RTL 跑過整個模型。** 結果取決於每一層交給誰算，所以分成兩種：

- **照上游 ResNet-50 程式的做法**（gemmini-rocc-tests commit `7c540b3` 的 `imagenet/resnet50.c`，預設的 `conv` 選項）：33 個 stride 1 的 1x1 層用矩陣乘法（`tiled_matmul_nn_auto`）；
  7x7、3x3 與 layer4 的 downsample 共 18 層用 LoopConv（`tiled_conv_auto`）；layer2、layer3 的 downsample 每列輸出呼叫一次矩陣乘法（`tiled_conv_downsample`）。
- **卷積全部用 LoopConv**：P4b 的 `gemmini_estimate()` 就是這樣假設。把上限拿掉時，逐層與合計都等於 `gemmini_estimate()`，所以下表這兩列的差別只來自這個上限。

<!-- table:resnet -->
| 整個 ResNet-50，只算運算（千 cycles） | 16x16 | 32x32 | 64x64 | 128x128 | 64 換 128 快幾倍 |
|---|---|---|---|---|---|
| **照上游 ResNet-50 程式的做法** | 17,424 | 5,107 | 1,838 | 877 | 2.09 |
| 同上，假設沒有同時進行的指令數上限 | 17,280 | 4,729 | 1,464 | 617 | 2.37 |
| `gemmini_estimate()`，P4b 用的：卷積全部用 LoopConv，沒有上限 | 16,929 | 4,608 | 1,394 | 572 | 2.44 |
| 卷積全部用 LoopConv，有上限（受限公式） | 17,155 | 5,231 | 2,064 | 1,055 | 1.96 |
| 同上，加上每層的啟動時間 | 17,158 | 5,237 | 2,074 | 1,072 | 1.93 |
| 受限公式，1x1 的層全部改成一長列（含 stride 2） | 17,350 | 4,886 | 1,653 | 772 | 2.14 |
| ONNXim，逐一載入 kernel 位置 | 18,092 | 5,173 | 1,669 | 1,028 | 1.62 |
| ONNXim，攤平 kernel | 16,135 | 4,067 | 1,092 | 401 | 2.73 |
<!-- /table:resnet -->

- 和同樣全部用 LoopConv、但有上限的公式相比，`gemmini_estimate()` 在 16x16 只少算 1%，在 32x32、64x64、128x128 是 12%、32%、46%。所以它在大陣列高估了加大陣列的好處。
- ONNXim 的兩列是 `../onnxim/resnet50_ops.csv` 的陣列最少需要的 cycles。它一個指令最多算 D x D 個像素，等待佇列有 D 筆，所以碰不到這個上限。
- 照上游的做法，128x128 有上限時是 877 千 cycles，拿掉上限是 617 千，所以**只拿掉這個上限，運算時間減少約 30%**，不是全部用 LoopConv 時的 46%。P4d 要用上游的做法當比較基準。讓一個指令多算幾列可能還會再少，這裡沒有算。
- 「1x1 的層全部改成一長列」把 stride 2 的 downsample 也當成可以這樣做，這一點沒有量過；RTL 量過的是 stride 1 的兩種形狀（上一節）。
- 上游程式一次算 4 張影像，這裡是 1 張。batch 加大時，影像小的 1x1 層用矩陣乘法會更有效率，這裡沒有算。
- 上游程式的 downsample 每列都重新載入 weight，所以 layer2、layer3 那兩層會比 ONNXim 多搬約 10 MB（依程式推算，沒有模擬）。

照上游的做法，時間花在哪些層：

<!-- table:resupstream -->
| 層 | 上游的做法 | 層數 | 64x64（千 cycles） | 128x128（千 cycles） | 佔 128x128 的時間 | 128x128，假設沒有上限（千 cycles） |
|---|---|---|---|---|---|---|
| 7x7 與 3x3 | LoopConv | 17 | 1,010 | 550 | 63% | 318 |
| 1x1，stride 2（layer4 的 downsample） | LoopConv | 1 | 105 | 51 | 6% | 22 |
| 1x1，stride 2（layer2、layer3 的 downsample） | 每列輸出一次矩陣乘法 | 2 | 172 | 86 | 10% | 86 |
| 1x1，stride 1 | 矩陣乘法 | 33 | 518 | 174 | 20% | 174 |
| fc | 矩陣乘法 | 1 | 33 | 16 | 2% | 16 |
<!-- /table:resupstream -->

7x7 與 3x3 的 17 層都有 RTL 對照（完整的一層，或只有列數、輸出 channel 不同）。1x1 用矩陣乘法的公式，它在四種陣列都對照過 RTL（只有 3 個小案例誤差超過 5%）。layer4 的 downsample 只有公式。

卷積全部用 LoopConv 時，哪些層有 RTL（時間的比例也以這種做法計算）：

<!-- table:resbasis -->
| 依據 | 層數 | 佔 64x64 的時間 | 佔 128x128 的時間 | 128x128：受限 ÷ `gemmini_estimate()` |
|---|---|---|---|---|
| RTL 量過完整的一層 | 11 | 23% | 22% | 2.50 |
| RTL 量過 kernel、輸入 channel、寬度相同，但列數或輸出 channel 不同的一層 | 15 | 42% | 46% | 1.65 |
| 只有公式 | 27 | 33% | 31% | 1.91 |
| fc：矩陣乘法的公式 | 1 | 2% | 2% | 1.00 |
<!-- /table:resbasis -->

運算指令只由 kernel、channel 與輸出大小決定，和 stride 無關：`r50_l2_3x3s2` 與 `r50_l2_3x3` 的 RTL 時間相差不到 2 cycles，所以相同形狀的層視為同一種。逐層的依據在 `resnet50_compute.csv` 的 `rtl_basis`。

## 限制

- 只量運算時間。端到端、HBM、scratchpad bank 衝突、attention 的切法、softmax 與其他向量運算都沒有 RTL。
- 「同時進行約 5 個指令」是這一版 Gemmini（Chipyard 1.15.0，PE 之間沒有額外的 pipeline）的數字，換版本或加深 PE 的 pipeline 要重看。
- 資料是亂數，64x64 以上能不溢位是因為先檢查過。真實模型要先加寬 PE 內 20-bit 的累加。
- 每個案例只在一台機器、一個 Verilator 版本上量，重跑兩遍。RTL 模擬是確定性的，重跑相同只能證明沒有殘留狀態，不是獨立驗證。
- 不含面積、功耗與時脈。128x128 能不能和 64x64 用同樣的時脈，這裡沒有依據。

## 量測前的獨立檢查（2026-12-25）

- **兩份預測都等於已 commit 的公式**：另寫程式照 `LoopConv.scala` 的迴圈逐個指令相加，MatMul 36 列、卷積 44 列全部相同；自己列出 53 層相加，四種陣列都等於 `gemmini_estimate()`。ONNXim 抽 12 點重跑，cycle 數與 MAC 數都相同。
- **當時沒有找到任何正式 cycle 數**：檢查 `.work/` 的 log，新 RTL 的 cycle 數都已遮掉；看得到的只有 P3 的 16x16、32x32（本來就已公開）。Verilator 印的整支程式模擬時間沒有遮，它包含開機、載入與比對，推不出 T1。
- **正式案例中，當時只有 2 個卷積（`r50_conv1`、`r50_l3_3x3s2`）在 32x32 上跑過功能比對**，cycle 數遮掉。其他卷積案例還沒有在新的 RTL 上執行過，MatMul 的 9 個案例只在 P3 的 RTL 上跑過。
- 檢查時修正的問題：上面的記憶體搬移檢查；平行執行時 MatMul 的兩遍共用同一個 ELF 檔；舊版程式的 log 會被沿用（現在每份 log 都記錄程式與資料的識別碼，不同就不採計）。修正後重跑並全部 PASS 的有：卷積功能測試（四種陣列）、`selftest`、MatMul 的 16x16 功能測試。MatMul 的 C 程式沒有改，所以其他陣列的 MatMul 功能測試沒有重跑。

兩份預測的 SHA-256（量測程式開始前會核對）：

```
4c10eadab115bbdb076cf79430c08e3f87c814e83d5930248386d61125dc8000  matmul_predictions.csv
064146904790b41cc9867260577b69cdefb5ced1608be3599760249e25648260  conv_predictions.csv
```

## 建置時間與模擬速度（M4，10 核心）

2026-12-25 實測。當時同一台機器還有別的工作在跑（load average 13～55），所以實際時間偏長、模擬速度偏低；CPU 時間比較能代表工作量。

| 陣列 | `build_sim.sh` 實際時間 | CPU 時間 | 單一程式最高記憶體 | 模擬速度（cycles/s） | 模擬速度（cycles/CPU 秒） |
|---|---|---|---|---|---|
| 16x16 | 254 秒 | 232 秒 | 1.6 GB | 5,800～7,400 | 8,900～10,700 |
| 32x32 | 301 秒 | 323 秒 | 2.0 GB | 2,800～3,500 | 4,000～5,400 |
| 64x64 | 582 秒 | 722 秒 | 4.2 GB | 390～1,260 | 720～1,400 |
| 128x128 | 3,300 秒 | 4,111 秒 | 8.8 GB | 290～360 | 340～410 |

- 16x16、32x32 的模擬速度在機器閒置時是約 28,900、22,300 cycles/s（`../gemmini/README.md`），差距來自機器負載；64x64、128x128 見下一點。
- 機器較空閒時（load average 約 5），卷積功能測試同時跑 2 個模擬，每個模擬約 29,800、19,300、7,800、750 cycles/s（依序是 16、32、64、128），比表中快很多。
- 加了 monitor 的模擬器要另外建（只重做 Verilator 與 C++ 編譯），依序是 88、132、286、1,351 秒；卷積的 128x128 monitor 版是 1,486 秒，單一程式最高 9.1 GB。
- 正式量測 184 個模擬都在本機完成，約 1.5 小時（128x128 與其他三種陣列分開同時跑）；各模擬的時間相加約 5.9 小時，其中 128x128 佔 75%。
- 一個量測程式約 3 萬～42 萬 cycles，主要花在 Rocket 逐元素比對結果，所以時間由結果矩陣的大小決定，不是由 T1 決定。
