# ONNXim：編譯與校正（P4b 第一段）

ONNXim 是 cycle 等級的 NPU 模擬器，內含 HBM2 模型。用它推論大陣列之前，先對照 P3 的 Gemmini RTL 與 HBM2 規格。
通過條件在 `project-plan.md` §3.1，是看到這裡的結果之前就固定的。

## 結論

1. **校正沒有全部通過，所以沒有跑 HBM2 掃描，也沒有任何大陣列的結論。** 差在「16x16 → 32x32 加速比誤差 5% 以內」這一項。

<!-- table:conditions -->
| 條件 | 結果 |
|---|---|
| 只算運算，64x64x64 以上的案例 cycle 數誤差 10% 以內 | PASS |
| 加速比誤差 5% 以內，9 個案例全部 | **FAIL**（2 個案例超過） |
| 同上，只看 64x64x64 以上的 6 個案例 | PASS |
| HBM2 連續讀取不超過尖峰（1、2、4 個 stack） | PASS |
| negative test：19 個植入的錯誤都抓得到，2 個對照組都 PASS | PASS |
<!-- /table:conditions -->

   §3.1 沒有寫明加速比條件是否只看 64x64x64 以上的案例，這裡從嚴解釋，沒有修改條件。可行的下一步見「校正沒通過，接下來怎麼辦」。
2. **主要原因：ONNXim 把第一次載入 weight 算成 2D - 1 cycles，比 RTL 多 D - 16 cycles**（同一個定義下比較）。16x16 剛好沒有差別，32x32 固定多約 16 cycles。
   大矩陣可以忽略；總共只有一百多 cycles 的小案例，加速比因此偏低約 10%～11%（同一個定義）。改用另一種切塊，T1 完全不變，所以不是切塊造成的。
   另外約 2～3 個百分點來自兩邊量法不同：RTL 的 T1 還含 CPU 發指令與 fence 的時間，ONNXim 沒有。
3. **這個 HBM2 模型連續讀取可達約 225 GB/s，是尖峰 256 GB/s 的 88%**，2 與 4 個 stack 等比例增加。
   真實的 HBM2 可能更高，也可能更低，**沒有驗證**：模型沒有執行 refresh，會偏高；row 與 column 命令共用一個匯流排，會偏低。
4. **ONNXim 的 Conv 有錯，跑 ResNet-50 之前要先處理**：weight 的讀取量只有應有的 1/D 左右（128x128 時是 0.8%）。MatMul 沒有這個問題。
5. ONNXim 可以在 macOS arm64 原生編譯與執行，不需要 VM 或 conan。

## 使用方式

```sh
cd arch-explore/onnxim
./setup.sh                                   # 下載、套用 patches、編譯，約 2～3 分鐘，只寫入 .work/onnxim
PY=../../.work/onnxim/venv/bin/python
$PY rtl_monitor/run_monitor.py               # rtl_monitor.csv，約 15 分鐘；需要 P3 的 .work/gemmini。平常不必重跑
$PY run_calibration.py                       # calibration.csv、calibration_detail.csv；目前結束碼是 1，因為加速比條件沒有全部通過
$PY run_bandwidth.py                         # bandwidth.csv、dram_commands.csv，約 30 秒
$PY run_negative.py                          # negative_tests.csv
$PY check_log_patch.py                       # 確認加 log 的 patch 不改變計時（會重編兩次 Simulator）
$PY check_conv_bytes.py                      # conv_bytes.csv：Conv 少算讀取量的證據
$PY run_experiments.py                       # exp_*.csv：找原因的實驗，暫時改原始碼再還原，約 1 分鐘
$PY gen_configs.py --check                   # configs/ 與腳本一致
$PY report.py                                # 由 CSV 更新本檔的表格；--check 只檢查
```

| 檔案 | 用途 |
|---|---|
| `lib.py` | 產生設定與模型、執行模擬、讀 log、單次模擬的檢查 |
| `gen_configs.py`、`configs/*.json` | ONNXim 設定。檔名規則見 `docs/data-structures.md` §5.2；accumulator 容量不在檔名裡（基準是 64 KiB） |
| `configs/ramulator2_configs/HBM2_2Gbps.yaml` | HBM2 2 Gb/s 的 DRAM 設定 |
| `rtl_monitor/` | 接在 P3 Gemmini RTL 上的 monitor 與執行腳本 |
| `run_experiments.py`、`patches/experiments/` | 找原因用的實驗；`setup.sh` 不會套用這些 patch |
| `tools/bw_test.cc` | 只測 DRAM 模型頻寬的程式 |
| `cmake/conanbuildinfo.cmake` | 取代 conan |
| `patches/` | 對上游的修改 |

## 運算校正

T1 是「運算元已經在 scratchpad，從第一個 weight 載入指令到最後一筆結果進 accumulator」。
ONNXim 沒有這個數字，所以從 log 的時間戳記算：第一個運算指令送進陣列的 cycle，到最後一個運算指令完成的 cycle。
**兩邊的定義差一點**：RTL 的 T1 是 CPU 讀計時器量的，含 CPU 發第一個指令與 fence 的時間，約多 4～15 cycles（`../gemmini/README.md` 的「定義」）。
通過條件用 T1，因為 §3.1 寫的是 T1；下面的「同定義比較」只用來找原因。

- **去掉記憶體限制的方法**：DRAM 與 interconnect 調快到 8192 GB/s，再檢查相鄰兩塊運算的間隔，確認中途沒有等資料。
  改用真正的 1 個 HBM2 stack 時，數字完全相同，所以結果不依賴這個選擇。
- **切塊**：`calibration.csv` 用 ONNXim 自己的切塊規則。它把 scratchpad 分成兩半輪流用，所以會切得比 RTL 小；
  `calibration_detail.csv` 另外列出「指定 mapping，整個矩陣一塊」的結果，和 RTL T1 的做法相同（scratchpad 給 512 KiB，因為一塊只能用一半）。兩種切塊的 T1 完全相同。
- `calibration.csv` 的 `checker` 只代表該點的 T1 誤差在 10% 以內；加速比要兩個陣列一起看，結果在下表最後一欄與 `run_calibration.py` 的結束碼。

<!-- table:summary -->
- 64x64x64 以上的 12 個點，T1 誤差最大 1.33%；全部 18 個點最大 9.30%。
- 以 cycle 數看，ONNXim 減 RTL 在 16x16 是 -18～-4，在 32x32 是 +1～+12，不隨矩陣變大而增加。
- 加速比：64x64x64 以上最大誤差 2.4%；全部 9 個案例中有 2 個超過 5%，最大 13.0%。
- 記憶體速度（2 種）與切塊方式（2 種）組合出的 72 次模擬全部通過單次檢查：是；18 個點中有 18 個在 4 種組合下 cycle 數完全相同；運算中途等資料的 cycle 數最大為 0。
- 同一個定義下（見下表），ONNXim 減 RTL 在 16x16 是 +0～+3，在 32x32 是 +16～+19。
- 下面的公式與模擬結果相同的有 72/72。
<!-- /table:summary -->

<!-- table:t1 -->
| 案例 MxKxN | 64x64x64 以上 | 16x16 RTL | ONNXim | 誤差 | 32x32 RTL | ONNXim | 誤差 | 加速比 RTL | ONNXim | 誤差 | 加速比 5% 以內 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16x16x16 | 否 | 81 | 77 | -4.94% | 129 | 141 | +9.30% | 0.628 | 0.546 | -13.0% | **FAIL** |
| 32x32x32 | 否 | 200 | 189 | -5.50% | 145 | 157 | +8.28% | 1.379 | 1.204 | -12.7% | **FAIL** |
| 64x64x64 | 是 | 1097 | 1085 | -1.09% | 376 | 381 | +1.33% | 2.918 | 2.848 | -2.4% | PASS |
| 128x128x128 | 是 | 8265 | 8253 | -0.15% | 2169 | 2173 | +0.18% | 3.811 | 3.798 | -0.3% | PASS |
| 256x64x64 | 是 | 4170 | 4157 | -0.31% | 1145 | 1149 | +0.35% | 3.642 | 3.618 | -0.7% | PASS |
| 64x256x64 | 是 | 4169 | 4157 | -0.29% | 1144 | 1149 | +0.44% | 3.644 | 3.618 | -0.7% | PASS |
| 64x64x256 | 是 | 4169 | 4157 | -0.29% | 1144 | 1149 | +0.44% | 3.644 | 3.618 | -0.7% | PASS |
| 1x256x256 | 否 | 4157 | 4145 | -0.29% | 2140 | 2145 | +0.23% | 1.943 | 1.932 | -0.5% | PASS |
| 128x1024x64 | 是 | 32847 | 32829 | -0.05% | 8316 | 8317 | +0.01% | 3.950 | 3.947 | -0.1% | PASS |
<!-- /table:t1 -->

### 同定義比較

「RTL 同定義」是第一個 preload 指令到最後一次寫 accumulator。它由 P3 的 `T1_ex_busy`（execute controller 忙碌的 cycles）換算：加 9；最後一塊 A 少於 4 列時，每少一列減 1。
<!-- table:monitor -->
RTL monitor 直接量了 8 個點（16x16x16、32x32x32、64x64x64、1x256x256，兩種陣列），8 個 PASS：結果比對正確，而且 T1 與 P3 完全相同。
<!-- /table:monitor -->
換算值與這些直接量測完全相同；其餘案例是用同一條換算推得。

<!-- table:samedef -->
| 案例 MxKxN | 16x16 RTL T1 | RTL 同定義 | ONNXim | 差（cycles） | 32x32 RTL T1 | RTL 同定義 | ONNXim | 差（cycles） | 加速比誤差（對 T1） | 加速比誤差（同定義） |
|---|---|---|---|---|---|---|---|---|---|---|
| 16x16x16 | 81 | 77 | 77 | +0 | 129 | 125 | 141 | +16 | -13.0% | -11.3% |
| 32x32x32 | 200 | 189 | 189 | +0 | 145 | 141 | 157 | +16 | -12.7% | -10.2% |
| 64x64x64 | 1097 | 1085 | 1085 | +0 | 376 | 365 | 381 | +16 | -2.4% | -4.2% |
| 128x128x128 | 8265 | 8253 | 8253 | +0 | 2169 | 2157 | 2173 | +16 | -0.3% | -0.7% |
| 256x64x64 | 4170 | 4157 | 4157 | +0 | 1145 | 1133 | 1149 | +16 | -0.7% | -1.4% |
| 64x256x64 | 4169 | 4157 | 4157 | +0 | 1144 | 1133 | 1149 | +16 | -0.7% | -1.4% |
| 64x64x256 | 4169 | 4157 | 4157 | +0 | 1144 | 1133 | 1149 | +16 | -0.7% | -1.4% |
| 1x256x256 | 4157 | 4142 | 4145 | +3 | 2140 | 2126 | 2145 | +19 | -0.5% | -0.8% |
| 128x1024x64 | 32847 | 32829 | 32829 | +0 | 8316 | 8301 | 8317 | +16 | -0.1% | -0.2% |
<!-- /table:samedef -->

**為什麼小案例的加速比不準。** B 是塊數，r 是最後一塊 A 的列數、至少 4：

| | 公式 | 來源 |
|---|---|---|
| RTL，P3 的 T1 | `B*D + r + 2D + 25` | `arch-explore/README.md` |
| RTL，同定義 | `B*D + r + 2D + 13` | 上表；1x256x256 只寫一列，實際再少 3 |
| ONNXim | `B*D + r + 3D - 3` | `src/SystolicWS.cc`：第一次載入 weight 是 2D-1，資料走過陣列是 2D-2+r，後續每塊間隔 D |

兩邊都把「載入下一塊 weight」和「計算目前這塊」重疊，所以主要項 `B*D` 相同。同定義下兩者差 `D - 16`：16x16 是 0，32x32 是 16。
RTL 的 T1 公式在最小的案例也有 8 cycles 的誤差，所以小案例的實際差距和公式相減不完全相同。

照公式推算到大陣列（**假設**；RTL 公式在 64 與 128 沒有驗證過），ONNXim 會多出：

| | 64x64 | 128x128 |
|---|---|---|
| 對 P3 的 T1（D - 28） | 36 cycles | 100 cycles |
| 對同定義（D - 16） | 48 cycles | 112 cycles |

### 實驗：把第一次載入 weight 改成 D + 15 cycles

只為了確認原因，**沒有用在正式校正**。`patches/experiments/onnxim-weight-load.patch` 只改 `SystolicWS.cc` 一行。

<!-- table:expload -->
| 案例 MxKxN | 校正用的 9 個案例 | 16x16 RTL T1 | 原版 | 修改後 | 32x32 RTL T1 | 原版 | 修改後 | 加速比誤差（原版） | 加速比誤差（修改後） |
|---|---|---|---|---|---|---|---|---|---|
| 16x16x16 | 是 | 81 | 77 | 77 | 129 | 141 | 125 | -13.0% | -1.9% |
| 32x32x32 | 是 | 200 | 189 | 189 | 145 | 157 | 141 | -12.7% | -2.8% |
| 64x64x64 | 是 | 1097 | 1085 | 1085 | 376 | 381 | 365 | -2.4% | +1.9% |
| 128x128x128 | 是 | 8265 | 8253 | 8253 | 2169 | 2173 | 2157 | -0.3% | +0.4% |
| 256x64x64 | 是 | 4170 | 4157 | 4157 | 1145 | 1149 | 1133 | -0.7% | +0.7% |
| 64x256x64 | 是 | 4169 | 4157 | 4157 | 1144 | 1149 | 1133 | -0.7% | +0.7% |
| 64x64x256 | 是 | 4169 | 4157 | 4157 | 1144 | 1149 | 1133 | -0.7% | +0.7% |
| 1x256x256 | 是 | 4157 | 4145 | 4145 | 2140 | 2145 | 2129 | -0.5% | +0.2% |
| 128x1024x64 | 是 | 32847 | 32829 | 32829 | 8316 | 8317 | 8301 | -0.1% | +0.1% |
| 8x256x256 | 否 | 4161 | 4149 | 4149 | 2144 | 2149 | 2133 | -0.5% | +0.2% |
| 16x256x256 | 否 | 4169 | 4157 | 4157 | 2152 | 2157 | 2141 | -0.5% | +0.2% |
| 32x256x256 | 否 | 8265 | 8253 | 8253 | 2168 | 2173 | 2157 | -0.4% | +0.4% |
| 64x256x256 | 否 | 16461 | 16445 | 16445 | 4217 | 4221 | 4205 | -0.2% | +0.2% |
| 96x192x160 | 否 | 11594 | 11581 | 11581 | 3001 | 3005 | 2989 | -0.2% | +0.3% |
<!-- /table:expload -->

<!-- table:exploadsum -->
修改後，校正用的 9 個案例加速比誤差最大 2.8%、T1 誤差最大 5.5%；定常數時沒有看過的 5 個 P3 加測案例，加速比誤差最大 0.4%（原版是 0.5%）。
<!-- /table:exploadsum -->

常數 15 是看了 RTL monitor 的數字之後定的，只在 16x16 與 32x32 成立；64 與 128 仍是假設。所以前 9 個案例變好不能當成獨立驗證；
加測案例沒有參與定常數，但它們都比較大，原版的誤差本來就小。

### 校正沒通過，接下來怎麼辦

**已決定採用 B（`project-plan.md` D10），還沒套用。** 本檔的數字都是套用前的結果；重跑校正通過之前不跑 HBM2 掃描。當時的兩個選項：

| 選項 | 要做的事 | 好處與代價 |
|---|---|---|
| A. 確認 §3.1 的加速比條件只看 64x64x64 以上 | 在 `project-plan.md` 寫明範圍與理由 | 不改模型，現有結果就通過；等於在看到結果後才講清楚條件，要記錄下來。陣列閒置後重新開始時會多算約 D - 16 cycles，decode 的 attention 有很多小矩陣，時間可能偏長（推測，沒有量） |
| B. 正式採用 D + 15 的修改 | 把 patch 移到 `patches/`，由 `setup.sh` 套用，重跑本目錄全部檢查 | 不改條件，9 個案例都通過；代價是 ONNXim 多一處依 RTL 調整的常數，64 與 128 沒有 RTL 可驗證 |

不論選哪一個，跑 ResNet-50 之前都要先修 Conv 的讀取量錯誤並驗證；結論也要註明 ONNXim 沒有模擬 scratchpad bank 衝突與 DMA 指令數上限。

## HBM2 頻寬校正

**尖峰的算法**（ONNXim 每個 DRAM channel 各建一個 ramulator2）：

| 項目 | 值 | 來源 |
|---|---|---|
| channel 寬度 | 128 bit = 2 個 64-bit pseudo channel | `HBM2.cpp`：`HBM2_8Gb` 的 Pch = 2，`channel_width` 預設 64 是 pseudo channel 的寬度 |
| 每次讀取 | 32 bytes（64 bit x burst 4） | `m_internal_prefetch_size = 4`；`dram_req_size` 必須也是 32 |
| tCK | 1000 ps（data rate 2000 MT/s） | timing preset `HBM2_2Gbps` |
| 每個 channel 的上限 | 每個 tCK 32 bytes = 32 GB/s | 每個 pseudo channel 一次讀取佔 `nBL` = 2 個 tCK |
| 1 個 stack | 8 channel x 32 = 256 GB/s | `dram_channels` 8、`dram_freq` 1000 |

**上游的設定不是一個 stack。** `systolic_ws_128x128_c4_simple_noc_tpuv4_half_ramulator2.json` 用 16 個 channel、1200 MHz，尖峰 614 GB/s，等於 2 個 2.4 Gb/s 的 stack。
它的 `HBM2.yaml` 指定 preset `HBM2_2.5Gbps`，這個名稱在 fork 中存在，但內容是 data rate 2400、tCK 833 ps，和 `dram_freq` 1200 一致；名稱寫 2.5，實際是 2.4 Gb/s。
另有 `HBM2_64B`（一次 64 bytes），這裡沒有使用。

<!-- table:bw -->
| 量法 | stack 數 | DMA 寬度（bytes/cycle） | 存取方式 | 尖峰 GB/s | 實測 GB/s | 佔尖峰 | 不超過尖峰 |
|---|---|---|---|---|---|---|---|
| 只測 DRAM 模型 | 1 | — | 連續讀 | 256 | 224.7 | 87.8% | PASS |
| 只測 DRAM 模型 | 1 | — | 連續寫 | 256 | 224.7 | 87.8% | PASS |
| 只測 DRAM 模型 | 1 | — | 隨機讀（32 bytes） | 256 | 70.0 | 27.4% | PASS |
| 只測 DRAM 模型 | 2 | — | 連續讀 | 512 | 449.4 | 87.8% | PASS |
| 只測 DRAM 模型 | 2 | — | 連續寫 | 512 | 449.4 | 87.8% | PASS |
| 只測 DRAM 模型 | 2 | — | 隨機讀（32 bytes） | 512 | 139.9 | 27.3% | PASS |
| 只測 DRAM 模型 | 4 | — | 連續讀 | 1024 | 898.7 | 87.8% | PASS |
| 只測 DRAM 模型 | 4 | — | 連續寫 | 1024 | 898.7 | 87.8% | PASS |
| 只測 DRAM 模型 | 4 | — | 隨機讀（32 bytes） | 1024 | 279.9 | 27.3% | PASS |
| 經過 DMA 與 interconnect | 1 | 256 | 載入 8 MiB weight | 256 | 224.5 | 87.7% | PASS |
| 經過 DMA 與 interconnect | 2 | 512 | 載入 8 MiB weight | 512 | 448.4 | 87.6% | PASS |
| 經過 DMA 與 interconnect | 4 | 1024 | 載入 8 MiB weight | 1024 | 896.5 | 87.6% | PASS |
| 經過 DMA 與 interconnect | 1 | 64 | 載入 8 MiB weight | 256 | 64.0 | 25.0% | PASS |
| 經過 DMA 與 interconnect | 1 | 128 | 載入 8 MiB weight | 256 | 127.9 | 50.0% | PASS |
<!-- /table:bw -->

連續讀取為什麼到不了 100%：

<!-- table:commands -->
- 一個 channel 連續讀 16 MiB 共 597398 cycles，發出 524288 個 RD、32768 個 ACT、32736 個 PRE，合計佔 98.7% 的 cycle。這個模型每個 channel 每個 cycle 只能發一個命令，所以換列會佔掉讀取的時間。
- 每個 ACT 只讀 512 bytes。
- refresh 是 0 次；照 preset 的 `nREFI` 3900 cycles，應該有 153 次。
<!-- /table:commands -->

**主要原因是命令匯流排共用**，用實驗確認：讓 row 命令（ACT、PRE）可以和 column 命令（RD、WR）在同一個 cycle 發出，其他不變，連續讀就達到尖峰。
（`patches/experiments/ramulator2-row-column-bus.patch`，由 `run_experiments.py` 執行，**沒有用在正式結果**。）

<!-- table:expbus -->
| 1 個 stack、連續讀 | 實測 GB/s | 佔尖峰 | 一個 channel 讀 16 MiB 的 cycles | RD | ACT | PRE |
|---|---|---|---|---|---|---|
| 原版：每個 cycle 一個命令 | 224.7 | 87.8% | 597398 | 524288 | 32768 | 32736 |
| 修改：同一個 cycle 可再多發一個 row 命令 | 256.0 | 100.0% | 524326 | 524288 | 32768 | 32736 |
<!-- /table:expbus -->

真實的 HBM2 有分開的 row 與 column 命令介面，可以平行發出。這一點來自 Micron HBM2E white paper 與 Synopsys 的 HBM2 說明文章的**搜尋摘要，沒有取得原文，也沒有查 JEDEC JESD235**；
做最後決定之前要再確認。旁證是 ramulator2 的 `HBM2.cpp` 有「2-cycle ACT command (for row commands)」的註解。

- 「每個 ACT 512 bytes」來自 preset：容量用 DQ 128 計算，位址卻用 64 bit 計算，所以只用到一半容量，一列也只有一半。
  改成 1 KB 讓換列次數減半，頻寬只多約 1 個百分點。

<!-- table:variant -->
| 改動（1 個 stack、連續讀） | 實測 GB/s | 佔尖峰 |
|---|---|---|
| 一列改成 1 KB（`dq: 64`、`column: 128`） | 227.6 | 88.9% |
| 位址對應改成 `M2NDP` | 227.6 | 88.9% |
<!-- /table:variant -->

- 沒有 refresh 的原因：`AllBank` refresh 依 `rank` 的數量發出，而 HBM2 模型沒有 `rank` 這一層。preset 的 tRFC 是 350 ns、tREFI 是 3900 cycles，
  tCK 是 1 ns，所以 refresh 約佔 9% 的時間（350 ÷ 3900，**這是估算，沒有模擬**）。
- 兩個簡化的方向相反：只看命令匯流排，88% 偏低；只看 refresh，88% 偏高。不能只扣其中一項，所以這裡不給「真實 HBM2 的效率」。

## negative test

每一項都用正式流程的同一組檢查，期望值不變，只改設定、模型或 log。

<!-- table:negative -->
| 植入的錯誤 | 預期 | 檢查結果 | 檢查回報的原因 |
|---|---|---|---|
| （對照組）16x16、1 個 stack、INT8 | PASS | PASS | — |
| （對照組）DRAM 1 個 stack | PASS | PASS | — |
| 頻寬：1 個 stack 設成 16 個 channel（整體模擬） | FAIL | FAIL | DRAM 尖峰 512 GB/s，應為 256 |
| 頻寬：1 個 stack 設成 16 個 channel（只測 DRAM） | FAIL | FAIL | 設定檔換算的尖峰 512.0 GB/s，應為 256；實測 449.4 GB/s 超過尖峰 256 |
| 頻寬：dram_freq 設成 2000 MHz | FAIL | FAIL | 設定檔換算的尖峰 512.0 GB/s，應為 256；dram_freq 2000 MHz（500 ps）與 timing preset 的 tCK 1000 ps 不一致；實測 449.4 GB/s 超過尖峰 256 |
| 頻寬：dram_freq 1200 MHz 配 2 Gb/s 的 timing preset | FAIL | FAIL | 設定檔換算的尖峰 307.3 GB/s，應為 256；dram_freq 1200 MHz（833 ps）與 timing preset 的 tCK 1000 ps 不一致；實測 269.7 GB/s 超過尖峰 256 |
| 頻寬：channel 只設 4 個 | FAIL | FAIL | 設定檔換算的尖峰 128.0 GB/s，應為 256 |
| 頻寬：YAML 指定不存在的 timing preset | FAIL | FAIL | DRAM 模型沒有跑完 |
| 頻寬：YAML 用 2.4 Gb/s 的 preset，dram_freq 仍是 1000（整體模擬） | FAIL | FAIL | dram_freq 1000 MHz（1000 ps）與 timing preset 的 tCK 833 ps 不一致 |
| 頻寬：dram_freq 設成 500 MHz（整體模擬） | FAIL | FAIL | dram_freq 500 MHz（2000 ps）與 timing preset 的 tCK 1000 ps 不一致；DRAM 尖峰 128 GB/s，應為 256 |
| DMA：應為 256 bytes/cycle，設成 32 | FAIL | FAIL | DMA 寬度 32 bytes/cycle，應為 256 |
| 容量：scratchpad 應為 256 KiB，設成 64 | FAIL | FAIL | scratchpad／accumulator 是 64／64 KiB，應為 256／64 |
| 容量：accumulator 應為 64 KiB，設成 16 | FAIL | FAIL | scratchpad／accumulator 是 256／16 KiB，應為 256／64 |
| 陣列：要 16x16，設成 32x32 | FAIL | FAIL | 陣列尖峰 2048 GFLOPS，應為 512；運算塊數 64，應為 512；讀寫 65536／16384 bytes，應為 65536／32768；總時間小於 MAC 數 ÷ 每 cycle MAC 數；T1 誤差 -74% |
| 陣列：要 32x32，設成 16x16 | FAIL | FAIL | 陣列尖峰 512 GFLOPS，應為 2048；運算塊數 512，應為 64；讀寫 65536／32768 bytes，應為 65536／16384；T1 誤差 280% |
| 陣列：寬 32、高 16 | FAIL | FAIL | 結束碼 -6；assert 失敗；沒有正常結束的訊息 |
| precision：INT8 設成 2 bytes | FAIL | FAIL | 讀寫 131072／32768 bytes，應為 65536／32768 |
| 模型：跑成 64x64x64 | FAIL | FAIL | MAC 數 262144，應為 2097152；運算塊數 64，應為 512；讀寫 8192／8192 bytes，應為 65536／32768；T1 誤差 -87% |
| 模型：ONNXim 不認得的運算（它只印警告） | FAIL | FAIL | 有不認得的運算，被當成空運算 |
| log：總時間改成比 MAC 下限少 1 cycle | FAIL | FAIL | 總時間小於 MAC 數 ÷ 每 cycle MAC 數 |
| log：32x32 的總時間改成比搬運下限少 1 cycle（同時低於 MAC 下限） | FAIL | FAIL | 總時間小於 MAC 數 ÷ 每 cycle MAC 數；總時間小於搬運量 ÷ 尖峰頻寬 |
<!-- /table:negative -->

DMA 寬度沒有印在 ONNXim 的 log，檢查的是實際送進去的設定。「channel 只設 4 個」只有設定檢查抓得到：頻寬設得太低時，實測值當然不會超過尖峰。

## 設定欄位的實際意義

| 欄位 | 意義 |
|---|---|
| `precision` | 每個元素的 bytes，權重、activation、輸出都用它。INT8 是 1。accumulator 以每個元素 4 bytes 決定切塊，但寫出 DRAM 時用 `precision` |
| `dram_req_size` | 每個 DRAM 要求的 bytes。ramulator2 HBM2 必須是 32，程式不會檢查和 DRAM 模型是否一致 |
| `dram_freq` | DRAM 模型的時脈（MHz）。必須等於 timing preset 的 1/tCK；設錯不會報錯，只會讓頻寬等比例變錯 |
| `dram_channels` | channel 數，每個 128 bit。位址以 32 bytes 為單位用 hash 分散到各 channel |
| `dram_nbl` | 只影響印出的理論頻寬，用 1 |
| `icnt_injection_ports_per_core` | 每個 core 每個 interconnect cycle 最多送出、收回幾個要求。DMA 寬度 = 這個值 x 32 bytes（`icnt_freq` 與 core 同為 1 GHz 時） |
| `spad_size`、`accum_spad_size` | KiB，分成兩半輪流使用，一塊最多用一半 |
| `sram_width` | 沒有作用 |

**切塊**：沒有 `.mapping` 檔時用 Gemmini 的規則。先由 accumulator 決定 M、N 方向的塊大小，再由 scratchpad 決定 K。
每一塊先載入 A 與 B，再計算；同時最多兩塊，所以「計算這塊」與「載入下一塊」重疊。

**cycle 數**：`Simulation Finished at <n> cycle` 是整個模擬，含載入與寫出。`Layer <名稱> finish at` 是每層結束的時間。
patch 加的 `[OPENNPU]` 行提供運算時間戳記、MAC 數、DRAM 讀寫 bytes。

**從 log 認錯誤**：不能只看結束碼。`lib.py` 的 `log_errors()` 與 `check_run()` 會檢查：

- `[error]` 訊息、assert 失敗、沒有 `Simulation Finished`。
- `returned dummy operator`：ONNXim 遇到不認得的運算只印警告，以空運算帶過，結束碼仍是 0。
- log 印出的陣列尖峰與 DRAM 尖峰、scratchpad 與 accumulator 容量；DMA 寬度；`dram_freq` 與 timing preset 的 tCK 是否一致。
- MAC 數、運算塊數、讀寫 bytes 是否等於獨立算出的值（讀寫 bytes 依 log 印出的切塊推算，所以要靠上一項確認容量正確），以及物理下限。

`HBM2-CH_0: avg BW utilization` 不要使用：它是整數百分比，只印第 0 個 channel，而且用 32-bit 整數相乘，一個 channel 超過約 2,100 萬次要求就會溢位。

## 限制

- **Conv 的 weight 讀取量少算。** `ConvWS.cc` 的 `make_weight_address()` 在 `NHWC` layout 只用到 `M / core_width`，同一組的輸出 channel 全部對到同一段位址，被合併成一次讀取。
  修正前，ONNXim 的 Conv 結果不能用來討論頻寬。1x1 kernel、256 → 256 channel 的實測：

<!-- table:conv -->
| 陣列 | 應讀 weight bytes | 實際讀 | 比例 |
|---|---|---|---|
| 16x16 | 65536 | 8192 | 0.1250 |
| 32x32 | 65536 | 2048 | 0.0312 |
| 64x64 | 65536 | 1024 | 0.0156 |
| 128x128 | 65536 | 512 | 0.0078 |
<!-- /table:conv -->

- **沒有模擬 P3 發現的兩個瓶頸**：scratchpad bank 每個 cycle 只能讀或寫一列（`Sram.cc` 沒有 port 限制），以及同時處理的 DMA 指令數上限。ONNXim 的端到端時間因此偏樂觀。
- 陣列邊長小於 32 且 INT8 時，每塊輸出一列不到 32 bytes，但仍寫一個 32-byte 要求，所以 16x16 的寫出量是實際的兩倍。
- interconnect 的 `simple` 模型沒有佇列上限。
- 只校正了單一 MatMul。LLM 的其他運算（softmax、LayerNorm 等向量運算）與多核心沒有對照過 RTL。
- 運算校正只有 16x16 與 32x32；64x64 與 128x128 沒有 RTL 可比。
- HBM2 的 timing 在 ramulator2 原始碼中標註「需要更多來源」，延遲的可信度有限。

## 版本與修改

| 元件 | 版本 |
|---|---|
| ONNXim（MIT） | `8599bee46b311fb267ac34b0677ad7db3d8a8ccd` |
| extern/booksim | `1d69c9d9db190d130087471b373d12ed4605bf6e` |
| extern/onnx | `f7ee1ac60d06abe8e26c9b6bbe1e3db5286b614b` |
| extern/protobuf | `0dab03ba7bc438d7ba3eac2b2c1eb39ed520f928`（3.18.1） |
| extern/ramulator2 | `0d063011281a112da29e67cbd708308dd05e7e64` |
| extern/torch2timeloop | `1e36aa55072a7762579146aea19443ac5d782398`，用不到，沒有下載 |
| boost / nlohmann_json / robin-hood-hashing / spdlog | 1.79.0 / 3.11.2 / 3.11.5 / 1.11.0，和上游 `conanfile.txt` 相同；前三個檢查 SHA-256，spdlog 檢查 commit |
| yaml-cpp / argparse | 0.7.0（`0579ae3d9760`）/ 2.9（`997da9255618`），與 spdlog 1.11.0（`ad0e89cbfb4d`）一樣由 ramulator2 的 CMake 依 git tag 下載；`setup.sh` 檢查 commit |
| 編譯器 | Apple clang 21.0.0，CMake 4.2.3，Ninja 1.13.2 |
| Python 套件 | `requirements.lock.txt`（只用來寫 ONNX 檔） |

| patch | 內容 | 原因 |
|---|---|---|
| `onnxim-0001-log-and-tools.patch` | 印出運算時間戳記、MAC 數、DRAM bytes；讓 CMake 可以加入 `bw_test` | 上游沒有印出這些數字。`check_log_patch.py` 確認加上前後總 cycle 數相同 |
| `booksim-0001-clang.patch` | 前置宣告改寫法、補 `#include <sstream>` | Apple clang 不接受原本的寫法；不影響行為 |
| `ramulator2-0001-clang.patch` | 補 `template` 關鍵字 | 同上 |

`patches/experiments/` 的兩個 patch 只給 `run_experiments.py` 使用，跑完就還原，不屬於正式版本。

編譯時保留 `assert`（不加 `-DNDEBUG`），不合理的設定會直接停止。

`check_log_patch.py` 也會跑上游的 ResNet-18 範例，能正常結束；但因為上面的 Conv 問題，它的時間不可引用。
