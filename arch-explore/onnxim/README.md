# ONNXim：HBM2 模擬（P4b）

ONNXim 是 cycle 等級的 NPU 模擬器，內含 HBM2 模型。這裡先對照 P3 的 Gemmini RTL 與 HBM2 規格做校正，再跑 Llama 3 8B 與 ResNet-50，檢查 P4a 用公式做的預測（`../bandwidth/`）。

校正的門檻（T1 誤差 10%、加速比誤差 5%）在看到結果之前就寫在 `project-plan.md` §3.1。加速比要「9 個 WS 案例全部」通過，則是第一次校正有兩個小案例沒過之後，才由 D10 寫明的；方向是從嚴，沒有放寬。

## 結論

### LLM 和 ResNet-50 對硬體的要求有何不同

都是 1 個陣列、NPU 1 GHz（假設值）、INT8。兩邊的細節與限制見後面各節。

> **P5a 用 RTL 對照後（2026-12-25）：** 矩陣乘法只算運算的時間，在 64x64、128x128 也通過相同的條件，所以 LLM 的結論不變。
> 卷積則不同：Gemmini 陣列內同時進行的運算指令有上限，ONNXim 沒有模擬，所以 ResNet-50 的時間只適用於沒有這個上限的硬體。受影響的敘述已在下面更正，依據見 [`../rtl-scale/README.md`](../rtl-scale/README.md)。
> HBM2 的端到端時間、attention 與 softmax 在任何大小都仍沒有 RTL 可以對照。

<!-- table:crossconclusion -->
- **陣列大小：差很多。** 64x64 換成 128x128，prefill 快 3.7 倍，ResNet-50 快 1.54～2.31 倍，decode 快約 2.0 倍；PE 增加 4 倍，只有 prefill 接近用滿。原因不同：decode 卡在陣列每個 cycle 只能收一列 weight，ResNet-50 卡在有些層的矩陣比陣列小，以及卷積的算法。LLM 的倍數來自矩陣乘法，P5a 的 RTL 已確認它的運算時間；ResNet-50 的倍數不適用於現有的 Gemmini（只算運算約 2.09 倍，P5a）。
- **DMA：結論相同。** 128x128 用 DMA 64 時，LLM 慢約 101%，ResNet-50 慢 39%～86%。DMA 128 時 decode batch 32 慢 14%、ResNet-50（攤平）慢 12%，所以 128x128 建議 256。
- **scratchpad：1 MiB 用 ONNXim 內建的做法就夠；256 KiB 要靠軟體。** 256 KiB 用內建的切塊，時間是基準的 1.7～2.8 倍；容量不變，換切塊並把 weight 依切塊連續存放，是 1.00～1.11 倍。所以這裡**不能證明硬體至少需要 1 MiB**。2048 tokens 的 prefill 也一樣：1 MiB 用內建的切塊是 3.44 倍，換切塊後是 1.00 倍。但 ONNXim 沒有模擬 scratchpad bank 衝突（同一個 bank 不能同時讀寫），所以**也不能證明 256 KiB 在真實硬體上夠用**。
- **accumulator：512 KiB 就夠。** 512 KiB 和 1 MiB 相差 2.3% 以內；256 KiB 時 prefill 慢 17%，ResNet-50（攤平）慢 14%，decode 幾乎不變。換切塊後，prefill 是基準的 0.98 倍，不再變慢；ResNet-50（攤平）仍慢 7%。
- **HBM2 stack：都是一個就夠。** 加到 2 個並加寬 DMA，LLM 快不到 3%，ResNet-50 快 4%～10%，因為層多而短，每層開頭都在等資料。
- **如果硬體同時要跑兩者：** 只看這份模擬，128x128 配 DMA 256、scratchpad 1 MiB、accumulator 512 KiB、一個 HBM2 stack 是合理的起點：這個組合的時間是表中基準的 0.99～1.02 倍；2048 tokens 的 prefill 要換切塊，是 1.02 倍。**對 LLM 這個起點仍成立；對 ResNet-50 還不能確定**：卷積除了要能攤平 kernel，還要讓陣列同時進行足夠多的運算指令，或一個指令多算幾列，否則輸出寬 14 以下的 3x3 層在 128x128 大部分時間空著（P5a）。怎麼做由 P4d 比較。DMA、stack 與容量的建議不受影響，因為 Gemmini 的運算比攤平 kernel 時慢，所需頻寬不會更高（推論，沒有模擬）。這些數字沒有算 scratchpad bank 衝突，weight 要分散放在多個 bank（P4a 結論 6）。面積、功耗與時脈都沒有評估。
<!-- /table:crossconclusion -->

128x128；DMA 以後的欄位是「時間 ÷ 基準」，基準是 1 個 HBM2 stack、DMA 256、scratchpad 8 MiB、accumulator 1 MiB：

<!-- table:compare -->
| 工作負載 | 64x64 換成 128x128 快幾倍 | PE 利用率 | 用到的 HBM2 尖峰頻寬 | DMA 128 | DMA 64 | DMA 16 | 2 個 stack、DMA 512 | scratchpad 1 MiB | scratchpad 256 KiB | 同左，換切塊且 weight 連續存放 | accumulator 512 KiB | accumulator 256 KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM decode，batch 1 | 2.00 | 1% | 50% | 1.01 | 2.00 | 7.94 | 1.00 | 1.00 | 1.85 | 1.00 | 1.00 | 1.00 |
| LLM decode，batch 32 | 1.97 | 15% | 48% | 1.14 | 1.97 | 7.74 | 0.97 | 1.02 | 1.73 | 1.08 | 1.00 | 1.00 |
| LLM prefill，512 tokens | 3.74 | 90% | 49% | 1.04 | 2.01 | 7.83 | 0.99 | 1.00 | 2.56 | 1.01 | 0.99 | 1.17 |
| ResNet-50，逐一載入 kernel 位置 | 1.54 | 22% | 19% | 1.06 | 1.39 | 3.57 | 0.96 | 1.02 | 2.80 | 1.11 | 1.01 | 1.06 |
| ResNet-50，攤平 kernel | 2.31 | 49% | 43% | 1.12 | 1.86 | 6.89 | 0.91 | 1.01 | 1.94 | 1.01 | 1.02 | 1.14 |
<!-- /table:compare -->

### Llama 3 8B

基準是 1 個 HBM2 stack、1 個陣列、NPU 1 GHz（假設值）、DMA 256 bytes/cycle、scratchpad 8 MiB、accumulator 1 MiB、INT8。
矩陣乘法的運算時間在四種陣列都對照過 RTL（P5a），端到端時間沒有。decode 的絕對時間偏樂觀；prefill 兩個方向的誤差都有，見「LLM：限制」。

<!-- table:llmconclusion -->
1. **decode 每加大一級陣列只快約 2 倍：預測正確。** batch 1 是 2.01、1.99、2.00 倍；batch 32 是 3.32、2.07、1.97 倍，第一級較大是因為 32 列在 16x16 要分兩塊算，P4a 也預測到了。128x128 在 batch 1、8、32 時每秒合計 16.5、114、306 個 token。
2. **一個 HBM2 stack 夠一個 128x128 陣列使用：正確。** 加到 2 個 stack、DMA 同時加寬到 512，decode batch 1 快 0.4%，batch 32 快 2.7%，prefill（512 tokens）快 1.3%。accumulator 由 1 MiB 縮到 512 KiB 也夠（prefill 512 tokens 與 decode 和 1 MiB 相差 1.2% 以內，2048 tokens 慢 0.6%）。縮到 256 KiB 時，內建的切塊會讓 prefill 頻寬不夠用，慢 17%，加到 2 個 stack 可快 19.5%；但不加 stack、只換切塊，時間就是基準的 0.98 倍，所以這不是需要第二個 stack 的證據。P4a 說過 accumulator 只有 256 KiB 時搬運量會變多，但沒有預測到頻寬會不夠。
3. **DMA 16 bytes/cycle 時加大陣列沒有好處：decode 正確，prefill 要到 64x64 以上才成立。** decode batch 1 四種陣列都是每秒 2.04～2.08 個 token；batch 32 從 32x32 起不再變快。prefill（512 tokens）由 16x16 到 32x32、64x64 仍快 3.84、1.92 倍，到 128x128 才停（1.02 倍）。用 P4a 的公式在 512 tokens 重算，128x128 還能再快 1.53 倍（事先寫下的預測只有 2048 tokens，是 2.34 倍），**模擬沒有看到**，因為搬運量比 P4a 估的多（見第 5 點）。
4. **最先卡住的因素（128x128）：** decode 是陣列每個 cycle 只能收下一列 weight；DMA 比 128 窄時換成 DMA；都夠寬之後，加 stack 幾乎沒有用。prefill 是 PE 數量；DMA 64 時慢 101%。
5. **P4a 低估了 prefill 的搬運量。** 128x128、2048 tokens 時 ONNXim 搬 125 GB，P4a 是 26 GB，因為 ONNXim 每一塊都重讀 activation 與 weight。所以 128x128 的 prefill 需要約 128 bytes/cycle 的 DMA，不是 P4a 說的 32～64。**這和切塊方式有關，不是硬體的限制**：prefill（512 tokens）配 DMA 64，內建切塊比 DMA 256 慢 101%，換成搜尋的切塊慢 54%，有改善但還沒有接近 P4a。
6. **P4a 漏掉 softmax，影響多大取決於向量單元的寬度。** 128x128、2048 tokens 的 prefill，attention 佔 15%，其中 44% 的時間只有向量單元在工作；整體比 P4a 的上限慢 1.9%。寬度是假設值，上游的 128x128 設定是 4 倍或 16 倍寬：加寬 4 倍快 6.0%，16 倍快 7.6%，兩種都落在 P4a 的上下限內。
7. **scratchpad 256 KiB 變慢，主因是怎麼切塊、weight 怎麼存放，不是容量放不下。** 用 ONNXim 內建的做法，decode batch 1、batch 32、prefill（512 tokens）的時間是基準的 1.85、1.73、2.56 倍，512 KiB 是 1.14、1.22、1.20 倍，1 MiB 以上和基準相差 2.4% 以內。容量不變，把 weight 改成依切塊連續存放，並換成搜尋的切塊，256 KiB 是 1.00、1.08、1.01 倍。所以 P4a 說 scratchpad 對 decode 幾乎沒有影響，**這裡沒有推翻它**，但前提是軟體要這樣存放 weight。
   - **只換切塊不一定變快**：weight 維持 ONNXim 的一列一列存放時，第一版搜尋只求搬運量最少，decode 在 512 KiB 反而比內建規則慢 40.9%（batch 1）與 12.8%（batch 32），因為每列只連續讀 256 bytes，DRAM 的讀取速度掉到約 68 bytes/cycle；同一組切塊只要把 weight 連續存放，就是基準的 1.00 與 1.04 倍。
   - 2048 tokens 的 prefill 在 1 MiB 要 3,657.0 ms，因為一半的 scratchpad 放不下一個 head 的 KV 時，內建規則一次只算一個 query；只換切塊就是 1,068.6 ms，和 8 MiB 的 1,064.5 ms 幾乎相同。
8. **第一次載入 weight 的 D + 15 不影響結論，P5a 的 RTL 也證實它在 64x64、128x128 成立**：改回 2D - 1，64x64 與 128x128 的時間最多差 1.4%。
<!-- /table:llmconclusion -->

<!-- table:llmcount -->
113 點都通過檢查。和 P4a 的上下限比：94 點在範圍內，19 點比上限慢，0 點比下限快。
<!-- /table:llmcount -->

### ResNet-50

224x224、batch 1，基準設定和 LLM 相同。每一點都跑兩種卷積算法（見「ResNet-50：卷積的兩種算法」），兩種的 DRAM 讀寫量完全相同：
「逐一載入 kernel 位置」是 ONNXim 原本的做法，「攤平 kernel」和 P4a 的假設相同。

<!-- table:resconclusion -->
1. **128x128 對 ResNet-50 有沒有用，取決於硬體怎麼算卷積。** kernel 的每個位置各載入一次 weight 時，64x64 換成 128x128 只快 1.54 倍，因為第一層（7x7、只有 3 個輸入 channel）就佔 54% 的時間，而且 64x64 以上不再變快。能把 kernel 攤平填滿陣列時是 2.31 倍，一張 0.51 ms，不攤平要 1.14 ms。**這兩個時間都假設陣列能同時進行足夠多的運算指令，Gemmini 目前不行**：照上游 ResNet-50 程式的做法（stride 1 的 1x1 用矩陣乘法，3x3 與 7x7 用 LoopConv），只算運算在 128x128 約 0.88 ms，在兩種算法（1.03、0.40 ms）之間；64x64 約 1.84 ms，比兩種（1.67、1.09 ms）都慢。64x64 換成 128x128 約快 2.09 倍，不攤平與攤平是 1.62、2.73 倍；卷積全部交給 LoopConv 時是 1.06 ms、1.96 倍。Gemmini 的數字都是用 RTL 校正過的公式，沒有用 RTL 跑過整個模型。這裡原本低估了 Gemmini 在 128x128 的運算時間（0.57 ms），所以高估了加速比（2.44 倍），由 P5a 的 RTL 更正（`../rtl-scale/README.md`）。16x16 與 32x32 時兩種算法只差 12% 與 27%。
2. **P4a 說 64x64 換成 128x128 只快 2.7 倍（上限算 2.39 倍）：攤平 kernel 時大致正確**，模擬是 2.31 倍；不攤平時高估，只有 1.54 倍。
3. **一個 HBM2 stack 夠一個 128x128：對，但 ResNet-50 比 LLM 更能利用多的頻寬。** 攤平 kernel 時平均只用尖峰的 43%，加到 2 個 stack、DMA 512 仍快 10%（不攤平是 4%），因為有 54 層，每層開頭都要等資料，等待時間佔 18%。
4. **P4a 說 128x128 只要 DMA 64：在 ONNXim 每層都把 activation 寫回 DRAM 的做法下不夠。** 攤平 kernel 時 DMA 64 慢 86%、DMA 128 慢 12%。原因是 P4a 假設 activation 留在 scratchpad，只搬 25.5 MB；ONNXim 每層都寫回 DRAM 再讀回來，搬 56.2 MB。P4a 的 64 也寫明是沒有餘裕的最低需求。軟體把 activation 留在晶片內時可以接近 P4a，這裡沒有模擬。
5. **scratchpad 256 KiB 變慢多少，取決於怎麼切塊，不是容量放不下。** 用 ONNXim 內建的規則，時間是基準的 1.94 倍（攤平）與 2.80 倍（不攤平）；容量不變、只換成搜尋出來的切塊，是 1.01 與 1.11 倍（基準也換切塊時是 1.04 與 1.12 倍）。所以 P4a 說 256 KiB 的下限不受影響，**這裡沒有推翻它**。4 MiB 以上再加大沒有好處，這點也和 P4a 相同，但 ONNXim 看不到把 activation 留在 scratchpad 的好處。
6. **P4a 的「下限」對卷積不是真正的下限**：攤平 kernel 時有 10 點比它快，最多快 8.0%。P4a 把輸出像素數補成陣列邊長的倍數，ONNXim 的卷積沒有補。所有點都通過物理下限的檢查。
7. **絕對時間的可信度比 LLM 低。** 兩種卷積算法都沒有對應的 RTL；P5a 量的是 Gemmini 的 LoopConv，算法不同（第 1 點）。在 ONNXim 裡改成每個運算指令只算一列輸出，會慢 4%～21%，64x64 到 128x128 的加速比變成 2.35（攤平）與 1.61（不攤平），但**這個實驗沒有算同時進行的指令數上限**，所以不能代表 Gemmini。第一次載入 weight 改回 2D - 1 最多差 3.0%，比 LLM 大，因為層數多、常重新開始。
<!-- /table:resconclusion -->

<!-- table:rescount -->
- 逐一載入 kernel 位置：30 點，0 點在 P4a 的上下限內，30 點比上限慢，0 點比下限快。
- 攤平 kernel：30 點，15 點在 P4a 的上下限內，5 點比上限慢，10 點比下限快。
<!-- /table:rescount -->

### 校正

1. **修正兩個地方之後，校正全部通過。**

<!-- table:conditions -->
| 條件 | 結果 |
|---|---|
| 只算運算，64x64x64 以上的案例 cycle 數誤差 10% 以內 | PASS |
| 加速比誤差 5% 以內，9 個案例全部 | PASS |
| 同上，只看 64x64x64 以上的 6 個案例 | PASS |
| HBM2 連續讀取不超過尖峰（1、2、4 個 stack） | PASS |
| 單層 Conv 的讀寫量、涵蓋範圍與 MAC 數（188 個設定） | PASS |
| negative test：31 個植入的錯誤都抓得到，7 個對照組都 PASS | PASS |
<!-- /table:conditions -->

   通過條件沒有放寬：加速比仍是 9 個案例全部要在 5% 以內（`project-plan.md` D10）。
2. **修正一：第一次載入 weight 由 2D - 1 改成 D + 15 cycles**（`patches/onnxim-0002-weight-load.patch`）。
   上游的算法比 RTL 多 D - 16 cycles，修正前最小的兩個案例加速比差約 13%，其中 10～11 個百分點來自這裡，其餘來自 RTL 的 T1 多含 CPU 發指令與 fence 的時間。
   **這個常數是看了 16x16、32x32 的 RTL 才定的，所以這 9 個案例通過不是獨立驗證。** 後來 P5a 量了 64x64、128x128，沒有再調整，都剛好是 D + 15，見「第一次載入 weight 的時間」。
3. **這個 HBM2 模型連續讀取可達約 225 GB/s，是尖峰 256 GB/s 的 88%**，2 與 4 個 stack 等比例增加。
   真實的 HBM2 可能更高，也可能更低，**沒有驗證**：模型沒有執行 refresh，會偏高；row 與 column 命令共用一個匯流排，會偏低。
4. **修正二：Conv 的讀寫位址**（`patches/onnxim-0003-conv-addresses.patch`）。上游的 weight 讀取量在 128x128 只有應有的 0.8%；
   另外還有三個錯：stride 2 的 3x3 與 7x7 會漏讀 activation、切塊後讀錯列、切塊大小不是陣列邊長的倍數時多寫輸出。
   修正後的讀寫量與獨立計算完全相同，MatMul 的結果逐 byte 不變。見「Conv 的讀寫量」。
   **ONNXim 的兩種卷積算法沒有對應的 RTL**；P5a 量的是 Gemmini 的 LoopConv，做法不同，在 64x64、128x128 上輸出寬 28 以下的層也更慢。ONNXim 對 kernel 的算法也和 P4a 不同，128x128 的 ResNet-50 運算 cycles 差約 2.3 倍，所以 ResNet-50 兩種算法都跑。
5. ONNXim 可以在 macOS arm64 原生編譯與執行，不需要 VM 或 conan。

## 使用方式

```sh
cd arch-explore/onnxim
./setup.sh                                   # 下載、套用 patches、編譯，約 2～3 分鐘，只寫入 .work/onnxim
PY=../../.work/onnxim/venv/bin/python
$PY rtl_monitor/run_monitor.py               # rtl_monitor.csv，約 15 分鐘；需要 P3 的 .work/gemmini。平常不必重跑
$PY run_calibration.py                       # calibration.csv、calibration_detail.csv
$PY run_bandwidth.py                         # bandwidth.csv、dram_commands.csv，約 30 秒
$PY run_negative.py                          # negative_tests.csv
$PY run_llm.py                               # LLM：results.csv、llm_ops.csv、llm_scaling.csv、llm_sensitivity.csv、llm_tiling.csv，全部重跑約 2 小時；跑過的會沿用
$PY run_llm_negative.py                      # llm_negative.csv，約 2 分鐘（會重編 Simulator）；先跑過 run_llm.py
$PY check_resnet50_model.py                  # resnet50_model.csv：模型形狀和 P4a、公開的 ONNX 檔核對；第一次會下載 51 MB
$PY run_resnet50.py                          # ResNet-50：results.csv、resnet50_ops.csv、resnet50_sensitivity.csv、resnet50_tiling.csv，約 4 分鐘；跑過的會沿用
$PY run_resnet50_negative.py                 # resnet50_negative.csv，約 1 分鐘（會重編 Simulator）；先跑過上面兩個
python3 check_results.py                     # 只檢查 LLM 與 ResNet-50 的 CSV，不必有 ONNXim
$PY check_log_patch.py                       # 確認加 log 的 patches 不改變計時（會重編兩次 Simulator）
$PY check_conv_bytes.py                      # conv_bytes.csv、conv_model.csv、conv_negative.csv：Conv 的讀寫量，約 1～2 分鐘
$PY run_experiments.py                       # exp_*.csv：載入時間修改前後的比較、命令匯流排的實驗，約 1 分鐘
$PY gen_configs.py --check                   # configs/ 與腳本一致
$PY report.py                                # 由 CSV 更新本檔的表格；--check 只檢查
```

| 檔案 | 用途 |
|---|---|
| `lib.py` | 產生設定與模型、執行模擬、讀 log、單次模擬的檢查 |
| `gen_configs.py`、`configs/*.json` | ONNXim 設定。檔名規則見 `docs/data-structures.md` §5.2；accumulator 不是 64 KiB 時才寫在檔名裡 |
| `configs/ramulator2_configs/HBM2_2Gbps.yaml` | HBM2 2 Gb/s 的 DRAM 設定 |
| `rtl_monitor/` | 接在 P3 Gemmini RTL 上的 monitor 與執行腳本 |
| `tiling.py` | 重算 ONNXim 內建的切塊規則（每次模擬都和 log 核對）；搜尋較好的切塊，只給敏感度實驗用 |
| `llm.py`、`run_llm.py`、`run_llm_negative.py` | LLM 的工作負載與檢查、掃描、negative test |
| `resnet.py`、`check_resnet50_model.py`、`run_resnet50.py`、`run_resnet50_negative.py` | ResNet-50 的模型、設定與檢查、模型形狀核對、掃描、negative test |
| `results.py`、`check_results.py`、`results.csv` | 正式結果的欄位與寫檔、檢查 |
| `report.py`、`report_llm.py`、`report_resnet50.py` | 由 CSV 產生本檔的表格 |
| `run_experiments.py` | 重現載入時間「修改前」的數字；找原因用的實驗 |
| `check_conv_bytes.py` | Conv 的 checker 與 negative test；也確認 MatMul 不受影響 |
| `tools/bw_test.cc` | 只測 DRAM 模型頻寬的程式 |
| `cmake/conanbuildinfo.cmake` | 取代 conan |
| `patches/*.patch` | 對上游的修改，由 `setup.sh` 依編號套用 |
| `patches/experiments/`、`patches/negative/` | 實驗用、negative test 用；`setup.sh` 不會套用 |

`check_log_patch.py`、`check_conv_bytes.py`、`run_negative.py`、`run_llm_negative.py`、`run_resnet50_negative.py`、`run_experiments.py` 會暫時換掉 patch 重編，結束時還原，**不要同時執行**，也不要和正式模擬同時執行。
`run_llm.py`、`run_resnet50.py` 開頭也會編敏感度用的 Simulator（patch 沒變時不重編），所以這兩支也要一支跑完再跑另一支。
中途被強制中斷時，重跑 `setup.sh` 會恢復正式的原始碼。
之後要比較「修改前」的載入時間，用 `lib.before_load_fix()` 取得 Simulator，再傳給 `run_sim(simulator=...)`。

## LLM：結果

單位：時間是整個模型（32 層加輸出層）。prefill 是整個 prompt，decode 是走一步，每個序列各產生一個 token，已有 2048 tokens。
每秒 token 數是所有序列合計。P4a 的上下限都用相同的 accumulator 容量與 prompt 長度，以 `../bandwidth/model.py` 重算；`../bandwidth/` 的檔案沒有修改。

### 陣列大小

1 個 stack、DMA 256、scratchpad 8 MiB、accumulator 1 MiB：

<!-- table:llmbase -->
| 工作負載 | 陣列 | 時間（ms） | 每秒 token 數 | 比前一個陣列快幾倍 | P4a 的下限～上限（ms） | 模擬 ÷ P4a 下限 | 和 P4a 相比 | 用到的 HBM2 尖峰頻寬 | PE 利用率 |
|---|---|---|---|---|---|---|---|---|---|
| decode，batch 1 | 16x16 | 484.2 | 2.1 | — | 477.5～507.4 | 1.01 | 範圍內 | 6% | 6% |
| decode，batch 1 | 32x32 | 240.9 | 4.2 | 2.01 | 238.8～268.7 | 1.01 | 範圍內 | 12% | 3% |
| decode，batch 1 | 64x64 | 120.8 | 8.3 | 1.99 | 119.5～149.4 | 1.01 | 範圍內 | 25% | 2% |
| decode，batch 1 | 128x128 | 60.5 | 16.5 | 2.00 | 60.0～89.8 | 1.01 | 範圍內 | 50% | 1% |
| decode，batch 8 | 16x16 | 590.0 | 13.6 | — | 536.9～570.5 | 1.10 | **比上限慢 3.4%** | 6% | 43% |
| decode，batch 8 | 32x32 | 283.2 | 28.2 | 2.08 | 269.0～302.5 | 1.05 | 範圍內 | 12% | 22% |
| decode，batch 8 | 64x64 | 140.2 | 57.1 | 2.02 | 135.2～168.8 | 1.04 | 範圍內 | 25% | 11% |
| decode，batch 8 | 128x128 | 70.5 | 113.5 | 1.99 | 68.8～102.3 | 1.02 | 範圍內 | 49% | 6% |
| decode，batch 32 | 16x16 | 1,421.8 | 22.5 | — | 1,209.6～1,255.8 | 1.18 | **比上限慢 13.2%** | 4% | 71% |
| decode，batch 32 | 32x32 | 428.3 | 74.7 | 3.32 | 372.4～418.5 | 1.15 | **比上限慢 2.3%** | 12% | 59% |
| decode，batch 32 | 64x64 | 206.8 | 154.7 | 2.07 | 189.1～235.2 | 1.09 | 範圍內 | 24% | 30% |
| decode，batch 32 | 128x128 | 104.7 | 305.5 | 1.97 | 99.0～145.1 | 1.06 | 範圍內 | 48% | 15% |
| prefill，512 tokens | 16x16 | 14,410.2 | — | — | 14,260.0～14,296.6 | 1.01 | **比上限慢 0.8%** | 1% | 99% |
| prefill，512 tokens | 32x32 | 3,622.2 | — | 3.98 | 3,573.3～3,609.9 | 1.01 | **比上限慢 0.3%** | 3% | 98% |
| prefill，512 tokens | 64x64 | 922.2 | — | 3.93 | 897.6～934.2 | 1.03 | 範圍內 | 13% | 96% |
| prefill，512 tokens | 128x128 | 246.6 | — | 3.74 | 226.7～263.4 | 1.09 | 範圍內 | 49% | 90% |
| prefill，2048 tokens | 32x32 | 15,133.2 | — | — | 15,048.9～15,149.6 | 1.01 | 範圍內 | 3% | 99% |
| prefill，2048 tokens | 64x64 | 3,849.5 | — | 3.93 | 3,766.5～3,867.1 | 1.02 | 範圍內 | 13% | 98% |
| prefill，2048 tokens | 128x128 | 1,064.5 | — | 3.62 | 943.9～1,044.6 | 1.13 | **比上限慢 1.9%** | 46% | 88% |
<!-- /table:llmbase -->

- prefill 另外跑 512 tokens，因為 2048 tokens 在 16x16 的指令太多，模擬器需要的記憶體太大（32x32 是 3.7 GB，指令數多 8 倍，推估約 30 GB）。四種陣列都有的是 512 tokens；32x32 以上兩種長度都有。
- decode 的 PE 利用率很低是正常的：每塊 weight 只用來算 1～32 列就要換掉。

### DMA 寬度

時間（ms），括號是 DMA 256 的幾倍。1 個 stack：

<!-- table:llmdma -->
| 工作負載 | 陣列 | DMA 16 | DMA 64 | DMA 128 | DMA 256 | P4a 預測：DMA 16 的下限是 256 的幾倍 |
|---|---|---|---|---|---|---|
| decode，batch 1 | 16x16 | 490.2（1.01） | 484.8（1.00） | 484.4（1.00） | 484.2（1.00） | 1.00 |
| decode，batch 1 | 32x32 | 482.0（2.00） | 242.1（1.01） | 241.2（1.00） | 240.9（1.00） | 2.00 |
| decode，batch 1 | 64x64 | 481.8（3.99） | 123.7（1.02） | 121.5（1.01） | 120.8（1.00） | 3.99 |
| decode，batch 1 | 128x128 | 480.4（7.94） | 120.7（2.00） | 61.2（1.01） | 60.5（1.00） | 7.96 |
| decode，batch 8 | 16x16 | 621.9（1.05） | 592.0（1.00） | 591.1（1.00） | 590.0（1.00） | 1.00 |
| decode，batch 8 | 32x32 | 556.9（1.97） | 287.4（1.01） | 284.4（1.00） | 283.2（1.00） | 1.99 |
| decode，batch 8 | 64x64 | 557.1（3.97） | 150.0（1.07） | 141.8（1.01） | 140.2（1.00） | 3.97 |
| decode，batch 8 | 128x128 | 555.0（7.88） | 140.1（1.99） | 74.3（1.05） | 70.5（1.00） | 7.80 |
| decode，batch 32 | 16x16 | 1,492.9（1.05） | 1,427.8（1.00） | 1,425.3（1.00） | 1,421.8（1.00） | 1.00 |
| decode，batch 32 | 32x32 | 813.7（1.90） | 442.5（1.03） | 432.5（1.01） | 428.3（1.00） | 1.98 |
| decode，batch 32 | 64x64 | 815.0（3.94） | 240.1（1.16） | 211.3（1.02） | 206.8（1.00） | 3.90 |
| decode，batch 32 | 128x128 | 810.4（7.74） | 206.6（1.97） | 119.3（1.14） | 104.7（1.00） | 7.45 |
| prefill，512 tokens | 16x16 | 14,483.4（1.01） | — | — | 14,410.2（1.00） | 1.00 |
| prefill，512 tokens | 32x32 | 3,769.4（1.04） | — | — | 3,622.2（1.00） | 1.00 |
| prefill，512 tokens | 64x64 | 1,962.0（2.13） | 943.3（1.02） | 927.5（1.01） | 922.2（1.00） | 1.00 |
| prefill，512 tokens | 128x128 | 1,930.3（7.83） | 495.0（2.01） | 256.9（1.04） | 246.6（1.00） | 2.59 |
<!-- /table:llmdma -->

- DMA 剛好等於陣列邊長時（128x128 配 128），batch 1 幾乎不變，batch 32 明顯變慢，所以 P4a「建議 256」的說法成立。
- 16x16 配 16 bytes/cycle 只比 DMA 256 慢不到 6%。P4a 說供需剛好相等時會慢很多（P3 有一個 RTL 點慢 22%），ONNXim 沒有看到；
  但 ONNXim 沒有模擬 scratchpad bank 互相擋住，**不能用來否定 RTL 的結果**。

### stack 數

<!-- table:llmstack -->
| 128x128 | 1 個 stack，DMA 256 | 2 個，DMA 256 | 4 個，DMA 256 | 2 個，DMA 512 | 4 個，DMA 1024 | 最快的一種比 1 個 stack 快 |
|---|---|---|---|---|---|---|
| decode，batch 1 | 60.5 | 60.4 | 60.4 | 60.2 | 60.1 | 0.7% |
| decode，batch 8 | 70.5 | 70.2 | 70.2 | 69.6 | 69.1 | 2.0% |
| decode，batch 32 | 104.7 | 103.9 | 103.9 | 102.0 | 100.1 | 4.6% |
| prefill，512 tokens | 246.6 | 245.5 | 245.5 | 243.6 | 242.3 | 1.8% |
| prefill，2048 tokens | 1,064.5 | — | — | 1,053.4 | — | 1.1%（2 個 stack） |
<!-- /table:llmstack -->

只加 stack、不加寬 DMA，幾乎沒有差別。

### scratchpad 與 accumulator

1 個 stack、DMA 256。基準是 8 MiB 與 1 MiB：

<!-- table:llmspad -->
| 128x128 | scratchpad | accumulator | 時間（ms） | 是基準的幾倍 | 搬運量（GB） | P4a 的搬運量（GB） | 和 P4a 相比 |
|---|---|---|---|---|---|---|---|
| decode，batch 1 | 256 KiB | 1 MiB | 112.2 | 1.85 | 7.7 | 7.6 | **比上限慢 24.9%** |
| decode，batch 1 | 512 KiB | 1 MiB | 68.8 | 1.14 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 1 MiB | 1 MiB | 60.3 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 4 MiB | 1 MiB | 60.4 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 8 MiB | 1 MiB | 60.5 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 32 MiB | 1 MiB | 60.6 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 8 MiB | 256 KiB | 60.6 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 8 MiB | 512 KiB | 60.5 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 8 MiB | 4 MiB | 60.6 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 1 | 1 MiB | 512 KiB | 60.3 | 1.00 | 7.7 | 7.6 | 範圍內 |
| decode，batch 32 | 256 KiB | 1 MiB | 181.0 | 1.73 | 12.9 | 12.0 | **比上限慢 24.2%** |
| decode，batch 32 | 512 KiB | 1 MiB | 127.3 | 1.22 | 12.9 | 11.9 | 範圍內 |
| decode，batch 32 | 1 MiB | 1 MiB | 107.2 | 1.02 | 12.9 | 11.9 | 範圍內 |
| decode，batch 32 | 4 MiB | 1 MiB | 104.7 | 1.00 | 12.9 | 11.8 | 範圍內 |
| decode，batch 32 | 8 MiB | 1 MiB | 104.7 | 1.00 | 12.9 | 11.8 | 範圍內 |
| decode，batch 32 | 32 MiB | 1 MiB | 104.9 | 1.00 | 12.9 | 11.8 | 範圍內 |
| decode，batch 32 | 8 MiB | 256 KiB | 104.9 | 1.00 | 13.8 | 11.8 | 範圍內 |
| decode，batch 32 | 8 MiB | 512 KiB | 104.7 | 1.00 | 12.9 | 11.8 | 範圍內 |
| decode，batch 32 | 8 MiB | 4 MiB | 104.9 | 1.00 | 12.4 | 11.8 | 範圍內 |
| decode，batch 32 | 1 MiB | 512 KiB | 107.2 | 1.02 | 12.9 | 11.9 | 範圍內 |
| prefill，512 tokens | 256 KiB | 1 MiB | 632.3 | 2.56 | 48.0 | 22.9 | **比上限慢 100.0%** |
| prefill，512 tokens | 512 KiB | 1 MiB | 295.1 | 1.20 | 30.8 | 22.8 | 範圍內 |
| prefill，512 tokens | 1 MiB | 1 MiB | 246.1 | 1.00 | 30.8 | 22.7 | 範圍內 |
| prefill，512 tokens | 4 MiB | 1 MiB | 246.5 | 1.00 | 30.8 | 11.3 | 範圍內 |
| prefill，512 tokens | 8 MiB | 1 MiB | 246.6 | 1.00 | 30.8 | 9.4 | 範圍內 |
| prefill，512 tokens | 32 MiB | 1 MiB | 247.6 | 1.00 | 30.8 | 7.6 | 範圍內 |
| prefill，512 tokens | 8 MiB | 256 KiB | 288.5 | 1.17 | 58.9 | 11.3 | **比上限慢 6.6%** |
| prefill，512 tokens | 8 MiB | 512 KiB | 243.7 | 0.99 | 30.8 | 9.4 | 範圍內 |
| prefill，512 tokens | 8 MiB | 4 MiB | 241.0 | 0.98 | 16.7 | 9.4 | 範圍內 |
| prefill，512 tokens | 1 MiB | 512 KiB | 243.1 | 0.99 | 30.8 | 29.7 | 範圍內 |
| prefill，2048 tokens | 1 MiB | 1 MiB | 3,657.0 | 3.44 | 396.2 | 92.1 | **比上限慢 180.5%** |
| prefill，2048 tokens | 8 MiB | 1 MiB | 1,064.5 | 1.00 | 125.4 | 25.8 | **比上限慢 1.9%** |
| prefill，2048 tokens | 8 MiB | 512 KiB | 1,070.9 | 1.01 | 129.9 | 35.4 | 範圍內 |
<!-- /table:llmspad -->

accumulator 只有 256 KiB 的 prefill（512 tokens），是正式掃描中唯一加 stack 會明顯變快的情況：

<!-- table:llmacc -->
| 陣列 | accumulator | stack | 時間（ms） | 用到的 HBM2 尖峰頻寬 | 運算單元全部閒置的時間 |
|---|---|---|---|---|---|
| 128x128 | 512 KiB | 1 個，DMA 256 | 243.7 | 49% | 2% |
| 128x128 | 512 KiB | 2 個，DMA 512 | 240.6 | 25% | 1% |
| 128x128 | 256 KiB | 1 個，DMA 256 | 288.5 | 80% | 13% |
| 128x128 | 256 KiB | 2 個，DMA 512 | 241.4 | 48% | 1% |
| 128x128 | 256 KiB | 4 個，DMA 1024 | 241.5 | 24% | 0% |
| 64x64 | 256 KiB | 1 個，DMA 256 | 912.6 | 25% | 0% |
<!-- /table:llmacc -->

128x128 的 accumulator 有 512 KiB 或 1 MiB 時，每塊輸出都是 256x256；256 KiB 時內建規則只切出 128x128，每載入一次 weight 能做的運算少一半，需要的頻寬變成兩倍（256 bytes/cycle），超過 HBM2 模型能達到的約 225。
改成 128x256 的輸出塊也放得進 256 KiB，時間就回到基準（見下面的換切塊實驗），所以不加 stack 也能解決。64x64 用 256 KiB 不受影響。

### 換切塊與 weight 存放方式

scratchpad 變小時變慢，是容量真的不夠，還是 ONNXim 的做法造成的？這裡把兩件事分開看，硬體設定與容量檢查都不變：

- **切塊**：內建規則，或 `tiling.py` 搜尋的切塊（`llm_tiling.csv` 列出兩種）。搜尋的成本只是粗估，不保證最好。
- **weight 在 DRAM 裡怎麼存放**：ONNXim 把 MatMul 的 weight 一列一列存放；實驗改成依切塊連續存放（`patches/experiments/packed-weights.patch`），讀寫量不變。

只換切塊，weight 維持一列一列存放：

<!-- table:llmtiling -->
| 128x128 | stack | scratchpad | accumulator | 內建切塊（ms） | ÷ 基準 | 搜尋的切塊（ms） | ÷ 基準 | ÷ 基準也用搜尋的切塊 |
|---|---|---|---|---|---|---|---|---|
| decode，batch 1 | 1 個，DMA 256 | 8 MiB | 1 MiB | 60.5 | 1.00 | 60.6 | 1.00 | 1.00 |
| decode，batch 1 | 1 個，DMA 256 | 512 KiB | 1 MiB | 68.8 | 1.14 | 60.4 | 1.00 | 1.00 |
| decode，batch 1 | 1 個，DMA 256 | 256 KiB | 1 MiB | 112.2 | 1.85 | 68.8 | 1.14 | 1.13 |
| decode，batch 32 | 1 個，DMA 256 | 8 MiB | 1 MiB | 104.7 | 1.00 | 104.9 | 1.00 | 1.00 |
| decode，batch 32 | 1 個，DMA 256 | 512 KiB | 1 MiB | 127.3 | 1.22 | 112.9 | 1.08 | 1.08 |
| decode，batch 32 | 1 個，DMA 256 | 256 KiB | 1 MiB | 181.0 | 1.73 | 137.2 | 1.31 | 1.31 |
| prefill，512 tokens | 1 個，DMA 256 | 8 MiB | 1 MiB | 246.6 | 1.00 | 240.9 | 0.98 | 1.00 |
| prefill，512 tokens | 1 個，DMA 256 | 512 KiB | 1 MiB | 295.1 | 1.20 | 289.1 | 1.17 | 1.20 |
| prefill，512 tokens | 1 個，DMA 256 | 256 KiB | 1 MiB | 632.3 | 2.56 | 442.4 | 1.79 | 1.84 |
| prefill，512 tokens | 1 個，DMA 256 | 8 MiB | 256 KiB | 288.5 | 1.17 | 242.1 | 0.98 | 1.01 |
| prefill，512 tokens | 2 個，DMA 512 | 8 MiB | 256 KiB | 241.4 | 0.98 | 238.7 | 0.97 | 0.99 |
| prefill，512 tokens | 1 個，DMA 64 | 8 MiB | 1 MiB | 495.0 | 2.01 | 380.0 | 1.54 | 1.58 |
| prefill，2048 tokens | 1 個，DMA 256 | 8 MiB | 1 MiB | 1,064.5 | 1.00 | 1,068.9 | 1.00 | 1.00 |
| prefill，2048 tokens | 1 個，DMA 256 | 1 MiB | 1 MiB | 3,657.0 | 3.44 | 1,068.6 | 1.00 | 1.00 |
| prefill，2048 tokens | 1 個，DMA 256 | 1 MiB | 512 KiB | 沒有跑 | — | 1,081.2 | 1.02 | 1.01 |
<!-- /table:llmtiling -->

兩者分開看，數字是「時間 ÷ 正式的基準」：

<!-- table:llmpacked -->
| 128x128 | scratchpad | 內建切塊，一列一列存放（正式結果） | 第一版搜尋，一列一列存放 | 搜尋的切塊，一列一列存放 | 內建切塊，連續存放 | 搜尋的切塊，連續存放 |
|---|---|---|---|---|---|---|
| decode，batch 1 | 8 MiB | 1.00 | — | 1.00 | 1.00 | 1.00 |
| decode，batch 1 | 512 KiB | 1.14 | 1.60 | 1.00 | 1.00 | 1.00 |
| decode，batch 1 | 256 KiB | 1.85 | 1.63 | 1.14 | 1.00 | 1.00 |
| decode，batch 32 | 8 MiB | 1.00 | — | 1.00 | 1.00 | 1.00 |
| decode，batch 32 | 512 KiB | 1.22 | 1.37 | 1.08 | 1.04 | 1.04 |
| decode，batch 32 | 256 KiB | 1.73 | 1.50 | 1.31 | 1.10 | 1.08 |
| prefill，512 tokens | 8 MiB | 1.00 | — | 0.98 | 1.00 | 0.98 |
| prefill，512 tokens | 512 KiB | 1.20 | — | 1.17 | 1.00 | 0.98 |
| prefill，512 tokens | 256 KiB | 2.56 | — | 1.79 | 1.97 | 1.01 |
<!-- /table:llmpacked -->

- **decode 變慢，幾乎全部來自 weight 的存放方式。** 切塊維持內建規則、只把 weight 連續存放，batch 1 在 256 KiB 就回到基準；batch 32 剩約 1 成。
  一列一列存放時，每塊的 K 只有 256，每列只連續讀 256 bytes 就要跳到下一列，DRAM 讀取速度只有尖峰的約四分之一。
- **第一版搜尋是反例：換切塊反而更慢。** 它假設 DRAM 的速度和存放方式無關，只求搬運量最少，在 512 KiB 把 gate 與 up projection 等層的 K 由 512 切成 256、N 加大，所以比內建規則慢。
  現在的搜尋把「連續讀取太短會變慢」算進成本（`tiling.py` 的 `RUN`）。這個折扣是看了第一版的模擬結果才加上的粗估值，只影響選哪一種切塊，不影響模擬本身。
- **prefill 在 512 KiB 只要 weight 連續存放；256 KiB 兩者都要換**，才回到基準：內建規則在 256 KiB 一次只算一個 query，光是把 weight 連續存放不夠。
- 基準（8 MiB）下兩種存放方式的時間相同，所以基準的結果不受影響。1 MiB 沒有比較過兩種存放方式。
- ONNXim 沒有模擬 scratchpad bank 衝突，也沒有算把 weight 重新排列的時間（weight 固定，事先排一次即可）。所以這裡只能說「看不出需要 1 MiB」，**不能反過來證明 256 KiB 在真實硬體上夠用**。

## LLM：P4a 的預測哪些對、哪些錯

| P4a 的預測 | 模擬結果 | 說明 |
|---|---|---|
| decode 每加大一級陣列只快約 2 倍 | **對** | 見「陣列大小」 |
| 一個 stack 夠一個 128x128 | **對** | accumulator 512 KiB 也夠；256 KiB 用內建切塊時不夠，換切塊就夠 |
| DMA 16 bytes/cycle 時加大陣列沒有好處（P4a 只對 decode 這樣說） | **decode 對** | prefill 到 64x64 都還有好處 |
| DMA 16 時，prefill 由 64x64 換成 128x128 還會變快 | **模擬沒有看到** | 模擬幾乎不再變快，因為搬運量比 P4a 估的多，64x64 就已經卡在 DMA |
| 128x128 的 prefill 只要 DMA 32～64（P4a 註明是沒有餘裕的最低需求） | **在 ONNXim 不夠** | 內建切塊需要約 128；換成搜尋的切塊，DMA 64 仍慢約一半 |
| scratchpad 對 decode 幾乎沒有影響 | **1 MiB 以上對；512 與 256 KiB 要 weight 連續存放才對** | 見「換切塊與 weight 存放方式」 |
| scratchpad 由 1 MiB 加到 8 MiB，prefill 的搬運量大減 | **ONNXim 看不到** | ONNXim 的切塊不會利用較大的 scratchpad，所以這裡無法檢查 |
| 時間落在上下限之間 | **多數對** | 例外見下表 |

比 P4a 上限慢的點：

<!-- table:llmout -->
| 工作負載 | 陣列 | stack | DMA | scratchpad | accumulator | 模擬（ms） | P4a 的下限～上限（ms） | 模擬 ÷ 上限 |
|---|---|---|---|---|---|---|---|---|
| prefill，2048 tokens | 128x128 | 1 | 256 | 1 MiB | 1 MiB | 3,657.0 | 943.9～1,303.6 | 2.81 |
| prefill，512 tokens | 128x128 | 1 | 16 | 8 MiB | 1 MiB | 1,930.3 | 586.8～813.5 | 2.37 |
| prefill，512 tokens | 128x128 | 1 | 256 | 256 KiB | 1 MiB | 632.3 | 226.7～316.1 | 2.00 |
| prefill，512 tokens | 128x128 | 1 | 64 | 8 MiB | 1 MiB | 495.0 | 226.7～373.4 | 1.33 |
| prefill，512 tokens | 64x64 | 1 | 16 | 8 MiB | 1 MiB | 1,962.0 | 897.6～1,484.3 | 1.32 |
| decode，batch 1 | 128x128 | 1 | 256 | 256 KiB | 1 MiB | 112.2 | 60.0～89.8 | 1.25 |
| decode，batch 32 | 128x128 | 1 | 256 | 256 KiB | 1 MiB | 181.0 | 99.0～145.8 | 1.24 |
| decode，batch 32 | 16x16 | 1 | 256 | 8 MiB | 1 MiB | 1,421.8 | 1,209.6～1,255.8 | 1.13 |
| decode，batch 32 | 16x16 | 1 | 128 | 8 MiB | 1 MiB | 1,425.3 | 1,209.6～1,301.9 | 1.09 |
| prefill，512 tokens | 128x128 | 1 | 256 | 8 MiB | 256 KiB | 288.5 | 226.7～270.7 | 1.07 |
| prefill，2048 tokens | 128x128 | 2 | 512 | 8 MiB | 1 MiB | 1,053.4 | 943.9～994.3 | 1.06 |
| decode，batch 8 | 16x16 | 1 | 256 | 8 MiB | 1 MiB | 590.0 | 536.9～570.5 | 1.03 |
| prefill，512 tokens | 128x128 | 4 | 1024 | 8 MiB | 1 MiB | 242.3 | 226.7～235.9 | 1.03 |
| decode，batch 32 | 16x16 | 1 | 64 | 8 MiB | 1 MiB | 1,427.8 | 1,209.6～1,394.1 | 1.02 |
| decode，batch 32 | 32x32 | 1 | 256 | 8 MiB | 1 MiB | 428.3 | 372.4～418.5 | 1.02 |
| prefill，2048 tokens | 128x128 | 1 | 256 | 8 MiB | 1 MiB | 1,064.5 | 943.9～1,044.6 | 1.02 |
| prefill，512 tokens | 128x128 | 4 | 1024 | 8 MiB | 256 KiB | 241.5 | 226.7～237.7 | 1.02 |
| prefill，512 tokens | 16x16 | 1 | 256 | 8 MiB | 1 MiB | 14,410.2 | 14,260.0～14,296.6 | 1.01 |
| prefill，512 tokens | 32x32 | 1 | 256 | 8 MiB | 1 MiB | 3,622.2 | 3,573.3～3,609.9 | 1.00 |
<!-- /table:llmout -->

### 差異的原因

下表每個 op 是一層的 cycles（千），輸出層只有一次。「陣列最少需要」是依 ONNXim 的指令算出的下限，不含等資料；
「運算單元全部閒置」是陣列與向量單元都沒有在工作的 cycles，主要是等資料，由 log 直接計數。

<!-- table:llmops -->
| 工作負載 | 陣列 | op | 佔整個模型的時間 | 時間 | 陣列最少需要 | P4a 的運算 | 只有向量單元在工作 | 運算單元全部閒置 | 搬運 MB | P4a 的搬運 MB |
|---|---|---|---|---|---|---|---|---|---|---|
| decode，batch 1 | 128x128 | Q、K、V projection | 11% | 199 | 197 | 197 | 0 | 3 | 25 | 25 |
| decode，batch 1 | 128x128 | attention（含 softmax） | 2% | 44 | 38 | 39 | 0 | 4 | 4 | 4 |
| decode，batch 1 | 128x128 | output projection | 7% | 134 | 131 | 131 | 0 | 3 | 17 | 17 |
| decode，batch 1 | 128x128 | gate 與 up projection | 49% | 920 | 918 | 918 | 0 | 3 | 118 | 117 |
| decode，batch 1 | 128x128 | down projection | 25% | 464 | 459 | 459 | 0 | 5 | 59 | 59 |
| decode，batch 1 | 128x128 | 輸出層 | 7% | 4,107 | 4,104 | 4,104 | 0 | 3 | 528 | 525 |
| decode，batch 32 | 128x128 | Q、K、V projection | 6% | 200 | 197 | 198 | 0 | 3 | 29 | 25 |
| decode，batch 32 | 128x128 | attention（含 softmax） | 43% | 1,411 | 1,219 | 1,260 | 0 | 138 | 135 | 134 |
| decode，batch 32 | 128x128 | output projection | 4% | 134 | 131 | 131 | 0 | 3 | 19 | 17 |
| decode，batch 32 | 128x128 | gate 與 up projection | 28% | 921 | 918 | 918 | 0 | 3 | 133 | 117 |
| decode，batch 32 | 128x128 | down projection | 14% | 467 | 459 | 459 | 0 | 8 | 66 | 59 |
| decode，batch 32 | 128x128 | 輸出層 | 4% | 4,108 | 4,104 | 4,105 | 0 | 3 | 595 | 529 |
| decode，batch 32 | 16x16 | Q、K、V projection | 7% | 3,146 | 3,146 | 3,146 | 0 | 1 | 28 | 25 |
| decode，batch 32 | 16x16 | attention（含 softmax） | 34% | 15,075 | 14,795 | 8,485 | 101 | 43 | 135 | 134 |
| decode，batch 32 | 16x16 | output projection | 5% | 2,098 | 2,097 | 2,097 | 0 | 1 | 19 | 17 |
| decode，batch 32 | 16x16 | gate 與 up projection | 33% | 14,681 | 14,680 | 14,680 | 0 | 1 | 131 | 117 |
| decode，batch 32 | 16x16 | down projection | 17% | 7,343 | 7,340 | 7,340 | 0 | 3 | 65 | 59 |
| decode，batch 32 | 16x16 | 輸出層 | 5% | 65,668 | 65,667 | 65,667 | 0 | 1 | 581 | 529 |
| prefill，512 tokens | 128x128 | Q、K、V projection | 10% | 792 | 786 | 788 | 0 | 5 | 104 | 35 |
| prefill，512 tokens | 128x128 | attention（含 softmax） | 7% | 541 | 194 | 138 | 331 | 2 | 8 | 5 |
| prefill，512 tokens | 128x128 | output projection | 7% | 531 | 524 | 525 | 0 | 6 | 69 | 23 |
| prefill，512 tokens | 128x128 | gate 與 up projection | 48% | 3,680 | 3,670 | 3,671 | 0 | 10 | 484 | 144 |
| prefill，512 tokens | 128x128 | activation 與 gate 相乘 | 2% | 119 | 0 | 沒有算 | 57 | 62 | 29 | 沒有算 |
| prefill，512 tokens | 128x128 | down projection | 24% | 1,864 | 1,835 | 1,835 | 0 | 29 | 237 | 70 |
| prefill，512 tokens | 128x128 | 輸出層 | 2% | 4,107 | 4,104 | 4,104 | 0 | 3 | 528 | 525 |
| prefill，2048 tokens | 128x128 | Q、K、V projection | 9% | 3,151 | 3,146 | 3,147 | 0 | 5 | 415 | 80 |
| prefill，2048 tokens | 128x128 | attention（含 softmax） | 15% | 5,084 | 2,678 | 2,104 | 2,226 | 8 | 155 | 29 |
| prefill，2048 tokens | 128x128 | output projection | 6% | 2,102 | 2,097 | 2,098 | 0 | 5 | 277 | 59 |
| prefill，2048 tokens | 128x128 | gate 與 up projection | 44% | 14,695 | 14,680 | 14,681 | 0 | 14 | 1,938 | 340 |
| prefill，2048 tokens | 128x128 | activation 與 gate 相乘 | 2% | 522 | 0 | 沒有算 | 229 | 293 | 118 | 沒有算 |
| prefill，2048 tokens | 128x128 | down projection | 22% | 7,368 | 7,340 | 7,340 | 0 | 28 | 948 | 281 |
| decode，batch 1 | 128x128，scratchpad 256 KiB | Q、K、V projection | 11% | 370 | 197 | 197 | 0 | 93 | 25 | 25 |
| decode，batch 1 | 128x128，scratchpad 256 KiB | attention（含 softmax） | 2% | 55 | 45 | 39 | 0 | 6 | 4 | 4 |
| decode，batch 1 | 128x128，scratchpad 256 KiB | output projection | 7% | 247 | 131 | 131 | 0 | 62 | 17 | 17 |
| decode，batch 1 | 128x128，scratchpad 256 KiB | gate 與 up projection | 49% | 1,727 | 918 | 918 | 0 | 427 | 118 | 117 |
| decode，batch 1 | 128x128，scratchpad 256 KiB | down projection | 25% | 864 | 459 | 459 | 0 | 217 | 59 | 59 |
| decode，batch 1 | 128x128，scratchpad 256 KiB | 輸出層 | 7% | 7,722 | 4,104 | 4,104 | 0 | 1,907 | 528 | 525 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | Q、K、V projection | 8% | 1,519 | 786 | 788 | 0 | 302 | 104 | 79 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | attention（含 softmax） | 31% | 6,207 | 4,588 | 138 | 8 | 845 | 543 | 10 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | output projection | 5% | 1,013 | 524 | 525 | 0 | 202 | 69 | 55 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | gate 與 up projection | 36% | 7,094 | 3,670 | 3,671 | 0 | 1,415 | 484 | 374 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | activation 與 gate 相乘 | 1% | 156 | 0 | 沒有算 | 57 | 99 | 34 | 沒有算 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | down projection | 18% | 3,471 | 1,835 | 1,835 | 0 | 634 | 237 | 180 |
| prefill，512 tokens | 128x128，scratchpad 256 KiB | 輸出層 | 1% | 7,722 | 4,104 | 4,104 | 0 | 1,907 | 528 | 525 |
<!-- /table:llmops -->

1. **prefill 的搬運量是 P4a 的 3～5 倍。** 全連接層的「搬運 MB」遠大於 P4a。ONNXim 每一塊都重新載入 activation 與 weight，不會把其中一個留在 scratchpad 給下一塊用；
   P4a 假設會挑搬運量最少的留法。128x128 每塊 256x4096 的 activation 加 256x4096 的 weight 是 2 MiB，運算 16384 cycles，所以需要 128 bytes/cycle。
   運算時間本身和 P4a 相同（「陣列最少需要」與「P4a 的運算」相差 0.3% 以內），所以 DMA 夠寬時看不出差別，DMA 64 時就慢一倍。
2. **attention 比 P4a 慢，有三個來源**：
   - softmax 用向量單元算，P4a 沒有算。prompt 越長佔比越高（隨長度平方增加）。
   - 4 個 query head 共用一份 KV。P4a 把它們合成一次運算；ONNXim 分成 4 個指令，每個至少佔 4 cycles，所以 decode 每塊 weight 要 D + 12 cycles，不是 D。
     這對 16x16 影響最大（28 對 16），是 decode batch 8、32 在 16x16 超過 P4a 上限的原因。哪一種比較接近實際，取決於軟體怎麼發指令，沒有 RTL 可以對照。
   - prefill 時 accumulator 放不下整排 score，query 要分批。每批不是陣列邊長的倍數，陣列沒有填滿；最後一批不足時 ONNXim 仍照滿的算；KV 每批都要重讀。
3. **scratchpad 256 KiB 時 128x128 會慢，全連接層與 attention 的原因不同**：
   - 全連接層（decode 與 prefill 都有）：每塊的 K 只有 256，weight 一列一列存放時 DRAM 讀取變慢，陣列等資料。把 weight 連續存放就幾乎消失，見「換切塊與 weight 存放方式」。
   - prefill 的 attention：一個 head 的 K 加 V（每個 token 256 bytes）放不進一半的 scratchpad，ONNXim 改成一次只算一個 query。
     陣列每塊至少佔 D cycles，所以「陣列最少需要」由 194 變成 4,588（千 cycles），而且每個 query 都重讀 KV，搬運量由 8 MB 變成 543 MB。
     512 tokens 時 256 KiB 會這樣，2048 tokens 時 1 MiB 也會。這是 ONNXim 切塊規則的極端情況，換切塊就不會發生。
   - 上游原版在這裡還會多算大量的向量運算（每個 query 都重算整個 prompt），已由 `onnxim-0008` 修正。
4. **ONNXim 的 op 之間幾乎不重疊**：前一個 op 的最後一個寫出指令送出後，才開始下一個。decode batch 32 每層有 32 個獨立的 attention，每個開頭都要等第一批 KV 載入，所以閒置比例比 batch 1 高。

## LLM：ONNXim 怎麼模擬 Llama

讀 `src/models/LanguageModel.cc`、`src/operations/`、`src/scheduler/` 得到的結果；讀寫量與 MAC 都用手算逐 op 核對過（`llm.py` 的 `expected_ops()`）。

| 運算 | ONNXim 的做法 |
|---|---|
| Q、K、V projection | 合成一個 4096 → 6144 的 MatMul，MAC 與 weight 不變。輸出全部寫到 DRAM，所以 KV cache 的寫入量已經包含在這裡 |
| KV cache 與 attention 結果的合併 | 0 cycle、不讀寫，是空的步驟 |
| attention | 每個序列一個 op，每個 KV head 一塊以上，每次都從 DRAM 讀整個 K 與 V。沒有利用 causal mask 省下一半，和 P4a 相同 |
| softmax | 在 accumulator 內用向量單元算，每個 cycle 處理 D 個 4-byte 元素（假設值） |
| attention 輸出除以 softmax 的總和 | 每一批 query 最後用向量單元做一次除法與一次乘法。**上游在這裡有錯**：每一批都用整個 prompt 的長度算，不是這一批的長度，query 分成幾批就多算幾倍。由 `onnxim-0008` 修正。讀寫量與 MAC 不受影響，所以原本的檢查抓不到；現在另外核對向量單元的 cycles |
| gate 與 up projection | 合成一個 4096 → 28672 的 MatMul |
| SiLU 與 gate 相乘 | 有算時間與讀寫。寫出量是該寫的兩倍（28672 而不是 14336 bytes／token），佔總搬運量不到 1% |
| 殘差相加與 normalization | 有算讀寫；**運算時間幾乎是 0**，因為程式沒有設定運算量。128x128、2048 tokens 的 prefill 估計少算約 2%（推估，用 5 個向量運算計） |
| 輸出層 | **沒有模擬**，只配置了 weight。這裡另外當成一個 batch x 4096 x 128256 的 MatMul 跑，prefill 只算最後一個 token |
| embedding、最後一次 normalization、RoPE、取樣 | **沒有模擬**。embedding 只查表，讀寫量可以忽略 |
| bias | Llama 沒有 bias，但 ONNXim 在 3 個 MatMul 與 SiLU 前多讀 bias，decode batch 1 每層約 43 KB，是總量的 0.02% |

- `run_single_layer: true` 時只跑 1 層；`precision` 設 1。log 沒有不認得的運算，op 清單也逐一核對。
- decode 的寫法是 request 清單中「已有 2048 tokens、prompt 1 token、再產生 1 token」，剛好跑一步，K、V 長度是 2049，和 P4a 相同。
- query 不能被切塊整除時，ONNXim 最後一塊仍照滿的算。基準設定下，2048 tokens 分成 33 批、每批 63，多算 1.5%；512 tokens 分成 3 批、每批 252，**attention 多算 48%**。
  context 不能被切塊整除時也一樣，例子見 [`arch-params/`](../arch-params/README.md) 的「這一節的限制」。
  attention 在 128x128、512 tokens 只佔 7% 的時間，所以整體多約 2%。`mac_ops` 與 PE 利用率用手算值，不含多算的部分。
- accumulator 切 attention 的塊時，ONNXim 以每個 score 1 byte 計算容量，沒有用 4 bytes，所以 attention 的塊可能比實際放得下的大。

**記憶體容量沒有限制。** batch 32 的 weight 加 KV cache 是 11.8 GB，放不進一個 8 GB 的 stack；batch 8 是 8.6 GB，剛好在邊界。
模擬關掉了 ONNXim 的容量檢查，只看頻寬。實際上 batch 32 至少要兩個 8 GB 的 stack。

## LLM：換算成整個模型

`model_cycles = 32 x 一層的 cycles + 輸出層的 cycles`。ONNXim 一次只跑一個 op，所以可以直接相加。直接模擬多層來驗證，包含完整的 32 層：

<!-- table:llmscaling -->
| 工作負載 | 設定 | 直接模擬幾層 | 模擬的 cycles | 1 層的 cycles x 層數 | 誤差 |
|---|---|---|---|---|---|
| decode，batch 1 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 1 | 1761549 | 1761549 | +0.000% |
| decode，batch 1 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 2 | 3523273 | 3523098 | -0.005% |
| decode，batch 1 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 4 | 7046570 | 7046196 | -0.005% |
| decode，batch 1 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 32 | 56372018 | 56369568 | -0.004% |
| decode，batch 1 | `ws16_c1_hbm2x1_dma256_sp8192_acc1024` | 2 | 28212292 | 28212334 | +0.000% |
| decode，batch 1 | `ws128_c1_hbm2x1_dma64_sp8192_acc1024` | 2 | 7029971 | 7029982 | +0.000% |
| decode，batch 32 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 2 | 6289672 | 6289548 | -0.002% |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 2 | 15155345 | 15156320 | +0.006% |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 4 | 30311074 | 30312640 | +0.005% |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma256_sp8192_acc256` | 2 | 17768639 | 17774208 | +0.031% |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma16_sp8192_acc1024` | 2 | 118581685 | 118581694 | +0.000% |
<!-- /table:llmscaling -->

下一個 op 會在前一個 op 的寫出全部完成之前開始，但它的載入排在那些寫出後面，所以幾乎不影響換算；誤差最大的是受頻寬限制的設定（accumulator 256 KiB），也只有 0.03%。
輸出層和前面的層沒有一起模擬過；依 ONNXim 的做法，它也會等前一個 op 結束才開始。真實硬體如果能讓前後 op 重疊，會比這裡快一點。

## LLM：敏感度

時間相對於正式結果的變化：

<!-- table:llmsens -->
| 工作負載 | 設定 | 正式結果（ms） | 第一次載入 weight 改回 2D - 1 | 向量單元加寬 4 倍 | 加寬 16 倍 | 記憶體與 DMA 不受限 |
|---|---|---|---|---|---|---|
| decode，batch 1 | `ws64_c1_hbm2x1_dma256_sp8192_acc1024` | 120.8 | +0.03% | -0.01% | -0.01% | -0.60% |
| decode，batch 1 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 60.5 | +0.05% | -0.00% | -0.02% | -0.83% |
| decode，batch 32 | `ws64_c1_hbm2x1_dma256_sp8192_acc1024` | 206.8 | +0.11% | -0.13% | -0.14% | -1.94% |
| decode，batch 32 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 104.7 | +0.45% | -0.02% | -0.25% | -4.45% |
| prefill，512 tokens | `ws64_c1_hbm2x1_dma256_sp8192_acc1024` | 922.2 | +0.01% | -0.97% | -0.98% | -0.50% |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 246.6 | +0.01% | -3.47% | -4.19% | -2.07% |
| prefill，2048 tokens | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 1,064.5 | +0.00% | -5.65% | -7.10% | — |
| decode，batch 1 | `ws128_c1_hbm2x1_dma256_sp256_acc1024` | 112.2 | +0.06% | — | — | — |
| decode，batch 32 | `ws128_c1_hbm2x1_dma128_sp8192_acc1024` | 119.3 | +0.74% | — | — | — |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma64_sp8192_acc1024` | 495.0 | +0.00% | — | — | — |
| prefill，512 tokens | `ws128_c1_hbm2x1_dma256_sp8192_acc256` | 288.5 | -1.38% | — | — | — |
<!-- /table:llmsens -->

- **第一次載入 weight 的 D + 15 不影響結論**，P5a 的 RTL 也證實它在 64x64、128x128 成立。陣列只有停下來等資料後才會重新計這段時間，所以常停下來的設定差得比較多，仍然很小。
- 向量單元寬度的基準是每個 cycle D 個 4-byte 元素。上游的四個 128x128 設定中，三個是 16 倍寬，一個是 4 倍寬，所以基準偏窄，softmax 的佔比偏高。只有 prefill 明顯受影響。
- accumulator 256 KiB 那一列改回 2D - 1 反而變快，是等待時間錯開後讀寫的先後改變造成的（推測，沒有逐一追查）。
- 「記憶體與 DMA 不受限」把 DRAM 與 interconnect 調到 8192 GB/s，說明基準設定還有多少時間花在等資料。

## LLM：檢查

每次模擬都檢查：設定（陣列、容量、DRAM 尖峰、DMA、tCK）；層數與 op 清單；每個 op 的讀寫 bytes 與 MAC 等於手算值；每個 op 的時間不小於陣列最少需要的 cycles；
總時間不小於 MAC ÷ 每 cycle MAC 數、搬運量 ÷ 尖峰頻寬、搬運量 ÷ DMA 寬度。`check_results.py` 不看 log，再從頭算一次每個 op 的期望值，並重算換算、利用率、閒置比例、token 數與 P4a 的預測。

向量單元工作的 cycles 也必須等於由指令順序算出的值，差 1 cycle 就 FAIL。

「手算」由矩陣形狀與切塊大小算出，切塊由 `tiling.py` 依 ONNXim 的規則重算，並核對 log 印出的相同。所以驗證的是「照這種切塊該搬多少」；
另外檢查 weight 剛好讀整數遍、KV cache 不少於一遍，並用 decode batch 1 的基準設定核對不重複的位址涵蓋了所有 weight 與整個 KV cache。scratchpad 1 MiB 以下時 KV 的涵蓋不完整，見「LLM：限制」。

<!-- table:llmneg -->
| 植入的錯誤 | 預期 | 檢查結果 | 檢查回報的原因 |
|---|---|---|---|
| （對照組）decode batch 1，128x128，基準設定 | PASS | PASS | — |
| （對照組）decode batch 1，DMA 64 | PASS | PASS | — |
| （對照組）prefill 512 tokens，128x128 | PASS | PASS | — |
| （對照組）輸出層 | PASS | PASS | — |
| （對照組）prefill 512 tokens，用搜尋的切塊 | PASS | PASS | — |
| （對照組）weight 與 KV cache 的每個位址都有讀到 | PASS | PASS | — |
| （對照組）同上，scratchpad 256 KiB，weight 依切塊存放、KV 位址修正（兩個實驗用的 patch） | PASS | PASS | — |
| 位址涵蓋：scratchpad 256 KiB，正式的 Simulator（已知問題：context 切塊時每塊都讀同一段 KV） | FAIL | FAIL | weight 涵蓋 218532096 bytes，至少應為 220210176；bias 涵蓋 434176 bytes，至少應為 2112512 |
| 位址涵蓋：context 少 32 個 token | FAIL | FAIL | weight 涵蓋 220177664 bytes，至少應為 220210176；bias 涵蓋 2079744 bytes，至少應為 2112512 |
| Simulator：attention 最後的乘除用整個 prompt 的長度（上游原版），prefill 512 tokens | FAIL | FAIL | attn.Attention.0 向量單元工作 558048 cycles，應為 532896 |
| 切塊：應為內建規則，用搜尋的切塊跑，prefill 512 tokens | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；attn.QKVgen 讀寫 {100: 25165824, 101: 50331648, 102: 12288}／3145728 bytes，應為 {100: 50331648, 101: 50331648, 102: 12288}／3145728；attn.proj 讀寫 {100: 16777216, 101: 33554432, 102: 8192}／2097152 bytes，應為 {100: 33554432, 101: 33554432, 102: 8192}／2097152 |
| 向量單元：加寬成 4 倍，prefill 512 tokens | FAIL | FAIL | attn.Attention.0 向量單元工作 133440 cycles，應為 532896；attn.Attention.0 時間 278375 小於陣列最少需要的 193536 或向量單元的 532896 cycles；ffn.act 向量單元工作 14336 cycles，應為 57344 |
| precision：INT8 設成 2 bytes | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；attn.QKVgen 讀寫 {100: 196608, 101: 50331648, 102: 12288}／12288 bytes，應為 {100: 98304, 101: 25165824, 102: 6144}／6144；attn.proj 讀寫 {100: 131072, 101: 33554432, 102: 8192}／8192 bytes，應為 {100: 65536, 101: 16777216, 102: 4096}／4096 |
| 陣列：應為 128x128，設成 64x64 | FAIL | FAIL | 陣列尖峰 8192 GFLOPS，應為 32768；log 裡的矩陣形狀、序列數或切塊和工作負載不符 |
| 頻寬：1 個 stack 設成 16 個 channel | FAIL | FAIL | DRAM 尖峰 512 GB/s，應為 256 |
| DMA：應為 256 bytes/cycle，設成 64 | FAIL | FAIL | DMA 寬度 64 bytes/cycle，應為 256 |
| DMA：應為 256 bytes/cycle，interconnect 時脈設成 500 MHz | FAIL | FAIL | DMA 寬度 128 bytes/cycle，應為 256 |
| 容量：scratchpad 應為 8 MiB，設成 4 MiB | FAIL | FAIL | scratchpad／accumulator 是 4096／1024 KiB，應為 8192／1024；log 裡的矩陣形狀、序列數或切塊和工作負載不符 |
| 容量：accumulator 應為 1 MiB，設成 256 KiB | FAIL | FAIL | scratchpad／accumulator 是 8192／256 KiB，應為 8192／1024；log 裡的矩陣形狀、序列數或切塊和工作負載不符；attn.QKVgen 讀寫 {100: 196608, 101: 25165824, 102: 6144}／6144 bytes，應為 {100: 98304, 101: 25165824, 102: 6144}／6144 |
| request：已有的 context 應為 2048，設成 1024 | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；attn.Attention.0 讀寫 {100: 4096, 101: 1049600, 102: 1049600}／4096 bytes，應為 {100: 4096, 101: 2098176, 102: 2098176}／4096；attn.Attention.0 MAC 數 8396800，應為 16785408 |
| request：batch 應為 1，設成 2 | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；op 清單不符：多 ['layer0.attn.Attention.1']，少 [] |
| request：decode 應算 1 個 token，設成 2 個 | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；attn.QKVgen 讀寫 {100: 196608, 101: 25165824, 102: 6144}／12288 bytes，應為 {100: 98304, 101: 25165824, 102: 6144}／6144；attn.QKVgen MAC 數 50331648，應為 25165824 |
| 模型：KV heads 應為 8，設成 32 | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；attn.QKVgen 讀寫 {100: 196608, 101: 50331648, 102: 12288}／12288 bytes，應為 {100: 98304, 101: 25165824, 102: 6144}／6144；attn.QKVgen MAC 數 50331648，應為 25165824 |
| 模型：intermediate 應為 14336，設成 11008 | FAIL | FAIL | log 裡的矩陣形狀、序列數或切塊和工作負載不符；ffn.fc1 讀寫 {100: 352256, 101: 90177536}／22016 bytes，應為 {100: 458752, 101: 117440512}／28672；ffn.fc1 MAC 數 90177536，應為 117440512 |
| 模型：應模擬 1 層，跑成 2 層 | FAIL | FAIL | 模擬了 2 層，應為 1；op 清單不符：多 ['layer1.attn.Atccat', 'layer1.attn.Attention.0', 'layer1.attn.KVccat']，少 [] |
| 輸出層：vocab 應為 128256，設成 32000 | FAIL | FAIL | MAC 數 131072000，應為 525336576；運算塊數 8000，應為 32064；讀寫 131584000／32000 bytes，應為 527388672／128256 |
| 輸出層：batch 應為 1，設成 8 | FAIL | FAIL | MAC 數 4202692608，應為 525336576；讀寫 541753344／1026048 bytes，應為 527388672／128256 |
| log：少一個 op（ffn.fc2） | FAIL | FAIL | op 清單不符：多 []，少 ['layer0.ffn.fc2'] |
| log：fc1 的時間改成比陣列最少需要的少 1 cycle | FAIL | FAIL | ffn.fc1 時間 917503 小於陣列最少需要的 917504 或向量單元的 0 cycles |
| log：總時間改成比搬運量 ÷ 尖峰頻寬少 1 cycle | FAIL | FAIL | 總時間小於搬運量 ÷ 尖峰頻寬；總時間小於搬運量 ÷ DMA 寬度 |
| log：DMA 64，總時間改成比搬運量 ÷ DMA 寬度少 1 cycle | FAIL | FAIL | 總時間小於搬運量 ÷ DMA 寬度 |
| log：prefill，總時間改成比 MAC 下限少 1 cycle | FAIL | FAIL | 總時間小於 MAC 數 ÷ 每 cycle MAC 數 |
| （對照組）results.csv 沒有修改 | PASS | PASS | — |
| results.csv：少一列 | FAIL | FAIL | 列不完整：少 [('llama3-8b-decode-b1', 'ws128_c1_hbm2x1_dma256_sp8192_acc1024')]，多 []，共 112 列；各 op 的 CSV 有多餘的列：('llama3-8b-decode-b1', 'ws128_c1_hbm2x1_dma256_sp8192_acc1024') |
| results.csv：換算時沒有加輸出層 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：利用率不符；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：position 不符；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：各 op 的時間合計和總時間（LLM 是每層）差 -128312 cycles，超過最後寫出需要的時間 |
| results.csv：把 1 層當成整個模型 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：總時間小於搬運量 ÷ 尖峰頻寬；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：總時間小於搬運量 ÷ DMA 寬度；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：利用率不符 |
| results.csv：陣列欄位和設定檔名不同 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：設定檔名、欄位與 configs/ 的內容不一致；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：利用率不符；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：P4a 的預測和公式不符 |
| results.csv：tokens_per_s 用錯的 batch 算 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：tokens_per_s 不符 |
| results.csv：P4a 的下限被改過 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：P4a 的預測和公式不符 |
| results.csv：checker 是 FAIL 卻留著結果 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：checker 不是 PASS，卻留有結果 |
| results.csv 與 llm_ops.csv：所有搬運量一起變成 2 倍 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：attn.QKVgen 的 read_bytes、write_bytes 和手算不符；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：attn.proj 的 read_bytes、write_bytes 和手算不符；llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：ffn.fc1 的 read_bytes、write_bytes 和手算不符 |
| results.csv：閒置比例被改過 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：閒置或只有向量單元工作的比例和各 op 的合計不符 |
| results.csv：P4a 的限制因素被改過 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：P4a 的預測和公式不符 |
| results.csv：log 指到別的設定 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：log 的檔名和工作負載、設定不符 |
| llm_ops.csv：attention 的向量單元 cycles 被改過 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：attn.Attention 的 vector_busy 和手算不符 |
| llm_ops.csv：P4a 的運算 cycles 被改過 | FAIL | FAIL | llama3-8b-decode-b1 ws128_c1_hbm2x1_dma256_sp8192_acc1024：ffn.fc1 的 p4a_compute_cycles 和手算不符 |
<!-- /table:llmneg -->

## LLM：限制

- **decode 的絕對時間偏樂觀**：沒有模擬 scratchpad bank 衝突與 DMA 指令數上限（見最後的「限制」），也沒有 CPU 發指令的時間。P4a 推估 batch 32 的指令時間可能到 9%。
- **prefill 兩個方向的誤差都有，不能說偏快或偏慢**：
  - 讓它偏快的：上面幾項、沒有 refresh、normalization 的運算時間幾乎是 0（2048 tokens 約少算 2%，推估）。
  - 讓它偏慢的：最後一批 query 照滿的算（512 tokens 的 attention 多 48%，整體約 2%）；每塊都重讀 activation 與 weight，DMA 不夠寬時才看得到；向量單元比上游窄（見「LLM：敏感度」）。
- **已知、沒有修正的上游錯誤**：attention 的 context 切塊時，每一塊都讀同一段 KV 位址（`Attention.cc` 算了位移卻沒有用）；讀取量正確。scratchpad 1 MiB 以下才會發生。
  影響很小，所以只用 `patches/experiments/kv-addresses.patch` 量差異，沒有列入正式修正：
<!-- table:llmkv -->
  改成讀各自的位址後，10 個受影響的設定，時間最多差 0.002%。
<!-- /table:llmkv -->
- MatMul 的 weight 在 DRAM 裡是一列一列存放（ONNXim 原本的做法），Conv 則是依切塊連續存放（`onnxim-0003` 的假設），兩者不同。基準設定下時間相同，scratchpad 512 KiB 以下差很多，見「換切塊與 weight 存放方式」。
- ONNXim 的切塊規則不會重複利用 scratchpad 裡的資料，所以搬運量偏大。「需要多少 DMA」因此偏保守，scratchpad 加大的好處則看不到。
- attention、softmax 沒有對照過 RTL；校正只涵蓋單一 MatMul（P5a 之後四種陣列都有）。
- HBM2 模型連續讀取只能到尖峰的 88%，也沒有 refresh。
- 只有一個陣列。P4a 推論「兩個 128x128 才能用滿一個 stack」，這裡沒有驗證。
- 時脈對所有陣列都假設 1 GHz，沒有評估面積與功耗。

## ResNet-50：結果

單位：時間是一張影像從頭到尾，整個模型一次模擬完，不需要換算。P4a 的上下限用相同的 accumulator 容量，以 `../bandwidth/model.py` 重算；`../bandwidth/` 的檔案沒有修改。

### 陣列大小

1 個 stack、DMA 256、scratchpad 8 MiB、accumulator 1 MiB：

<!-- table:resbase -->
| 卷積的算法 | 陣列 | 時間（ms） | 每秒張數 | 比前一個陣列快幾倍 | P4a 的下限～上限（ms） | 模擬 ÷ P4a 下限 | 和 P4a 相比 | 用到的 HBM2 尖峰頻寬 | PE 利用率 | 運算單元全部閒置的時間 |
|---|---|---|---|---|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | 16x16 | 18.22 | 55 | — | 17.33～17.43 | 1.05 | **比上限慢 4.5%** | 2% | 88% | 1% |
| 逐一載入 kernel 位置 | 32x32 | 5.25 | 190 | 3.47 | 4.51～4.61 | 1.17 | **比上限慢 14.0%** | 5% | 76% | 1% |
| 逐一載入 kernel 位置 | 64x64 | 1.76 | 569 | 2.99 | 1.23～1.33 | 1.43 | **比上限慢 32.5%** | 13% | 57% | 5% |
| 逐一載入 kernel 位置 | 128x128 | 1.14 | 878 | 1.54 | 0.46～0.56 | 2.50 | **比上限慢 104.8%** | 19% | 22% | 8% |
| 攤平 kernel | 16x16 | 16.26 | 61 | — | 17.33～17.43 | 0.94 | **比下限快 6.2%** | 2% | 98% | 1% |
| 攤平 kernel | 32x32 | 4.15 | 241 | 3.92 | 4.51～4.61 | 0.92 | **比下限快 8.0%** | 6% | 96% | 2% |
| 攤平 kernel | 64x64 | 1.18 | 847 | 3.51 | 1.23～1.33 | 0.96 | **比下限快 3.7%** | 19% | 85% | 7% |
| 攤平 kernel | 128x128 | 0.51 | 1,955 | 2.31 | 0.46～0.56 | 1.12 | 範圍內 | 43% | 49% | 18% |
<!-- /table:resbase -->

### DMA 寬度

時間（ms），括號是 DMA 256 的幾倍。1 個 stack：

<!-- table:resdma -->
| 卷積的算法 | 陣列 | DMA 16 | DMA 64 | DMA 128 | DMA 256 | P4a 預測：DMA 16 的下限是 256 的幾倍 |
|---|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | 16x16 | 19.18（1.05） | 18.34（1.01） | 18.25（1.00） | 18.22（1.00） | 1.00 |
| 逐一載入 kernel 位置 | 32x32 | 6.95（1.32） | 5.38（1.02） | 5.29（1.01） | 5.25（1.00） | 1.00 |
| 逐一載入 kernel 位置 | 64x64 | 4.29（2.44） | 1.97（1.12） | 1.79（1.02） | 1.76（1.00） | 1.30 |
| 逐一載入 kernel 位置 | 128x128 | 4.07（3.57） | 1.58（1.39） | 1.20（1.06） | 1.14（1.00） | 3.49 |
| 攤平 kernel | 16x16 | 17.23（1.06） | 16.39（1.01） | 16.30（1.00） | 16.26（1.00） | 1.00 |
| 攤平 kernel | 32x32 | 5.85（1.41） | 4.27（1.03） | 4.18（1.01） | 4.15（1.00） | 1.00 |
| 攤平 kernel | 64x64 | 3.75（3.17） | 1.39（1.18） | 1.22（1.03） | 1.18（1.00） | 1.30 |
| 攤平 kernel | 128x128 | 3.52（6.89） | 0.95（1.86） | 0.58（1.12） | 0.51（1.00） | 3.49 |
<!-- /table:resdma -->

### stack 數

時間（ms）：

<!-- table:resstack -->
| 128x128 | accumulator | 1 個 stack，DMA 256 | 2 個，DMA 256 | 4 個，DMA 256 | 2 個，DMA 512 | 4 個，DMA 1024 | 2 個 stack、DMA 512 比 1 個快 |
|---|---|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | 1 MiB | 1.14 | 1.11 | 1.11 | 1.09 | 1.07 | 4.4% |
| 攤平 kernel | 1 MiB | 0.51 | 0.48 | 0.48 | 0.46 | 0.44 | 10.4% |
| 逐一載入 kernel 位置 | 512 KiB | 1.15 | — | — | 1.10 | — | 5.1% |
| 攤平 kernel | 512 KiB | 0.52 | — | — | 0.47 | — | 11.9% |
| 逐一載入 kernel 位置 | 256 KiB | 1.21 | — | — | 1.13 | — | 6.7% |
| 攤平 kernel | 256 KiB | 0.58 | — | — | 0.50 | — | 15.8% |
<!-- /table:resstack -->

只加 stack、不加寬 DMA 時，由 1 個加到 2 個有一點幫助，推測是因為一個 stack 實際只能到約 225 bytes/cycle，比 DMA 窄；再加到 4 個沒有差別。

### scratchpad 與 accumulator

1 個 stack、DMA 256。「陣列最少需要」是依 ONNXim 的指令算出的下限，不含等資料：

<!-- table:resspad -->
| 128x128 | scratchpad | accumulator | 時間（ms） | 是基準的幾倍 | 陣列最少需要（ms） | 搬運量（MB） | P4a 的搬運量（MB） | 和 P4a 相比 |
|---|---|---|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | 256 KiB | 1 MiB | 3.19 | 2.80 | 3.08 | 76.4 | 52.7 | **比上限慢 381.5%** |
| 逐一載入 kernel 位置 | 1 MiB | 1 MiB | 1.16 | 1.02 | 1.05 | 57.7 | 46.0 | **比上限慢 82.0%** |
| 逐一載入 kernel 位置 | 4 MiB | 1 MiB | 1.14 | 1.00 | 1.03 | 56.4 | 25.5 | **比上限慢 104.8%** |
| 逐一載入 kernel 位置 | 8 MiB | 1 MiB | 1.14 | 1.00 | 1.03 | 56.2 | 25.5 | **比上限慢 104.8%** |
| 逐一載入 kernel 位置 | 32 MiB | 1 MiB | 1.14 | 1.00 | 1.03 | 56.2 | 25.5 | **比上限慢 104.8%** |
| 逐一載入 kernel 位置 | 8 MiB | 256 KiB | 1.21 | 1.06 | 1.04 | 68.6 | 25.5 | **比上限慢 117.1%** |
| 逐一載入 kernel 位置 | 8 MiB | 512 KiB | 1.15 | 1.01 | 1.03 | 59.8 | 25.5 | **比上限慢 107.0%** |
| 逐一載入 kernel 位置 | 8 MiB | 4 MiB | 1.15 | 1.01 | 1.03 | 52.6 | 25.5 | **比上限慢 106.3%** |
| 逐一載入 kernel 位置 | 1 MiB | 512 KiB | 1.16 | 1.02 | 1.04 | 60.7 | 46.0 | **比上限慢 83.0%** |
| 攤平 kernel | 256 KiB | 1 MiB | 0.99 | 1.94 | 0.79 | 76.4 | 52.7 | **比上限慢 49.5%** |
| 攤平 kernel | 1 MiB | 1 MiB | 0.52 | 1.01 | 0.40 | 57.7 | 46.0 | 範圍內 |
| 攤平 kernel | 4 MiB | 1 MiB | 0.51 | 1.00 | 0.40 | 56.4 | 25.5 | 範圍內 |
| 攤平 kernel | 8 MiB | 1 MiB | 0.51 | 1.00 | 0.40 | 56.2 | 25.5 | 範圍內 |
| 攤平 kernel | 32 MiB | 1 MiB | 0.51 | 1.00 | 0.40 | 56.2 | 25.5 | 範圍內 |
| 攤平 kernel | 8 MiB | 256 KiB | 0.58 | 1.14 | 0.41 | 68.6 | 25.5 | **比上限慢 5.2%** |
| 攤平 kernel | 8 MiB | 512 KiB | 0.52 | 1.02 | 0.40 | 59.8 | 25.5 | 範圍內 |
| 攤平 kernel | 8 MiB | 4 MiB | 0.52 | 1.02 | 0.40 | 52.6 | 25.5 | 範圍內 |
| 攤平 kernel | 1 MiB | 512 KiB | 0.52 | 1.02 | 0.40 | 60.7 | 46.0 | 範圍內 |
<!-- /table:resspad -->

256 KiB 變慢，是因為 ONNXim 內建的規則把一層切成很多小塊：很多層每塊只有 4～16 個輸入 channel，陣列大部分的列空著，「陣列最少需要」本身就變成 2～3 倍。
accumulator 縮到 256 KiB 時，輸出要切得更小，weight 與 activation 重讀較多。

**換切塊的實驗**：硬體設定與容量檢查都不變，只把每層的切塊換成 `tiling.py` 搜尋的結果（`resnet50_tiling.csv` 列出兩種切塊）。成本只是粗估，不保證是最好的切法：

<!-- table:restiling -->
| 卷積的算法（128x128） | scratchpad | accumulator | 內建切塊（ms） | ÷ 基準 | 搜尋的切塊（ms） | ÷ 基準 | ÷ 基準也用搜尋的切塊 |
|---|---|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | 8 MiB | 1 MiB | 1.14 | 1.00 | 1.12 | 0.99 | 1.00 |
| 逐一載入 kernel 位置 | 512 KiB | 1 MiB | 跑不完（assert） | — | 1.11 | 0.98 | 0.99 |
| 逐一載入 kernel 位置 | 256 KiB | 1 MiB | 3.19 | 2.80 | 1.26 | 1.11 | 1.12 |
| 逐一載入 kernel 位置 | 8 MiB | 256 KiB | 1.21 | 1.06 | 1.17 | 1.03 | 1.05 |
| 攤平 kernel | 8 MiB | 1 MiB | 0.51 | 1.00 | 0.50 | 0.97 | 1.00 |
| 攤平 kernel | 512 KiB | 1 MiB | 跑不完（assert） | — | 0.48 | 0.94 | 0.98 |
| 攤平 kernel | 256 KiB | 1 MiB | 0.99 | 1.94 | 0.52 | 1.01 | 1.04 |
| 攤平 kernel | 8 MiB | 256 KiB | 0.58 | 1.14 | 0.55 | 1.07 | 1.11 |
<!-- /table:restiling -->

- 容量 256 KiB 幾乎不變慢，所以內建規則下的變慢不能當成硬體需要 1 MiB 的證據。
- 512 KiB 用內建規則會停在 `ConvWS.cc` 的 assert（切塊放不進一半的 scratchpad），所以沒有正式結果；換切塊就能跑完。
- accumulator 256 KiB 換切塊後仍比基準慢，這項變慢有一部分是容量造成的。

## ResNet-50：和 P4a 不同的原因

依層的種類合計，基準設定：

<!-- table:resops -->
| 卷積的算法 | 陣列 | 層 | 層數 | 佔總時間 | 時間（千 cycles） | 陣列最少需要 | P4a 的運算 | 運算單元全部閒置 | 搬運 MB | P4a 的搬運 MB |
|---|---|---|---|---|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | 128x128 | conv1（7x7） | 1 | 54% | 615 | 615 | 25 | 0 | 1.2 | 0.0 |
| 逐一載入 kernel 位置 | 128x128 | 1x1，其他 | 20 | 13% | 151 | 111 | 130 | 33 | 18.2 | 7.1 |
| 逐一載入 kernel 位置 | 128x128 | 3x3（conv2） | 16 | 20% | 229 | 211 | 196 | 14 | 15.0 | 11.3 |
| 逐一載入 kernel 位置 | 128x128 | 1x1，有殘差相加（conv3） | 16 | 11% | 126 | 75 | 88 | 42 | 19.7 | 5.0 |
| 逐一載入 kernel 位置 | 128x128 | fc | 1 | 2% | 18 | 16 | 17 | 1 | 2.1 | 2.0 |
| 攤平 kernel | 128x128 | conv1（7x7） | 1 | 5% | 26 | 25 | 25 | 0 | 1.2 | 0.0 |
| 攤平 kernel | 128x128 | 1x1，其他 | 20 | 29% | 151 | 111 | 130 | 33 | 18.2 | 7.1 |
| 攤平 kernel | 128x128 | 3x3（conv2） | 16 | 37% | 191 | 173 | 196 | 14 | 15.0 | 11.3 |
| 攤平 kernel | 128x128 | 1x1，有殘差相加（conv3） | 16 | 25% | 126 | 75 | 88 | 42 | 19.7 | 5.0 |
| 攤平 kernel | 128x128 | fc | 1 | 4% | 18 | 16 | 17 | 1 | 2.1 | 2.0 |
| 攤平 kernel | 64x64 | conv1（7x7） | 1 | 3% | 38 | 38 | 38 | 0 | 1.1 | 0.0 |
| 攤平 kernel | 64x64 | 1x1，其他 | 20 | 31% | 367 | 332 | 376 | 32 | 19.3 | 7.1 |
| 攤平 kernel | 64x64 | 3x3（conv2） | 16 | 42% | 492 | 478 | 539 | 13 | 14.7 | 11.3 |
| 攤平 kernel | 64x64 | 1x1，有殘差相加（conv3） | 16 | 21% | 250 | 212 | 241 | 35 | 20.8 | 5.0 |
| 攤平 kernel | 64x64 | fc | 1 | 3% | 34 | 33 | 33 | 1 | 2.1 | 2.0 |
<!-- /table:resops -->

1. **搬運量是 P4a 的 2 倍以上。** P4a 在 8 MiB 的 scratchpad 中把 activation 留在晶片內，只從 DRAM 讀 weight；ONNXim 每一層都把輸出寫回 DRAM，下一層再讀回來。
   weight 讀取量兩邊幾乎相同，多出來的都是 activation：

<!-- table:resbytes -->
| 陣列（基準設定） | 讀 weight（MB） | 讀輸入 activation | 讀殘差相加的另一個輸入 | 寫輸出 | 合計 | P4a 的合計 |
|---|---|---|---|---|---|---|
| 16x16 | 26.3 | 20.5 | 7.5 | 22.2 | 76.6 | 25.5 |
| 32x32 | 25.5 | 22.8 | 5.5 | 11.1 | 65.0 | 25.5 |
| 64x64 | 25.8 | 15.5 | 5.5 | 11.1 | 58.0 | 25.5 |
| 128x128 | 26.4 | 13.2 | 5.5 | 11.1 | 56.2 | 25.5 |
<!-- /table:resbytes -->

   16x16 的寫出量是 2 倍，因為一列輸出只有 16 bytes，仍寫一個 32-byte 要求。
2. **1x1 且有殘差相加的層（conv3）閒置最多。**
<!-- table:resconv3 -->
攤平 kernel、128x128 時，這 16 層每層的運算只要 3,136～8,192 cycles（只有 1x1，兩種算法相同），卻要先讀完輸入、weight 與殘差相加的另一個輸入，再寫出同樣大的輸出。2 個 stack、DMA 512 省下的時間，有 50% 在這 16 層。
<!-- /table:resconv3 -->

3. **輸出像素數不是陣列邊長的倍數時，P4a 算得比較多。** P4a 沿用 P3 矩陣乘法的公式，像素數補成 D 的倍數：14x14 = 196 個像素在 128x128 算成 256。ONNXim 的卷積一次處理整塊輸出，只算 196。
   P4a 的文件已寫明「邊長不是 D 的倍數又大於 D 時沒有驗證過」。真正的硬體是哪一種，見下一節。
4. **第 1 與第 4 階段的層填不滿 128x128。**

<!-- table:resstage -->
攤平 kernel、128x128 時，四個階段的 PE 利用率是 33%、62%、76%、39%。第 1 階段低，是因為很多層的輸入或輸出 channel 只有 64；第 4 階段低，是因為輸出只有 7x7 = 49 個像素，算完還要等下一塊 weight 載完（128 cycles）。P4a 也有算到這兩點。
<!-- /table:resstage -->

## ResNet-50：怎麼模擬

模型由 `resnet.py` 產生（只需要形狀），`check_resnet50_model.py` 和三個來源核對，全部相同：torchvision 公布的 MAC 與參數量、P4a 的 `workloads.csv`、公開的 ONNX 檔。

<!-- table:resmodel -->
共 54 層（53 個卷積加 fc），MAC 4,089,184,256，weight 25,502,912 bytes；加上 BatchNorm 53,120 與 fc bias 1,000 是 25,557,032 個參數。所有層的輸出合計 11.1 MB，殘差相加多讀 5.5 MB。
<!-- /table:resmodel -->

公開檔是 `onnx-community/resnet-50-ONNX`（由 `microsoft/resnet-50` 轉出）的 `onnx/model_fp16.onnx`，固定在 commit `b6ef686fe842`，SHA-256 `0d21a5b8b9272f47770d9ad1eab741499b0c653f191f37cd5aceebbbe5b25901`，放在 `.work/onnxim/public_model/`。
它也是 stride 放在 3x3 的版本（v1.5），BatchNorm 已經併進卷積。只用來核對每層的形狀、stride、padding 與殘差相加接在哪裡，沒有送進 ONNXim。

| 運算 | 做法 |
|---|---|
| 卷積、fc | 有算運算時間與讀寫。fc 是 1x2048x1000 的 MatMul |
| BatchNorm | 推論時併進卷積的 weight 與 bias，沒有額外運算。模型裡沒有這個節點 |
| ReLU | 寫出時完成，不佔時間；P4a 的假設相同 |
| 殘差相加 | 併進 block 的最後一個卷積：先把另一個輸入從 DRAM 讀進 accumulator，乘加結果直接累加上去。讀取量有算，相加不另外佔時間。上游把這段讀取註解掉了，由 `onnxim-0006` 補上。獨立的 `Add` 節點 ONNXim 不認得，會當成空運算，所以不用 |
| max pooling | **ONNXim 沒有模擬**：0 cycle、不讀寫。所以 conv1 寫出的是 pooling 前的 112x112x64（0.80 MB），P4a 是 pooling 後的 0.20 MB。多寫的 0.60 MB 是總量的 1% |
| global average pooling | **沒有模擬**。fc 的輸入只有 2048 bytes（128x128 時輸出切成 4 塊，每塊重讀一次，共 8192），P4a 讀 7x7x2048（0.10 MB），約少總量的 0.2% |
| bias | 沒有讀。每個輸出 channel 一個 32-bit，共 0.11 MB，是總量的 0.2%；P4a 也沒有算 |

每次模擬都檢查 log 沒有「不認得的運算」，而且 57 個節點一個不少：54 個有運算與讀寫，其餘 3 個是 max pooling、global average pooling 與 flatten。

## ResNet-50：卷積的兩種算法

陣列的列對應輸入 channel，行對應輸出 channel。輸入 channel 比陣列邊長少時，要怎麼填滿列，做法不同：

- **逐一載入 kernel 位置**（`resnet50`）：3x3 的 kernel 分 9 次，7x7 分 49 次，每次載入一塊 weight、算完所有輸出像素。第一層只有 3 個輸入 channel，所以 128 列只用到 3 列。
- **攤平 kernel**（`resnet50-flat`）：把 kernel 高 x 寬 x 輸入 channel 排成一維再填滿列。第一層 7x7x3 = 147，只要 2 次。硬體要能在同一個 cycle 讀到不同像素的 activation。
  由 `onnxim-0007` 加入，只改運算指令，DRAM 讀寫不變。
- **沒有改寫成 MatMul**：MatMul 的輸入矩陣是展開後的 activation，3x3 的層從 DRAM 讀的 activation 會變成約 9 倍，不能和 P4a 比。

<!-- table:resways -->
| 運算 cycles（千），不含等資料 | 16x16 | 32x32 | 64x64 | 128x128 | 64x64 到 128x128 快幾倍 |
|---|---|---|---|---|---|
| ONNXim，逐一載入 kernel 位置 | 18,092 | 5,173 | 1,669 | 1,028 | 1.62 |
| Gemmini，照上游 ResNet-50 程式的做法（P5a 用 RTL 校正過的公式） | 17,424 | 5,107 | 1,838 | 877 | 2.09 |
| Gemmini，卷積全部用 LoopConv（同樣校正過） | 17,155 | 5,231 | 2,064 | 1,055 | 1.96 |
| 同上，沒有算同時進行的指令數上限（原本的推估，**已由 RTL 推翻**） | 16,929 | 4,608 | 1,394 | 572 | 2.44 |
| ONNXim，攤平 kernel | 16,135 | 4,067 | 1,092 | 401 | 2.73 |
| P4a 的公式 | 17,334 | 4,509 | 1,227 | 456 | 2.69 |
<!-- /table:resways -->

「上游 ResNet-50 程式的做法」是 gemmini-rocc-tests 的 `imagenet/resnet50.c`：33 個 stride 1 的 1x1 層用矩陣乘法，不受下面的上限影響；3x3 與 7x7 用 LoopConv。逐層的分配見 [`../rtl-scale/README.md`](../rtl-scale/README.md)「整個 ResNet-50」。

LoopConv 的 cycles 依 `LoopConv.scala` 的 `LoopConvExecute`、`gemmini.h` 的 `max_pixels_per_row`（Gemmini commit `8c3f9923a44a`、gemmini-rocc-tests `7c540b3adf1b`）逐層計算。P5a 用 11 種卷積、四種陣列的 RTL 對照，加入同時進行的指令數上限後誤差在 2% 以內；沒有這個上限的原本推估最多低估 61%：

- 它逐一處理 kernel 位置，但輸入 channel 不到陣列邊長的一半時，會把同一列的幾個像素合併，所以第一層是 7 次，不是 49 次。
- 每個運算指令只算一列輸出，載入下一塊 weight 前的最後一個指令至少佔 D cycles。ONNXim 一個指令最多算 D x D 個像素。
- **陣列內同時只能進行約 5 個運算指令**（`MeshWithDelays.scala` 的 tag queue 記錄陣列裡還沒算完的指令，只有 6 筆）。影像窄、陣列大時指令很短，陣列會空著等。ONNXim 的等待佇列有 D 筆，沒有這個限制。這是 Gemmini 現有設計加上一個指令只算一列造成的，不是大陣列本身的限制，見 [`../rtl-scale/README.md`](../rtl-scale/README.md)。

## ResNet-50：敏感度

時間相對於正式結果的變化：

<!-- table:ressens -->
| 卷積的算法 | 設定 | 正式結果（ms） | 第一次載入 weight 改回 2D - 1 | 每個運算指令只算一列輸出 | 記憶體與 DMA 不受限 |
|---|---|---|---|---|---|
| 逐一載入 kernel 位置 | `ws16_c1_hbm2x1_dma256_sp8192_acc1024` | 18.22 | +0.00% | +3.63% | — |
| 逐一載入 kernel 位置 | `ws32_c1_hbm2x1_dma256_sp8192_acc1024` | 5.25 | +0.02% | +10.10% | — |
| 逐一載入 kernel 位置 | `ws64_c1_hbm2x1_dma256_sp8192_acc1024` | 1.76 | +0.17% | +14.37% | -4.04% |
| 逐一載入 kernel 位置 | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 1.14 | +0.66% | +9.65% | -7.61% |
| 攤平 kernel | `ws16_c1_hbm2x1_dma256_sp8192_acc1024` | 16.26 | +0.00% | +3.97% | — |
| 攤平 kernel | `ws32_c1_hbm2x1_dma256_sp8192_acc1024` | 4.15 | +0.02% | +11.92% | — |
| 攤平 kernel | `ws64_c1_hbm2x1_dma256_sp8192_acc1024` | 1.18 | +0.26% | +21.14% | -6.01% |
| 攤平 kernel | `ws128_c1_hbm2x1_dma256_sp8192_acc1024` | 0.51 | +1.46% | +18.93% | -16.95% |
| 逐一載入 kernel 位置 | `ws128_c1_hbm2x1_dma64_sp8192_acc1024` | 1.58 | +0.16% | — | — |
| 逐一載入 kernel 位置 | `ws128_c1_hbm2x1_dma256_sp256_acc1024` | 3.19 | +0.33% | — | — |
| 逐一載入 kernel 位置 | `ws128_c1_hbm2x1_dma256_sp8192_acc256` | 1.21 | +1.47% | — | — |
| 攤平 kernel | `ws128_c1_hbm2x1_dma64_sp8192_acc1024` | 0.95 | +0.27% | — | — |
| 攤平 kernel | `ws128_c1_hbm2x1_dma256_sp256_acc1024` | 0.99 | +2.32% | — | — |
| 攤平 kernel | `ws128_c1_hbm2x1_dma256_sp8192_acc256` | 0.58 | +3.04% | — | — |
<!-- /table:ressens -->

- **第一次載入 weight 的 D + 15**：影響比 LLM 大，因為層多而短，陣列常停下來。結論不變。
- **每個運算指令只算一列輸出**：依 Gemmini 的 LoopConv，用 `patches/experiments/conv-row-commands.patch` 跑，沒有用在正式結果。**它只改指令的切法，沒有算同時進行的指令數上限，所以不能代表 Gemmini**：P5a 的 RTL 顯示，128x128 上輸出寬 28 以下的層，時間是這個實驗的 1.4～2.5 倍，64x64 換成 128x128 的好處也不同。
- 「記憶體與 DMA 不受限」說明還有多少時間花在等資料。16x16 與 32x32 本來就幾乎不等，沒有跑。

## ResNet-50：檢查

每次模擬都檢查：設定；節點清單；每一層的 activation、weight、殘差相加的讀取量，輸出的寫出量，MAC 數與運算指令數等於手算值；每一層的時間不小於陣列最少需要的 cycles；
總 MAC 是 4,089,184,256；總時間不小於 MAC ÷ 每 cycle MAC 數、搬運量 ÷ 尖峰頻寬、搬運量 ÷ DMA 寬度。
「手算值」由層的形狀與切塊算出，切塊由 `tiling.py` 重算並和 log 核對；另外檢查讀寫過的不重複位址剛好涵蓋每個 tensor，這一項不看切塊。`check_results.py` 再從 CSV 檢查一次。

這些檢查在正式掃描時抓到上游的一個錯誤：scratchpad 1 MiB 以下、第一層的 kernel 被切塊時，會多算 MAC、多讀 weight（`onnxim-0005` 已修正）。

<!-- table:resneg -->
| 植入的錯誤 | 預期 | 檢查結果 | 檢查回報的原因 |
|---|---|---|---|
| （對照組）128x128，基準設定 | PASS | PASS | — |
| （對照組）128x128，攤平 kernel | PASS | PASS | — |
| （對照組）scratchpad 1 MiB（kernel 有切塊） | PASS | PASS | — |
| （對照組）16x16 | PASS | PASS | — |
| （對照組）每個 tensor 的每個位址都有讀寫到 | PASS | PASS | — |
| （對照組）同上，攤平 kernel | PASS | PASS | — |
| （對照組）模型形狀和公開的 ONNX 檔相同 | PASS | PASS | — |
| （對照組）scratchpad 256 KiB，用搜尋的切塊 | PASS | PASS | — |
| 切塊：應為內建規則，用搜尋的切塊跑 | FAIL | FAIL | log 裡的卷積切塊和 ResNet-50 的各層對不起來；conv1 讀寫 {100: 314944, 101: 978432}／802816 bytes，應為 {100: 3190496, 101: 1053696}／802816；conv1 運算指令數 5096，應為 5488 |
| scratchpad 512 KiB，內建切塊（ONNXim 停在 assert，不是植入的錯誤） | FAIL | FAIL | 結束碼 -6；assert 失敗；沒有正常結束的訊息 |
| Simulator：Conv 的 weight 位址是上游原版 | FAIL | FAIL | conv1 讀寫 {100: 272384, 101: 20384}／802816 bytes，應為 {100: 272384, 101: 122304}／802816；layer1.0.downsample 讀寫 {100: 401408, 101: 512}／802816 bytes，應為 {100: 401408, 101: 65536}／802816；layer1.0.conv1 讀寫 {100: 200704, 101: 256}／200704 bytes，應為 {100: 200704, 101: 16384}／200704 |
| 同上，只用涵蓋範圍檢查 | FAIL | FAIL | weight 涵蓋 2233888 bytes，應為 25502912 |
| Simulator：沒有讀殘差相加的輸入（上游原版） | FAIL | FAIL | layer1.0.conv3 讀寫 {100: 401408, 101: 65536}／802816 bytes，應為 {100: 401408, 101: 65536, 103: 802816}／802816；layer1.1.conv3 讀寫 {100: 401408, 101: 65536}／802816 bytes，應為 {100: 401408, 101: 65536, 103: 802816}／802816；layer1.2.conv3 讀寫 {100: 401408, 101: 65536}／802816 bytes，應為 {100: 401408, 101: 65536, 103: 802816}／802816 |
| Simulator：kernel 切塊沒有上限（上游原版），scratchpad 1 MiB | FAIL | FAIL | conv1 讀寫 {100: 525280, 101: 306432}／802816 bytes，應為 {100: 525280, 101: 178752}／802816；conv1 MAC 數 202309632，應為 118013952；conv1 運算指令數 1596，應為 931 |
| Simulator：stride 不同的兩層共用切塊（上游原版） | FAIL | FAIL | log 裡的卷積切塊和 ResNet-50 的各層對不起來 |
| 模型：殘差相加寫成獨立的 Add，ONNXim 不認得 | FAIL | FAIL | 有不認得的運算，被當成空運算 |
| 模型：留著 BatchNormalization，ONNXim 不認得 | FAIL | FAIL | 有不認得的運算，被當成空運算 |
| 模型：有一層少了殘差相加 | FAIL | FAIL | layer3.2.conv3 讀寫 {100: 100352, 101: 262144}／200704 bytes，應為 {100: 100352, 101: 262144, 103: 200704}／200704；DRAM 讀寫合計 56001984 bytes，應為 56202688 |
| 同上，和公開的 ONNX 檔比較 | FAIL | FAIL | 卷積或殘差相加和公開檔不同（1 層） |
| 模型：stride 放在 1x1（v1） | FAIL | FAIL | log 裡的卷積切塊和 ResNet-50 的各層對不起來；layer2.0.conv1 讀寫 {100: 200704, 101: 32768}／100352 bytes，應為 {100: 802816, 101: 131072}／401408；layer2.0.conv1 MAC 數 25690112，應為 102760448 |
| 同上，和公開的 ONNX 檔比較 | FAIL | FAIL | 卷積或殘差相加和公開檔不同（41 層） |
| 模型：少一個 block | FAIL | FAIL | 層的清單不符：多 []，少 ['layer3.5.conv1', 'layer3.5.conv2', 'layer3.5.conv3'] |
| 模型：應為原本的做法，跑成攤平 kernel | FAIL | FAIL | conv1 運算指令數 26，應為 637；conv1 時間 25666 小於陣列最少需要的 614656 cycles；layer1.0.conv2 運算指令數 20，應為 36 |
| 模型：應為攤平 kernel，跑成原本的做法 | FAIL | FAIL | conv1 運算指令數 637，應為 26；layer1.0.conv2 運算指令數 36，應為 20；layer1.1.conv2 運算指令數 36，應為 20 |
| precision：INT8 設成 2 bytes | FAIL | FAIL | log 裡的卷積切塊和 ResNet-50 的各層對不起來；conv1 讀寫 {100: 465920, 101: 244608}／1605632 bytes，應為 {100: 272384, 101: 122304}／802816；layer1.0.downsample 讀寫 {100: 802816, 101: 131072}／1605632 bytes，應為 {100: 401408, 101: 65536}／802816 |
| 陣列：應為 128x128，設成 64x64 | FAIL | FAIL | 陣列尖峰 8192 GFLOPS，應為 32768；log 裡的卷積切塊和 ResNet-50 的各層對不起來；conv1 讀寫 {100: 197856, 101: 75264}／802816 bytes，應為 {100: 272384, 101: 122304}／802816 |
| 頻寬：1 個 stack 設成 16 個 channel | FAIL | FAIL | DRAM 尖峰 512 GB/s，應為 256 |
| DMA：應為 256 bytes/cycle，設成 64 | FAIL | FAIL | DMA 寬度 64 bytes/cycle，應為 256 |
| 容量：scratchpad 應為 8 MiB，設成 4 MiB | FAIL | FAIL | scratchpad／accumulator 是 4096／1024 KiB，應為 8192／1024；log 裡的卷積切塊和 ResNet-50 的各層對不起來；layer4.0.downsample 讀寫 {100: 100352, 101: 2097152}／100352 bytes，應為 {100: 50176, 101: 2097152}／100352 |
| 容量：accumulator 應為 1 MiB，設成 256 KiB | FAIL | FAIL | scratchpad／accumulator 是 8192／256 KiB，應為 8192／1024；log 裡的卷積切塊和 ResNet-50 的各層對不起來；conv1 讀寫 {100: 738304, 101: 526848}／802816 bytes，應為 {100: 272384, 101: 122304}／802816 |
| log：少一層（layer2.1.conv2） | FAIL | FAIL | 層的清單不符：多 []，少 ['layer2.1.conv2'] |
| log：conv1 的時間改成比陣列最少需要的少 1 cycle | FAIL | FAIL | conv1 時間 614655 小於陣列最少需要的 614656 cycles |
| log：總時間改成比搬運量 ÷ 尖峰頻寬少 1 cycle | FAIL | FAIL | 總時間小於 MAC 數 ÷ 每 cycle MAC 數；總時間小於搬運量 ÷ 尖峰頻寬；總時間小於搬運量 ÷ DMA 寬度 |
| log：DMA 64，總時間改成比搬運量 ÷ DMA 寬度少 1 cycle | FAIL | FAIL | 總時間小於搬運量 ÷ DMA 寬度 |
| log：16x16，總時間改成比 MAC 下限少 1 cycle | FAIL | FAIL | 總時間小於 MAC 數 ÷ 每 cycle MAC 數 |
| （對照組）results.csv 與 resnet50_ops.csv 沒有修改 | PASS | PASS | — |
| results.csv：少一列 | FAIL | FAIL | 列不完整：少 [('resnet50', 'ws128_c1_hbm2x1_dma256_sp8192_acc1024')]，多 []，共 59 列；各 op 的 CSV 有多餘的列：('resnet50', 'ws128_c1_hbm2x1_dma256_sp8192_acc1024') |
| results.csv：model_cycles 被改過 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：利用率不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：各 op 的時間合計和總時間（LLM 是每層）差 -991 cycles，超過最後寫出需要的時間；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：陣列工作、只有向量單元工作、全部閒置的 cycles 合計不等於總時間 |
| results.csv：陣列欄位和設定檔名不同 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：設定檔名、欄位與 configs/ 的內容不一致；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：利用率不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：P4a 的預測和公式不符 |
| results.csv：P4a 的下限被改過 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：P4a 的預測和公式不符 |
| results.csv：checker 是 FAIL 卻留著結果 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：checker 不是 PASS，卻留有結果 |
| 兩個 CSV、兩種算法：activation 讀取量一起少一半 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：conv1 的 act_read_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：layer1.0.downsample 的 act_read_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：layer1.0.conv1 的 act_read_bytes 和手算不符 |
| 兩個 CSV、兩種算法：沒有讀 activation | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：conv1 的 act_read_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：layer1.0.downsample 的 act_read_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：layer1.0.conv1 的 act_read_bytes 和手算不符 |
| 兩個 CSV、兩種算法：所有搬運量一起變成 2 倍 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：conv1 的 act_read_bytes、weight_read_bytes、write_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：layer1.0.downsample 的 act_read_bytes、weight_read_bytes、write_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：layer1.0.conv1 的 act_read_bytes、weight_read_bytes、write_bytes 和手算不符 |
| results.csv：閒置比例被改過 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：閒置或只有向量單元工作的比例和各 op 的合計不符 |
| results.csv：P4a 的限制因素被改過 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：P4a 的預測和公式不符 |
| results.csv：填了每秒 token 數 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：ResNet-50 不該有 token 數、每秒 token 數或輸出層 log |
| results.csv：log 指到別的檔案 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：log 的檔名和工作負載、設定不符 |
| resnet50_ops.csv：P4a 的運算 cycles 被改過 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：conv1 的 p4a_compute_cycles 和手算不符 |
| resnet50_ops.csv：conv1 的 weight 讀取量少一半 | FAIL | FAIL | resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：conv1 的 weight_read_bytes 和手算不符；resnet50 ws128_c1_hbm2x1_dma256_sp8192_acc1024：各 op 的搬運量合計不等於總量 |
<!-- /table:resneg -->

## ResNet-50：限制

- **兩種卷積算法都沒有對應的 RTL，而且沒有模擬 Gemmini 同時進行的指令數上限。** Gemmini 照上游 ResNet-50 程式的做法，只算運算約要 1.84 ms（64x64）與 0.88 ms（128x128），公式由 P5a 的 RTL 校正；64x64 的這個時間，已經和這裡不攤平 kernel 的端到端時間（1.76 ms）差不多。有這個上限時的端到端時間還沒有模擬，由 P4d 處理。
- ONNXim 不會把 activation 留在 scratchpad 給下一層用，所以搬運量、DMA 與頻寬的需求偏高，scratchpad 加大的好處看不到。這方面 P4a 是樂觀的一端，ONNXim 是保守的一端。
- 沒有模擬 scratchpad bank 衝突、DMA 指令數上限、CPU 發指令的時間，這些會讓實際更慢；切塊與 activation 重讀則讓模擬偏慢。
- scratchpad 512 KiB 沒有內建切塊的結果，見「scratchpad 與 accumulator」。
- pooling、bias 沒有算（合計約總搬運量的 1～2%）。requantization 沒有算時間。
- 只有 batch 1。batch 加大時，1x1 與最後一階段的層利用率會上升，這裡沒有驗證。
- HBM2 模型的限制和 LLM 相同。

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
- 64x64x64 以上的 12 個點，T1 誤差最大 2.93%；全部 18 個點最大 5.50%。
- 以 cycle 數看，ONNXim 減 RTL 在 16x16 是 -18～-4，在 32x32 是 -15～-4，不隨矩陣變大而增加。
- 加速比：64x64x64 以上最大誤差 1.9%；全部 9 個案例中有 0 個超過 5%，最大 2.8%。
- 記憶體速度（2 種）與切塊方式（2 種）組合出的 72 次模擬全部通過單次檢查：是；18 個點中有 18 個在 4 種組合下 cycle 數完全相同；運算中途等資料的 cycle 數最大為 0。
- 同一個定義下（見下表），ONNXim 減 RTL 在 16x16 是 +0～+3，在 32x32 是 +0～+3。
- 下面的公式與模擬結果相同的有 72/72。
<!-- /table:summary -->

<!-- table:t1 -->
| 案例 MxKxN | 64x64x64 以上 | 16x16 RTL | ONNXim | 誤差 | 32x32 RTL | ONNXim | 誤差 | 加速比 RTL | ONNXim | 誤差 | 加速比 5% 以內 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16x16x16 | 否 | 81 | 77 | -4.94% | 129 | 125 | -3.10% | 0.628 | 0.616 | -1.9% | PASS |
| 32x32x32 | 否 | 200 | 189 | -5.50% | 145 | 141 | -2.76% | 1.379 | 1.340 | -2.8% | PASS |
| 64x64x64 | 是 | 1097 | 1085 | -1.09% | 376 | 365 | -2.93% | 2.918 | 2.973 | +1.9% | PASS |
| 128x128x128 | 是 | 8265 | 8253 | -0.15% | 2169 | 2157 | -0.55% | 3.811 | 3.826 | +0.4% | PASS |
| 256x64x64 | 是 | 4170 | 4157 | -0.31% | 1145 | 1133 | -1.05% | 3.642 | 3.669 | +0.7% | PASS |
| 64x256x64 | 是 | 4169 | 4157 | -0.29% | 1144 | 1133 | -0.96% | 3.644 | 3.669 | +0.7% | PASS |
| 64x64x256 | 是 | 4169 | 4157 | -0.29% | 1144 | 1133 | -0.96% | 3.644 | 3.669 | +0.7% | PASS |
| 1x256x256 | 否 | 4157 | 4145 | -0.29% | 2140 | 2129 | -0.51% | 1.943 | 1.947 | +0.2% | PASS |
| 128x1024x64 | 是 | 32847 | 32829 | -0.05% | 8316 | 8301 | -0.18% | 3.950 | 3.955 | +0.1% | PASS |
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
| 16x16x16 | 81 | 77 | 77 | +0 | 129 | 125 | 125 | +0 | -1.9% | +0.0% |
| 32x32x32 | 200 | 189 | 189 | +0 | 145 | 141 | 141 | +0 | -2.8% | +0.0% |
| 64x64x64 | 1097 | 1085 | 1085 | +0 | 376 | 365 | 365 | +0 | +1.9% | +0.0% |
| 128x128x128 | 8265 | 8253 | 8253 | +0 | 2169 | 2157 | 2157 | +0 | +0.4% | +0.0% |
| 256x64x64 | 4170 | 4157 | 4157 | +0 | 1145 | 1133 | 1133 | +0 | +0.7% | +0.0% |
| 64x256x64 | 4169 | 4157 | 4157 | +0 | 1144 | 1133 | 1133 | +0 | +0.7% | +0.0% |
| 64x64x256 | 4169 | 4157 | 4157 | +0 | 1144 | 1133 | 1133 | +0 | +0.7% | +0.0% |
| 1x256x256 | 4157 | 4142 | 4145 | +3 | 2140 | 2126 | 2129 | +3 | +0.2% | -0.1% |
| 128x1024x64 | 32847 | 32829 | 32829 | +0 | 8316 | 8301 | 8301 | +0 | +0.1% | +0.0% |
<!-- /table:samedef -->

### 第一次載入 weight 的時間

B 是塊數，r 是最後一塊 A 的列數、至少 4：

| | 公式 | 來源 |
|---|---|---|
| RTL，P3 的 T1 | `B*D + r + 2D + 25` | `arch-explore/README.md` |
| RTL，同定義 | `B*D + r + 2D + 13` | 上表；1x256x256 只寫一列，實際再少 3 |
| ONNXim 上游原版 | `B*D + r + 3D - 3` | `src/SystolicWS.cc`：第一次載入 weight 是 2D-1，資料走過陣列是 2D-2+r，後續每塊間隔 D |
| ONNXim 修改後 | `B*D + r + 2D + 13` | 第一次載入改成 D+15，其他不變 |

兩邊都把「載入下一塊 weight」和「計算目前這塊」重疊，所以主要項 `B*D` 相同。上游原版比 RTL 的同定義多 `D - 16`：16x16 剛好沒有差別，32x32 固定多 16 cycles。
大矩陣可以忽略；總共只有一百多 cycles 的小案例，加速比因此偏低 10%～11%（同定義）。修改後剩下的 2%～3% 來自兩邊量法不同。

**哪些有根據，哪些是假設：**

- 常數 15 來自 D = 16、32 的 RTL monitor（`rtl_monitor.csv`）。用在 D = 64、128 原本是假設，**P5a 用相同方法量了 8 個點，都剛好是 D + 15**（`../rtl-scale/matmul_first_load.csv`），所以不再是假設。
- 改回上游的 2D - 1 時，陣列每次閒置後重新開始會多算 D - 16 cycles：64x64 是 48，128x128 是 112。
  用修改前的版本重跑 LLM 的代表設定，差別很小，見「LLM：敏感度」。

`run_experiments.py` 同時跑修改前與修改後，並核對兩者都和上面的公式相同：

<!-- table:expload -->
| 案例 MxKxN | 校正用的 9 個案例 | 16x16 RTL T1 | 修改前 | 修改後 | 32x32 RTL T1 | 修改前 | 修改後 | 加速比誤差（修改前） | 加速比誤差（修改後） |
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
修改後，校正用的 9 個案例加速比誤差最大 2.8%、T1 誤差最大 5.5%；另外 5 個 P3 加測案例，加速比誤差最大由 0.5% 變成 0.4%，本來就準。
<!-- /table:exploadsum -->

**這個表能證明什麼：** 前 9 個案例變好，是因為常數就是照 RTL 定的，不能當成獨立驗證。
5 個加測案例沒有參與定常數，但它們都比較大，**修改前就已經準，所以不能拿來證明小案例的修正是對的**；它們只說明修改沒有讓大案例變差。
小案例只有 16x16x16 與 32x32x32 兩種，沒有其他 RTL 量測可以做獨立驗證。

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

## Conv 的讀寫量

**根因**（`src/operations/ConvWS.cc`，修正前只影響 Conv，MatMul 用的是 `GemmWS.cc`）：

| 錯誤 | 原因 | 影響 |
|---|---|---|
| weight 少讀 | `make_weight_address()` 在 `NHWC` 只算到「第幾組輸出 channel」（`M / core_width`），沒有乘上每組的寬度，也沒有加組內的位置。一組 D 個輸出 channel 全部落在同一段位址，重複的位址被合併成一次讀取 | D x D 的一塊只讀 D bytes（一次至少讀 32 bytes），128x128 只剩 0.8% |
| activation 漏讀 | 讀取的迴圈每隔 stride 取一列、一行。只有 1x1 kernel 才對；3x3 與 7x7 每一列都用得到 | stride 2 的 3x3 只讀到四分之一 |
| 切塊後讀錯列 | 輸入的起始列用「輸出的起始列」，沒有乘 stride | stride 2 且輸出高或寬有切塊時，重複讀前半、沒讀後半 |
| 輸出多寫 | 寫出時，輸出 channel 的上限用整層，不是用這一塊 | 只在切塊的 channel 數不是陣列邊長的倍數時發生 |

修正後，陣列一次載入的 weight（最多 D x D）在 DRAM 中連續存放。這是假設 weight 事先依切塊排好，符合一般編譯器的做法，但不是 ONNXim 上游寫明的格式。

**怎麼檢查**（`check_conv_bytes.py`）：由卷積定義手算的 weight bytes 與 MAC 數；讀過的不重複位址必須剛好涵蓋整個 weight 與用得到的 activation；總讀寫量必須等於依切塊獨立算出的值。

<!-- table:convsum -->
單層卷積 188 個設定，188 個 PASS：12 種手算的卷積（四種陣列、兩種容量），加上 ResNet-50 的 23 種不重複的卷積層（四種陣列）。weight bytes 與 MAC 數另外和 P4a 的 `workloads.csv` 核對。
negative test：10 個植入的錯誤都抓得到，3 個對照組都 PASS。
<!-- /table:convsum -->

weight bytes，scratchpad 8 MiB、accumulator 1 MiB。channel 不是 32 的倍數時，因為一次至少讀 32 bytes，會比手算值略多；128x128 時卷積有切塊的，還會多出重讀。右邊四欄是上游原版：

<!-- table:convhand -->
| 輸入、kernel、channel | 手算的 weight bytes | 16x16 讀取 | 32x32 讀取 | 64x64 讀取 | 128x128 讀取 | 16x16 上游原版 | 32x32 上游原版 | 64x64 上游原版 | 128x128 上游原版 |
|---|---|---|---|---|---|---|---|---|---|
| 8x8，1x1，stride 1，256 → 256 | 65536 | 65536 | 65536 | 65536 | 65536 | 8192 | 2048 | 1024 | 512 |
| 16x16，3x3，stride 1，64 → 64 | 36864 | 36864 | 36864 | 36864 | 36864 | 4608 | 1152 | 576 | 576 |
| 16x16，3x3，stride 2，64 → 128 | 73728 | 73728 | 73728 | 73728 | 73728 | 9216 | 2304 | 1152 | 576 |
| 16x16，1x1，stride 2，128 → 256 | 32768 | 32768 | 32768 | 32768 | 32768 | 4096 | 1024 | 512 | 256 |
| 32x32，7x7，stride 2，3 → 64 | 9408 | 12544 | 9408 | 9408 | 9408 | 6272 | 3136 | 1568 | 1568 |
| 14x14，5x5，stride 1，48 → 96 | 115200 | 115200 | 115200 | 115200 | 115200 | 14400 | 4800 | 3200 | 1600 |
| 12x12，3x3，stride 1，40 → 72 | 25920 | 25920 | 25920 | 25920 | 25920 | 4320 | 1728 | 1152 | 576 |
| 12x12，1x1，stride 1，100 → 50 | 5000 | 5024 | 5024 | 5024 | 5024 | 896 | 256 | 128 | 128 |
| 13x13，3x3，stride 2，20 → 130 | 23400 | 23808 | 23616 | 23616 | 23616 | 5184 | 1440 | 864 | 576 |
| 15x15，3x3，stride 2，33 → 17 | 5049 | 6272 | 5568 | 5312 | 5312 | 1728 | 576 | 576 | 576 |
| 14x14，3x3，stride 1，256 → 256 | 589824 | 589824 | 589824 | 589824 | 589824 | 73728 | 18432 | 9216 | 4608 |
| 14x14，3x3，stride 2，256 → 512 | 1179648 | 1179648 | 1179648 | 1179648 | 1179648 | 147456 | 36864 | 18432 | 9216 |
<!-- /table:convhand -->

上游原版在 ResNet-50 各卷積層讀寫的總量，佔應有值的比例（只算不重複的層；修正後都是 100%）：

<!-- table:convr50 -->
| 陣列 | weight 讀取 | activation 讀取 | 輸出寫出 |
|---|---|---|---|
| 16x16 | 12.8% | 94.9% | 100.0% |
| 32x32 | 3.2% | 94.6% | 100.0% |
| 64x64 | 1.7% | 92.6% | 100.0% |
| 128x128 | 0.9% | 90.4% | 100.0% |
<!-- /table:convr50 -->

**整個 ResNet-50**（53 個卷積加 fc，單一模型）也檢查過 weight 剛好全部讀到。這是檢查讀寫量用的，**不是正式結果**，`conv_model.csv` 的 `sim_cycles` 不可引用。

<!-- table:convmodel -->
| 陣列 | MAC 數 | 模型的 weight bytes | 讀到的不重複 weight | weight 總讀取量 | 檢查 | ONNXim 的算法：運算 cycles | P4a 預測的運算 cycles | 倍數 |
|---|---|---|---|---|---|---|---|---|
| 16x16 | 4089184256 | 25502912 | 25502912 | 26343680 | PASS | 18092032 | 17333770 | 1.04 |
| 32x32 | 4089184256 | 25502912 | 25502912 | 25531136 | PASS | 5170944 | 4508671 | 1.15 |
| 64x64 | 4089184256 | 25502912 | 25502912 | 25814528 | PASS | 1669248 | 1226783 | 1.36 |
| 128x128 | 4089184256 | 25502912 | 25502912 | 26353088 | PASS | 1027488 | 456479 | 2.25 |
<!-- /table:convmodel -->

- **最後三欄是算法的差異**：ONNXim 對 kernel 的每個位置各載入一次 weight，每次只用 C 列；P4a 把 kernel^2 x C 攤平後填滿陣列。
  例如第一層 7x7、3 個輸入 channel，在 128x128 要 49 x 12544 = 614656 cycles，P4a 是 25088。正式結果因此跑兩種算法，見「ResNet-50：卷積的兩種算法」。
- accumulator 太小時，輸出的高或寬會被切塊，weight 就要重讀。例如 1 MiB、128x128 的第一層切成 13 塊，weight 讀 13 次。
- 用同一個 checker 掃過另外 1152 個組合（陣列 32～128、scratchpad 256 KiB～1 MiB），全部 PASS（`check_conv_bytes.py --sweep`，約 1 分鐘，只印結果，不寫 CSV）。

negative test（期望值不變，只換掉模擬器或模型）：

<!-- table:convneg -->
| 植入的錯誤 | 預期 | 檢查結果 | 檢查回報的原因 |
|---|---|---|---|
| （對照組）3x3、stride 1 | PASS | PASS | — |
| （對照組）3x3、stride 2，切塊 | PASS | PASS | — |
| 上游原版的 ConvWS.cc，3x3、stride 1 | FAIL | FAIL | weight 讀取涵蓋 1152 bytes，應為 36864；weight 讀取 1152 bytes，應為 36864 |
| 只把 weight 位址改回上游 | FAIL | FAIL | weight 讀取涵蓋 1152 bytes，應為 36864；weight 讀取 1152 bytes，應為 36864 |
| 只把 activation 改回每隔 stride 取一列 | FAIL | FAIL | activation 讀取涵蓋 4096 bytes，應為 16384；activation 讀取 4096 bytes，應為 16384 |
| 只把塊的位移改回沒有乘 stride | FAIL | FAIL | activation 讀取涵蓋 258048 bytes，應為 401408 |
| （對照組）每塊的輸出 channel 不是陣列邊長的倍數 | PASS | PASS | — |
| 只拿掉寫出時輸出 channel 的上限 | FAIL | FAIL | 輸出寫出 75264 bytes，應為 62720 |
| 模型：應為 stride 2，跑成 stride 1 | FAIL | FAIL | MAC 數 18874368，應為 4718592；輸出寫出涵蓋 32768 bytes，應為 8192；輸出寫出 32768 bytes，應為 8192 |
| 模型：應為 3x3，跑成 1x1 | FAIL | FAIL | MAC 數 1048576，應為 9437184；總時間小於物理下限；weight 讀取涵蓋 4096 bytes，應為 36864；weight 讀取 4096 bytes，應為 36864；activation 讀取 16384 bytes，應為 14400 |
| 模型：輸出 channel 應為 64，跑成 63 | FAIL | FAIL | MAC 數 9289728，應為 9437184；weight 讀取涵蓋 36288 bytes，應為 36864；輸出寫出涵蓋 16128 bytes，應為 16384；輸出寫出 32000 bytes，應為 16384 |
| 陣列：要 32x32，設成 64x64 | FAIL | FAIL | 陣列或容量不對：Systolic Array Throughput: 8192 GFLOPS, Spad size: 8192 KB, Accumulator size: 1024 KB；總時間小於物理下限 |
| depthwise 卷積（ONNXim 沒有實作） | FAIL | FAIL | 結束碼 1；log 有 [error]；有 group／depthwise 卷積，ONNXim 沒有實作它的運算；有沒設定延遲的向量運算；沒有正常結束的訊息 |
<!-- /table:convneg -->

**沒有修正、使用時要注意的：**

- group 與 depthwise 卷積：ONNXim 沒有產生運算指令，會停在錯誤；`log_errors()` 會判 FAIL。ResNet-50 用不到。
- bias：讀 bias 的程式在上游被註解掉，有 bias 也不會讀。ResNet-50 每個輸出 channel 一個 32-bit bias，共約 0.11 MB，是 weight 的 0.4%。
- 獨立的 `Add` 不認得，會當成空運算；殘差相加要寫成 `FusedConv` 的第 4 個輸入（上游沒有讀它，由 `onnxim-0006` 補上）。pooling 與 global average pooling 是 0 cycle、不讀寫記憶體。P4a 也沒有把 bias 與 pooling 算進去。

## negative test

每一項都用正式流程的同一組檢查，期望值不變，只改設定、模型或 log。

<!-- table:negative -->
| 植入的錯誤 | 預期 | 檢查結果 | 檢查回報的原因 |
|---|---|---|---|
| （對照組）16x16、1 個 stack、INT8 | PASS | PASS | — |
| （對照組）DRAM 1 個 stack | PASS | PASS | — |
| （對照組）加速比條件，16x16x16 | PASS | PASS | — |
| 第一次載入 weight 改回 2D - 1 cycles，16x16x16 | FAIL | FAIL | 加速比誤差 -13.0% |
| （對照組）加速比條件，32x32x32 | PASS | PASS | — |
| 第一次載入 weight 改回 2D - 1 cycles，32x32x32 | FAIL | FAIL | 加速比誤差 -12.7% |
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
| `icnt_injection_ports_per_core` | 每個 core 每個 interconnect cycle 最多送出、收回幾個要求。DMA 寬度 = 這個值 x 32 bytes（`icnt_freq` 與 core 同為 1 GHz 時）。DMA 16 用 1 個 port、`icnt_freq` 500 MHz 表示 |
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

- **Conv 的兩種算法沒有對應的 RTL**，只檢查過讀寫量、MAC 數與運算指令數，也沒有模擬 Gemmini 同時進行的指令數上限。見「ResNet-50：卷積的兩種算法」。
- MatMul 的輸出寬度不是 32 的倍數、又分成多次寫出時，寫出量比 `check_run()` 的期望值少，會判 FAIL：`GemmWS.cc` 每 32 個元素只送一個要求，
  沒有算跨越 32 bytes 邊界而要多寫的部分。輸出仍然全部寫到，只是少算重複寫的邊界。Llama 3 8B 的尺寸都是 32 的倍數，不受影響；ResNet-50 的 fc（1x2048x1000）是對的。`check_conv_bytes.py --sweep` 會列出這兩種情況。
- **沒有模擬 P3 發現的兩個瓶頸**：scratchpad bank 每個 cycle 只能讀或寫一列（`Sram.cc` 沒有 port 限制），以及同時處理的 DMA 指令數上限。只看這兩項，端到端時間會偏樂觀；prefill 與 ResNet-50 另有相反方向的誤差，見「LLM：限制」與「ResNet-50：限制」。
- 陣列邊長小於 32 且 INT8 時，每塊輸出一列不到 32 bytes，但仍寫一個 32-byte 要求，所以 16x16 的寫出量是實際的兩倍。
- interconnect 的 `simple` 模型沒有佇列上限。
- 只校正了單一 MatMul。LLM 的其他運算（softmax、LayerNorm 等向量運算）與多核心沒有對照過 RTL。LLM 專屬的限制見「LLM：限制」。
- 這裡的運算校正只用 16x16 與 32x32；64x64 與 128x128 的對照在 `../rtl-scale/`（P5a），同樣的條件全部通過。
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
| `onnxim-0001-log-and-tools.patch` | 印出運算時間戳記、MAC 數、DRAM bytes、依 operand 分開的讀寫量；讓 CMake 可以加入 `bw_test` | 上游沒有印出這些數字。`check_log_patch.py` 確認加上前後總 cycle 數相同 |
| `onnxim-0002-weight-load.patch` | 陣列閒置後第一次載入 weight：2D - 1 改成 D + 15 cycles | 依 D = 16、32 的 RTL monitor（`project-plan.md` D10）；64、128 後來由 P5a 的 RTL 證實。patch 內的註解寫於 P5a 之前，仍寫 64、128 是假設；只改註解也要重新套用與編譯，所以沒有改 |
| `onnxim-0003-conv-addresses.patch` | Conv 的 weight 位址、activation 讀取範圍、輸出 channel 上限 | 上游的錯誤，見「Conv 的讀寫量」 |
| `onnxim-0004-op-log.patch` | 依 op 分開印出讀寫量、MAC，以及陣列、向量單元有沒有在工作的 cycles | 同 0001；`check_log_patch.py` 一起檢查 |
| `onnxim-0005-conv-tiling.patch` | Conv 的 kernel 被切塊而且除不盡時，最後一塊加上上限；stride 不同的兩層分開切塊 | 上游的錯誤：前者多算 MAC、多讀 weight；後者讓 stride 1 的層沿用 stride 2 的切塊，scratchpad 小時明顯變慢。scratchpad 4 MiB 以上不受影響 |
| `onnxim-0006-conv-residual.patch` | `FusedConv` 的第 4 個輸入（殘差相加）讀進 accumulator | 上游把這段註解掉，讀取量沒有算 |
| `onnxim-0007-conv-flatten.patch` | 節點有 `open_npu_flatten_kernel` 屬性時，把 kernel 攤平填滿陣列；沒有這個屬性時行為不變 | 和 P4a 的假設用相同的算法比較 |
| `onnxim-0008-attention-tail.patch` | attention 每一批 query 最後的向量除法與乘法，長度由整個 prompt 改成這一批 | 上游的錯誤，見「LLM：ONNXim 怎麼模擬 Llama」 |
| `booksim-0001-clang.patch` | 前置宣告改寫法、補 `#include <sstream>` | Apple clang 不接受原本的寫法；不影響行為 |
| `ramulator2-0001-clang.patch` | 補 `template` 關鍵字 | 同上 |

`setup.sh` 會記下套用後的內容；patch 更新過，或原始碼和上次不同時，先還原成上游再依序套用。

編譯時保留 `assert`（不加 `-DNDEBUG`），不合理的設定會直接停止。

`check_log_patch.py` 也會跑上游的 ResNet-18 範例，能正常結束。它的 pooling 沒有計入時間，不可引用。
