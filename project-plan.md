# open-npu 專案規劃書

> 這裡寫目標、決策、階段與目錄結構。目前做到哪裡看 [`status.md`](status.md)，工具版本看 [`toolchain.md`](toolchain.md)，
> 檔案格式看 [`docs/data-structures.md`](docs/data-structures.md)。

## 1. 目標

1. 盤點開源 NPU，知道哪些能用、能改、授權允不允許。
2. 在 QEMU + qbox 虛擬平台上，用開源 NPU 跑通一個影像辨識 demo。
3. 用可產生 RTL 的開源 NPU 做 AI 推論 NPU 的架構探討：陣列大小、dataflow、記憶體容量與頻寬。

第 3 點對應的課題，推定是 `~/claude_prjs/arvinsa-virtual-sim/examples/ai_inference_soc`（自研雲端推論 TPU）。
**這是推定，使用者還沒有逐字確認。**

不在範圍內：實體設計、面積、頻率與功耗；修改 `~/claude_prjs/qbox` 或 `~/claude_prjs/arvinsa-virtual-sim`（只讀）。

## 2. 決策紀錄

| # | 日期 | 決策 | 理由 |
|---|---|---|---|
| D1 | 2026-12-24 | 影像辨識 demo 用 Google Coral NPU，以官方指令集模擬器 MPACT 接上 qbox | 開源、有現成模擬器與 TFLite Micro 流程。它是小型邊緣 NPU，只用來走通流程，不拿來推論雲端 TPU 的規格 |
| D2 | 2026-12-24 | 架構探討以 Gemmini 為參考架構，SCALE-Sim 為主要估算工具 | Gemmini 的參數（mesh、scratchpad、accumulator、bank、DMA 寬度）和 `tpu-uarch-spec.yaml` 的欄位幾乎一對一，而且能產生 RTL 來校正估算 |
| D3 | 2026-12-24 | 先比 16×16 與 32×32；差異解釋得通，才做 64×64 與 128×128 | 先確認 SCALE-Sim 的相對比較可不可信，再用它探索大陣列 |
| D4 | 2026-12-24 | 目標模型：8B 等級 LLM（INT8，prefill 與 decode 分開看），ResNet-50 當對照 | 兩者的矩陣形狀差很多，陣列大小的取捨會不同 |
| D5 | 2026-12-24 | 有比較結果後，才決定繼續改 Gemmini，或把參數交給自家的 RTL 產生器 | 目前沒有數據可以支持任何一邊 |
| D6 | 2026-12-24 | 任何結果要寫進 `tpu-uarch-spec.yaml` 或 `ais_tpu`，先取得使用者同意 | 那是另一個 repo |
| D7 | 2026-12-24 | 專案以 MIT 授權公開在 GitHub | 使用者決定 |
| D8 | 2026-12-24 | A53 平台與開機程式以 qbox 官方範例為基礎（`vp/platform/base.lua`、`vp/fw/host/` 的 `start.S`、`host.ld`、`build.sh`） | 來源單純，授權清楚；不需要經過其他專案的 demo |
| D9 | 2026-12-24 | P4 改為先探討記憶體頻寬，再看陣列大小；用 ONNXim + HBM2，不先把 HBM 放進 Gemmini RTL | 目前 Gemmini 的記憶體匯流排只有 8 bytes/cycle（500 MHz 時 4 GB/s），只換 DRAM 模型不會變快；RTL 模擬 128×128 也太慢 |
| D10 | 2026-12-25 | ONNXim 第一次載入 weight 的時間依 RTL 改為 D + 15 cycles（原本 2D − 1）；加速比條件維持從嚴，9 個 WS 案例都要在 5% 以內 | 校正有 2 個小案例沒通過。使用者選擇修正模擬器，不放寬條件。常數由 16×16、32×32 的 RTL 得到，用在 64、128 當時是假設，P5a 的 RTL 已證實 |
| D11 | 2026-12-25 | ResNet-50 的卷積兩種算法都跑：ONNXim 原本的「kernel 每個位置各載入一次 weight」，以及和 P4a 相同的「攤平 kernel」；不改寫成 MatMul | 兩者在 128×128 差兩倍以上，只跑一種會得到不同的結論。改寫成 MatMul 會讓 activation 讀取量變成數倍。使用者 2026-12-25 確認 |
| D12 | 2026-12-25 | P5 先做 P5a：用 Gemmini 產生 64×64 RTL 並加測卷積，確認 P4 的推估，再決定改 Gemmini 或交給自家 RTL 產生器（P5b）。128×128 能建得起來就一起量 | P4 的 64×64、128×128、卷積時間都沒有 RTL 可以對照，直接選 RTL 路線的依據不足 |
| D13 | 2026-12-25 | P4c 延到 P5 方向確定之後；開始前仍要先問使用者 | 會改到 `arvinsa-virtual-sim`，而且要接什麼規格取決於 P5 |
| D14 | 2026-12-25 | 先把模型與架構探討完，再決定 RTL。P5a 的 RTL 只用來校正模型，不改 Gemmini；接著做 P4d；P5b 延到架構規格定案之後 | 使用者決定。準備 P5a 時讀 RTL 發現，Gemmini 同時進行的運算指令數有固定上限，ONNXim 沒有算進去；這是架構參數，要先在模型裡探討 |
| D15 | 2026-12-25 | P4d 選陣列切法時，用「問 512 tokens、回答 256 tokens」的總時間判斷；以 Llama 3 8B 為準，ResNet-50 只列出 | 使用者在看到任何掃描結果之前決定。prefill 與 decode 可能各有勝負，要先定好怎麼合成一個數字；256 接近一般聊天 |

## 3. 階段

| 階段 | 內容 | 完成條件 |
|---|---|---|
| P1 盤點 | 開源 NPU 清單、優缺點、適用場景 | HTML 報告，每個論點附來源 |
| P2 虛擬平台 demo | Cortex-A53 + Coral NPU，ResNet-8 辨識 CIFAR-10 | regression test 全部 PASS，negative test 都抓得到植入的錯誤 |
| P3 小陣列校正 | Gemmini 16×16、32×32 的 RTL cycle 數，對照 SCALE-Sim | 每個 cycle 數都通過結果比對；差異能歸到具體原因；獨立重跑一致 |
| P4a 頻寬需求 | 用 P3 對過 RTL 的公式，掃 16×16～128×128、記憶體頻寬與 scratchpad 容量 | P3 驗證通過才開始；公式對 P3 沒用過的案例也要準；每個設定都標明受運算或頻寬限制 |
| P4b HBM2 模擬 | ONNXim + HBM2：8B LLM（prefill、decode 分開）與 ResNet-50，陣列到 128×128 | 先通過 §3.1 的校正；結論附上頻寬、DMA 寬度、scratchpad 各自的影響 |
| P4c 虛擬平台接 HBM | 用 DRAMSys（SystemC/TLM-2.0）提供記憶體時間 | 延到 P5b 之後（D13）；會動到另一個 repo，做之前先問使用者 |
| P5a 大陣列與卷積的 RTL 對照 | Gemmini 64×64（可行時加 128×128）的 MatMul；16×16 起各種陣列的卷積 | 預測在量測之前固定；符合 §3.2 的條件，或說明不符合的原因並更正 P4 的結論 |
| P4d 架構參數探討 | 在模型加入「同時進行的運算指令數」並掃描；比較三種做法：加大這個上限、每個指令多餵幾列、用 4 個 64×64 取代 1 個 128×128 | P5a 校正完才開始；模型先重現 P5a 的 RTL cycle 數；更正 P4 的結論並定出架構規格 |
| P5b 決定 RTL 路線 | 改 Gemmini，或交給自家 RTL 產生器 | P4d 的架構規格定案後，由使用者決定（D14） |

### 3.1 P4 的設定與通過條件

**基準：** 一個 HBM2 stack，8 個 128-bit channel、2 Gb/s，尖峰 256 GB/s；NPU 時脈 1 GHz（假設值）；INT8。再往上掃 2 與 4 個 stack。

**為什麼用 ONNXim：** 它的 WS 計時把「載入下一塊 weight」和「計算目前這塊」重疊（`src/SystolicWS.cc`），和 Gemmini 的行為相同；SCALE-Sim 沒有重疊。
它也內附 128×128 WS 的設定與 Llama 3 8B 的模型描述。

**先校正，不通過就不看後面的結果：**

| 檢查 | 條件 |
|---|---|
| 只算運算，對照 P3 的 RTL（16×16、32×32） | 運算量 64×64×64 以上的案例，cycle 數誤差 10% 以內；16×16 → 32×32 的加速倍數誤差 5% 以內（9 個 WS 案例全部，見 D10） |
| HBM2 頻寬 | 用連續讀取實測，不可超過尖峰；記錄實際可達到的比例 |
| 物理下限 | 任何結果的時間都不可小於「搬運的 bytes ÷ 尖峰頻寬」與「MAC 數 ÷ 每 cycle MAC 數」 |
| negative test | 故意設錯頻寬或陣列大小，上面的檢查要抓得到 |

**讀 ONNXim 原始碼時發現、一定要處理的事**（commit `8599bee46b31`）：

- `llama3-8b.json` 預設 `run_single_layer: true`，只模擬 1 層。換算整個模型時，32 層與輸出層要分開計算。
- `precision` 預設 2 bytes，INT8 要改成 1；它同時套用在權重、activation 與 KV cache。
- 內附的 HBM2 timing 在原始碼中標註「需要更多來源」，所以 HBM2 的延遲細節可信度有限，結論以頻寬為主。
- 內建的 `simple` DRAM 在原始碼中標註有 bug，不使用。
- 官方只測過 Ubuntu 20.04；能不能在 macOS 執行要實測。

### 3.2 P5a 的設定與通過條件

以下在量到任何 64×64、128×128 或卷積的 RTL 結果之前寫定，看到結果後不放寬。

**要回答的問題：** P4 用在大陣列的運算時間（公式與 ONNXim）對不對；ResNet-50 由 64×64 換成 128×128 的好處，實際硬體的卷積做法落在哪裡。

| 檢查 | 條件 |
|---|---|
| 功能 | 每次量測都逐元素比對整個結果；比對沒過就沒有 cycle 數 |
| MatMul 只算運算（T1，WS，P3 的 9 個案例） | P3 的公式 `B×D + r + 2D + 25`：每個案例誤差 5% 以內 |
| ONNXim 只算運算，同樣 9 個案例 | 運算量 64×64×64 以上的案例誤差 10% 以內；每加大一級陣列的加速比誤差 5% 以內，9 個案例全部（和 §3.1 相同） |
| 第一次載入 weight 的時間 | 用 RTL monitor 量；和 D + 15 相差 2 cycles 以內 |
| 卷積只算運算 | P4b 由 Gemmini 原始碼推估的 cycles（`onnxim/resnet.py` 的 `gemmini_estimate`，改成單層）：每個案例誤差 10% 以內 |
| 可重現 | 同一設定重跑，cycle 數完全相同 |
| negative test | 改錯期望值、漏發運算、改錯卷積參數，checker 都要抓得到 |

- 預測寫進 CSV 並記下 SHA-256 之後，才開始量測。
- 為了放得下 128×128 而加大 scratchpad 或 accumulator 時，先用 32×32 或 64×64 確認容量不影響 T1。
- 端到端時間（T2）受 8 bytes/cycle 的記憶體匯流排限制，不能推論到 HBM，只記錄，不列通過條件。
- 面積、功耗與時脈仍不在範圍內。

**結果（2026-12-25）：** MatMul 只有 3 個量測前就知道的小案例不符，64×64、128×128 全部通過；卷積有 17／44 個點不符，原因是同時進行的運算指令數有上限，P4 的結論已更正。見 [`arch-explore/rtl-scale/README.md`](arch-explore/rtl-scale/README.md)。

### 3.3 P4d 要回答的問題

P5a 確認：Gemmini 陣列內同時只能進行約 5 個運算指令，LoopConv 一個指令又只算一列輸出，所以影像窄的卷積層在大陣列上會空等。

**比較基準用上游 ResNet-50 程式的做法**（`imagenet/resnet50.c`）：33 個 stride 1 的 1×1 層用矩陣乘法，不受這個上限影響；7×7、3×3 與 layer4 的 downsample 用 LoopConv；layer2、layer3 的 downsample 每列輸出做一次矩陣乘法。
只算運算（公式），128×128 約 0.88 ms，拿掉上限是 0.62 ms。「卷積全部用 LoopConv」（1.06 ms，沒有上限是 0.57 ms）另列一種，不當基準，否則會高估改硬體的好處。

1. **同時進行的指令數**要加到多少，128×128 才不會空等？加大之後，下一個限制是不是 16 筆的指令佇列（讀 RTL 的推測，沒有驗證）？
2. **每個指令多算幾列**：stride 1 的 1×1 層，上游程式已經用矩陣乘法做到（RTL 量過兩種形狀，在 128×128 比原本交給 LoopConv 快 2.8～3.0 倍）。剩下受影響的是 3×3 與 layer4 的 downsample，要怎麼改 LoopConv？和先把 activation 展開成矩陣（im2col，要多花展開時間與搬運量）相比呢？
3. **4 個 64×64 對 1 個 128×128**：PE 數相同，ResNet-50、prefill、decode 各是哪個快？多個陣列共用 HBM2 與 scratchpad 時，搬運量增加多少？
4. **端到端**：把這個上限加進 ONNXim，重跑 ResNet-50 的 HBM2 掃描。128×128 對 64×64 還快幾倍？DMA 256、scratchpad 1 MiB、accumulator 512 KiB 是否仍是合適的起點？

**答案（2026-12-26）：** 建議 4 個 64×64；1 個 HBM2 stack 時合計 scratchpad 2 MiB、accumulator 1 MiB。同時進行的指令數（Q = 12）或多列（Q = 6）只差不到 5%，由使用者決定。
這些只有模型依據，而且取決於每個陣列每 cycle 只載入一列 weight。四個問題的答案、什麼情況會改變選擇，見 [`arch-explore/arch-params/README.md`](arch-explore/arch-params/README.md)。

先決條件：模型要先重現 P5a 的 RTL cycle 數（`conv_measurements.csv` 44 點、`conv_wide_rows.csv`、`matmul_measurements.csv`）；通過條件在跑模型之前寫定，見 §3.4。

### 3.4 P4d 的設定與通過條件

2026-12-25 寫定，同一天依獨立審查修正（切塊方法、陣列切法的判斷方式、每個選項的軟體分配）。這時還沒有修改 ONNXim，也沒有跑過下面任何一個校正點或掃描點。看到結果後不放寬條件。

**做法：** 在 ONNXim 加入同時進行的運算指令數上限與 Gemmini 的卷積指令產生方式；先重現 P5a 的 RTL，再用 6 個沒量過的卷積檢驗；都通過才跑 34 個 HBM2 端到端模擬（另有 4 個有時間才跑）。
**比較原則：** 每種硬體都用它最快的軟體做法（切塊、weight 存放方式、哪些層交給 LoopConv），否則比到的是軟體，不是硬體。

**名詞：** Q 是 tag queue 筆數（記錄陣列內還沒算完的指令）。Gemmini 是 6，實際最多同時 Q − 1 = 5 個。本節的上限 6、12、24 都指 Q，也就是同時 5、11、23 個。

**寫條件時已經看過的數字**（公式與小試跑，所以下面的判斷規則不是盲測）：

| 來源 | 內容 |
|---|---|
| 公式，ResNet-50 照上游程式，只算運算 | 一個指令一列，Q = 6、不限：128×128 是 879、617 千 cycles，64×64 是 1,843、1,464 千 |
| 公式，同上，但 layer2、layer3 的 downsample 也交給 LoopConv（下面的「最快分配」） | 128×128：一列，Q = 6、12、24、不限是 831、595、547、547 千；多列是 505 千，和 Q 無關。64×64：一列 1,753、1,352、1,350、1,350 千；多列 1,237 千 |
| 公式，decode 的 attention，128×128 | ONNXim 對每塊 weight 發 4 個很短的指令（4 個 query head 各一個），Q = 6 時每塊 228 cycles，不限是 140。**P5a 說 decode 不受影響，指的是一般矩陣乘法；ONNXim 這種 attention 寫法會受影響**，batch 32 推估整體慢約 24% |
| 試跑（正式的 ONNXim，沒有上限；縮小的案例） | 一層、2 個 token、context 30：1 個 128×128 是 1,721 千 cycles，4 個 64×64 是 1,130 千（向量單元沒有調成總寬度相同） |
| 試跑（同上），矩陣乘法 32×4096×8192（像 decode batch 32），4 個 64×64 ÷ 1 個 128×128 的時間 | 大容量：內建切塊 0.80，搜尋切塊加 weight 連續存放 0.78。起點：內建 **1.39**，搜尋加連續存放 **0.75** |
| 試跑（同上），矩陣乘法 512×2048×4096（像 prefill 512） | 大容量：內建 1.26，搜尋 1.07。起點：內建 1.57，加連續存放 1.38 |

最後兩列說明兩件事：切塊與存放方式就能讓勝負反過來，所以要用同一套方法替兩邊找最快的軟體；而且 decode 與 prefill 很可能一快一慢，所以要先決定怎麼合成一個數字（見「怎麼下結論」）。

#### 模型怎麼改

修改寫成一個 patch，在 `.work/p4d/` 的 ONNXim 副本編譯（`lib.py` 已支援 `AE_ONNXIM_WORK`），P4b、P5a 用的 Simulator 不動。新欄位都不寫時，行為必須和原本完全相同。

| 要加的 | 檔案與函式（ONNXim `src/`） | 做法 |
|---|---|---|
| 上限 Q | `SimulationConfig.h` 的 `CoreConfig`、`Common.cc` 的 `initialize_config()`；`SystolicWS.cc` 的 `cycle()` | 設定 `tag_queue_entries`，0 或不寫是不限。記住最近 Q − 1 個指令何時讓出位置，新指令的 `start_cycle` 不得早於往前數第 Q − 1 個。不能只改 `can_issue_compute()` 的佇列長度：指令從 tile 到陣列要經過兩級，會多出原本沒有的等待 |
| 佔用時間 | 同上 | 2D + 1 + max(像素數, 4) cycles。多的 1 cycle 是看過 44 點才定的（P5a「給 P4d 的參考」）：少算或多算 1 cycle，和 RTL 的差距會隨 weight 塊數增加到約 3,000 cycles，用這個值則全部在 5～166 cycles。新案例大多分不出這 1 cycle，見校正的最後一段。結果可用的時間不改 |
| LoopConv | `operations/Conv.cc`（讀節點屬性）、`operations/ConvWS.cc` 的 `initialize_instructions()` | 新增一種指令產生方式，迴圈順序照 `LoopConv.scala`：輸出 channel、kernel 列、kernel 行、輸入 channel、輸出列、輸出行。kernel 同一列可合併的像素數同 `max_pixels_per_row`；一個指令算一列輸出中的最多 D 個像素 |
| 一個指令算多列 | 同上；`operations/Attention.cc` 的 `initialize_instructions()` | 設定 `merge_rows`。卷積：合併連續的整列，總數不超過 D；一列已達 D 時不變。attention：同一塊 weight 的幾個 query head 接成一長串，每 D 列一個指令 |
| attention 的指令不可超過 D 列 | `Attention.cc`，只在有設 Q 時 | ONNXim 現在把一個 head 的 query 全放進一個指令，prefill 512 tokens 是 252 列，Gemmini 做不到。沒有設 `merge_rows` 時，每個 head 各自每 D 列切一個指令 |
| ResNet-50 的兩種分配 | `Conv.cc`、`ConvWS.cc`；模型由新腳本產生 | 兩種都把 33 個 stride 1 的 1×1 當成一長列，每 D 個像素一個指令。**上游**：layer2、layer3 的 downsample 用切塊檔指定每塊一列輸出，每列重新載入 weight；其餘 18 層用 LoopConv。**最快**：這兩個 downsample 也交給 LoopConv，共 20 層 |
| 核對用的 log | `SystolicWS.cc` 的 `print_stats()` | 每個 core 印出生效的 Q、`merge_rows`、同時進行指令數的最大值、因上限而等待的 cycles |

- **2026-12-26 修正佔用時間（第一次新案例檢驗 FAIL 之後）：** 一塊 weight 的最後一個指令同時載入下一塊 weight，RTL 固定送滿 D 列，所以這個指令改用 2D + 1 + max(像素數, D)，其他指令不變。原因與結果見 `arch-explore/arch-params/README.md`。
  校正另外加一項：4 個 64×64 各算一個卷積，每個陣列的 cycles 都要等於 1 個 64×64。本節的條件與門檻沒有改，仍要用沒量過的新案例檢驗通過才能掃描。
- **2026-12-26 修正 attention 的等待（寫第二次預測之前）：** ONNXim 的三種寫法會造成硬體不需要的等待，已在有設 Q 或 `merge_rows` 時拿掉：softmax 乘 V 寫回輸入的同一個位址、較早的一塊被較晚的一塊卡住、前一個序列算完才開始下一個。KV head 落在 HBM2 同一個 bank 是硬體也會有的現象，沒有改。依據與影響見 `arch-explore/arch-params/README.md`。條件與門檻沒有改，校正已全部重跑。
  P4b 沒有上限的 LLM 仍包含這些等待，不能直接比，所以改用 Q = 1000 重跑，見「掃描的點」的 U1～U4。
  「不同序列可以重疊」是對軟體的假設，不重疊時的對照見同一節的 S1～S8。
- 不把 1×1 改寫成 MatMul 節點：讀寫量不變，也保留殘差相加（`GemmWS.cc` 沒有第 4 個輸入）。限制是切塊用 ONNXim 的卷積規則，不是上游 `tiled_matmul_auto()` 的。
- 和現有兩種卷積算法的關係：「逐一載入 kernel 位置」和 LoopConv 只差兩點，LoopConv 會合併 kernel 同一列的像素，而且一個指令最多 D 個像素（原本最多 D × D）。「攤平 kernel」Gemmini 做不到，只當成沒有上限時的參考。兩種都沿用 P4b 結果，不重跑。
- 切塊檔需要 `patches/experiments/given-tiling.patch`，weight 連續存放需要 `packed-weights.patch`，和新 patch 一起套用（P4b 的 `searched_packed` 已經同時用過這兩個）。
- **P4b 的 Python 函式多數假設只有 1 個陣列**，直接用會把正確的結果判 FAIL。在 `arch-params/` 寫多陣列版本，P4b 的檔案不改：

| 函式 | 要改的 |
|---|---|
| `llm.py` 的 `check_bounds()` | MAC 與 DMA 的下限都要乘陣列數 |
| `check_layers()`、`check_model()`、`check_lm_head()` | 呼叫 `check_setup()`、`check_run()` 時傳陣列數（這兩個函式已支援） |
| `expected_ops()`、`expected_layer()` | 陣列時間下限改成**最忙的陣列**；向量單元寬度可以是每個陣列 32 個元素；運算指令數照新的切法算 |
| `tiling.py` 的 `gemm()`、`tokens()` | 加上 `Mapping.cc` 依陣列數增加塊數的規則；逐 token 的運算至少切成陣列數 × 2 塊 |
| `search_gemm()`、`search_attention()`、`search_conv()` | 成本改成「整顆晶片的搬運量 ÷ 共用頻寬」與「最忙陣列的運算時間」取大者；卷積的塊組數不少於陣列數 |
| `lib.py` 的 `parse()` | 它把各陣列的同一個 op 相加；另外保留每個陣列的 MAC 數（log 已經分開印） |

  先用設計時 4 個 64×64 的試跑 log 確認這些檢查是 PASS，再開始掃描。公式試算（`.work/p4d/final/arrays.py`）：`gemm()` 的多陣列版本和試跑 log 的 5 個切塊相同；新的搜尋讓 ResNet-50 每層最忙的陣列不超過平均的 1.14 倍，原本的搜尋有 16 層少於 4 組，MAC 加權後是 1.60 倍。
- **16 筆運算指令佇列（reservation station）不模擬，列為已知限制。** 讀 RTL 的推測：每個進行中的指令佔 1 筆，另外約 2 筆給正要送進陣列的指令，所以 Q 約 14 以上時它會先滿。公式上，同時 13 個和不限只差 5%（650 對 617 千 cycles）。
  因此 Q = 24 與不限的結果都要註明「前提是這個佇列也加大」。筆數是 `GemminiConfigs.scala` 已有的參數 `reservation_station_entries_ex`，必須是 2 的次方，所以下一級是 32 筆。

#### 先校正，不通過就不掃描

誤差是「ONNXim ÷ RTL − 1」，ONNXim 用只算運算的量法（同 §3.1）。

| 檢查 | 條件 | 理由 |
|---|---|---|
| 沒有上限時不變 | 新欄位不寫，P5a 的 ONNXim 欄位（卷積 44 × 4 種、MatMul 36 點）與 P4b 的 6 點（ResNet-50 兩種算法 × 64、128；decode batch 1、prefill 512 tokens 在 128）cycle 數**完全相同** | 同一段程式，任何差異都是改壞 |
| MatMul，Q = 6，36 點 | 和沒有上限時完全相同；§3.1 的 10% 與 5% 條件照舊 | 同時不超過約 3 個指令，加上限不該有變化 |
| 卷積，Q = 6，`conv_measurements.csv` 44 點與 `conv_wide_rows.csv` 新量的 4 點 | 每點 5% 以內；64 換 128 的加速比 5% 以內 | 用 Python 照同樣算法試算是 −1.9%～0%，5% 留給模擬器的細節。同時 5 個改成 4 或 6 個，最大誤差約 23%、19%，5% 分得出來 |
| **新案例**，6 個卷積 × 64、128，12 點 | 每點 5% 以內；加速比 5% 以內；兩遍 cycle 數相同，結果逐元素比對 | 上面的點都已看過，這才是真正的檢驗 |
| 每次模擬 | MAC 數、指令數、讀寫量等於手算；同時進行的指令數不超過 Q − 1；有設 Q 時，任何運算指令不超過 D 列；§3.1 的物理下限（乘上陣列數） | 同 P4b |
| 多陣列，每一層 | 各陣列的 MAC 數等於手算；最忙的陣列不超過平均的 1.15 倍 | 前者不符是 FAIL。後者超過時不算 FAIL，但要在結果標明「分工不平均」。整次模擬加總後各層會互相抵消，所以要逐層看 |
| prefill 512，1 個 128×128，大容量，內建切塊，Q = 6（L4） | 和 P4b 的 7,578,160 cycles 相差 0.5% 以內 | 指令幾乎都是滿的 D 列，上限不該影響它；用來確認切開指令沒有改壞 |

新案例（RTL 是 P5a 的 64×64、128×128，不改）。先做遮掉 cycle 數的功能測試，再用 ONNXim 寫預測並記下 SHA-256，最後才量：

| 案例 | 輸入×輸出 channel | kernel、stride | 輸出 | 要檢驗的事 | 同時 5 個改成 6 個，公式在 64、128 的變化 |
|---|---|---|---|---|---|
| `p4d_3x3_w20` | 128×256 | 3、1 | 16×20 | 沒量過的寬度 | −17%、−20% |
| `p4d_3x3s2_w10` | 256×128 | 3、2 | 10×10 | 很窄，stride 2 | −11%、−11% |
| `p4d_5x5_w40` | 48×128 | 5、1 | 12×40 | kernel 合併除不盡；64 不受限、128 受限 | 0%、−18% |
| `p4d_3x3_w65` | 64×128 | 3、1 | 14×65 | 64 的第二個指令只有 1 個像素；128 剛好在受限邊緣 | 0%、0% |
| `p4d_1x1_4x1` | 1024×512 | 1、1 | 4×1 | 每塊 weight 4 個極短指令，和 decode 的 attention 相同 | −13%、−13% |
| `p4d_1x1_w40` | 512×256 | 1、1 | 10×40 | 1×1 交給 LoopConv | 0%、−8% |

- `p4d_1x1_4x1` 的功能測試若因寬度 1 失敗，改成寬度 2，並在寫預測之前記錄。
- 這 12 點檢驗的是 Q、LoopConv 的指令切法與 kernel 合併。**它們不檢驗「多的 1 cycle」**：差 1 cycle 時預測最多只變 0.7%，都在 5% 以內，所以通過後不可寫成「1 cycle 已由新案例證實」。
  另外記錄一項，不影響能不能掃描：`p4d_3x3_w20` 在 64×64 有 72 塊 weight，差 1 cycle 會累積成 216 cycles，大於 44 點固定差距的範圍（5～166）。RTL（`loop_to_lastacc_cycles`）減公式在 0～200 cycles 之間，才寫「新案例也支持這 1 cycle」；否則寫「只由 44 點得到」。
- 新案例沒通過：不掃描。找到原因、改模型後，這 12 點就算看過，要另選新案例再檢驗。
- **negative test（都必須判 FAIL）：** Q 設成 5、7；Q 沒有生效；RTL 是一列而模型用多列；LoopConv 不合併 kernel 像素；少算一列輸出；4 個 core 只有一個設了 Q；檢查程式的陣列數填錯（4 填成 1、1 填成 4）；運算指令超過 D 列；4 個 64×64 的總容量或 DMA 寬度設成 4 倍；結果 CSV 的 cycle 數、Q、設定名稱被改過；預測檔的 SHA-256 不符。

#### 第二次檢驗與掃描前的規則（2026-12-26 寫定，還沒有預測、量測或掃描）

第一次的 12 點已看過，所以另選 12 個案例 × 64、128，共 24 點。**條件和第一次相同**：每點 5% 以內、64 換 128 的加速比 5% 以內、兩遍 cycle 數相同、結果逐元素比對；24 點都要過，有一點沒過就不掃描。

| 案例 | 輸入×輸出 channel | kernel、stride、padding | 輸入 | 輸出 | 每塊 weight 幾個指令 |
|---|---|---|---|---|---|
| `p4d2_1x1_5x28` | 1024×256 | 1、1、0 | 5×28 | 5×28 | 5 |
| `p4d2_3x3_5x14` | 256×256 | 3、1、1 | 5×14 | 5×14 | 5 |
| `p4d2_3x3s2_10x24` | 128×256 | 3、2、1 | 20×48 | 10×24 | 10 |
| `p4d2_5x5_15x9` | 64×128 | 5、1、2 | 15×9 | 15×9 | 15 |
| `p4d2_1x1_4x6` | 1024×512 | 1、1、0 | 4×6 | 4×6 | 4，很短 |
| `p4d2_3x3_13x18` | 128×256 | 3、1、1 | 13×18 | 13×18 | 13 |
| `p4d2_rand1` | 128×96 | 5、1、2 | 6×40 | 6×40 | 6 |
| `p4d2_rand2` | 96×128 | 5、2、2 | 30×28 | 15×14 | 15 |
| `p4d2_rand3` | 256×48 | 3、1、1 | 28×12 | 28×12 | 28 |
| `p4d2_rand4` | 64×128 | 5、1、2 | 14×11 | 14×11 | 14 |
| `p4d2_rand5` | 128×48 | 3、2、1 | 38×20 | 19×10 | 19 |
| `p4d2_rand6` | 384×64 | 3、1、1 | 16×33 | 16×33 | 16 |

- 前 6 個針對這次修正的錯誤挑選。後 6 個用固定種子（20261226）隨機抽，避免只挑到已知原因；只要求放得進 RTL、沒量過、公式估算在 5,000～60,000 cycles 之間。抽到什麼就用什麼，不替換。
- 預測要先 commit 並 push，才開始量 RTL。預測之後不可以再改會影響模擬 cycle 數的程式。
- **搜尋切塊要算進指令數上限。** `search_conv()` 估運算時間時，要用同一個受限公式。R2～R7 仍用同一組切塊（以 Q = 6、一列搜尋），差別才只來自硬體；另外用公式比較每個設定自己的最佳切塊，差超過 1% 的設定要多跑一次自己的切塊，並用較快的一個。
- **attention 的等待要先查清楚**：4 個 64×64 與 1 個 128×128 幾乎一樣慢，是硬體真的會有，還是 ONNXim 的寫法造成。只有找到程式或 RTL 的依據才改模型，不可以因為結果看起來不合理就改。改了就重跑全部校正，而且要在寫預測之前完成。

#### 4 個 64×64 怎麼分資源

原則是**總資源相同**，只改變怎麼切。都是 1 個 HBM2 stack、NPU 1 GHz（假設值）。

| 項目 | 1 個 128×128 | 4 個 64×64，每個 | 理由 |
|---|---|---|---|
| PE | 16,384 | 4,096 | 題目的前提 |
| HBM2 | 256 GB/s | 4 個共用同一個 stack | 記憶體是整顆晶片的，搶頻寬正是要看的事 |
| DMA | 256 bytes/cycle | 64 | 晶片內搬運的總線寬相同；一個 64×64 每 cycle 最多收 64 bytes 的 weight |
| scratchpad | 8 MiB／1 MiB | 2 MiB／256 KiB | SRAM 總量相同。各自獨立、不共用，因為 ONNXim 只能這樣模擬；兩個陣列要同一份 weight 時各讀一次，**對 4 個 64×64 不利** |
| accumulator | 1 MiB／512 KiB | 256／128 KiB | 同上 |
| 向量單元 | 每 cycle 128 個元素 | 32 個 | 總寬度相同。ONNXim 預設是每個陣列 D 個，4 個合計會是 2 倍，所以要另外設定 |
| 切塊與 weight 存放 | 同右 | LLM 每個點都跑兩種，**取較快的來比較，兩個數字都列出**：A 是內建切塊、weight 一列一列存放（P4b 的正式做法）；B 是考慮陣列數的搜尋切塊、weight 依切塊連續存放 | 搜尋的成本是粗估，不一定比較快，所以兩種都跑。連續存放只對起點的 4 個 64×64 有明顯影響：每個陣列只有 256 KiB，一塊 weight 每列只有 512 bytes，一列一列讀時 HBM2 每 cycle 只給約 115 bytes |
| ResNet-50 | 考慮陣列數的搜尋切塊 | 同左 | 內建規則讓小的卷積層只有一塊，其他 3 個陣列會閒著。卷積沒有連續存放的版本，列為限制；ResNet-50 不參與陣列切法的選擇 |

「大容量」是 8 MiB／1 MiB（P4b 的基準），「起點」是 1 MiB／512 KiB（P4b 建議的起點）。

#### 掃描的點

時間是單次模擬的秒數，取自 P4b log 的 `Simulation time`（同時跑 4 個時測得）。4 個 64×64 沒有整層的 log，用試跑的矩陣乘法模擬時間比值（1.3～3.0 倍）換算，是推測。A、B 是上表的兩種切塊與存放方式。

| 點 | 陣列 | 容量 | 工作負載 | Q | 每個指令 | 分配或切塊 | 回答的問題 | 每點秒數 |
|---|---|---|---|---|---|---|---|---|
| R1 | 128 | 大容量 | ResNet-50 | 6 | 一列 | 上游 | 現況基準 | 6 |
| R2～R5 | 128 | 大容量 | ResNet-50 | 6、12、24、不限 | 一列 | 最快 | 1：要加到多少。R1 對 R2：只改軟體有多少好處 | 6 |
| R6、R7 | 128 | 大容量 | ResNet-50 | 6、不限 | 多列 | 最快 | 2：多列能不能取代加大 Q；兩者都做有沒有更好 | 6 |
| R8、R9 | 64 | 大容量 | ResNet-50 | 6 | 一列、多列 | 上游、最快 | 4：128 對 64 快幾倍，現況與改進後 | 6.5 |
| R10、R11 | 4 個 64 | 大容量 | ResNet-50 | 6 | 一列、多列 | 上游、最快 | 3：同上（只列出） | 8 |
| R12、R13 | 128、4 個 64 | 起點 | ResNet-50 | 6 | 多列 | 最快 | 3、4：容量縮小後結論變不變 | 11、14 |
| L1 | 128 | 大容量 | decode batch 32 | 6 | 一個 head | A | 1：attention 受上限影響多少 | 31 |
| L2、L3 | 128 | 大容量 | decode batch 32 | 6 | 合併 head | A、B | 2、3 | 31、40 |
| L4、L5 | 128 | 大容量 | prefill 512 | 6 | 合併 head | A、B | 3 | 65、85 |
| L6、L7 | 4 個 64 | 大容量 | decode batch 32 | 6 | 合併 head | A、B | 3 | 43、56 |
| L8、L9 | 4 個 64 | 大容量 | prefill 512 | 6 | 合併 head | A、B | 3 | 165、107 |
| L10、L11 | 4 個 64 | 大容量 | 輸出層，batch 1、32 | 6 | — | B | 換算整個模型 | 70、79 |
| L12、L13 | 128 | 起點 | decode batch 32 | 6 | 合併 head | A、B | 3、4 | 50、50 |
| L14、L15 | 128 | 起點 | prefill 512 | 6 | 合併 head | A、B | 3、4 | 141、141 |
| L16、L17 | 4 個 64 | 起點 | decode batch 32 | 6 | 合併 head | A、B | 3、4 | 85、70 |
| L18、L19 | 4 個 64 | 起點 | prefill 512 | 6 | 合併 head | A、B | 3、4 | 380、423 |
| L20、L21 | 4 個 64 | 起點 | 輸出層，batch 1、32 | 6 | — | B | 換算整個模型 | 102、130 |
| O1、O2 | 128、4 個 64 | 大容量 | decode batch 1 | 6 | 合併 head | B | 只列出，最後才跑，時間不夠就不跑 | 15、21 |
| O3、O4 | 128、4 個 64 | 大容量 | prefill 2048 | 6 | 合併 head | B | 同上 | 288、720 |

- 沿用 P4b、不重跑：128 與 64 的輸出層（一般矩陣乘法，校正會確認加上限後不變；P4b 的內建與搜尋切塊相差不到 0.01%）。
  **2026-12-26 更正（還沒有掃描）：** 這一條原本也沿用 P4b 沒有上限的 128 LLM，以及 64×64 的 LLM 時間 ÷ 4（當作 4 個 64×64 完全平行、不搶頻寬的理想值）。這兩種改用下面的 U1～U4。
- LLM 不掃 Q = 12、24：公式上 Q = 12 已和不限相同，不限用 U1、U2。
- 內建與搜尋選出完全相同的切塊、存放方式也相同時，只跑一次。R2～R7 用同一組切塊，差別才只來自 Q 與每個指令的列數。

**2026-12-26 補的對照，掃描前寫定。** 上面的點、門檻與「怎麼下結論」都沒有改；這 12 點只當對照，不參與選擇。都用 A 或 B 切塊，意思同上表。

| 點 | 陣列 | 容量 | 工作負載 | Q | 每個指令 | 切塊 | 用途 | 每點秒數 |
|---|---|---|---|---|---|---|---|---|
| U1 | 128 | 大容量 | decode batch 32 | 1000 | 一個 head | A | 沒有上限；和 L1 比，看 attention 受上限影響多少 | 31 |
| U2 | 128 | 大容量 | prefill 512 | 1000 | 合併 head | A | 沒有上限；和 L4 比 | 65 |
| U3 | 1 個 64 | 大容量 | decode batch 32 | 1000 | 合併 head | A | ÷ 4 當作 4 個 64×64 的理想值；和 L6、L7 比 | 32 |
| U4 | 1 個 64 | 大容量 | prefill 512 | 1000 | 合併 head | A | 同上；和 L8、L9 比 | 77 |
| S1、S2 | 128 | 大容量 | decode batch 32 | 6 | 合併 head | A、B | 不同序列的 attention 不重疊；其餘和 L2、L3 相同 | 31、40 |
| S3、S4 | 4 個 64 | 大容量 | decode batch 32 | 6 | 合併 head | A、B | 同上，對應 L6、L7 | 43、56 |
| S5、S6 | 128 | 起點 | decode batch 32 | 6 | 合併 head | A、B | 同上，對應 L12、L13 | 50、50 |
| S7、S8 | 4 個 64 | 起點 | decode batch 32 | 6 | 合併 head | A、B | 同上，對應 L16、L17 | 85、70 |

- U3、U4 的設定同 P4b 的 1 個 64×64：scratchpad 8 MiB、accumulator 1 MiB、DMA 256、向量單元 64 個元素。理想值只有大容量，和原本相同；向量單元合計是 4 個 64×64 的 2 倍，所以理想值略為樂觀。
- S1～S8 用 `patches/negative/attention-one-sequence.patch` 編的 Simulator，其餘設定不變。檢查也相同，只有「不同序列要重疊」反過來：這裡必須**沒有**重疊。
- S1～S8 怎麼用：decode 改用這 8 點（A、B 取較快的），prefill 照舊，再算一次 T(N)，和正式結果並列。prefill 只有一個序列，有沒有重疊都一樣（384 tokens 試過，cycle 數完全相同），所以不重跑。
  正式選擇仍用可以重疊的 T(N)。如果兩種算法在 N = 256 選出不同的陣列切法，結論要寫明「選擇取決於軟體能不能讓不同序列的 attention 重疊」。
- 寫這張表時已看過 context 1024 的試跑（不是掃描點，內建切塊、大容量）：decode batch 32 整層的時間比，4 個 64×64 ÷ 1 個 128×128，重疊時 0.76，不重疊時 0.86。
- 只在需要時補的點：(a) prefill 512 在 4 個 64×64 慢 10% 以上時，把每個的 accumulator 加到 1 MiB，看差距是不是容量造成的；(b) 起點比大容量慢 5% 以上時，加 scratchpad 2 MiB、accumulator 1 MiB 一點。

| 步驟 | 機器時間 |
|---|---|
| 編譯、ONNXim 校正與 negative test | 約 10 分鐘（P5a 的 192 次卷積模擬合計 302 秒，P4b 的 6 點約 104 秒，`setup.sh` 2～3 分鐘） |
| 新案例的 RTL，12 點 × 2 遍 | 合計約 70 分鐘，同時 2 個約 35 分鐘（P5a 同類案例的 `wall` 平均：64 是 106 秒、128 是 242 秒）；功能測試另計 |
| 掃描 34 點 | 合計約 41 分鐘；同時最多 4 個，約 12～18 分鐘 |
| 對照 U1～U4、S1～S8 | 合計約 11 分鐘；同時 4 個約 3～5 分鐘，另加編譯 2 個 Simulator |
| 最後的 O1～O4 | 合計約 17 分鐘，下限是 O4 的約 12 分鐘 |

#### 怎麼下結論

相差 5% 以內視為相同，選硬體改動較少的（5% 是校正的門檻，再小的差別模型分不出來）。陣列切法用 10%，因為多個陣列、attention 與 HBM2 端到端都沒有 RTL 可以對照。

| 問題 | 結果 | 選擇 |
|---|---|---|
| 1. Q 要多少 | 一列、最快分配時，端到端時間在「不限」（R5）5% 以內的最小 Q | 這是「只加大 Q」的候選值 |
| 2. 加大 Q 或一個指令多列 | 多列、Q = 6（R6）比候選 Q 的一列快 5% 以上 | 選多列；R7 再快 5% 以上才同時加大 Q |
| | 兩者相差 5% 以內，或一列較快 | 只加大 Q。`MeshWithDelays.scala` 已有這個參數（`n_simultaneous_matmuls`），只差由外層傳入；多列要改 LoopConv 的位址產生邏輯。候選 Q 大於 14 時，硬體改動要多列一項「運算指令佇列由 16 加到 32 筆」，並註明沒有驗證 |
| | LLM 的 attention（L1 對 L2） | 合併 head 是軟體就能做的，快 5% 以上就列為對軟體的要求，不當成加大 Q 的理由 |
| 2. im2col | 只用公式比較，不模擬 | 128×128 上，不是用矩陣乘法的 20 層由多列的 315 降到 248 千 cycles（downsample 也算多列），但至少多搬 28.5 MB（以實測頻寬約 127 千 cycles）。只有多列做不到時才重新考慮 |
| 3. 1 個 128×128 或 4 個 64×64。用下面的 T(N)，在大容量與起點各比一次 | 其中一種至少一處快 10% 以上，而且另一處沒有慢 10% 以上 | 選這一種 |
| | 兩處都相差 10% 以內 | 選 1 個 128×128：只有一套控制與 DMA，軟體不必分工 |
| | 一處快 10% 以上，另一處慢 10% 以上 | 不選，列出數字給使用者決定 |
| | ResNet-50、decode batch 1、prefill 2048 | 只列出，不參與選擇；和選擇相反時寫明 |
| | 4 個 64×64 輸，但理想值會贏 | 註明原因是資料重複讀取，共用 scratchpad 或廣播 weight 可能翻轉結論，本階段沒有模擬 |
| 4. 起點還合不合適 | 選出的設計在起點比大容量慢 5% 以內（用 T(N) 比，ResNet-50 只列出） | 維持 1 MiB、512 KiB；否則用補點 (b)，仍超過就用 8 MiB、1 MiB 並註明沒有找到最小值 |
| | DMA | 維持總共 256 bytes/cycle：P4b 的 decode batch 32 用 128 會慢 14%，不必再掃 |

**第 3 題怎麼把 prefill 與 decode 合成一個數字：**

T(N) = prefill 512 tokens 的整個模型時間 + N × decode batch 32 一步的整個模型時間 ÷ 32

- 意思是一個使用者問 512 tokens、得到 N 個 token 的回答，平均佔用晶片多久；32 個使用者一起 decode。每種硬體的 prefill、decode 各取 A、B 較快的一種。
- **N 用 256**（使用者在掃描前決定，D15）。結果一定同時列出 N = 64、256、1024，以及兩種硬體時間相等的 N；三個 N 的選擇不同時，要寫明「選擇取決於回答長度」。
- 為什麼需要使用者決定：只拿設計時兩個矩陣乘法的比值粗估，時間相等的 N 在大容量約 22、起點約 108。N = 64 會選 1 個 128×128，N = 256 會選 4 個 64×64，但起點只快約 12%，很接近門檻。
- 限制：decode 用的 context 固定是 2048 tokens，比 512 + N 長，attention 會多算；prefill 與 decode 不重疊。

**P4d 結束時要定出的規格欄位：** 陣列數與邊長、dataflow（WS）；Q、同時進行的指令數；每個運算指令最多幾列、是否可跨輸出列；運算指令佇列筆數；每個陣列與合計的 scratchpad、accumulator；每個陣列與合計的 DMA 寬度；HBM2 stack 數；PE 內累加的位寬（由 D 與 INT8 算出，不靠模擬）；向量單元寬度；對軟體的要求（1×1 用矩陣乘法、layer2 與 layer3 的 downsample 交給 LoopConv、合併 query head、切塊與 weight 存放方式）。
每個欄位註明依據：`rtl`（RTL 量過）、`model`（只有模型）、`formula`、`assumed`（假設，例如 1 GHz）。

#### 不做的事

| 不做 | 原因 |
|---|---|
| 模擬 16 筆的指令佇列 | 只影響 Q 約 14 以上，公式上差 5%；見上 |
| 改 Gemmini 去量 Q = 12 或多列 | D14：這個階段不改 Gemmini。所以加大 Q 與 3×3 多列只有模型依據，報告要寫明 |
| 共用 scratchpad、陣列之間廣播 weight | ONNXim 沒有，加進去也沒有 RTL 可以校正 |
| im2col 的端到端模擬 | 公式已能判斷，而且要先決定由誰展開 |
| 其他陣列組合、2 個以上的 stack、再掃 DMA 與容量 | §3.3 的問題用不到；P4b 已掃過 1 個陣列的 DMA、stack 與容量 |
| scratchpad bank 衝突、面積、功耗、時脈差異 | 沿用 P4b 的限制。陣列大小不同時脈可能不同，這裡都假設 1 GHz |
| 寫入 `tpu-uarch-spec.yaml` | D6：先取得使用者同意 |

## 4. 專案目錄結構

```
open-npu/
├── README.md  README.zh-TW.md  LICENSE
├── project-plan.md          本檔：目標、決策、階段、目錄結構
├── status.md                目前進度、卡住的事、下一步
├── toolchain.md             工具與版本
├── docs/
│   ├── data-structures.md   交接檔格式（改格式前先改這份）
│   └── survey/              P1：盤點報告、來源資料、產生報告的腳本
├── vp/                      P2：虛擬平台 demo（說明見 vp/README.md）
│   ├── run_demo.sh  run_regression.sh
│   ├── fw/host/             A53 裸機韌體
│   ├── fw/npu/              NPU 推論程式、golden reference 產生工具
│   ├── platform/            qbox 平台設定
│   ├── qbox-module/         coral_npu TLM 模組
│   ├── tools/               後端編譯、影像包、checker
│   └── patches/             讓 MPACT 在 macOS 編譯的 patch
├── arch-explore/            P3 起：架構探討
│   ├── scalesim/            SCALE-Sim 預測：腳本與 predictions.csv
│   ├── gemmini/             Gemmini config、環境腳本、量測程式與 measurements.csv
│   │   └── colab/           在 Colab 重跑同一份 RTL 並比對
│   ├── compare/             預測與量測的對照、找差異原因的加做模擬
│   ├── bandwidth/           P4a：頻寬需求公式、掃描結果、checker（完成）
│   ├── onnxim/              P4b：ONNXim 設定、修正、校正、HBM2 掃描與敏感度實驗（LLM 與 ResNet-50）
│   │   ├── configs/         ONNXim 設定
│   │   ├── patches/         對上游的修改；experiments/ 給找原因的實驗用，negative/ 給 negative test 用
│   │   ├── rtl_monitor/     接在 P3 RTL 上的 monitor
│   │   └── tools/  cmake/   頻寬測試程式、取代 conan 的設定
│   ├── rtl-scale/           P5a：16×16～128×128 的 RTL config、預測、MatMul（matmul_*）與卷積（conv_*）的量測與 checker、重算 ResNet-50 運算時間（resnet50_compute.*）
│   └── arch-params/         P4d：ONNXim 的 patch、校正、兩次新案例檢驗的預測與 RTL 量測（holdout*；第二次 24 點都 PASS）、掃描與檢查（sweep.py、check.py；58 點）、事後對照（followup*；31 點，不參與選擇）、架構規格（arch_spec.csv）；結論與限制見它的 README.md
│       └── patches/         tag queue 上限、LoopConv 指令順序、attention 的等待；negative/ 給 negative test 用
└── .work/                   下載、編譯產物、log；不進版控
```

### 新檔案放哪裡

| 內容 | 位置 |
|---|---|
| 人寫的程式、設定、patch | 所屬階段的目錄（`vp/`、`arch-explore/<工具>/`） |
| 結果表（CSV），要能由腳本重建 | 產生它的腳本旁邊 |
| 跨階段的文件 | `docs/` |
| 只跟單一目錄有關的說明 | 該目錄的 `README.md` |
| 下載、編譯產物、log、可重建的 binary | `.work/<用途>/` |
| 上游原始碼 | `.work/`，只記 commit；要改就在所屬目錄放 `patches/` |

### `.work/` 各目錄

| 目錄 | 內容 | 可否刪除 |
|---|---|---|
| `mpact/` | MPACT 後端的原始碼、編譯產物 | 可；`vp/run_demo.sh` 會重建，要重新下載 |
| `npu_fw/` | RISC-V 工具鏈、模型、CIFAR-10、影像包、golden | **P4 校正還會用到，先不要刪**：`gemmini/` 用的 RISC-V 編譯器在這裡，而它的 `setup.sh` 不會重裝；要由 `vp/run_demo.sh` 重建 |
| `qbox_side/` | `coral_npu` TLM 模組的編譯產物 | 可；會重建 |
| `integration/` | `vp/run_demo.sh` 用的 A53 韌體 | 可；會重建 |
| `gemmini/` | Chipyard、Verilator 模擬器、量測 log。`chipyard-big/` 是 P5a 用的副本，P5a 的模擬器都在這裡 | P5a 會用到，**先不要刪** |
| `scalesim/` | SCALE-Sim 原始碼、venv、執行結果 | P4 校正還會用到，**先不要刪** |
| `notes/` | 只留本機、不公開的筆記 | **不要刪**，無法重建 |
| `onnxim/` | ONNXim 原始碼、編譯產物、venv、log、RTL monitor 模擬器（`rtl_monitor/`） | 可；`arch-explore/onnxim/setup.sh` 會重建，要重新下載 |
| `p4_verify/`、`p4_final/` | P4a 獨立驗證與收尾時的暫存檔，沒有腳本引用 | 可 |
| `p4b_verify/` | P4b 獨立驗證時的暫存檔，含 ONNXim 副本，約 2.8 GB，沒有腳本引用 | 可 |
| `p5a/` | P5a 的 ELF、輸入資料、log、加了 monitor 的模擬器；`colab/` 是沒有用在正式量測的遠端執行腳本 | **先不要刪**：結果 CSV 引用正式量測的 log，P4d 也會用到。之後要刪可以由 `arch-explore/rtl-scale/` 的腳本重建，重量約 1.5 小時 |
| `p4d/` | P4d 的試算、ONNXim 副本、模擬與 RTL 的 log | P5b 決定前**先不要刪**：結果 CSV 引用這裡的 log。要刪可以由 `arch-explore/arch-params/` 的腳本重建 |
| `p5_probe/` | P5a 評估 64×64、128×128 能不能建置的試建腳本與 log | 可 |
| `logs/` | demo 與 regression 的 log | 可 |
| `verify_run/` | P2 獨立驗證時的暫存檔，沒有腳本引用 | 可 |

## 5. 風險

| 風險 | 影響 | 處理 |
|---|---|---|
| SCALE-Sim 的假設和 Gemmini 不同：每塊矩陣不重疊計算、WS 沒有 accumulator | 絕對 cycle 數可能差很多 | 預測在量 RTL 之前就固定；P3 逐項找原因 |
| P3 的端到端結果受限於很窄的記憶體匯流排 | 不能推論到使用 HBM 的設計 | 報告中標明；由 P4 回答 |
| Gemmini 的 PE 陣列內累加只有 20 bit，超過會 wrap | OS 在 K 較大時可能算錯 | 每個案例逐元素比對，不通過就不採計 cycle 數；要改 Gemmini 時先檢討位寬 |
| MPACT 只算指令數，不是 cycle 數 | 不能當 Coral NPU 的效能 | 文件與輸出都標明 |
| Gemmini 授權沒有明文的專利授權 | 商用前有法律疑慮 | P5 決定前請法務確認 |
