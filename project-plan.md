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

先決條件：模型要先重現 P5a 的 RTL cycle 數（`conv_measurements.csv` 44 點、`conv_wide_rows.csv`、`matmul_measurements.csv`）；通過條件在跑模型之前寫定。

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
│   └── rtl-scale/           P5a：16×16～128×128 的 RTL config、預測、MatMul（matmul_*）與卷積（conv_*）的量測與 checker、重算 ResNet-50 運算時間（resnet50_compute.*）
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
