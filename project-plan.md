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

## 3. 階段

| 階段 | 內容 | 完成條件 |
|---|---|---|
| P1 盤點 | 開源 NPU 清單、優缺點、適用場景 | HTML 報告，每個論點附來源 |
| P2 虛擬平台 demo | Cortex-A53 + Coral NPU，ResNet-8 辨識 CIFAR-10 | regression test 全部 PASS，negative test 都抓得到植入的錯誤 |
| P3 小陣列校正 | Gemmini 16×16、32×32 的 RTL cycle 數，對照 SCALE-Sim | 每個 cycle 數都通過結果比對；差異能歸到具體原因；獨立重跑一致 |
| P4 大陣列探索 | 64×64、128×128，以及記憶體容量與頻寬 | P3 解釋得通才開始；範圍屆時再定 |
| P5 決定 RTL 路線 | 改 Gemmini，或交給自家 RTL 產生器 | 使用者依 P3、P4 的數據決定 |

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
│   └── gemmini/             Gemmini config、環境腳本、量測程式與 measurements.csv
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
| `npu_fw/` | RISC-V 工具鏈、模型、CIFAR-10、影像包、golden | P3 進行中，**先不要刪**：`gemmini/` 用的 RISC-V 編譯器在這裡，而它的 `setup.sh` 不會重裝；要由 `vp/run_demo.sh` 重建 |
| `qbox_side/` | `coral_npu` TLM 模組的編譯產物 | 可；會重建 |
| `integration/` | `vp/run_demo.sh` 用的 A53 韌體 | 可；會重建 |
| `gemmini/` | Chipyard、兩個 Verilator 模擬器、量測 log | P3 進行中，**先不要刪** |
| `scalesim/` | SCALE-Sim 原始碼、venv、執行結果 | P3 進行中，**先不要刪** |
| `logs/` | demo 與 regression 的 log | 可 |
| `verify_run/` | P2 獨立驗證時的暫存檔，沒有腳本引用 | 可 |

## 5. 風險

| 風險 | 影響 | 處理 |
|---|---|---|
| SCALE-Sim 的假設和 Gemmini 不同：每塊矩陣不重疊計算、WS 沒有 accumulator | 絕對 cycle 數可能差很多 | 預測在量 RTL 之前就固定；P3 逐項找原因 |
| Gemmini 的 PE 陣列內累加只有 20 bit，超過會 wrap | OS 在 K 較大時可能算錯 | 每個案例逐元素比對，不通過就不採計 cycle 數；要改 Gemmini 時先檢討位寬 |
| MPACT 只算指令數，不是 cycle 數 | 不能當 Coral NPU 的效能 | 文件與輸出都標明 |
| Gemmini 授權沒有明文的專利授權 | 商用前有法律疑慮 | P5 決定前請法務確認 |
