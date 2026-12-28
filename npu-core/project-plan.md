# npu-core 規劃書

> 決策的編號（D25 等）在上一層的 [`project-plan.md`](../project-plan.md)。目前進度看 [`status.md`](status.md)，工具看 [`toolchain.md`](toolchain.md)，檔案格式看 [`docs/data-structures.md`](docs/data-structures.md)。

## 1. 目標

1. 寫出一個 NPU 運算單元的**規格書**與 **SystemC 模型**，兩者一起交給自家的 RTL 產生流程，由流程拆模組、產生可合成的 SystemVerilog。
2. 用這顆 IP 實際走一遍「規格加模型」兩個來源的流程；遇到的流程問題逐條記下來，用來改善流程。

**這裡不寫 Verilog。** RTL 由流程產生，不放在這個目錄。

## 2. 範圍

| 做 | 先不做 |
|---|---|
| D×D 的 INT8 陣列，weight 固定在陣列內；D 是參數，先驗 16，再放大到 64 | DMA、HBM 介面 |
| scratchpad：每個 bank 一個 cycle 只能讀或寫（單 port，D24） | 多個陣列的整合、共用匯流排 |
| INT32 accumulator，含縮放、捨入、飽和到 INT8 | 卷積專用的位址產生器 |
| 12 筆的指令佇列（D19） | softmax、normalization、浮點數 |
| 給 CPU 設定用的暫存器介面、資料進出的串流介面 | 功耗管理、DFT、實體設計 |

## 3. 原則

- **規格書是時序的依據，模型是功能的依據。** 幾個 cycle 內要做完、延遲多少，寫在規格書；模型量到的 cycle 數不能拿來當規格。
- **兩邊用同一套名稱與參數。** 暫存器、訊號、參數由程式逐項比對，不一致就先改到一致，改不了才由使用者裁決。狀態機只寫在規格書，因為模型沒有 cycle。
- **模型不能只靠自己證明正確。** 規格和模型是同一方寫的，可能一起錯。運算結果另外和一般的矩陣乘法程式比對，再和 `arch-explore/` 已量過的 Gemmini RTL 輸出比對。
- 規格的每個數字都要寫出處：`arch-explore/` 的量測、模型，或註明是這次才定的設計選擇。只用這個專案已公開的資料。
- 規格書與模型先給使用者看過，才送進流程。

## 4. 階段

| 階段 | 內容 | 完成條件 |
|---|---|---|
| N1 介面與架構草案 | 參數、指令、暫存器、port、狀態機、時序要求 | 使用者看過；每個數字有出處或標明是設計選擇 |
| N2 規格書 | Markdown 原稿，轉成 PDF | 由獨立檢查者照規格手算幾個案例，不必猜 |
| N3 SystemC 模型 | 模型、描述檔、測試 | 和獨立的矩陣乘法程式、Gemmini RTL 的輸出逐 byte 相同；植入的錯誤都抓得到；名稱與規格逐項相符 |
| N4 送進流程 | 抽取、合併、拆模組、產生 RTL、比對 | 依流程的規定；使用者審拆法與整包架構 |
| N5 放大到 64×64 | 同一份規格，只改參數 | N4 通過之後再定 |

**通過條件在看到結果之前寫定，之後不放寬。** 沒過就照實記錄。

**N4 的完成條件（D26）：** UVM sign-off 以外的必要項全部 PASS 就算完成；整體狀態是 INCOMPLETE，不可以寫成 PASS。

## 5. 專案目錄結構

```
npu-core/
├── project-plan.md  status.md  toolchain.md
├── LICENSE                   MIT，著作權人 Arvinsa；名稱與 logo 不在授權內
├── brand/                    Arvinsa logo，淺底與深底各一張
├── docs/data-structures.md   交接檔格式，改格式前先改這份
├── spec/                     規格書原稿、圖與轉 PDF 的腳本
└── model/                    SystemC 模型、描述檔、測試
.work/npu-core/               編譯產物、log、草稿；不進版控
```
