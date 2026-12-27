# npu-core 交接檔格式

> 改格式的順序：先改這份，再改寫檔與讀檔的程式。
> 狀態：**待產生**＝格式已約定，檔案還沒出現；**未定**＝用到時再定。

## 1. 資料流

```
arch-explore/ 的量測與結論 ─► 介面與架構草案 ─┬─► spec/npu_core_spec.md ─► PDF ─┐
                                              │          ▲                      ├─► RTL 產生流程
                                              │     名稱與參數逐項比對          │
                                              │          ▼                      │
                                              └─► model/（SystemC＋ir.json）────┘
                                                         │
          獨立的矩陣乘法程式、Gemmini RTL 的輸出 ────────┴─► 逐 byte 比對 ─► PASS/FAIL
```

## 2. 檔案

| 檔案 | 寫 | 讀 | 內容 | 狀態 |
|---|---|---|---|---|
| `spec/npu_core_spec.md` | 人工 | 轉 PDF 的腳本、比對程式 | 規格書原稿。每個數字附出處，或標明是設計選擇 | 待產生 |
| `spec/npu_core_spec.pdf` | 轉 PDF 的腳本 | RTL 產生流程 | 只由原稿產生，不直接修改 | 待產生 |
| `model/*.h`、`model/*.cpp` | 人工 | 流程、測試 | SystemC 模型，不含 cycle 的概念。只有一個 `sc_module`；不放型別名含 `state` 的 enum，狀態機只寫在規格書 | 待產生 |
| `model/ir.json` | 人工 | 流程、比對程式 | IP 的基本資料、暫存器與欄位；名稱、位置、reset 值與規格書相同。不放時脈、reset、port，那些以規格書為準 | 待產生 |
| `model/ports.json` | 人工 | 比對程式 | port 的名稱、方向、寬度（可以是 `DIM` 的算式）。流程不讀 | 待產生 |
| 測試向量 | 測試程式 | 模型、流程 | 運算元、指令、期望值 | 未定 |

## 3. 共通規則

- 矩陣一律是 `C(M×N) = A(M×K) × B(K×N)`，B 是 weight；順序寫 M、K、N。
- binary 是 little-endian；JSON、CSV、Markdown 是 UTF-8。
- 版控的單一檔案不超過 5 MB；更大的放 `.work/npu-core/`，由腳本重建。
- checker 每個檢查項印一行 `PASS`、`FAIL` 或 `NOT RUN（原因）`，最後一行印合計；有 `FAIL` 或 `NOT RUN` 時結束碼不是 0。
