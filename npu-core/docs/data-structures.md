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
| `spec/npu_core_spec.md` | 人工 | 轉 PDF 的腳本、比對程式 | 規格書原稿。每個數字附出處，或標明是設計選擇 | 已產生 |
| `spec/make_pdf.py` | 人工 | — | 由原稿與圖產生 PDF，再用 PDF 的文字層核對；`--check` 只核對，不寫檔 | 已產生 |
| `spec/figures/*.svg` | `figures/make_figures.py`、`figures/fig_components.py` | 轉 PDF 的腳本 | 規格書的 8 張圖，不直接修改。其中 4 張由同目錄的 `*.json` 產生 | 已產生 |
| `spec/npu_core_spec.pdf` | 轉 PDF 的腳本 | RTL 產生流程 | 只由原稿與圖產生，不直接修改；原稿或圖改動後要重跑 `make_pdf.py` | 已產生 |
| `model/*.h`、`model/*.cpp` | 人工 | 流程、測試 | SystemC 模型，不含 cycle 的概念。只有一個 `sc_module`；不放型別名含 `state` 的 enum，狀態機只寫在規格書 | 已產生 |
| `model/ir.json` | 人工 | 流程、比對程式 | IP 的基本資料、暫存器與欄位；名稱、位置、reset 值與規格書相同。不放時脈、reset、port，那些以規格書為準。欄位見 §5 | 已產生 |
| `model/ports.json` | 人工 | 比對程式 | port 的名稱、方向、寬度（可以是 `DIM` 的算式）。流程不讀。欄位見 §6 | 已產生 |
| 測試向量 `<案例>.txt`、`.in.bin`、`.out.bin` | `model/tests/cases.py` | `model/tests/player.cpp`、RTL 的 testbench | 匯流排操作、輸入資料、期望值，格式見 §4。不進版控，由 `model/tests/run_tests.py` 重建到 `.work/npu-core/tests/` | 已產生 |

## 3. 共通規則

- 矩陣一律是 `C(M×N) = A(M×K) × B(K×N)`，B 是 weight；順序寫 M、K、N。
- binary 是 little-endian；JSON、CSV、Markdown 是 UTF-8。
- 版控的單一檔案不超過 5 MB；更大的放 `.work/npu-core/`，由腳本重建。
- checker 每個檢查項印一行 `PASS`、`FAIL` 或 `NOT RUN（原因）`，最後一行印合計；有 `FAIL` 或 `NOT RUN` 時結束碼不是 0。
- `NOT APPLICABLE（原因）` 只用在「這個階段沒有對象可以驗」的項目，例如模型沒有 cycle，所以不能驗時序要求。它不算 PASS，合計要分開列。

## 4. 測試向量

一個案例三個檔，同一個 `DIM` 的案例放同一個目錄 `d<DIM>/`。期望值由 `model/tests/refcalc.py` 以 64-bit 整數算出，不使用模型的程式碼。

| 檔案 | 內容 |
|---|---|
| `<案例>.txt` | 一行一個操作，依序執行。`#` 之後是註解 |
| `<案例>.in.bin` | 送進 `s_axis` 的資料，每拍 `DIM` bytes，照送出順序接在一起 |
| `<案例>.out.bin` | `m_axis` 應該送出的資料，每拍 `DIM` bytes。Gemmini 案例取已和 Gemmini RTL 比對過的期望值檔，只重排成送出的順序，來源見下 |

Gemmini 案例的期望值來源，兩種不同：

- **INT8：** `arch-explore/rtl-multi/cases.py` 產生的期望值檔，和 Gemmini RTL 模擬結束時的輸出逐 byte 相同。
- **INT32：** `arch-explore/gemmini/measure/gen_data.py` 在 host 用整數算出的值，不是 RTL 的輸出檔。RTL 模擬時逐元素比對過，只留下 PASS 的 log。

操作的數字：位址、資料、`pstrb` 是 hex，拍數是十進位。

| 操作 | 意思 | 接模型時 | 接 RTL 時 |
|---|---|---|---|
| `W 位址 資料 pstrb slverr` | APB 寫入，`slverr` 是期望的 `pslverr_o` | 直接寫 | 一筆 APB 傳輸 |
| `P 資料` | 寫 `CMD_PUSH`，`pslverr_o` 期望是 0 | 同 `W` | 先讀 `STATUS.FREE`，大於 0 才寫 |
| `R 位址 資料 slverr` | APB 讀取，和期望值比 | 直接讀；模型不回傳讀取的 `pslverr`，不比這一項 | 一筆 APB 傳輸 |
| `I n` | 送 `.in.bin` 接下來的 n 拍 | 立刻送完 | 排給輸入的 driver，**不擋住**後面的操作 |
| `O n` | 收 n 拍，和 `.out.bin` 接下來的 n 拍逐 byte 比 | 立刻收完 | 排給輸出的 driver，不擋住後面的操作。沒有排到的時候 `m_axis_tready_i` = 0 |
| `Q` | 等到停下來：全部做完，或最舊的指令在等資料或等 `tready` | 不必做事 | 等到一段時間沒有握手，而且 `FREE` 不變 |
| `N` | 此時不可以有輸出 | `m_axis` 沒有資料 | `m_axis_tvalid_o` = 0 |
| `X` | reset，之前已收、未用的資料都丟掉 | reset | 拉低 `rst_n_i` |

- `STATUS` 只在和時間無關的時候讀：`Q` 之後，或最舊的指令確定停住的時候。
- 沒有寫過的 scratchpad、accumulator 列不會被使用。

## 5. `model/ir.json`

RTL 產生流程會讀，所以欄位名稱照流程的規定（camelCase），2 個空白縮排、一個鍵一行、LF 換行，不可以有表中以外的鍵。

| 路徑 | 型別 | 內容 |
|---|---|---|
| `ip.name` | 字串 | `npu_core_vp`，和模型的 `sc_module` 同名 |
| `ip.dataWidth`、`ip.addrWidth` | 整數 | APB 資料與位址寬度，32、12 |
| `ip.busAttributes.decodeRegionBytes` | hex 字串 | 位址區塊大小，`0x1000` |
| `registers[].name`、`.offset`、`.resetValue` | 字串 | 和規格書逐字相同；hex 用大寫、不補零，例如 `0xC` |
| `registers[].width` | 整數 | 32 |
| `registers[].access` | 字串 | `RW`、`RO`、`RW1C` |
| `registers[].description` | 字串 | 說明，不比對 |
| `registers[].fields[].name`、`.access`、`.resetValue` | 字串 | 同上 |
| `registers[].fields[].bitRange` | `[msb, lsb]` | 兩個整數，高位在前；1 bit 的欄位兩個相同 |
| `registers[].fields[].description` | 字串 | 說明，不比對 |

不放時脈、reset、port、狀態機、指令說明。

## 6. `model/ports.json`

只給自己的比對程式讀。

| 路徑 | 型別 | 內容 |
|---|---|---|
| `ports[].name` | 字串 | 和規格書逐字相同，以 `_i` 或 `_o` 結尾 |
| `ports[].direction` | 字串 | `in`、`out` |
| `ports[].width` | 整數或字串 | bits。隨陣列大小改變時寫 `DIM` 的算式字串，例如 `"8*DIM"`；只用整數、`DIM`、`+ - *` 與括號 |

比對時把 `DIM` 代成 4、16、64，和規格書的 port 表逐一比。`DIM` 的預設值取自模型標頭檔的建構子，那一行註解最後的 `[最小,最大]` 要等於合法值的最小與最大，合法值用實際建立模型確認：4、16、64 可以，其他值要報錯而且訊息含 `DIM`。
