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
| `spec/npu_core_spec.md` | 人工 | 轉 PDF 的腳本、比對程式 | 規格書原稿，中文，是依據。每個數字附出處，或標明是設計選擇 | 已產生 |
| `spec/npu_core_spec_en.md` | 人工翻譯 | 轉 PDF 的腳本、`spec/check_lang.py` | 規格書的英文版。兩版不同時以中文版為準；中文版改動時要一起改，寫法的限制見 §7 | 已產生 |
| `spec/make_pdf.py` | 人工 | — | 由兩種語言的原稿與圖產生 PDF，再用 PDF 的文字層核對；`--check` 只核對，不寫檔；`--lang zh` 或 `--lang en` 只做一種語言。每次都會執行 `check_lang.py` | 已產生 |
| `spec/check_lang.py` | 人工 | — | 比對兩份原稿的內容是否相同，不寫檔；`--selftest` 另外植入錯誤，確認抓得到。比對的項目見 §7 | 已產生 |
| `brand/*.png` | 公司提供 | 轉 PDF 的腳本、原稿 | Arvinsa logo，不修改。原稿第一行依 GitHub 的深色、淺色模式換圖，PDF 只用淺底的那一張。每個程式檔開頭有一行 copyright，JSON 與 SVG 沒有，依 `LICENSE` | 已產生 |
| `spec/figures/*.svg` | `figures/make_figures.py`、`figures/fig_components.py` | 轉 PDF 的腳本 | 規格書的 8 張圖，不直接修改。`fig_components.svg` 兩種語言共用，其餘 7 張各有中文版與英文版（檔名加 `_en`）。其中 4 張由同目錄的 `fig*.json` 產生，英文標籤在 `labels_en.json` | 已產生 |
| `spec/npu_core_spec.pdf`、`spec/npu_core_spec_en.pdf` | 轉 PDF 的腳本 | RTL 產生流程讀中文版；英文版給人看 | 只由原稿與圖產生，不直接修改；原稿或圖改動後要重跑 `make_pdf.py` | 已產生 |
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
| `<案例>.in.bin` | 送進 `s_axis` 的資料，每個 beat `DIM` bytes，照送出順序接在一起。INT4 的 A 與 weight、W4 模式的 weight 先打包成 bytes，一個 byte 兩個元素，排列見規格書 6.4 節 |
| `<案例>.out.bin` | `m_axis` 應該送出的資料，每個 beat `DIM` bytes。Gemmini 案例取已和 Gemmini RTL 比對過的期望值檔，只重排成送出的順序，來源見下 |

Gemmini 案例的期望值來源，兩種不同：

- **INT8：** `arch-explore/rtl-multi/cases.py` 產生的期望值檔，和 Gemmini RTL 模擬結束時的輸出逐 byte 相同。
- **INT32：** `arch-explore/gemmini/measure/gen_data.py` 在 host 用整數算出的值，不是 RTL 的輸出檔。RTL 模擬時逐元素比對過，只留下 PASS 的 log。

操作的數字：位址、資料、`pstrb` 是 hex，beat 數是十進位。

| 操作 | 意思 | 接模型時 | 接 RTL 時 |
|---|---|---|---|
| `W 位址 資料 pstrb slverr` | APB 寫入，`slverr` 是期望的 `pslverr_o` | 直接寫 | 一筆 APB 傳輸 |
| `P 資料` | 寫 `CMD_PUSH`，`pslverr_o` 期望是 0 | 同 `W` | 先讀 `STATUS.FREE`，大於 0 才寫 |
| `R 位址 資料 slverr` | APB 讀取，和期望值比 | 直接讀；模型不回傳讀取的 `pslverr`，不比這一項 | 一筆 APB 傳輸 |
| `I n` | 送 `.in.bin` 接下來的 n 個 beats | 立刻送完 | 排給輸入的 driver，**不擋住**後面的操作 |
| `O n` | 接收 n 個 beats，和 `.out.bin` 接下來的 n 個 beats 逐 byte 比 | 立刻接收完 | 排給輸出的 driver，不擋住後面的操作。沒有排到的時候 `m_axis_tready_i` = 0 |
| `Q` | 等到指令都完成或無法繼續：全部完成，或最舊的指令在等資料或等 `tready` | 不必做事 | 等到一段時間沒有握手，而且 `FREE` 不變 |
| `N` | 此時不可以有輸出 | `m_axis` 沒有資料 | `m_axis_tvalid_o` = 0 |
| `X` | reset，之前已接收、未用的資料都丟掉 | reset | 拉低 `rst_n_i` |

- `STATUS` 只在和時間無關的時候讀：`Q` 之後，或最舊的指令確定 stall 的時候。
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

## 7. 規格書的中文版與英文版

`npu_core_spec.md` 是依據，`npu_core_spec_en.md` 是翻譯。兩份原稿的區塊（標題、段落、列表、表格、圖、換頁）一一對應，英文版只在開頭多一段說明。`spec/check_lang.py` 逐一比對：

| 檢查項 | 規則 |
|---|---|
| 結構 | 章節編號、區塊種類、段落行數、列表項數、表格的列數與欄數、粗體數目相同 |
| 記號 | code span、數字、hex、識別字、運算符號、章節與表圖的引用，內容與先後都相同。固定的例外：`WLOAD = 1 的 MATMUL` 對 `MATMUL with WLOAD = 1`；`需要等這個 STORE 的 MATMUL` 對 `MATMUL that has to wait for this STORE`。照中文語序會不自然的英文句子，在程式內的 `ORDER` 表逐句列出英文的先後，記號仍然要全部相同；每一項都要用得到，而且不可以增減記號。`ORDER` 只影響記號的先後，用詞與次數仍用原文比 |
| 公式 | 含運算符號的片段連空白都相同；公式裡的中文照程式內的 `FORMULA` 表換成英文 |
| 編號 | `**tr1**` 這類有編號的要求相同 |
| 數量 | 阿拉伯數字不可以改寫成文字。「兩」對 two 或 both，「三」對 three，「四」對 four；「最多一個」這類用法要有 one、single、once、only、each、every 或 per |
| 用語 | 「必須」對 shall，「不可以」對 shall not，次數相同；「建議」對 should 或 recommend；「說明：」對 NOTE。中文版 1.1 起，用「要」寫的要求都改成「必須」；剩下的「要」只表示需要，英文用 need，不用 shall；不用 must。哪些內容算要求，見規格書 1.3 節 |
| 用詞 | 程式內的 `TERMS` 表列出的中文詞，英文要有對應的詞；中文裡的英文單字，英文版也要出現 |
| 次數 | 否定（not、no、cannot、ignored 等）、or、before、after、high、low、greater、less、scratchpad、accumulator、assert、deassert、need，每一格、每一項或每一行出現的次數和中文相同。兩種語言各算哪些寫法，寫在程式內的 `COUNTS` 表；英文換了寫法而 FAIL 時，先確認意思沒變，再改這張表 |
| 引用 | 圖檔存在；文件內引用的章、節、表、圖都存在 |
| 中文 | 英文版與它的圖沒有中文字和全形標點 |

中英對照的標題，英文部分要逐字相同，中文部分只比記號。英文版不用冠詞 A，避免和矩陣 A 混淆。`TERMS` 與 `COUNTS` 沒有列的詞翻錯時，這個檢查抓不到，要由人看；例如誰等誰對調，只抓得到有列的句子。

兩版都是 1.4，全部 PASS。`--selftest` 另外在英文版植入 33 種錯誤，確認每一個都抓得到。其中一種是把邊界條件的用詞改成相反的意思，要改的寫法列在程式內的 `REVERSED` 表；英文改寫後表內的寫法找不到時會 FAIL，要一起更新。

圖：`fig_components.svg` 沒有中文，兩版共用；其他的英文圖是中文版的檔名加 `_en`。
