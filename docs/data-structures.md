# 交接檔格式

> 改格式的順序：先改這份，再改寫檔與讀檔的程式。
> 狀態：**使用中**＝程式已照此讀寫；**待產生**＝格式已約定，檔案還沒出現；**未定**＝用到時再定。

## 0. 共通原則

1. **三種「cycles」不能混用。** 表格與報告都要寫明是哪一種：

   | 來源 | 欄位 | 真正的意思 |
   |---|---|---|
   | MPACT（`vp/`） | UART 的 `cycles` | **指令數**，不是時間 |
   | SCALE-Sim | `scalesim_*_cycles` | 公式與模擬估算 |
   | Gemmini RTL | T1、T2 | Verilator 跑 RTL 量到的 clock cycle |

2. **結果比對不通過，就沒有 cycle 數。** 不留數字，也不用估計值代替。
3. **預測和量測分開存。** `predictions.csv` 在量 RTL 之前就固定，不因為看到量測結果而修改。
4. 矩陣一律是 `C(M×N) = A(M×K) × B(K×N)`，B 是 weight；順序寫 M、K、N。
5. binary 一律 little-endian；CSV 是 UTF-8、逗號分隔、第一列是欄名。
6. 能重建的 binary 與 log 放 `.work/`；結果 CSV 放在產生它的腳本旁邊。

## 1. 資料流

```
P2 虛擬平台
  CIFAR-10 / 照片 ─► 影像包 ──┬─► 桌面 TFLite、TFLite Micro ─► golden_*.bin ─┐
                              │                                              ▼
  ResNet-8 ─► itcm.bin、dtcm.bin ─► qbox + MPACT ─► UART log ────────► demo_log.py check ─► PASS/FAIL

P3 架構探討
  案例 (M,K,N) ─┬─► SCALE-Sim ─► predictions.csv ─────────────┐
                └─► A、B、gold ─► Gemmini RTL ─► log ─► measurements.csv ─┴─► 對照表 ─► arch-explore/README.md
```

## 2. P1：盤點報告（使用中）

| 檔案（`docs/survey/`） | 寫 | 讀 | 內容 |
|---|---|---|---|
| `entries.json` | 盤點與查核流程 | `build_report.py` | `F`：28 個重點專案；`B`：129 個簡列專案。key 是 repo 路徑（小寫） |
| `checked_repos.json` | 同上 | `build_report.py` | 159 筆 repo 查證資料：星數、授權、最後 commit、來源網址。比報告的 157 個專案多 |
| `2026-12-24_open_source_npu_survey.html` | `build_report.py` | 人 | 單一檔案，不連外部資源 |

重建：`python3 docs/survey/build_report.py docs/survey <輸出 HTML>`。資料是 2026-12-24 的快照，不會自動更新。

## 3. P2：虛擬平台（使用中）

### 3.1 影像包 `images_*.bin`

寫：`vp/fw/npu/make_golden.py`、`vp/tools/make_pack.py`。讀：A53 韌體、`demo_log.py`、`check_pack.py`。

| 位移 | 型別 | 內容 |
|---|---|---|
| 0 | u32 | 張數 n |
| 4 + 3076·i | u32 | 第 i 張的正確類別 0–9；未提供時 `0xFFFFFFFF` |
| 8 + 3076·i | int8 × 3072 | 32×32、HWC、RGB，值 = 像素 − 128 |

檔案大小必須剛好是 `4 + 3076·n`。DDR 從 `0x89000000` 到 `0x90000000` 放得下 38,179 張，超過時韌體會回報 FAIL。

### 3.2 golden reference

每張 10 個 int8（10 個類別的輸出），依影像包順序排列，檔案大小 = `10·n`。

| 檔案 | 產生方式 | 用途 |
|---|---|---|
| `golden_tflm_<n>.bin` | TFLite Micro reference kernel | **PASS/FAIL 的依據** |
| `golden_<n>.bin`、`.csv` | 桌面版 TFLite | 只列出差異，不影響 PASS/FAIL |

### 3.3 NPU 映像

`itcm.bin`、`dtcm.bin` 由 `vp/fw/npu/make_images.py` 從 ELF 產生，各自上限 1 MB。同時產生的 `npu_symbols.h` 給 A53 韌體使用。
memory map 與暫存器以 `vp/README.md` 為準。

### 3.4 UART log

寫：A53 韌體與 `coral_npu` 模組。讀：`vp/tools/demo_log.py`。每張影像一行，總結一行：

```
NPU_RESULT img=<n> label=<n> pred=<n> name=<類別> score=<int8> result=<OK 或原因> npu_status=<n> inf_status=<n> cycles=<指令數> raw=<10 個 int8，逗號分隔>
NPU_SUMMARY total=<n> correct=<n> wrong=<n> failed=<n> irqs=<n>
NPU_DEMO: PASS 或 FAIL
```

`demo_log.py check` 結束碼 0 是 PASS，非 0 是 FAIL 並列出原因。辨識答錯不等於 FAIL：PASS 看的是輸出和 golden 是否逐 byte 相同。

## 4. P3：架構探討

### 4.1 案例

9 組 (M,K,N)：16,16,16；32,32,32；64,64,64；128,128,128；256,64,64；64,256,64；64,64,256；1,256,256；128,1024,64。
陣列 16×16 與 32×32。WS 跑全部，OS 只跑 4 組正方形案例，所以共 26 列。

### 4.2 `arch-explore/scalesim/predictions.csv`（使用中，已固定）

寫：`run_predictions.sh`。讀：對照腳本。一列一個（陣列、dataflow、案例），key 是 `array, dataflow, M, K, N`。

| 欄位 | 內容 |
|---|---|
| `array` | `16x16` 或 `32x32` |
| `dataflow` | `WS` 或 `OS` |
| `scalesim_compute_cycles` | 只算運算，對照 T1 |
| `scalesim_total_cycles_bw8` | 含記憶體，對照 T2 的主要欄位；`bw4`、`bw16` 是範圍 |
| `own_overlap_total_cycles` | **不是 SCALE-Sim**，是讀 Gemmini 原始碼推導的估算 |

其餘欄位見 `arch-explore/scalesim/README.md`。

### 4.3 量測輸入（使用中）

寫：`arch-explore/gemmini/measure/gen_data.py`。讀：`matmul_bench.c`（編譯時嵌入）。放在 `.work/gemmini/measure/data/<M>x<K>x<N>/`。

| 檔案 | 格式 |
|---|---|
| `A.bin`、`B.bin` | int8，row-major，M×K 與 K×N |
| `gold.bin` | int32，row-major，M×N，在 Mac 上用整數算出 |
| `info.txt` | 期望值的最大絕對值、是否落在 PE 的 20 bit 範圍內 |

亂數種子只由 (M,K,N) 決定，所以兩種陣列、兩種 dataflow 用同一份資料。

### 4.4 `arch-explore/gemmini/measurements.csv`（待產生）

最少要有的內容如下；實際欄名等檔案產生後補上。

| 內容 | 說明 |
|---|---|
| 陣列、dataflow、M、K、N | 要能和 `predictions.csv` 的 key 對上 |
| T1 | 只算運算：運算元已在 scratchpad，從第一個 preload/compute 指令到最後一筆結果進 accumulator |
| T2 | 端到端：運算元與結果都在主記憶體，用 Gemmini 自己的 tiled matmul |
| checker 結果 | FAIL 時 T1、T2 必須留空 |
| log 路徑 | 每個數字都能追到原始 log |

### 4.5 預測與量測的對照表（待產生）

由腳本用 4.2 的 key 合併兩份 CSV，不手動抄數字。欄位等分析階段產生後補上。

## 5. 交給 TPU 規格的參數（未定）

P3、P4 有結論後，再決定用什麼格式把陣列大小、記憶體容量與頻寬等參數交給 `tpu-uarch-spec.yaml` 或自家 RTL 產生器。
寫入那個 repo 之前要先取得使用者同意。
