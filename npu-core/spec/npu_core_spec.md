# npu_core Specification 規格書

| 項目 | 內容 |
|---|---|
| IP | `npu_core`，頂層模組是 `npu_core_top` |
| 版本 | 1.0，2026-12-28 |
| 功能 | C = A × B 的整數矩陣乘法，INT8 輸入，INT32 累加，INT8 或 INT32 輸出 |
| 參數 | `DIM`，陣列邊長：4、16、64，預設 16 |
| 介面 | APB4（設定與指令）、AXI-Stream 輸入與輸出各一個 |

## 1 Overview 總覽

### 1.1 功能

- 計算 C(M×N) = A(M×K) × B(K×N)。A 與 B 是有號 INT8，累加用有號 INT32。
- B 是 weight，先放進 `DIM` × `DIM` 的 PE（processing element，做一次乘加的單元）陣列並固定在裡面，再把 A 一列一列送進去。
- 軟體經 APB 送指令，資料由兩個串流介面進出。指令只有三種：`LOAD`、`MATMUL`、`STORE`。
- 內部有兩種記憶體：scratchpad 放 A 與 weight，accumulator 放 INT32 結果。
- 指令佇列 12 筆。三種指令可以重疊執行。
- **執行結果的定義：** 結果必須等於「照送入的順序、一次只執行一個指令」的結果。重疊執行只影響時間，不可以改變結果。

### 1.2 不支援的功能

| 不支援 | 替代做法 |
|---|---|
| bias、輸入 zero point | 軟體取 INT32 輸出，自己加上修正值，之後的縮放也由軟體做 |
| ReLU | 軟體對 INT8 輸出做 max(y, 0)。結果和先做 ReLU 再縮放相同，因為 11.3 節的函式單調不減，而且輸入 0 時輸出 0 |
| 每個 channel 各自的倍率、輸出 zero point | 沒有。縮放倍率只能是 2 的負次方 |
| TFLite 的捨入方式 | 沒有，捨入方式見 11.3 節。所以不能直接執行 TFLite 的 INT8 模型 |
| 中斷 | 軟體輪詢 `STATUS` 的 `FREE` 欄位 |
| 輸出不滿 `DIM` 欄時的遮罩 | 多的欄由軟體補 0，收到後丟掉 |
| 寬度轉換 | 資料來源比一拍寬時，由外部電路分拍 |

### 1.3 寫法約定

- **必須**、**不可以**是要求，每一條都要驗證。**建議**與**說明**不是要求。
- 矩陣的順序寫 M、K、N。列（row）與欄（column）都由 0 編號。
- `DIM` 是參數。例子用 DIM = 16 與 DIM = 64 兩種數值。
- x[h:l] 是 x 的第 h 到第 l 個 bit。有號數用二補數表示。
- `wrap(v, b)`：取 v 的最低 b 個 bits，當成 b bits 的有號數。
- hex 用大寫，不補零，例如 `0x1C`。
- cycle 指 `clk_i` 的週期。計算 cycle 數的方法在 14.1 節。
- 每個數字的出處在附錄 A；沒有量測或公式依據的，標成設計選擇。

## 2 Architecture 架構

### 2.1 Block diagram 方塊圖

![Figure 2-1. Components 元件總覽，只列單元與包含關係](figures/fig_components.svg)

![Figure 2-2. Top-level block diagram 頂層方塊圖](figures/fig1_top_block.svg)

- **LOAD 的路徑：** `s_axis` → 輸入緩衝 → 寫入 scratchpad。
- **MATMUL 的路徑：** scratchpad 讀出 A 與 weight → PE 陣列 → 和 accumulator 的原值相加，或直接覆寫。
- **STORE 的路徑：** accumulator 讀出 → 縮放成 INT8，或 INT32 直接輸出 → 輸出緩衝 → `m_axis`。

<!-- page -->

### 2.2 Sub-modules 子模組

下表的模組拆法是建議。頂層名稱 `npu_core_top` 是要求。

Table 2-1. Modules 模組

| Module | 內容 | 數量 |
|---|---|---|
| `npu_core_top` | 頂層。檢查 `DIM` 是否合法 | 1 |
| `npu_core_reset_sync` | reset 同步器：非同步拉低，同步放開 | 1 |
| `npu_core_csr` | APB、5 個暫存器、指令合法性檢查 | 1 |
| `npu_core_cmd_queue` | 12 筆指令、相依性檢查、發出與釋放 | 1 |
| `npu_core_load_ctrl` | LOAD 的位址計數、輸入串流控制 | 1 |
| `npu_core_store_ctrl` | STORE 的位址計數、輸出串流控制 | 1 |
| `npu_core_exec_fsm` | 第 13 章的狀態機，A 與 weight 的讀取位址 | 1 |
| `npu_core_sp_bank` | scratchpad 的一個 bank，單 port SRAM | 4 |
| `npu_core_pe_array` | 輸入錯開、`DIM` × `DIM` 個 PE、輸出對齊 | 1 |
| `npu_core_acc_bank` | accumulator 的一個 bank，一讀一寫 SRAM | 2 |
| `npu_core_acc_ctrl` | accumulator 的讀、加、寫 | 1 |
| `npu_core_requant` | `DIM` 個 lane，各做移位、捨入、飽和 | 1 |
| `npu_core_in_buf` | 輸入緩衝，2 筆 | 1 |
| `npu_core_out_buf` | 輸出緩衝，要求見 15.2 節 | 1 |

- PE 與縮放的 lane 寫在所屬模組的 generate 迴圈內，不拆成獨立模組。
- DIM = 16 時有 256 個 PE、16 個 lane；DIM = 64 時有 4096 個 PE、64 個 lane。

<!-- page -->

### 2.3 PE 陣列與 weight 暫存器

![Figure 2-3. PE array and one PE 陣列與單一 PE](figures/fig2_pe_array.svg)

- 說明：A 由左往右傳，部分和由上往下傳，每經過一個 PE 晚 1 cycle，乘法器的 pipeline 另外加固定延遲。所以 A 的第 k 欄要延遲 k cycles 再送入，第 j 欄的部分和要延遲 DIM − 1 − j cycles，一列結果才會同時輸出。
- 每個 PE 有兩個 weight 暫存器：一個用來計算，另一個接收下一塊 weight。所以計算目前這一塊時，可以同時載入下一塊。
- 運算單元開始執行 WLOAD = 1 的指令時，兩個暫存器交換角色。
- 交換訊號跟著資料一級一級往右、往下傳，不必等前一個指令離開陣列。

## 3 Parameters 參數

Table 3-1. Parameters 參數表

| Name | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `DIM` | natural | 16 | 4, 16, 64 | PE 陣列的邊長 |

- `DIM` 只能是 4、16、64。最小值是 4，最大值是 64，中間只有 16 合法。
- `DIM` 是其他值時，elaboration 必須失敗，而且錯誤訊息要含 `DIM` 這個字。例如 3、5、10、15、40、65 都必須失敗。
- `npu_core_top` 只有這一個參數。第 4 章的常數都由 `DIM` 算出，不可以從外部設定。
- DIM = 4 只用來縮短功能驗證與流程檢查的時間，不適用第 14 章的時序要求。功能要求完全相同。

## 4 Derived constants 衍生常數

這一章的常數都不是參數，不開放設定。

Table 4-1. Derived constants 衍生常數

| Name | 意義 | 公式 | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|---|---|
| `QDEPTH` | 指令佇列筆數 | 12 | 12 | 12 | 12 |
| `ROW_W` | 一列 INT8 的 bits | 8 × DIM | 32 | 128 | 512 |
| `SP_BANKS` | scratchpad 的 bank 數 | 4 | 4 | 4 | 4 |
| `SP_BANK_ROWS` | scratchpad 每個 bank 的列數 | 32 × DIM | 128 | 512 | 2048 |
| `SP_ROWS` | scratchpad 總列數 | 128 × DIM | 512 | 2048 | 8192 |
| `ACC_BANKS` | accumulator 的 bank 數 | 2 | 2 | 2 | 2 |
| `ACC_BANK_ROWS` | accumulator 每個 bank 的列數 | 8 × DIM | 32 | 128 | 512 |
| `ACC_ROWS` | accumulator 總列數 | 16 × DIM | 64 | 256 | 1024 |
| `ACC_W` | 一列 INT32 的 bits | 32 × DIM | 128 | 512 | 2048 |
| `SUM_W` | 陣列內累加的 bits，有號 | 16 + log2(DIM) | 18 | 20 | 22 |
| `MIN_GAP` | 兩個 MATMUL 開始的最短間隔，cycles | 4 | 4 | 4 | 4 |

- scratchpad 的容量是 DIM² ÷ 8 KiB：DIM = 4、16、64 時是 2、32、512 KiB。
- accumulator 的容量是 DIM² ÷ 16 KiB：DIM = 4、16、64 時是 1、16、256 KiB。

## 5 Clock and reset 時脈與重置

### 5.1 Clock 時脈

- 只有一個時脈 `clk_i`，由外部提供，目標頻率 1000 MHz。所有電路都用上升緣。
- 1000 MHz 是假設值，還沒有用合成結果確認。
- 所有輸入與輸出都和 `clk_i` 同步，只有 `rst_n_i` 的拉低例外。沒有跨時脈訊號。

### 5.2 Reset 重置

- `rst_n_i` 是低電位有效的 reset：非同步拉低，在內部同步到 `clk_i` 之後放開。

兩條時間要求分開計算：

**rst1** Minimum reset assertion 最短 reset 寬度：\
`rst_n_i` 每次至少拉低 4 `clk_i` cycles。

**rst2** Wait after reset release 放開後的等待：\
`rst_n_i` 放開後 4 `clk_i` cycles 內，外部不可以開始 APB 或串流傳輸。\
這是傳輸開始前的等待時間，不是 reset 寬度。

Reset 之後的狀態：

- 所有暫存器回到第 8 章的 reset 值。
- 指令佇列、輸入緩衝、輸出緩衝都清空，執行中的指令全部取消。
- 第 13 章的狀態機回到 `IDLE`。
- 「曾經收下 WLOAD = 1 的 MATMUL」這個紀錄清除（9.4 節）。
- scratchpad、accumulator、PE 內 weight 的內容**不定**。軟體不可以使用 reset 之後還沒寫過的列。

## 6 Interface signal list 介面訊號

寬度寫成參數的算式。輸出 port 的 reset 值是 `rst_n_i` 拉低期間的值；輸入 port 寫「—」。

### 6.1 Clock and reset interface 時脈與重置介面

Table 6-1. Clock and reset signals 時脈與重置訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `clk_i` | in | 1 | 時脈 | — |
| `rst_n_i` | in | 1 | 低電位有效的 reset | — |

### 6.2 APB interface 設定介面

Table 6-2. APB signals 設定介面訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `psel_i` | in | 1 | APB4 select | — |
| `penable_i` | in | 1 | APB4 enable，1 表示 ACCESS 階段 | — |
| `pwrite_i` | in | 1 | 1 是寫入，0 是讀取 | — |
| `paddr_i` | in | 12 | byte 位址 | — |
| `pwdata_i` | in | 32 | 寫入資料 | — |
| `pstrb_i` | in | 4 | 寫入的 byte 遮罩，只接受 0xF | — |
| `prdata_o` | out | 32 | 讀取資料，只在讀取的 ACCESS 階段有效 | 不定 |
| `pready_o` | out | 1 | ACCESS 階段固定是 1 | 0 |
| `pslverr_o` | out | 1 | 錯誤回應，只在 ACCESS 階段有效 | 0 |

- **apb1** 每筆傳輸是 SETUP 與 ACCESS 兩個階段，共 2 cycles；`pready_o` 在 ACCESS 階段固定是 1，沒有等待。
- **apb2** 位址不在第 8 章的暫存器表內，或 `paddr_i`[1:0] 不是 0 時：讀到 0，寫入忽略，`pslverr_o` = 0。
- **apb3** 寫入時 `pstrb_i` 不是 0xF：不論位址是什麼，寫入都忽略，也不送出指令，`pslverr_o` = 1。這一條優先於 apb2 與 apb4。
- **apb4** 寫 `STATUS` 會被忽略；指令不合法只記在 `ERROR`。這兩種情況的 `pslverr_o` 都是 0。
- **apb5** 讀取時不看 `pstrb_i`，`pslverr_o` = 0。
- **apb6** 寫入的效果，在下一筆 APB 傳輸就必須看得到。內容見 14.2 節的 tr8；DIM = 4 也適用這一條。

<!-- page -->

### 6.3 AXI-Stream interface 串流介面

Table 6-3. Input stream signals 輸入串流訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `s_axis_tdata_i` | in | `8*DIM` | 一列 INT8，DIM = 16 是 128 bits，DIM = 64 是 512 bits | — |
| `s_axis_tvalid_i` | in | 1 | 輸入資料有效 | — |
| `s_axis_tready_o` | out | 1 | 輸入緩衝有空位 | 0 |

Table 6-4. Output stream signals 輸出串流訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `m_axis_tdata_o` | out | `8*DIM` | 一列 INT8，或四分之一列 INT32 | 不定 |
| `m_axis_tvalid_o` | out | 1 | 輸出資料有效，`m_axis_tdata_o` 只在它是 1 時有效 | 0 |
| `m_axis_tready_i` | in | 1 | 對方可以接收 | — |

兩個方向的規則相同。下面寫 `tvalid`、`tready`、`tdata` 時，兩個方向都適用。

- **axis1** `tvalid` 與 `tready` 在 `clk_i` 上升緣同時是 1，就傳一次資料，稱為一拍（beat）。
- **axis2** `tvalid` 拉高之後，到這一拍傳完之前，不可以拉低，`tdata` 也不可以改變。
- **axis3** 送方不可以等 `tready` 是 1 才拉高 `tvalid`。收方可以先拉高 `tready`，也可以隨時拉低。
- **axis4** 每一拍都是完整的 `DIM` bytes。沒有 `tkeep`、`tlast`，拍數由指令的 `ROWS` 決定。外部少送或多送一拍時，硬體不會回報：LOAD 會一直等，或後面的資料會寫到錯的列。
- **axis5** 輸入資料的順序就是 `LOAD` 被收下的順序，`LOAD` 的每一列剛好一拍。
- **axis6** 還沒有 `LOAD` 可以執行時，硬體最多先收 2 拍放在輸入緩衝，留給下一個 `LOAD`，不可以遺失。
- **axis7** 輸入、輸出、送指令三件事，外部必須各自進行。不可以等輸入全部送完才開始收輸出，也不可以等資料送完才送 `LOAD`。

axis7 的例子（DIM = 16）：依序送入 MATMUL、STORE、需要等這個 STORE 的 MATMUL、一個無關的 LOAD。外部若先等 LOAD 的資料送完才收輸出，STORE 送不出去，後面的 MATMUL 與 LOAD 也發不出去，永遠做不完。

<!-- page -->

### 6.4 Data order 資料排列

位元組順序是 little-endian：編號小的元素放在低位。

- **INT8 的一拍：** 第 j 欄（j = 0 到 DIM−1）在 `tdata`[8j+7:8j]。輸入與輸出相同。
- **INT32 的輸出：** 一列分 4 拍。第 b 拍（b = 0 到 3）放第 b × DIM/4 欄到第 (b+1) × DIM/4 − 1 欄；這一拍的第 e 個元素在 `tdata`[32e+31:32e]。

Table 6-5. INT32 beats 輸出一列 INT32 時每一拍的欄號

| 拍 | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|
| 0 | 0 | 0 到 3 | 0 到 15 |
| 1 | 1 | 4 到 7 | 16 到 31 |
| 2 | 2 | 8 到 11 | 32 到 47 |
| 3 | 3 | 12 到 15 | 48 到 63 |

![Figure 6-1. Stream handshake and INT32 beat order 串流的傳輸時序與 INT32 的拍順序](figures/fig5_stream_timing.svg)

## 7 Memory map 位址區塊

APB 上只有一個位址區塊。scratchpad 與 accumulator 不在 APB 的位址空間內，只能用指令存取。

Table 7-1. Address blocks 位址區塊

| Block | Base address | Size (bytes) | Data width (bits) | Usage |
|---|---|---|---|---|
| `csr` | 0x0 | 4096 | 32 | registers |

- 位元組順序是 little-endian：`pwdata_i`[7:0] 與 `prdata_o`[7:0] 對應最低的 byte 位址。
- 只支援 32-bit 存取。

## 8 Register map 暫存器表

### 8.1 Register summary 暫存器總表

Table 8-1. Register summary 暫存器總表

| Offset | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 0x0 | `CMD_SP` | RW | scratchpad 位址 | 0x0 |
| 0x4 | `CMD_ACC` | RW | accumulator 位址 | 0x0 |
| 0x8 | `CMD_PUSH` | RW | 指令的其他欄位；寫入就送出指令 | 0x0 |
| 0xC | `STATUS` | RO | 指令佇列的空位 | 0xC |
| 0x10 | `ERROR` | RW1C | 指令被拒絕的原因 | 0x0 |

- 每個暫存器都是 32 bits。RW 可讀可寫，RO 只能讀，RW1C 是寫 1 清除、寫 0 不變。
- 各節表中沒有列出的 bits 讀到 0，寫入忽略。
- 指令欄位的合法範圍在 9.2 節。

### 8.2 CMD_SP register

Table 8-2. CMD_SP (offset 0x0) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 15:0 | `SP_ADDR` | RW | LOAD 的目的列，或 MATMUL 的 A 起始列 | 0x0 |
| 31:16 | `W_ADDR` | RW | MATMUL 的 weight 起始列 | 0x0 |

### 8.3 CMD_ACC register

Table 8-3. CMD_ACC (offset 0x4) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 15:0 | `ACC_ADDR` | RW | MATMUL 的目的列，或 STORE 的起始列 | 0x0 |

### 8.4 CMD_PUSH register

Table 8-4. CMD_PUSH (offset 0x8) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 1:0 | `OP` | RW | 指令種類：1 是 LOAD，2 是 MATMUL，3 是 STORE，0 不合法 | 0x0 |
| 2 | `WLOAD` | RW | 1：先載入新的 weight；0：沿用陣列內的 weight | 0x0 |
| 3 | `ACCUM` | RW | 1：加上 accumulator 的原值；0：覆寫 | 0x0 |
| 4 | `FMT` | RW | 0：輸出 INT8；1：輸出 INT32 | 0x0 |
| 12:8 | `SHIFT` | RW | INT8 輸出的右移量，0 到 31 | 0x0 |
| 31:16 | `ROWS` | RW | 列數 | 0x0 |

- 寫入這個暫存器就送出一個指令。其他欄位取 `CMD_SP` 與 `CMD_ACC` 目前的值。
- 不論指令有沒有被收下，寫入的值都會存起來，可以讀回。讀取不會送出指令。

### 8.5 STATUS register

Table 8-5. STATUS (offset 0xC) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 3:0 | `FREE` | RO | 指令佇列的空位，0 到 12 | 0xC |

- `FREE` = 12 表示收下的指令全部做完，輸出也都被對方收走。

### 8.6 ERROR register

Table 8-6. ERROR (offset 0x10) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 0 | `BAD_OP` | RW1C | `OP` 是 0 | 0x0 |
| 1 | `BAD_ROWS` | RW1C | `ROWS` 超出範圍 | 0x0 |
| 2 | `BAD_ADDR` | RW1C | 位址超出範圍 | 0x0 |
| 3 | `NO_WEIGHT` | RW1C | 還沒有載入過 weight | 0x0 |
| 4 | `QUEUE_FULL` | RW1C | 指令佇列沒有空位 | 0x0 |

- 設定的條件在 9.4 節。同時最多一個 bit 是 1，因為 `ERROR` 不是 0 時不再檢查新的指令。

## 9 Commands 指令

### 9.1 指令的動作

Table 9-1. Commands 指令

| OP | 名稱 | 動作 |
|---|---|---|
| 1 | `LOAD` | 由 `s_axis` 收 ROWS 列，寫進 scratchpad 的第 SP_ADDR 到 SP_ADDR + ROWS − 1 列 |
| 2 | `MATMUL` | 由 scratchpad 的第 SP_ADDR 列起讀 ROWS 列 A，和 weight 相乘，結果寫進 accumulator 的第 ACC_ADDR 到 ACC_ADDR + ROWS − 1 列 |
| 3 | `STORE` | 由 accumulator 的第 ACC_ADDR 列起讀 ROWS 列，由 `m_axis` 送出 |

列的順序：

- LOAD 的第 i 拍（i = 0 到 ROWS−1）寫到第 SP_ADDR + i 列。
- STORE 依序送出第 ACC_ADDR + i 列（i = 0 到 ROWS−1）。FMT = 0 時一列一拍；FMT = 1 時一列 4 拍，4 拍送完才換下一列。

MATMUL 的 weight：

- WLOAD = 1：先由 scratchpad 的第 W_ADDR 列起讀 `DIM` 列，當成新的 weight。
- WLOAD = 0：沿用前一個 MATMUL 用的 weight。
- 第 W_ADDR + k 列放 B 的第 k 列（k = 0 到 DIM−1），第 j 欄是 B[k][j]。送進 PE 陣列的先後由硬體處理，軟體看不到。

一個 MATMUL 只算一塊 weight 與最多 `DIM` 列 A。更大的矩陣由軟體切塊（17.1 節）。

### 9.2 欄位的合法範圍

Table 9-2. Field ranges 欄位的合法範圍

| 欄位 | LOAD | MATMUL | STORE |
|---|---|---|---|
| `ROWS` | 1 到 `SP_ROWS` | 1 到 `DIM` | 1 到 `ACC_ROWS` |
| `SP_ADDR` | SP_ADDR + ROWS ≤ `SP_ROWS` | SP_ADDR + ROWS ≤ `SP_ROWS` | 不看 |
| `W_ADDR` | 不看 | WLOAD = 1 時 W_ADDR + DIM ≤ `SP_ROWS` | 不看 |
| `ACC_ADDR` | 不看 | ACC_ADDR + ROWS ≤ `ACC_ROWS` | ACC_ADDR + ROWS ≤ `ACC_ROWS` |
| `WLOAD` | 不看 | 0 或 1 | 不看 |
| `ACCUM` | 不看 | 0 或 1 | 不看 |
| `FMT` | 不看 | 不看 | 0 或 1 |
| `SHIFT` | 不看 | 不看 | FMT = 0 時 0 到 31；FMT = 1 時不看 |

- 位址的加法用 17 bits，不可以繞回 0。
- 「不看」的欄位填任何值都不影響結果，也不報錯。
- 一段列的範圍可以跨 bank。

### 9.3 送入

寫 `CMD_PUSH` 的 ACCESS 階段完成，而且 `pstrb_i` = 0xF，就檢查一個指令。檢查的結果是收下或拒絕，不會讓 APB 等待。

### 9.4 合法性檢查

依下表由上往下檢查，只處理第一個成立的條件。

Table 9-3. Command checks 指令的檢查順序

| 順序 | 條件 | 結果 |
|---|---|---|
| 0 | `ERROR` 不是 0 | 拒絕，`ERROR` 不變 |
| 1 | `OP` = 0 | 拒絕，`BAD_OP` 設成 1 |
| 2 | `ROWS` 超出 Table 9-2 的範圍 | 拒絕，`BAD_ROWS` 設成 1 |
| 3 | 任何一個要看的位址超出 Table 9-2 的範圍 | 拒絕，`BAD_ADDR` 設成 1 |
| 4 | MATMUL、WLOAD = 0，而且 reset 之後還沒收下過 WLOAD = 1 的 MATMUL | 拒絕，`NO_WEIGHT` 設成 1 |
| 5 | `FREE` = 0 | 拒絕，`QUEUE_FULL` 設成 1 |
| 6 | 以上都不成立 | 收下，佔用佇列一筆 |

- 順序 5 用這個 cycle 釋放之前的 `FREE`：同一個 cycle 才釋放的空位不算。
- 拒絕的指令沒有任何效果。已經收下的指令不受影響，會繼續做完。
- 軟體寫 1 清除 `ERROR` 之後，就可以再送指令。
- `ERROR` 不記錄是哪一個指令出錯。
- 收下之後就不會再有錯誤。資料一直不來的 LOAD 會一直等，只能用 reset 結束。
- `LOAD` 被拒絕時，輸入緩衝內已經收下的 0 到 2 拍不會丟掉，會留給下一個被收下的 `LOAD`。

### 9.5 Command queue 指令佇列

指令由收下到釋放，都佔用佇列的一筆。佇列有 12 筆，所以還沒釋放的指令最多 12 個。

Table 9-4. FREE updates 指令佇列空位的變化

| 事件 | `FREE` 的變化 |
|---|---|
| 收下一個指令 | 減 1 |
| 佇列中最舊的指令已完成 | 釋放這一筆，加 1 |
| 較新的指令先完成，較舊的還沒完成 | 不變，等較舊的先釋放 |

- 依收下的順序釋放，每個 cycle 最多釋放一筆。
- 同一個 cycle 又收下又釋放時，`FREE` 不變。
- 說明：很長的 LOAD 會讓後面已經做完的 MATMUL 繼續佔用佇列。建議每個 LOAD 最多約 8 × DIM 列，和 MATMUL 交錯送入。

![Figure 9-1. Life of a queue entry 佇列一筆的狀態變化](figures/fig7_queue.svg)

## 10 On-chip memories 內部記憶體

Table 10-1. Memories 記憶體

| 記憶體 | 一列的內容 | 每個 bank 的列數 | bank 數 | 每個 bank 的 port |
|---|---|---|---|---|
| scratchpad | `DIM` 個 INT8 | `SP_BANK_ROWS` | 4 | 單 port：每個 cycle 讀一列或寫一列 |
| accumulator | `DIM` 個 INT32 | `ACC_BANK_ROWS` | 2 | 一讀一寫：每個 cycle 可以讀一列並且寫一列 |

- 位址都以列為單位。bank 編號是位址除以每個 bank 列數的商，bank 內的位址是餘數。
- 第 j 欄永遠在低位：INT8 是 bits [8j+7:8j]，INT32 是 bits [32j+31:32j]。
- 只做整列寫入，沒有 byte 遮罩。
- scratchpad 發出讀取之後，1 cycle 得到資料。
- accumulator 在同一個 cycle 對同一個位址又讀又寫時，讀到舊值。
- 內容沒有 reset，也沒有初值。

### 10.1 同一個 bank 的優先順序

Table 10-2. Arbitration 同一個 bank 同時有多個要求時

| Bank | 要求 | 規則 |
|---|---|---|
| scratchpad | MATMUL 讀 A、MATMUL 讀 weight、LOAD 寫入 | 讀 A 優先，其次讀 weight，最後 LOAD 寫入；每個 cycle 只做一件 |
| accumulator | ACCUM = 1 的 MATMUL（用到讀與寫）、STORE 讀取 | MATMUL 優先，STORE 等待 |
| accumulator | ACCUM = 0 的 MATMUL（只用到寫）、STORE 讀取 | 可以同時進行 |

- 不同 bank 之間互不影響。
- 結果：LOAD 不會讓 MATMUL 變慢，STORE 也不會。
- 說明：LOAD 不會一直等不到 bank。它完成之前，佇列最多再收 11 個指令，那些 MATMUL 讀完就讓出 bank。
- 建議：正在計算的 A、正在計算的 weight、正在載入的 A、正在載入的 weight 各放一個 bank。

## 11 Arithmetic 運算定義

### 11.1 陣列內的乘加

對 i = 0 到 ROWS−1、j = 0 到 DIM−1：

`P[i][j] = wrap( Σ(k = 0 到 DIM−1) A[i][k] × W[k][j], SUM_W )`

- A[i][k] 是 scratchpad 第 SP_ADDR + i 列的第 k 欄。W[k][j] 是目前這塊 weight 的第 k 列第 j 欄。兩者都是有號 INT8，乘積是 16 bits。
- 總和的絕對值最大是 DIM × 16384，`SUM_W` 一定放得下，所以 wrap 實際上不會改變數值。

### 11.2 累加

`ACC[ACC_ADDR + i][j] = wrap( (ACCUM = 1 ? 原值 : 0) + P[i][j], 32 )`

- 超出 INT32 時 **wrap，不飽和**。
- 由 0 開始累加，K ≤ 131071 時一定不會超出 INT32。

### 11.3 INT8 輸出：移位、捨入、飽和

x 是 accumulator 的一個 INT32 元素，n 是 `SHIFT`（0 到 31）。

Table 11-1. Requantization steps INT8 輸出的計算步驟

| 步驟 | 公式 |
|---|---|
| 1 移位 | q = x >>> n，算術右移，等於 x 除以 2 的 n 次方，往負無限大取整數 |
| 2 剛好一半的 bit | n ≥ 1 時 g = x[n−1]；n = 0 時 g = 0 |
| 3 更低的 bits | n ≥ 2 而且 x[n−2:0] 不全是 0 時 s = 1；其他情況 s = 0 |
| 4 進位 | c = g AND (s OR q[0]) |
| 5 捨入 | t = q + c，用 33 bits |
| 6 飽和 | y = min( max(t, −128), 127 ) |

- 捨入方式是四捨六入五取偶（round-half-even）：剛好一半時，取偶數的那一邊。
- 倍率只能是 2 的負次方，也就是 2 的 −n 次方。
- INT32 輸出（FMT = 1）直接送出 x，不經過這些步驟。

![Figure 11-1. INT32 to INT8 縮放的資料路徑](figures/fig6_requant.svg)

### 11.4 Example 1 手算例子一：乘法與縮放

A 是 2 × 3，B 是 3 × 2，其餘的欄與列補 0。

Table 11-2. Example 1 inputs 輸入

| 列 | A | B |
|---|---|---|
| 0 | [1, −2, 3] | [10, −3] |
| 1 | [127, −128, 5] | [4, 7] |
| 2 | — | [−6, 2] |

Table 11-3. Example 1 results 結果

| 項目 | 結果的第 0 列 | 結果的第 1 列 |
|---|---|---|
| INT32 的第 0 欄 | 10 − 8 − 18 = −16 | 1270 − 512 − 30 = 728 |
| INT32 的第 1 欄 | −3 − 14 + 6 = −11 | −381 − 896 + 10 = −1267 |
| SHIFT = 3，第 0 欄 | −16 ÷ 8 = −2 → −2 | 728 ÷ 8 = 91 → 91 |
| SHIFT = 3，第 1 欄 | −11 ÷ 8 = −1.375 → −1 | −1267 ÷ 8 = −158.375 → −158 → 飽和成 −128 |
| 同一個 MATMUL 再做一次，ACCUM = 1，INT32 | [−32, −22] | [1456, −2534] |

### 11.5 Example 2 手算例子二：剛好一半與飽和

SHIFT = 3。

Table 11-4. Example 2 剛好一半與飽和

| x | x ÷ 8 | q | g | s | c | t | y |
|---|---|---|---|---|---|---|---|
| 20 | 2.5 | 2 | 1 | 0 | 0 | 2 | 2 |
| 28 | 3.5 | 3 | 1 | 0 | 1 | 4 | 4 |
| −20 | −2.5 | −3 | 1 | 0 | 1 | −2 | −2 |
| −28 | −3.5 | −4 | 1 | 0 | 0 | −4 | −4 |
| 1020 | 127.5 | 127 | 1 | 0 | 1 | 128 | 127 |
| −1028 | −128.5 | −129 | 1 | 0 | 1 | −128 | −128 |
| −1036 | −129.5 | −130 | 1 | 0 | 0 | −130 | −128 |

### 11.6 Example 3 手算例子三：位寬與溢位

A 與 B 全部是 −128，K = DIM。

Table 11-5. Example 3 位寬與溢位

| 項目 | DIM = 16 | DIM = 64 |
|---|---|---|
| 一個元素 DIM × 16384 | 262144 | 1048576 |
| 需要的 bits，有號 | 20 | 22 |
| 少 1 bit 時的錯誤結果 | −262144 | −1048576 |
| 第幾次累加會剛好到 2147483648 | 8192 | 2048 |
| 那一次累加之後的結果，wrap | −2147483648 | −2147483648 |

## 12 Command ordering 執行順序與相依性

### 12.1 發出

- **ord1** 依收下的順序發出，每個 cycle 最多發出一個。最舊、還沒發出的指令不能發出時，後面的都要等。
- **ord2** LOAD、MATMUL、STORE 各有一個執行單元，三個單元可以同時執行。
- **ord3** 每個單元依發出的順序執行。LOAD 單元與 STORE 單元最多各放 2 個還沒完成的指令：1 個執行中，1 個等待。
- **ord4** MATMUL 單元最多放 3 個還沒送完 A 的指令：1 個執行中，2 個等待。這樣換到下一個指令的同一個 cycle，就能開始載入再下一塊 weight。
- **ord5** 發出前，和每個較舊、還沒完成的指令比對列的範圍。符合 Table 12-1 就等那個指令完成。

### 12.2 相依性

Table 12-1. Dependencies 新的指令要等哪些較舊的指令完成

| 新的指令 | 較舊的 LOAD | 較舊的 MATMUL | 較舊的 STORE |
|---|---|---|---|
| LOAD | 不用等 | 寫入的 scratchpad 範圍和它的 A 或 weight 重疊 | 不用等 |
| MATMUL | A 或 weight 和它寫入的範圍重疊 | accumulator 範圍重疊，而且兩個 ACC_ADDR 不相同 | accumulator 範圍重疊 |
| STORE | 不用等 | accumulator 範圍重疊 | 不用等 |

- LOAD 與 LOAD、STORE 與 STORE 由同一個單元依序執行，所以不用等。
- WLOAD = 0 的 MATMUL 沒有 weight 範圍。WLOAD = 1 的 weight 範圍是 `DIM` 列。
- 範圍是 [起始列, 起始列 + 列數 − 1]。至少有一列相同才算重疊，相鄰不算。

### 12.3 Completion 完成的定義

- **LOAD：** 最後一列已寫入 scratchpad。
- **MATMUL：** 最後一列已寫入 accumulator，下一個 cycle 就讀得到。
- **STORE：** 最後一拍已被對方收下。

### 12.4 相同 ACC_ADDR 的連續 MATMUL

兩個 MATMUL 的 `ACC_ADDR` 相同時不用等。同一列前後兩次讀取至少相隔 `MIN_GAP` = 4 cycles，所以 accumulator 的讀、加、寫必須符合：

- **acc1** 第 t 個 cycle 發出讀取，最晚第 t + 3 個 cycle 寫入，第 t + 4 個 cycle 的讀取必須看到新值。

說明：寫入晚 1 cycle 時，下一個指令會讀到舊值，累加會少一次，而且不會有錯誤訊息。`ACC_ADDR` 不同但範圍重疊時，間隔可能只有 1 cycle，所以要等。

## 13 State machine 狀態機

運算單元有一個狀態機，名稱是 `exec_state`，reset 狀態是 `IDLE`。其他單元只有計數器與每一筆指令的標記，沒有狀態機。

狀態所在的 cycle，以 scratchpad 發出讀取的時間為準。

Table 13-1. States 狀態

| State | 動作 | 初始狀態 |
|---|---|---|
| `IDLE` | 沒有要計算的指令 | 是 |
| `WEIGHT_WAIT` | 只讀 weight，每個 cycle 一列；A 還不能開始 | 否 |
| `COMPUTE` | 前 ROWS 個 cycles 每個 cycle 讀一列 A；同時讀下一個指令的 weight（WLOAD = 1 時） | 否 |

條件用到的訊號：

- `nxt`：下一個要計算的指令已經發到這個單元。
- `w_ok`：那個指令的 WLOAD = 0，或它的 `DIM` 列 weight 都已發出讀取。這個 cycle 發出最後一列也算，不可以等資料收到才算。
- `last`：這是目前指令的第 max(ROWS, 4) 個 cycle。

Table 13-2. State transitions 狀態轉移，每個 cycle 判斷一次

| Current state | Condition | Next state | 說明 |
|---|---|---|---|
| `IDLE` | nxt = 1 而且 w_ok = 1 | `COMPUTE` | 開始這個指令 |
| `IDLE` | nxt = 1 而且 w_ok = 0 | `WEIGHT_WAIT` | 等 weight |
| `IDLE` | nxt = 0 | `IDLE` | 沒有指令 |
| `WEIGHT_WAIT` | w_ok = 1 | `COMPUTE` | 開始這個指令 |
| `WEIGHT_WAIT` | w_ok = 0 | `WEIGHT_WAIT` | 繼續等 weight |
| `COMPUTE` | last = 1、nxt = 1、w_ok = 1 | `COMPUTE` | 開始下一個指令 |
| `COMPUTE` | last = 1、nxt = 1、w_ok = 0 | `WEIGHT_WAIT` | 等下一個指令的 weight |
| `COMPUTE` | last = 1、nxt = 0 | `IDLE` | 沒有下一個指令 |
| `COMPUTE` | last = 0 | `COMPUTE` | 繼續目前的指令 |

- 進入 `COMPUTE` 開始一個新指令時，如果它的 WLOAD = 1，就交換 PE 的兩個 weight 暫存器。
- 下一個指令的 weight，最早可以在目前指令進入 `COMPUTE` 的同一個 cycle 開始讀。
- 讀 A 與讀 weight 用到同一個 bank 時，讀 A 優先，weight 等待。

![Figure 13-1. exec_state 狀態圖，編號是 Table 13-2 由上往下的順序](figures/fig3_exec_fsm.svg)

## 14 Timing requirements 時序要求

適用 DIM = 16 與 DIM = 64。這一章的 tr1 到 tr8 都必須達到，每一條都要有測試。

### 14.1 怎麼計算 cycle 數

`clk_i` 的每個上升緣依序編一個號碼。每個事件發生在某一個上升緣，兩個事件相隔的 cycles 是兩個號碼相減。

Table 14-1. Events 事件發生在哪一個上升緣

| 事件 | 上升緣 |
|---|---|
| 收下 | 寫 `CMD_PUSH` 的 ACCESS 階段完成，而且指令被收下 |
| 開始 start | MATMUL 的第一列 A，scratchpad 收下讀取命令 |
| 完成 done | LOAD：最後一列寫進 scratchpad。MATMUL：最後一列寫進 accumulator。STORE：最後一拍傳完 |
| 釋放 release | `FREE` 因為這個指令加 1 |

**可發出時間 E** 是一個指令最早可以發到執行單元的時間。E 是下列時間中最晚的一個，全部由上表的事件算出，不看硬體實際在哪個 cycle 發出：

1. 這個指令被收下。
2. 前一個指令的 E + 1。
3. Table 12-1 規定要等的每個指令，完成的時間。
4. 執行單元有空位。LOAD 與 STORE 是往前數第 2 個同類指令完成；MATMUL 是往前數第 3 個 MATMUL 的開始時間 + max(它的 ROWS, 4)。

符號：

- n 是目前的 MATMUL，m 是前一個 MATMUL。start(n) 是 n 的開始時間，E(n) 是 n 的可發出時間，ROWS(m) 是 m 的列數。
- k 是兩者搶同一個 scratchpad bank 的列數：m 的 A 之中，所在的 bank 也放了 n 的 weight，這樣的列有幾列，k 就是幾。完全不同 bank 時 k = 0，完全同一個 bank 時 k = ROWS(m)。
- 沒有前一個 MATMUL 時，tr2a 與 tr2b 的 max( ) 只剩 E(n) 那一項，k = 0。

<!-- page -->

### 14.2 Timing limits 時序上限

**tr1** LOAD latency：由起點到完成 ≤ ROWS + 8 cycles；\
DIM = 16、ROWS = 16 時 ≤ 24 cycles；\
DIM = 64、ROWS = 64 時 ≤ 72 cycles。

- 起點是下列三個時間中最晚的一個：E、前一個 LOAD 完成、這個 LOAD 的第一拍 `s_axis_tvalid_i` = 1。
- 前提：輸入資料不中斷，而且沒有和 MATMUL 搶同一個 scratchpad bank。

**tr2a** MATMUL start，n 的 WLOAD = 1：start(n) ≤ max( start(m) + DIM, E(n) + DIM + 6 ) + k；\
DIM = 16 時 start(n) ≤ max( start(m) + 16, E(n) + 22 ) + k；\
DIM = 64 時 start(n) ≤ max( start(m) + 64, E(n) + 70 ) + k。

**tr2b** MATMUL start，n 的 WLOAD = 0：start(n) ≤ max( start(m) + max(ROWS(m), 4), E(n) + 6 )；\
DIM = 16、ROWS(m) = 16 時 start(n) ≤ max( start(m) + 16, E(n) + 6 )；\
DIM = 64、ROWS(m) = 64 時 start(n) ≤ max( start(m) + 64, E(n) + 6 )。

**tr3** MATMUL latency：由開始到完成 ≤ 2 × DIM − 2 + ROWS + 14 cycles；\
DIM = 16、ROWS = 16 時 ≤ 60 cycles，ROWS = 1 時 ≤ 45 cycles；\
DIM = 64、ROWS = 64 時 ≤ 204 cycles，ROWS = 1 時 ≤ 141 cycles。

**tr4** STORE latency：由起點到完成 ≤ 拍數 + 12 cycles；\
DIM = 16、ROWS = 16 時，INT8 ≤ 28 cycles，INT32 ≤ 76 cycles；\
DIM = 64、ROWS = 64 時，INT8 ≤ 76 cycles，INT32 ≤ 268 cycles。

- 拍數：INT8 是 ROWS，INT32 是 4 × ROWS。
- 起點是下列兩個時間中較晚的一個：E、前一個 STORE 完成。
- 前提：`m_axis_tready_i` 一直是 1，而且沒有和 ACCUM = 1 的 MATMUL 搶同一個 accumulator bank。

**tr5** MATMUL read rate：開始之後連續 ROWS 個 cycles，每個 cycle 讀一列 A，中間不可以停；\
DIM = 16、ROWS = 16 時是連續 16 cycles；\
DIM = 64、ROWS = 64 時是連續 64 cycles。

**tr6** Concurrency：LOAD、MATMUL、STORE 用到不同 bank 而同時執行時，tr1 到 tr5 的上限增加 0 cycles；\
DIM = 16 時增加 0 cycles；\
DIM = 64 時增加 0 cycles。

**tr7** Release latency：指令 i 的釋放時間 ≤ max( 完成(i) + 2, 釋放(i−1) + 1 )，i−1 是前一個收下的指令；\
DIM = 16 時，前一個已經釋放的話 ≤ 完成後 2 cycles；\
DIM = 64 時，前一個已經釋放的話 ≤ 完成後 2 cycles。

**tr8** Register update：寫 `CMD_PUSH` 或 `ERROR` 的效果，在之後第 1 筆 APB 傳輸就必須看得到；\
DIM = 16 時是第 1 筆，緊接著的傳輸在 2 cycles 之後完成；\
DIM = 64 時是第 1 筆，緊接著的傳輸在 2 cycles 之後完成。

<!-- page -->

### 14.3 補充說明

- **tr1 的最大 ROWS：** DIM = 16、ROWS = 2048 時 ≤ 2056 cycles；DIM = 64、ROWS = 8192 時 ≤ 8200 cycles。
- **tr2a 的 bank 衝突：** 前後兩個 MATMUL 都趕得上時，k = 0 的間隔是 DIM；A 和 weight 完全在同一個 bank、ROWS(m) = DIM 時，間隔是 2 × DIM，DIM = 16 是 32，DIM = 64 是 128。
- **tr2b 的間隔：** DIM = 16 是 4 到 16 cycles，DIM = 64 是 4 到 64 cycles，由 ROWS(m) 決定。
- **趕不上的時候：** 佇列滿、APB 送得慢、要等別的指令時，E(n) 變晚，上限跟著變大。所以 tr2a、tr2b 不需要「佇列沒有滿」這種前提。
- **tr8 的內容：** 寫 `CMD_PUSH` 之後，下一筆讀取要讀到新的 `FREE` 與 `ERROR`，下一次寫 `CMD_PUSH` 也要用新的值檢查。寫 1 清除 `ERROR` 之後，緊接著送的指令就能被收下。
- 送一個指令要寫 1 到 3 個暫存器，每次 2 cycles，所以最多 6 cycles。

**一批 MATMUL 的總時間（由 tr2a、tr2b、tr3 相加，不是另外的要求）：** 第一個 WLOAD = 1、每一個都趕得上、k = 0 時，由第一個的 E 到最後一個完成 ≤ DIM + 間隔的總和 + (2 × DIM − 2 + 最後一個的 ROWS) + 20 cycles。

Table 14-2. Total time 只有一個 MATMUL，WLOAD = 1

| DIM | ROWS | 算式 | 上限（cycles） |
|---|---|---|---|
| 16 | 16 | 16 + (30 + 16) + 20 | 82 |
| 16 | 1 | 16 + (30 + 1) + 20 | 67 |
| 64 | 64 | 64 + (126 + 64) + 20 | 274 |
| 64 | 1 | 64 + (126 + 1) + 20 | 211 |

### 14.4 計算上限的例子

DIM = 16，三個 MATMUL 都是 ROWS = 16、WLOAD = 1，A 與 weight 在不同 bank（k = 0），彼此沒有相依。假設每個指令都剛好在上限完成。結果是第 2 個趕得上，間隔是 16；第 3 個送得太晚，由 E 決定。

Table 14-3. Example 上限的計算

| 指令 | 收下 | E | start 的上限 | done 的上限 |
|---|---|---|---|---|
| 第 1 個 | 100 | 100 | 100 + 22 = 122 | 122 + 60 = 182 |
| 第 2 個 | 106 | 106 | max( 122 + 16, 106 + 22 ) = 138 | 138 + 60 = 198 |
| 第 3 個 | 160 | 160 | max( 138 + 16, 160 + 22 ) = 182 | 182 + 60 = 242 |

![Figure 14-1. Two overlapping MATMUL commands 兩個連續 MATMUL 的重疊，DIM = 16](figures/fig4_matmul_timing.svg)

## 15 Back-pressure 停頓時的行為

### 15.1 行為

Table 15-1. Stall behavior 停頓時的行為

| 情況 | 必須的行為 |
|---|---|
| 輸入資料沒有來 | 只有 LOAD 等待。已發出而且和它無關的指令繼續執行 |
| LOAD 搶不到 bank，或沒有 LOAD 可以執行 | 輸入緩衝滿 2 筆之後，`s_axis_tready_o` = 0 |
| `m_axis_tready_i` = 0 | STORE 停止讀 accumulator，已讀出的資料要保留。已發出的 MATMUL 繼續執行 |
| 指令佇列滿 | 新的指令被拒絕，`QUEUE_FULL` 設成 1；APB 不等待 |

說明：輸出停住時，STORE 單元最多放 2 個指令。第 3 個 STORE 發不出去，它後面的指令也都要等。前面只有 2 個 STORE 時，後面無關的 MATMUL 可以照常執行。

### 15.2 輸出緩衝的要求

- **obuf1** `m_axis_tready_i` = 0 時，已經由 accumulator 讀出、還沒送走的每一列，都必須有地方放，不可以遺失或重複。
- **obuf2** `m_axis_tready_i` 一直是 1、沒有 bank 衝突時，必須每個 cycle 送一拍，並且符合 tr4。
- 說明：緩衝幾筆由設計決定。由讀 accumulator 到輸出約 5 cycles 時，只留 2 筆會讓輸出斷斷續續，不符合 tr4；留 5 筆以上就夠。
- 說明：輸出停住時，MATMUL 仍可能讀同一個 accumulator bank，所以不能靠 SRAM 的輸出保留資料。

## 16 Verification requirements 驗證要求

### 16.1 比對對象與時機

期望值由和 RTL 無關的參考模型產生，參考模型照送入的順序一次執行一個指令，不含 cycle 的概念。參考模型的運算結果要另外和獨立寫成的 64-bit 整數矩陣乘法程式比對，兩者不共用程式碼。

Table 16-1. Comparison points 比對項目與時機

| 比對項目 | 時機 |
|---|---|
| `m_axis_tdata_o` | 每一拍傳完時，逐 byte 比對 |
| `CMD_SP`、`CMD_ACC`、`CMD_PUSH` 的 9 個欄位 | 每次讀回時 |
| `ERROR` 的 5 個欄位 | 每次送指令之後、每次清除之後讀回 |
| `STATUS` 的 `FREE` | 全部做完時；或最舊的指令正在等輸入資料或等 `m_axis_tready_i`，而且其他指令都已停下時 |
| `prdata_o`、`pslverr_o` | 每一筆 APB 傳輸 |
| 執行中 reset | 只比 reset 之前已經傳完的拍；之後兩邊都重新開始，用到的列都重新載入 |

- 5 個暫存器共 15 個欄位，全部要比對。
- cycle 數不和參考模型比，另外用第 14 章的公式檢查。
- 亂數測試至少 32 個 seed。送指令之前先讀 `FREE`，大於 0 才送。`QUEUE_FULL` 只在指定的案例比對。

參考模型還要和 `arch-explore/` 已經和 Gemmini RTL 比對過的結果逐 byte 相同。相同只代表這些案例相同，不代表和 Gemmini 完全一致。

已知的差別：accumulator 數值的絕對值超過 16777216（2 的 24 次方）時，INT8 結果可能和 Gemmini 不同，因為 Gemmini 先把它轉成 float32 再縮放。例如 SHIFT = 18、x = 29229055 時，這份規格的結果是 111，Gemmini 是 112。這時以 11.3 節為準。

Table 16-2. Reference cases 和 Gemmini RTL 結果比對的案例

| DIM | 輸出 | M×K×N 與 SHIFT |
|---|---|---|
| 16 | INT32 | 16×16×16、32×32×32、64×64×64、64×256×64、8×8×32 |
| 16 | INT8 | 8×1024×128（SHIFT = 12）、32×640×128（SHIFT = 11） |
| 16 | INT8，attention 兩段 | 4×64×256、4×256×64（SHIFT 都是 10） |
| 64 | INT32 | 64×64×64、1×256×256、128×1024×64 |
| 64 | INT8 | 32×4096×448（SHIFT = 13）、128×2560×512（SHIFT = 12） |

### 16.2 必須走到的案例

Table 16-3. Shapes and values 形狀、位址與數值

| 類別 | 案例 |
|---|---|
| 形狀 | ROWS = 1、3、4、DIM−1、DIM；K、N 不滿一塊；M、K、N 是 1 |
| 位址 | 剛好用到最後一列；超出 1 列；A、weight、LOAD、STORE 的範圍跨 bank |
| 乘加 | A、B 全部是 −128 |
| INT32 溢位 | 往正、往負兩個方向 |
| 縮放 | SHIFT = 0、1、31；剛好一半而且商是奇數、偶數，正數、負數；t = 127、128、−128、−129 |

Table 16-4. Commands and protocol 指令、佇列與協定

| 類別 | 案例 |
|---|---|
| 指令 | 覆寫後累加；累加後覆寫；連續 2 個以上 WLOAD = 0；ROWS = 1、相同 ACC_ADDR 連續累加；ACC_ADDR 部分重疊 |
| 相依性 | Table 12-1 每一個要等的格子：剛好重疊 1 列、剛好相鄰而不重疊，各一個 |
| 佇列 | 0、1、11、12 筆。送 12 個 LOAD 但不給資料，第 13 個指令必須被拒絕 |
| 錯誤 | 每一種 ERROR；兩種同時成立時只記第一個；清除之前送的都拒絕；清除之後能繼續 |
| LOAD 被拒絕 | 輸入緩衝已收 2 拍時 LOAD 被拒絕，修正之後接著送剩下的資料，結果正確 |
| 停頓 | 輸入、輸出各自隨機停；輸出長時間停住，前面有 2 個與 3 個 STORE |
| Reset | 三種指令執行到一半時 reset，之後重做要正確 |
| APB | 位址不存在；沒有對齊；`pstrb_i` 不是 0xF，位址存在與不存在各一個；寫入之後緊接著讀回 |
| 參數 | DIM = 4、16、64 都要驗證功能；3、5、10、15、40、65 必須在 elaboration 失敗 |

### 16.3 植入錯誤

用來確認 checker 抓得到錯誤。每一項都必須讓至少一個測試 FAIL，沒有植入錯誤的對照組必須 PASS。

Table 16-5. Injected functional errors 植入的功能錯誤

| 植入的錯誤 | 用來抓的案例 |
|---|---|
| 剛好一半時往正無限大捨入 | 縮放，剛好一半 |
| 剛好一半時往遠離 0 的方向捨入 | 縮放，剛好一半 |
| 直接捨去小數 | 縮放 |
| 飽和下限寫成 −127 | 縮放，t ≤ −128 |
| `SUM_W` 少 1 bit | A、B 全部是 −128 |
| accumulator 改成飽和 | INT32 溢位 |
| weight 的列順序相反 | INT32 輸出 |
| INT32 四拍的順序錯 | INT32 輸出 |
| WLOAD = 0 時仍交換 weight 暫存器 | 連續 2 個以上 WLOAD = 0 |
| 忽略 `ACCUM` | 覆寫後累加、累加後覆寫 |

Table 16-6. Injected control and timing errors 植入的控制與時序錯誤

| 植入的錯誤 | 用來抓的案例 |
|---|---|
| 不檢查相依性，Table 12-1 每一格各一次 | 相依性案例，加上停頓 |
| `MIN_GAP` 改成 1；accumulator 晚 1 cycle 寫入 | ROWS = 1 到 4、相同 ACC_ADDR 連續累加 |
| 停頓時遺失或重複一拍；`tdata` 在等待中改變 | 停頓案例、串流協定檢查 |
| 發出時就釋放佇列；佇列變成 11 筆或 13 筆 | 12 個沒有資料的 LOAD |
| `ERROR` 的優先順序錯；出錯之後仍收指令 | 錯誤案例 |
| 寫 `CMD_PUSH` 之後，`FREE` 或 `ERROR` 晚 1 筆傳輸才更新 | 寫入之後緊接著讀回（tr8） |
| weight 不重疊載入；MATMUL 單元只多收 1 個；weight 收到資料才算載入完成 | tr2a |
| 陣列到 accumulator 多 12 cycles | tr3 |
| 輸出緩衝只留 2 筆 | tr4 |
| LOAD 優先於讀 A | tr5 |
| 三種指令不能同時執行 | tr6 |

### 16.4 時序的量測

- tr1 到 tr5、tr7 由 testbench 的 monitor 記錄 Table 14-1 的事件，照 14.1 節算出 E 與上限，每個指令都要檢查。
- tr6 用三種指令同時執行、各用不同 bank 的案例，再檢查 tr1 到 tr5。tr8 用緊接著的 APB 傳輸檢查。
- 要量 ROWS 小於 6 的間隔時，先送一個不給資料的 LOAD，後面排 11 個需要它的 MATMUL，再給資料。這樣每個 MATMUL 都趕得上前一個。
- DIM = 64 時，要測 40 個 WLOAD = 0 的 MATMUL，ROWS = 4 與 13 各一次。
- 不用內部訊號也能確認整批的時間：把 STORE 排在最後一個 MATMUL 後面，由第一個 MATMUL 的 E 到最後一拍，不可以超過 14.3 節的總時間加上 tr4。

## 17 Programming guide 使用說明

這一章是給軟體與 testbench 的說明，沒有新的硬體要求。

### 17.1 切塊

- 把 K 切成每塊 `DIM`，每一塊 weight 是 B 的 `DIM` 列 × `DIM` 欄。同一塊輸出的第一個 K 用 ACCUM = 0，之後用 ACCUM = 1。
- K 不滿 `DIM` 時，A 的多餘欄與 weight 的多餘列補 0。N 不滿 `DIM` 時，weight 的多餘欄補 0。
- M 大於 `DIM` 時，用同一塊 weight 連續送多個 MATMUL，第一個 WLOAD = 1，其餘 WLOAD = 0。

### 17.2 錯誤的處理

- **逐一檢查：** 每送一個指令就讀一次 `ERROR`，多 2 cycles。出錯時清除 `ERROR`、修正這個指令再送。
- **整批檢查：** 整批送完才讀 `ERROR`。出錯時不知道是從哪一個開始沒有收下，只能 reset 重來。
- 修正被拒絕的 LOAD 之後，資料要由還沒被收下的那一拍接著送，不可以從頭重送。要丟掉已經收下的資料，只能 reset。

### 17.3 完整的例子

DIM = 16，計算 11.4 節的例子。weight 放在第 512 列起（bank 1），A 放在第 0 列起（bank 0），結果放在 accumulator 第 0 列起。

Table 17-1. Register writes 每個指令要寫的暫存器

| 順序 | 指令 | CMD_SP | CMD_ACC | CMD_PUSH |
|---|---|---|---|---|
| 1 | LOAD，weight 16 列 | 0x200 | 0x0 | 0x100001 |
| 2 | LOAD，A 2 列 | 0x0 | 0x0 | 0x20001 |
| 3 | MATMUL，WLOAD = 1、ACCUM = 0 | 0x2000000 | 0x0 | 0x20006 |
| 4 | STORE，INT8、SHIFT = 3 | 0x2000000 | 0x0 | 0x20303 |
| 5 | MATMUL，WLOAD = 0、ACCUM = 1 | 0x2000000 | 0x0 | 0x2000A |
| 6 | STORE，INT32 | 0x2000000 | 0x0 | 0x20013 |

- 值沒有變的暫存器不必重寫。第 4、6 個指令不看 `CMD_SP`。
- 輸入一共 18 拍：B 的第 0 到 2 列各一拍，13 拍的 0，再來是 A 的 2 列。B 的第 0 列 [10, −3] 是 `tdata`[15:0] = 0xFD0A，其餘 bits 是 0。

Table 17-2. Expected output 預期的輸出，沒有列出的 bits 都是 0

| 拍 | 指令與內容 | 數值 | `tdata` 的低位 |
|---|---|---|---|
| 1 | 第 4 個，第 0 列 | −2、−1 | [15:0] = 0xFFFE |
| 2 | 第 4 個，第 1 列 | 91、−128 | [15:0] = 0x805B |
| 3 | 第 6 個，第 0 列第 0 拍 | −32、−22 | [63:0] = 0xFFFFFFEAFFFFFFE0 |
| 4 到 6 | 第 6 個，第 0 列第 1 到 3 拍 | 0 | 全部是 0 |
| 7 | 第 6 個，第 1 列第 0 拍 | 1456、−2534 | [63:0] = 0xFFFFF61A000005B0 |
| 8 到 10 | 第 6 個，第 1 列第 1 到 3 拍 | 0 | 全部是 0 |

## Appendix A Sources of numbers 數字的出處

路徑相對於這個 repo 的根目錄。**設計選擇**是這份規格自己決定的值，沒有量測依據。**公式**可以由本文重算。

Table A-1. Decisions and measured values 決策與已有的依據

| 數字 | 性質 | 出處或理由 |
|---|---|---|
| DIM = 16、64 | 專案決策 | `project-plan.md` D18、D25 |
| weight 固定在陣列內 | 專案決策 | `npu-core/project-plan.md` 第 2 節；`arch-explore/arch-params/arch_spec.csv` 的 `dataflow` 是 WS |
| scratchpad 單 port | 專案決策 | `project-plan.md` D24 |
| 指令佇列 12 筆，由收下到依序釋放都佔用 | 專案決策 | `project-plan.md` D19、D26 |
| 倍率只有 2 的負次方，SHIFT 0 到 31，四捨六入五取偶 | 專案決策 | `project-plan.md` D26 |
| DIM = 64 的容量 512 與 256 KiB | 模型結果 | `arch-explore/arch-params/arch_spec.csv` 的 `spad_kib_per_array`、`acc_kib_per_array` |
| DIM = 16 的容量 32 與 16 KiB | 等比例縮小 | `arch-explore/rtl-multi/ArchExploreMultiConfigs.scala` 的 `sp_capacity`、`acc_capacity` |
| 4 個與 2 個 bank | 和 Gemmini 相同 | `project-plan.md` 3.6 節「RTL 設定」 |
| MATMUL 最多 `DIM` 列 | 和 Gemmini 相同 | `arch_spec.csv` 的 `max_rows_per_command` |
| `SUM_W`，DIM = 64 是 22 bits | 公式 | `arch_spec.csv` 的 `pe_accumulator_bits` |
| 間隔 DIM 與 max(ROWS, 4) | Gemmini RTL | `project-plan.md` 3.5 節「模型哪些時間會變」 |
| 走過陣列 2 × DIM − 2 + ROWS | 公式，和 RTL 相符 | `arch-explore/rtl-scale/README.md` 的 MatMul 量測說明、`matmul_first_load.csv` |
| 1000 MHz | 假設值，沒有合成過 | `arch_spec.csv` 的 `clock_ghz` |

Table A-2. Design choices 設計選擇

| 數字或規則 | 理由 |
|---|---|
| DIM 也允許 4 | 只有 16 個 PE，驗證與流程檢查比較快 |
| INT32 累加 wrap | 不需要飽和電路；K ≤ 131071 時不會發生 |
| accumulator 一讀一寫 | 累加每個 cycle 要讀一列並且寫一列 |
| tr2a、tr2b 的 6；tr3 的 14 | 發出指令，以及 PE 陣列的 pipeline 與 accumulator 讀、加、寫的固定延遲，不隨 DIM 變大 |
| tr1 的 8；tr4 的 12；tr7 的 2 | 發出、SRAM 讀取、縮放與輸出的固定延遲，含餘裕 |
| 一拍 `DIM` bytes | scratchpad 每個 cycle 只能寫一列 |
| 位址與 ROWS 欄位 16 bits | 放得下 DIM = 64 的 8192 列 |
| 位址區塊 4096 bytes、`paddr_i` 12 bits | 常見的 APB 區塊大小 |
| 不存在的位址讀到 0、不報錯 | 電路簡單；代價是軟體寫錯位址時匯流排不會報錯 |
| rst1、rst2 的 4 cycles | 內部用 2 級同步器，留一倍 |
| 輸入緩衝 2 筆 | valid 與 ready 都用暫存器輸出時，每個 cycle 收一拍至少要 2 筆 |
| 單元內多放 1 個或 2 個指令 | 前一個指令結束時，下一個可以馬上開始 |
| 讀取優先於 LOAD 寫入 | 陣列開始計算之後不會停，tr5 才成立 |
| 依序發出、依序釋放 | 控制簡單；最舊的指令停住時，`FREE` 只由送入的順序決定，可以和參考模型比對 |
| 出錯時不記錄是哪一個指令 | 不加硬體；軟體的做法見 17.2 節 |
| 建議每個 LOAD 最多約 8 × DIM 列 | LOAD 太長時，後面已經做完的 MATMUL 會一直佔用佇列。只是建議值 |
| 輸出約 5 cycles，緩衝 5 筆以上 | 由讀 accumulator 到輸出的 5 cycles 是估計值。輸出停住時，這段時間內讀出的列都要放得下 |
| 亂數測試至少 32 個 seed | 驗證的份量，沒有量測依據 |
| 測 40 個 MATMUL，ROWS = 4 與 13 | 40 個遠多於佇列的 12 筆。DIM = 64 時，ROWS = 4 會讓陣列等佇列，13 大約是不必等的最小列數（估計值） |
