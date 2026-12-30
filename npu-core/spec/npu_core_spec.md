<picture><source media="(prefers-color-scheme: dark)" srcset="../brand/arvinsa-logo-reverse.png"><img src="../brand/arvinsa-logo.png" alt="Arvinsa" width="210"></picture>

# npu_core Specification 規格書

| 項目 | 內容 |
|---|---|
| IP | `npu_core`，頂層模組是 `npu_core_top` |
| 版本 | 1.4，2026-12-30 |
| 變更 | 1.3 到 1.4：MATMUL 新增 W4 模式，A 是有號 INT8，weight 是有號 INT4，由 `CMD_PUSH` 新增的 bit 6 `W4` 與 bit 7 `WHI` 選擇（6.4、8.4、9.1、11.1 節）；W4 = 0 時，除了 bit 7 可以寫入與讀回，其他和 1.3 版相同。1.2 節改寫混用的限制。新增手算例子五（11.8 節）、W4 的切塊與打包（17.6 節）、第 16 章的測試案例與植入錯誤。1.2 到 1.3：MATMUL 新增 INT4 模式，A 與 weight 都是有號 INT4，由 `CMD_PUSH` 新增的 bit 5 `INT4` 選擇（6.4、8.4、9.1、11.1 節）；INT4 = 0 時和 1.2 版相同。1.2 節新增 3 項不支援的功能。新增手算例子四（11.7 節）、INT4 的切塊與打包（17.5 節）、第 16 章的測試案例與植入錯誤。寫明兩處解讀：接受命令是指 SRAM 取樣命令的上升緣（第 10 章）；`exec_state` 在 `IDLE` 不讀 weight（第 13 章）。另外寫明 SRAM 前面有命令暫存器時，時間怎麼對齊（第 13 章）。1.1 到 1.2：新增 rst3（5.2 節）、4 個測試案例與 2 種植入錯誤。1.0 到 1.1：修改用詞；更正 ord4；寫明哪些內容是要求（1.3 節）；定清楚四處邊界，補上原本沒有寫明的情況；其他硬體行為不變 |
| 功能 | C = A × B 的整數矩陣乘法，A 與 B 是 INT8 或 INT4，INT32 累加，INT8 或 INT32 輸出 |
| 參數 | `DIM`，陣列邊長：4、16、64，預設 16 |
| 介面 | APB4（設定與指令）、AXI-Stream 輸入與輸出各一個 |

## 1 Overview 總覽

### 1.1 功能

- 計算 C(M×N) = A(M×K) × B(K×N)。A 與 B 都是有號 INT8，或都是有號 INT4，或 A 是有號 INT8 而 B 是有號 INT4，由每個 `MATMUL` 指令選擇。累加用有號 INT32。
- B 是 weight。矩陣乘法由 `DIM` × `DIM` 的 PE 陣列計算，架構是 weight-stationary systolic array：把 weight 預先載入（preload）到 PE 內並固定，再把 A 逐列送進陣列。PE（processing element）是做乘加（MAC）的單元，每個 cycle 做一次 INT8 乘加、兩次 INT4 乘加，或一次 INT8 乘 INT4 的乘加。
- 軟體經 APB 送出指令，資料由兩個串流介面進出。指令只有三種：`LOAD`、`MATMUL`、`STORE`。
- 內部有兩種記憶體：scratchpad 放 A 與 weight，accumulator 放 INT32 結果。
- 指令佇列有 12 個 entries。三種指令可以重疊執行。
- **執行結果的定義：** 結果必須等於「依指令被接受的順序，一次只執行一個指令」的結果。重疊執行只影響時間，不可以改變結果。

### 1.2 不支援的功能

| 不支援 | 替代做法 |
|---|---|
| bias、輸入 zero point | 軟體取 INT32 輸出，自己加上修正值，之後的 requantization（把 INT32 轉成 INT8）也由軟體做 |
| ReLU | 軟體對 INT8 輸出做 max(y, 0)。結果和先做 ReLU 再做 requantization 相同，因為 11.3 節的函式單調不減，而且輸入 0 時輸出 0 |
| per-channel 的 scale、輸出 zero point | 沒有。scale 只能是 2 的 −SHIFT 次方，SHIFT = 0 到 31 |
| 與 TFLite 相容的 requantization | 沒有。捨入方式（11.3 節）、scale 與 zero point 的支援都和 TFLite 不同，所以不能直接執行 TFLite 的 INT8 模型。需要時取 INT32 輸出，由軟體做 requantization |
| 中斷 | 軟體輪詢 `STATUS` 的 `FREE` 欄位 |
| 輸出不滿 `DIM` 欄時的遮罩（`tkeep`） | 軟體把 weight 多餘的欄補 0，收到輸出後丟掉多餘的欄 |
| 寬度轉換 | 資料來源比一個 beat 寬時，由外部電路拆成多個 beats |
| INT4 的 A 搭配 INT8 weight | 軟體把 A 做 sign extension 成 INT8，再用 INT8 模式 |
| INT4 輸出 | 軟體把 INT8 輸出限制到 −8 到 7，再把兩個元素打包成一個 byte。結果和 requantization 直接飽和到 INT4 相同，因為先飽和到 INT8 再限制到 −8 到 7，等於直接限制 |
| unsigned INT4 | 軟體把 0 到 15 的值存成 INT8，再用 INT8 模式；只有 A 是 unsigned 而 weight 是有號 INT4 時，也可以用 W4 模式 |

### 1.3 寫法約定

- 第 3 到 15 章全部都是要求，每一條都必須驗證，例子與標明「說明：」或「建議：」的文字除外，除外的範圍到那一項、那一段或那一格的結尾；14.3 節則整節都是說明。圖只用來輔助閱讀，沒有另外的要求。
- 第 1、2 章只有寫明「必須」或「不可以」的句子是要求，也就是 1.1 節執行結果的定義與 2.2 節的頂層名稱。
- 第 16 章是對驗證的要求，第 17 章是使用說明，兩章都不是對硬體的要求。附錄也不是要求。
- 要求的對象是外部電路或軟體時（例如 rst1、rst2、axis7），是使用條件，由 testbench 與軟體遵守，不是 `npu_core` 的行為。
- 矩陣的順序寫 M、K、N。列（row）與欄（column）都由 0 編號。
- `DIM` 是參數。例子用 DIM = 16 與 DIM = 64 兩種數值。
- x[h:l] 是 x 的第 h 到第 l 個 bit。有號數用二補數表示。
- INT4 是有號 4 bits 整數，範圍是 −8 到 7。寫「INT4 = 0」、「INT4 = 1」時，指 `CMD_PUSH` 的 `INT4` 欄位（8.4 節）。W4 = 0 而且 INT4 = 0 的 MATMUL 稱為 INT8 模式，W4 = 0 而且 INT4 = 1 的 MATMUL 稱為 INT4 模式。
- W4 = 1 的 MATMUL 稱為 W4 模式：A 是 INT8，weight 是 INT4。`W4` 與 `WHI` 也是 `CMD_PUSH` 的欄位（8.4 節）。
- 低 4 bits 指一個 byte 的 [3:0]，高 4 bits 指 [7:4]。
- `wrap(v, b)`：取 v 的最低 b 個 bits，當成 b bits 的有號數。
- hex 用大寫，不補零，例如 `0x1C`。
- cycle 指 `clk_i` 的週期。計算 cycle 數的方法在 14.1 節。
- beat 指 AXI-Stream 一次 handshake 傳送的資料（6.3 節）。entry 指佇列或緩衝的一個位置。issue 指把指令由佇列交給執行單元（12.1 節）。stall 指還不能繼續，停下來等待（第 15 章）。
- preload（預先載入）指把 weight 由 scratchpad 讀出，存進 PE 的 weight 暫存器。這和 `LOAD` 指令不同：`LOAD` 是把 `s_axis` 的資料寫進 scratchpad。
- 每個數字的出處在附錄 A；沒有量測或公式依據的，標成設計選擇。

## 2 Architecture 架構

### 2.1 Block diagram 方塊圖

![Figure 2-1. Components 元件總覽，只列單元與包含關係](figures/fig_components.svg)

![Figure 2-2. Top-level block diagram 頂層方塊圖](figures/fig1_top_block.svg)

- **LOAD 的路徑：** `s_axis` → 輸入緩衝 → 寫入 scratchpad。
- **MATMUL 的路徑：** scratchpad 讀出 A 與 weight → PE 陣列 → 和 accumulator 的原值相加，或直接覆寫。
- **STORE 的路徑：** accumulator 讀出 → requantization 轉成 INT8，或直接輸出 INT32 → 輸出緩衝 → `m_axis`。

<!-- page -->

### 2.2 Sub-modules 子模組

下表的模組拆法是建議。頂層名稱必須是 `npu_core_top`。

Table 2-1. Modules 模組

| Module | 內容 | 數量 |
|---|---|---|
| `npu_core_top` | 頂層。檢查 `DIM` 是否合法 | 1 |
| `npu_core_reset_sync` | reset 同步器：非同步 assert，同步 deassert | 1 |
| `npu_core_csr` | APB、5 個暫存器、指令合法性檢查 | 1 |
| `npu_core_cmd_queue` | 指令佇列，12 個 entries；相依性檢查、issue 與釋放 | 1 |
| `npu_core_load_ctrl` | LOAD 的位址計數、輸入串流控制 | 1 |
| `npu_core_store_ctrl` | STORE 的位址計數、輸出串流控制 | 1 |
| `npu_core_exec_fsm` | 第 13 章的狀態機，A 與 weight 的讀取位址 | 1 |
| `npu_core_sp_bank` | scratchpad 的一個 bank，single-port SRAM（1RW） | 4 |
| `npu_core_pe_array` | input skew（輸入錯開）、`DIM` × `DIM` 個 PE、output deskew（輸出對齊） | 1 |
| `npu_core_acc_bank` | accumulator 的一個 bank，1R1W SRAM（一個讀 port、一個寫 port） | 2 |
| `npu_core_acc_ctrl` | accumulator 的 read-modify-write（讀、加、寫） | 1 |
| `npu_core_requant` | `DIM` 個 lane，各做移位、捨入、飽和 | 1 |
| `npu_core_in_buf` | 輸入緩衝，2 個 entries | 1 |
| `npu_core_out_buf` | 輸出緩衝，要求見 15.2 節 | 1 |

- PE 與 requantization 的 lane 寫在所屬模組的 generate 迴圈內，不拆成獨立模組。
- DIM = 16 時有 256 個 PE、16 個 lane；DIM = 64 時有 4096 個 PE、64 個 lane。
- 整個陣列一個 cycle 的乘加次數，INT8 模式與 W4 模式是 DIM × DIM，INT4 模式是 2 × DIM × DIM：DIM = 16 時是 256 與 512，DIM = 64 時是 4096 與 8192。

<!-- page -->

### 2.3 PE 陣列與 weight 暫存器

![Figure 2-3. PE array and one PE 陣列與單一 PE](figures/fig2_pe_array.svg)

- 說明：A 由左往右傳，部分和由上往下傳，每經過一個 PE 晚 1 cycle，乘法器的 pipeline 另外加固定延遲。所以 A 的第 k 欄要延遲 k cycles 再送入（input skew），第 j 欄的部分和要延遲 DIM − 1 − j cycles（output deskew），一列結果才會同時輸出。
- 每個 PE 有兩個 weight 暫存器（double buffering）：active 暫存器用來計算，shadow 暫存器接收下一個 weight tile（9.1 節）。所以計算目前的 weight tile 時，可以同時預先載入下一個。
- MATMUL 單元開始執行 WLOAD = 1 的指令時，兩個暫存器交換角色，稱為 weight swap。
- weight swap 的訊號跟著資料逐級往右、往下傳，所以下一個指令不必等前一個指令的資料離開陣列。
- PE 的 weight 暫存器存原始的 byte，預先載入時不分 INT8 或 INT4。`INT4`、`W4`、`WHI` 的值跟著 A 逐級往右傳，每個 PE 依它們解讀這一筆 A 與 weight。
- 說明：INT4 模式時，Figure 2-3 中「A 的第 k 欄」是第 k 欄的 byte，裡面有 A 的兩個元素。

## 3 Parameters 參數

Table 3-1. Parameters 參數表

| Name | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `DIM` | natural | 16 | 4, 16, 64 | PE 陣列的邊長 |

- `DIM` 只能是 4、16、64。最小值是 4，最大值是 64，中間只有 16 合法。
- `DIM` 是其他值時，elaboration 必須失敗，而且錯誤訊息必須含 `DIM` 這個字。例如 3、5、10、15、40、65 都必須失敗。
- `npu_core_top` 只有這一個參數。第 4 章的常數都由 `DIM` 算出，不可以從外部設定。
- DIM = 4 不適用第 14 章的時序要求，功能要求完全相同。說明：DIM = 4 只用來縮短功能驗證與 EDA flow 檢查的時間。

## 4 Derived constants 衍生常數

這一章的常數都不是參數，不開放設定。

Table 4-1. Derived constants 衍生常數

| Name | 意義 | 公式 | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|---|---|
| `QDEPTH` | 指令佇列深度，entries | 12 | 12 | 12 | 12 |
| `ROW_W` | scratchpad 一列的位元寬度，一列是 `DIM` 個 bytes | 8 × DIM | 32 | 128 | 512 |
| `SP_BANKS` | scratchpad 的 bank 數 | 4 | 4 | 4 | 4 |
| `SP_BANK_ROWS` | scratchpad 每個 bank 的列數 | 32 × DIM | 128 | 512 | 2048 |
| `SP_ROWS` | scratchpad 總列數 | 128 × DIM | 512 | 2048 | 8192 |
| `ACC_BANKS` | accumulator 的 bank 數 | 2 | 2 | 2 | 2 |
| `ACC_BANK_ROWS` | accumulator 每個 bank 的列數 | 8 × DIM | 32 | 128 | 512 |
| `ACC_ROWS` | accumulator 總列數 | 16 × DIM | 64 | 256 | 1024 |
| `ACC_W` | 一列 INT32 的位元寬度 | 32 × DIM | 128 | 512 | 2048 |
| `SUM_W` | 陣列內部分和的位元寬度，有號 | 16 + log2(DIM) | 18 | 20 | 22 |
| `MIN_GAP` | 兩個 MATMUL 開始的最短間隔，cycles | 4 | 4 | 4 | 4 |

- scratchpad 的容量是 (DIM² ÷ 8) KiB：DIM = 4、16、64 時是 2、32、512 KiB。
- accumulator 的容量是 (DIM² ÷ 16) KiB：DIM = 4、16、64 時是 1、16、256 KiB。

## 5 Clock and reset 時脈與重置

### 5.1 Clock 時脈

- 只有一個時脈 `clk_i`，由外部提供。所有電路都用上升緣。
- 說明：`clk_i` 的目標頻率是 1000 MHz。這是假設值，還沒有用合成結果確認。
- 所有輸入與輸出都和 `clk_i` 同步，只有 `rst_n_i` 例外（5.2 節）。沒有跨 clock domain 的訊號。

### 5.2 Reset 重置

- `rst_n_i` 是 active-low reset（低電位有效）。`rst_n_i` assert（拉低）時，內部 reset 立即 assert（非同步）。
- 符合 rst1 之後，`rst_n_i` 可以在任何時間 deassert（拉高），不必和 `clk_i` 同步。內部的同步器會讓內部 reset 和 `clk_i` 同步 deassert。

三條時間要求分開計算：

**rst1** Minimum reset assertion 最短 reset 寬度：\
`rst_n_i` 每次 assert 都必須維持至少 4 `clk_i` cycles。

**rst2** Wait after reset deassertion 解除 reset 後的等待：\
`rst_n_i` deassert 之後的前 4 個 `clk_i` 上升緣，`psel_i` 與 `s_axis_tvalid_i` 必須是 0。\
說明：這是傳輸開始前的等待時間，不是 reset 寬度。

**rst3** Input ready after reset 解除 reset 後何時可以輸入：\
由 `rst_n_i` deassert 之後的第 5 個 `clk_i` 上升緣起，`s_axis_tready_o` 必須是 1，到輸入緩衝第一次存滿為止。\
說明：rst2 與 rst3 用同一個起點計算上升緣，所以外部最早可以在第 5 個上升緣傳送第一個 beat。

Reset 之後的狀態：

- 第 8 章的暫存器都回到各自的 reset 值。
- 指令佇列、輸入緩衝、輸出緩衝都清空，執行中的指令全部取消。還沒傳完的 beat 也會中止，所以對保留資料的要求（例如 axis2、axis6、obuf1）在 reset 時不適用。
- 第 13 章的狀態機回到 `IDLE`。
- 「曾經接受 WLOAD = 1 的 MATMUL」這個紀錄清除（9.4 節）。
- scratchpad、accumulator、PE 內 weight 的內容**不定**。軟體送出的指令不可以讀取 reset 之後還沒寫過的列。

## 6 Interface signal list 介面訊號

寬度寫成參數的算式。輸出 port 的 reset 值是 `rst_n_i` = 0 期間的值；輸入 port 寫「—」。

### 6.1 Clock and reset interface 時脈與重置介面

Table 6-1. Clock and reset signals 時脈與重置訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `clk_i` | in | 1 | 時脈 | — |
| `rst_n_i` | in | 1 | active-low reset（低電位有效） | — |

### 6.2 APB interface 設定介面

Table 6-2. APB signals 設定介面訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `psel_i` | in | 1 | APB4 select | — |
| `penable_i` | in | 1 | APB4 enable，1 表示 ACCESS 階段 | — |
| `pwrite_i` | in | 1 | 1 是寫入，0 是讀取 | — |
| `paddr_i` | in | 12 | byte 位址 | — |
| `pwdata_i` | in | 32 | 寫入資料 | — |
| `pstrb_i` | in | 4 | write strobe，每個 bit 對應一個 byte，只接受 0xF | — |
| `prdata_o` | out | 32 | 讀取資料，只在讀取的 ACCESS 階段有效 | 不定 |
| `pready_o` | out | 1 | ACCESS 階段固定是 1 | 0 |
| `pslverr_o` | out | 1 | 錯誤回應，只在 ACCESS 階段有效 | 0 |

- **apb1** 每筆傳輸是 SETUP 與 ACCESS 兩個階段，共 2 cycles；`pready_o` 在 ACCESS 階段固定是 1，沒有等待。
- **apb2** 位址不在第 8 章的暫存器表內，或 `paddr_i`[1:0] 不是 0 時：讀到 0，寫入忽略，`pslverr_o` = 0。
- **apb3** 寫入時 `pstrb_i` 不是 0xF：不論位址是什麼，寫入都忽略，也不送出指令，`pslverr_o` = 1。這一條優先於 apb2 與 apb4。
- **apb4** 寫 `STATUS` 會被忽略；指令被拒絕時只記在 `ERROR`。這兩種情況的 `pslverr_o` 都是 0。
- **apb5** 讀取時忽略 `pstrb_i`，`pslverr_o` = 0。
- **apb6** 寫入的效果，在下一筆 APB 傳輸就必須看得到。內容見 14.2 節的 tr8；DIM = 4 也適用這一條。

<!-- page -->

### 6.3 AXI-Stream interface 串流介面

Table 6-3. Input stream signals 輸入串流訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `s_axis_tdata_i` | in | `8*DIM` | scratchpad 的一列：`DIM` 個 INT8，或 2 × DIM 個 INT4；DIM = 16 是 128 bits，DIM = 64 是 512 bits | — |
| `s_axis_tvalid_i` | in | 1 | 輸入資料有效 | — |
| `s_axis_tready_o` | out | 1 | 輸入緩衝有空位 | 0 |

Table 6-4. Output stream signals 輸出串流訊號

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `m_axis_tdata_o` | out | `8*DIM` | 一列 INT8，或四分之一列 INT32 | 不定 |
| `m_axis_tvalid_o` | out | 1 | 輸出資料有效，`m_axis_tdata_o` 只在它是 1 時有效 | 0 |
| `m_axis_tready_i` | in | 1 | 接收端可以接收資料 | — |

兩個方向的規則相同。下面寫 `tvalid`、`tready`、`tdata` 時，兩個方向都適用。傳送端是驅動 `tvalid` 的一方，接收端是驅動 `tready` 的一方。

- **axis1** `tvalid` 與 `tready` 同時是 1 時，在 `clk_i` 上升緣完成一次 handshake，傳送的資料稱為一個 beat（Arm AXI-Stream 規格稱為 transfer）。
- **axis2** `tvalid` 拉高之後，到這個 beat 傳完之前，不可以拉低，`tdata` 也不可以改變。`rst_n_i` assert 時除外（5.2 節）。
- **axis3** 傳送端不可以等 `tready` 是 1 才拉高 `tvalid`。接收端可以先拉高 `tready`，也可以隨時拉低；`s_axis_tready_o` 另外有 axis6 的限制。
- **axis4** 每個 beat 都是完整的 `DIM` bytes。沒有 `tkeep`、`tlast`，beat 數由指令的 `ROWS` 決定。外部送出的 beat 數不對時，硬體不會回報。說明：少送時，LOAD 會一直等，或用到下一個 LOAD 的資料；多送時，多出的 beats 會被下一個 LOAD 用掉。只要用到別的 LOAD 的資料，後面的資料都會寫到錯的列。
- **axis5** 輸入資料的順序就是 `LOAD` 被接受的順序，`LOAD` 的每一列剛好一個 beat。
- **axis6** 還沒有 `LOAD` 可以執行時，硬體必須能先接收 2 個 beats 放在輸入緩衝，存滿之後才把 `s_axis_tready_o` 設成 0。這些 beats 留給下一個 `LOAD`，不可以遺失。`s_axis_tready_o` 在 reset 時是 0（Table 6-3），到它第一次變成 1 為止的這段時間，不算違反這一條；最晚何時變成 1，見 rst3。
- **axis7** 輸入、輸出、送出指令三件事，外部必須互相獨立地進行。不可以等輸入全部送完才開始接收輸出，也不可以等資料送完才送出 `LOAD`。

axis7 的例子（DIM = 16）：依序送出 MATMUL、STORE、需要等這個 STORE 的 MATMUL、一個無關的 LOAD。外部若先等 LOAD 的資料送完才接收輸出，STORE 無法完成，後面的 MATMUL 與 LOAD 也無法 issue，形成 deadlock（互相等待，都無法繼續）。

<!-- page -->

### 6.4 Data order 資料排列

資料的順序是 little-endian：編號小的元素放在低位，每個 INT32 元素最低的 byte 放在這個元素低位的 8 bits。

- **INT8 的一個 beat：** 第 j 欄（j = 0 到 DIM−1）在 `tdata`[8j+7:8j]。輸入與輸出相同。
- **INT4 的輸入：** 一個 byte 放兩個有號 INT4；INT4 模式時，編號小的元素放在低 4 bits。第 k 欄的 byte 是 `tdata`[8k+7:8k]（k = 0 到 DIM−1）。
- **INT4 模式的 A：** 一列有 2 × DIM 個元素。A[i][2k] 在第 k 欄 byte 的 [3:0]，A[i][2k+1] 在 [7:4]。
- **INT4 模式的 weight：** weight tile 第 k 列第 j 欄的 byte，[3:0] 是 B[2k][j]，[7:4] 是 B[2k+1][j]。說明：A 是同一列相鄰的兩個元素放在一起，weight 是同一欄上下相鄰的兩個元素放在一起。
- **W4 模式的 weight：** weight tile 第 k 列第 j 欄的 byte，[3:0] 是 B[k][j]，[7:4] 是 B[DIM+k][j]。A 的排列和 INT8 相同。說明：和 INT4 模式的 weight 不同，這裡放在一起的兩個元素相隔 `DIM` 列，所以 A 不必重排。
- **INT32 的輸出：** 一列分成 4 個 beats。第 b 個 beat（b = 0 到 3）放第 b × DIM/4 欄到第 (b+1) × DIM/4 − 1 欄；這個 beat 的第 e 個元素在 `tdata`[32e+31:32e]。

Table 6-5. INT32 beats 輸出一列 INT32 時每個 beat 的欄號

| beat | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|
| 0 | 0 | 0 到 3 | 0 到 15 |
| 1 | 1 | 4 到 7 | 16 到 31 |
| 2 | 2 | 8 到 11 | 32 到 47 |
| 3 | 3 | 12 到 15 | 48 到 63 |

![Figure 6-1. Stream handshake and INT32 beat order 串流的 handshake 時序與 INT32 的 beat 順序](figures/fig5_stream_timing.svg)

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
| 2 | `WLOAD` | RW | 1：預先載入新的 weight；0：沿用陣列內的 weight | 0x0 |
| 3 | `ACCUM` | RW | 1：加上 accumulator 的原值；0：覆寫 | 0x0 |
| 4 | `FMT` | RW | 0：輸出 INT8；1：輸出 INT32 | 0x0 |
| 5 | `INT4` | RW | W4 = 0 時 MATMUL 的 A 與 weight，0：都是 INT8；1：都是 INT4 | 0x0 |
| 6 | `W4` | RW | 1：MATMUL 的 A 是 INT8，weight 是 INT4；0：`INT4` 選擇 A 與 weight 的型別 | 0x0 |
| 7 | `WHI` | RW | W4 = 1 時 MATMUL 用 weight 的哪一半，0：每個 byte 的低 4 bits；1：高 4 bits | 0x0 |
| 12:8 | `SHIFT` | RW | INT8 輸出的右移量，0 到 31 | 0x0 |
| 31:16 | `ROWS` | RW | 列數 | 0x0 |

- 寫入這個暫存器就送出一個指令。其他欄位取 `CMD_SP` 與 `CMD_ACC` 目前的值。
- 不論指令有沒有被接受，寫入的值都會存起來，可以讀回。讀取不會送出指令。
- 可以寫入並讀回的 bits 是 `0xFFFF1FFF`，其他 bits 讀到 0，寫入忽略。

### 8.5 STATUS register

Table 8-5. STATUS (offset 0xC) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 3:0 | `FREE` | RO | 指令佇列的空位，0 到 12 | 0xC |

- `FREE` = 12 表示已接受的指令全部完成並釋放，輸出資料也都已傳完。

### 8.6 ERROR register

Table 8-6. ERROR (offset 0x10) fields 欄位

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 0 | `BAD_OP` | RW1C | `OP` 是 0 | 0x0 |
| 1 | `BAD_ROWS` | RW1C | `ROWS` 超出範圍 | 0x0 |
| 2 | `BAD_ADDR` | RW1C | 位址超出範圍 | 0x0 |
| 3 | `NO_WEIGHT` | RW1C | WLOAD = 0，但 reset 之後還沒接受過 WLOAD = 1 的 MATMUL | 0x0 |
| 4 | `QUEUE_FULL` | RW1C | 指令佇列沒有空位 | 0x0 |

- 設定的條件在 9.4 節。同時最多一個 bit 是 1。說明：這是因為 `ERROR` 不是 0 時不再檢查新的指令。

## 9 Commands 指令

### 9.1 指令的動作

Table 9-1. Commands 指令

| OP | 名稱 | 動作 |
|---|---|---|
| 1 | `LOAD` | 由 `s_axis` 接收 ROWS 列，寫進 scratchpad 的第 SP_ADDR 到 SP_ADDR + ROWS − 1 列 |
| 2 | `MATMUL` | 由 scratchpad 的第 SP_ADDR 列起讀 ROWS 列 A，和 weight 相乘，結果寫進（ACCUM = 0）或累加到（ACCUM = 1）accumulator 的第 ACC_ADDR 到 ACC_ADDR + ROWS − 1 列 |
| 3 | `STORE` | 由 accumulator 的第 ACC_ADDR 列起讀 ROWS 列，由 `m_axis` 送出 |

列的順序：

- LOAD 的第 i 個 beat（i = 0 到 ROWS−1）寫到第 SP_ADDR + i 列。
- STORE 依序送出第 ACC_ADDR + i 列（i = 0 到 ROWS−1）。FMT = 0 時一列一個 beat；FMT = 1 時一列 4 個 beats，4 個 beats 送完才換下一列。

MATMUL 的 weight：

- WLOAD = 1：先由 scratchpad 的第 W_ADDR 列起讀 `DIM` 列，預先載入成為新的 weight。
- WLOAD = 0：沿用前一個 MATMUL 用的 weight，也就是 PE 內同樣的 bytes。
- INT8 模式時，第 W_ADDR + k 列放 B 的第 k 列（k = 0 到 DIM−1），第 j 欄是 B[k][j]。
- INT4 模式時，第 W_ADDR + k 列放 B 的第 2k 與第 2k+1 列（k = 0 到 DIM−1），第 j 欄的 byte，[3:0] 是 B[2k][j]，[7:4] 是 B[2k+1][j]。
- W4 模式時，第 W_ADDR + k 列放 B 的第 k 與第 DIM+k 列（k = 0 到 DIM−1），第 j 欄的 byte，[3:0] 是 B[k][j]，[7:4] 是 B[DIM+k][j]。一個 MATMUL 只用其中一半，由 `WHI` 選擇。
- 說明：送進 PE 陣列的先後由硬體處理，軟體看不到。

MATMUL 的 `INT4`、`W4`、`WHI`：

- 每個 MATMUL 的 A 與 weight，都必須依這個指令自己的 `INT4`、`W4`、`WHI` 解讀。
- W4 = 1 時忽略 `INT4`。W4 = 0 時忽略 `WHI`。
- WLOAD = 0 而且這三個欄位有任何一個和前一個 MATMUL 不同，是合法的指令。PE 內同樣的 weight bytes，必須依目前指令的欄位解讀。說明：W4 模式時，載入一次 weight tile，就可以用 WHI = 0 與 WHI = 1 各計算一次。
- INT8 模式、INT4 模式與 W4 模式的 MATMUL 可以 back-to-back。重疊執行時，一個 MATMUL 的這三個欄位不可以影響其他 MATMUL 的結果。
- LOAD 與 STORE 忽略 `INT4`、`W4`、`WHI`（Table 9-2）。LOAD 把每個 beat 的 bytes 原樣寫進 scratchpad。

一個 MATMUL 只算一個 weight tile 與最多 `DIM` 列 A。一個 weight tile 是 scratchpad 的 `DIM` 列，每列 `DIM` 個 bytes；INT8 模式時是 B 的 `DIM` 列 × `DIM` 欄，INT4 模式與 W4 模式時是 B 的 2 × DIM 列 × `DIM` 欄。W4 模式的一個 MATMUL 只算其中 `DIM` 列。說明：更大的矩陣由軟體做 tiling（切塊，17.1、17.5 與 17.6 節）。

### 9.2 欄位的合法範圍

Table 9-2. Field ranges 欄位的合法範圍

| 欄位 | LOAD | MATMUL | STORE |
|---|---|---|---|
| `ROWS` | 1 到 `SP_ROWS` | 1 到 `DIM` | 1 到 `ACC_ROWS` |
| `SP_ADDR` | SP_ADDR + ROWS ≤ `SP_ROWS` | SP_ADDR + ROWS ≤ `SP_ROWS` | 忽略 |
| `W_ADDR` | 忽略 | WLOAD = 1 時 W_ADDR + DIM ≤ `SP_ROWS`；WLOAD = 0 時忽略 | 忽略 |
| `ACC_ADDR` | 忽略 | ACC_ADDR + ROWS ≤ `ACC_ROWS` | ACC_ADDR + ROWS ≤ `ACC_ROWS` |
| `WLOAD` | 忽略 | 0 或 1 | 忽略 |
| `ACCUM` | 忽略 | 0 或 1 | 忽略 |
| `FMT` | 忽略 | 忽略 | 0 或 1 |
| `INT4` | 忽略 | W4 = 0 時 0 或 1；W4 = 1 時忽略 | 忽略 |
| `W4` | 忽略 | 0 或 1 | 忽略 |
| `WHI` | 忽略 | W4 = 1 時 0 或 1；W4 = 0 時忽略 | 忽略 |
| `SHIFT` | 忽略 | 忽略 | FMT = 0 時 0 到 31；FMT = 1 時忽略 |

- 位址的加法用 17 bits，不可以繞回 0。
- 標示「忽略」的欄位填任何值都不影響結果，也不報錯。
- 一段列的範圍可以跨 bank。

### 9.3 送出指令

寫 `CMD_PUSH` 的 ACCESS 階段完成，而且 `pstrb_i` = 0xF，就檢查一個指令。檢查的結果是接受或拒絕，不會讓 APB 等待。

### 9.4 合法性檢查

依下表由上往下檢查，只處理第一個成立的條件。

Table 9-3. Command checks 指令的檢查順序

| 順序 | 條件 | 結果 |
|---|---|---|
| 0 | `ERROR` 不是 0 | 拒絕，`ERROR` 不變 |
| 1 | `OP` = 0 | 拒絕，`BAD_OP` 設成 1 |
| 2 | `ROWS` 超出 Table 9-2 的範圍 | 拒絕，`BAD_ROWS` 設成 1 |
| 3 | Table 9-2 沒有標示「忽略」的位址，任何一個超出範圍 | 拒絕，`BAD_ADDR` 設成 1 |
| 4 | MATMUL、WLOAD = 0，而且 reset 之後還沒接受過 WLOAD = 1 的 MATMUL | 拒絕，`NO_WEIGHT` 設成 1 |
| 5 | `FREE` = 0 | 拒絕，`QUEUE_FULL` 設成 1 |
| 6 | 以上都不成立 | 接受，佔用一個佇列 entry |

- 順序 5 的檢查用這個 cycle 更新前的 `FREE`：同一個 cycle 才釋放的 entry 不算。
- 拒絕的指令不會執行，也不佔用佇列 entry，只會更新 `ERROR`（依 Table 9-3）；寫入 `CMD_PUSH` 的值仍會存起來（8.4 節）。已經接受的指令不受影響，會繼續執行到完成。
- 軟體寫 1 清除 `ERROR` 之後，就可以再送出指令。
- 說明：`ERROR` 不記錄是哪一個指令出錯。
- 指令被接受之後就不會再有錯誤。資料一直不來的 LOAD 會一直等，只能用 reset 結束。
- `LOAD` 被拒絕時，輸入緩衝內已經接收的 0 到 2 個 beats 不會丟掉，會留給下一個被接受的 `LOAD`。

### 9.5 Command queue 指令佇列

指令由接受到釋放（release，相當於 in-order retire），都佔用一個佇列 entry。佇列有 12 個 entries，所以還沒釋放的指令最多 12 個。

Table 9-4. FREE updates 指令佇列空位的變化

| 事件 | `FREE` 的變化 |
|---|---|
| 接受一個指令 | 減 1 |
| 佇列中最舊的指令已完成 | 釋放這個 entry，加 1 |
| 較新的指令先完成，較舊的還沒完成 | 不變，等較舊的先釋放 |

- 依接受的順序釋放，每個 cycle 最多釋放一個 entry。
- 同一個 cycle 同時接受與釋放指令時，`FREE` 不變。
- 建議：每個 LOAD 最多約 8 × DIM 列，和 MATMUL 交錯送出。說明：很長的 LOAD 會讓後面已經完成的 MATMUL 繼續佔用佇列。

![Figure 9-1. Life of a queue entry 一個佇列 entry 的狀態變化](figures/fig7_queue.svg)

## 10 On-chip memories 內部記憶體

Table 10-1. Memories 記憶體

| 記憶體 | 一列的內容 | 每個 bank 的列數 | bank 數 | 每個 bank 的 port |
|---|---|---|---|---|
| scratchpad | `DIM` 個 bytes：`DIM` 個 INT8，或 2 × DIM 個 INT4 | `SP_BANK_ROWS` | 4 | single-port（1RW）：每個 cycle 讀一列或寫一列 |
| accumulator | `DIM` 個 INT32 | `ACC_BANK_ROWS` | 2 | 1R1W：每個 cycle 可以讀一列並且寫一列 |

- 位址都以列為單位。bank 編號是位址除以每個 bank 列數的商，bank 內的位址是餘數。
- 欄號小的元素放在低位：第 j 欄在 INT8 的列是 bits [8j+7:8j]，在 INT32 的列是 bits [32j+31:32j]。INT4 的列見 6.4 節。
- 只做整列寫入，沒有 byte write enable。
- scratchpad 與 accumulator「接受命令」的時間，都指 SRAM 取樣這個命令的 `clk_i` 上升緣，讀取與寫入都一樣；一列寫入的時間，也是這個上升緣。說明：命令先存進 SRAM 前面的暫存器時，存進暫存器的那個上升緣不算。
- scratchpad 的 read latency 是 1 cycle：接受讀取命令之後 1 cycle 得到資料。
- accumulator 在同一個 cycle 對同一個位址同時讀寫時，讀到舊值。
- 內容沒有 reset，也沒有初值。

### 10.1 同一個 bank 的優先順序

同一個 bank 在同一個 cycle 收到不能同時處理的存取請求，稱為 bank conflict，依下表決定先後。

Table 10-2. Arbitration 同一個 bank 同時有多個存取請求時的規則

| Bank | 存取請求 | 規則 |
|---|---|---|
| scratchpad | MATMUL 讀 A、MATMUL 讀 weight、LOAD 寫入 | 讀 A 優先，其次讀 weight，最後 LOAD 寫入；每個 cycle 只做一件 |
| accumulator | ACCUM = 1 的 MATMUL（用到讀與寫）、STORE 讀取 | MATMUL 優先，STORE 等待 |
| accumulator | ACCUM = 0 的 MATMUL（只用到寫）、STORE 讀取 | 可以同時進行 |

- 不同 bank 之間互不影響。
- 結果：LOAD 與 STORE 都不會讓 MATMUL 等待 bank。
- 說明：LOAD 不會發生 starvation（一直等不到 bank）。LOAD 完成之前，佇列最多再接受 11 個指令；其中的 MATMUL 讀完 A 與 weight 之後，就不再佔用 bank。
- 建議：同時進行的 MATMUL 讀 A、MATMUL 讀 weight、LOAD 寫 A、LOAD 寫 weight，各用不同的 bank。

## 11 Arithmetic 運算定義

### 11.1 陣列內的乘加（MAC）

對 i = 0 到 ROWS−1、j = 0 到 DIM−1，INT8 模式是：

`P[i][j] = wrap( Σ(k = 0 到 DIM−1) A[i][k] × W[k][j], SUM_W )`

- A[i][k] 是 scratchpad 第 SP_ADDR + i 列的第 k 欄。W[k][j] 是目前 weight tile 的第 k 列第 j 欄。兩者都是有號 INT8，乘積是 16 bits。
- 說明：總和的絕對值最大是 DIM × 16384，`SUM_W` 足以表示，所以 wrap 實際上不會改變數值。

INT4 模式是：

`P[i][j] = wrap( Σ(k = 0 到 DIM−1) ( Alo[i][k] × Wlo[k][j] + Ahi[i][k] × Whi[k][j] ), SUM_W )`

- Alo[i][k] 與 Ahi[i][k] 是 scratchpad 第 SP_ADDR + i 列第 k 欄 byte 的低 4 bits 與高 4 bits。Wlo[k][j] 與 Whi[k][j] 是目前 weight tile 第 k 列第 j 欄 byte 的低 4 bits 與高 4 bits。四個都是有號 INT4。
- 說明：依 6.4 節的排列，這等於 K = 2 × DIM 的內積，也就是 m = 0 到 2 × DIM − 1 的 A[i][m] × B[m][j] 相加。
- 說明：每個 PE 每次的結果，也就是兩個乘積的和，範圍是 −112 到 128。總和的絕對值最大是 DIM × 128，`SUM_W` 不必加寬。

W4 模式是：

`P[i][j] = wrap( Σ(k = 0 到 DIM−1) A[i][k] × Wn[k][j], SUM_W )`

- WHI = 0 時 Wn[k][j] 是低 4 bits，WHI = 1 時是高 4 bits，取自目前 weight tile 第 k 列第 j 欄的 byte，都是有號 INT4。A[i][k] 和 INT8 模式相同。
- 說明：每個 PE 每次的乘積，範圍是 −1016 到 1024。總和的絕對值最大是 DIM × 1024，`SUM_W` 不必加寬。
- 11.2 與 11.3 節不分 INT8 模式、INT4 模式或 W4 模式。

### 11.2 累加

`ACC[ACC_ADDR + i][j] = wrap( (ACCUM = 1 ? 原值 : 0) + P[i][j], 32 )`

- 超出 INT32 時 **wrap，不飽和**。
- 說明：由 0 開始累加，INT8 模式 K ≤ 131071、INT4 模式 K ≤ 33554431、W4 模式 K ≤ 2097151 時，一定不會超出 INT32。

### 11.3 INT8 輸出：移位、捨入、飽和

x 是 accumulator 的一個 INT32 元素，n 是 `SHIFT`（0 到 31）。

Table 11-1. Requantization steps INT8 輸出的計算步驟

| 步驟 | 公式 |
|---|---|
| 1 移位 | q = x >>> n，算術右移，等於 x 除以 2 的 n 次方，往負無限大取整數 |
| 2 Guard bit（移出的最高位） | n ≥ 1 時 g = x[n−1]；n = 0 時 g = 0 |
| 3 Sticky bit（移出的其餘 bits 做 OR） | n ≥ 2 而且 x[n−2:0] 不全是 0 時 s = 1；其他情況 s = 0 |
| 4 捨入增量 | c = g AND (s OR q[0]) |
| 5 捨入 | t = q + c，用 33 bits |
| 6 飽和 | y = min( max(t, −128), 127 ) |

- 捨入方式是四捨六入五取偶（round-half-even）：剛好一半時（g = 1 而且 s = 0），取偶數的那一邊。
- scale 只能是 2 的 −n 次方，n = 0 到 31。
- INT32 輸出（FMT = 1）直接送出 x，不經過這些步驟。

![Figure 11-1. INT32 to INT8 requantization 的資料路徑](figures/fig6_requant.svg)

### 11.4 Example 1 手算例子一：乘法與 requantization

INT8 模式。A 是 2 × 3，B 是 3 × 2，其餘的欄與列補 0。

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

### 11.6 Example 3 手算例子三：位元寬度與溢位

INT8 模式。A 與 B 全部是 −128，K = DIM。

Table 11-5. Example 3 位元寬度與溢位

| 項目 | DIM = 16 | DIM = 64 |
|---|---|---|
| 一個元素 DIM × 16384 | 262144 | 1048576 |
| 需要的 bits，有號 | 20 | 22 |
| 少 1 bit 時的錯誤結果 | −262144 | −1048576 |
| 第幾次累加會剛好到 2147483648 | 8192 | 2048 |
| 那一次累加之後的結果，wrap | −2147483648 | −2147483648 |

### 11.7 Example 4 手算例子四：INT4 的打包與乘法

INT4 模式。A 是 2 × 4，B 是 4 × 2，其餘的元素補 0。

Table 11-6. Example 4 inputs 輸入

| 列 | A | B |
|---|---|---|
| 0 | [−8, 7, 3, −5] | [−8, 3] |
| 1 | [5, −8, −1, 6] | [−2, −8] |
| 2 | — | [7, −1] |
| 3 | — | [−4, 5] |

Table 11-7. Example 4 packed rows 打包後的 A 與 weight tile，沒有列出的 bits 都是 0

| scratchpad 的列 | 第 0 欄的 byte | 第 1 欄的 byte | 這一列的 [15:0] |
|---|---|---|---|
| A 的第 0 列 | 低 −8、高 7 → 0x78 | 低 3、高 −5 → 0xB3 | 0xB378 |
| A 的第 1 列 | 低 5、高 −8 → 0x85 | 低 −1、高 6 → 0x6F | 0x6F85 |
| weight tile 的第 0 列 | 低 −8、高 −2 → 0xE8 | 低 3、高 −8 → 0x83 | 0x83E8 |
| weight tile 的第 1 列 | 低 7、高 −4 → 0xC7 | 低 −1、高 5 → 0x5F | 0x5FC7 |

Table 11-8. Example 4 results 結果

| 項目 | 結果的第 0 列 | 結果的第 1 列 |
|---|---|---|
| INT32 的第 0 欄 | 64 − 14 + 21 + 20 = 91 | −40 + 16 − 7 − 24 = −55 |
| INT32 的第 1 欄 | −24 − 56 − 3 − 25 = −108 | 15 + 64 + 1 + 30 = 110 |
| SHIFT = 3，第 0 欄 | 91 ÷ 8 = 11.375 → 11 | −55 ÷ 8 = −6.875 → −7 |
| SHIFT = 3，第 1 欄 | −108 ÷ 8 = −13.5 → −14 | 110 ÷ 8 = 13.75 → 14 |
| 同樣的 bytes，用 WLOAD = 0、ACCUM = 0、INT4 = 0 再算一次，INT32 | [1509, −22315] | [−3375, 25920] |

- 說明：最後一列是 `INT4` 改變時的結果。PE 內的 weight bytes 沒有變，只是改成 INT8 解讀。
- 說明：A 與 B 全部是 −8、K = 2 × DIM 時，一個元素是 DIM × 128，DIM = 16 是 2048，DIM = 64 是 8192。

### 11.8 Example 5 手算例子五：W4 的打包與乘法

W4 模式。A 是 2 × (DIM + 2)，B 是 (DIM + 2) × 2。A 只有第 0、1 欄與第 DIM、DIM+1 欄不是 0，B 只有第 0、1 列與第 DIM、DIM+1 列不是 0。A 與 B 都補 0 到 K = 2 × DIM。

Table 11-9. Example 5 inputs 輸入

| 項目 | 第一列 | 第二列 |
|---|---|---|
| A 的第 0、1 欄，第 0 列與第 1 列 | [−128, 127] | [5, −7] |
| A 的第 DIM、DIM+1 欄，第 0 列與第 1 列 | [100, −3] | [−128, 64] |
| B 的第 0、1 列 | [−8, 3] | [7, −2] |
| B 的第 DIM、DIM+1 列 | [−4, 5] | [6, −8] |

Table 11-10. Example 5 packed rows 打包後的 weight tile，沒有列出的 bits 都是 0

| scratchpad 的列 | 第 0 欄的 byte | 第 1 欄的 byte | 這一列的 [15:0] |
|---|---|---|---|
| weight tile 的第 0 列 | 低 −8、高 −4 → 0xC8 | 低 3、高 5 → 0x53 | 0x53C8 |
| weight tile 的第 1 列 | 低 7、高 6 → 0x67 | 低 −2、高 −8 → 0x8E | 0x8E67 |

Table 11-11. Example 5 results 結果

| 項目 | 結果的第 0 列 | 結果的第 1 列 |
|---|---|---|
| 第 1 個 MATMUL：WLOAD = 1、ACCUM = 0、WHI = 0，A 的第 0 到 DIM−1 欄，INT32 | [1913, −638] | [−89, 29] |
| 第 2 個 MATMUL：WLOAD = 0、ACCUM = 1、WHI = 1，A 的第 DIM 到 2 × DIM − 1 欄，INT32 | [1495, −114] | [807, −1123] |
| 第 2 個之後，SHIFT = 4，INT8 | [93, −7] | [50, −70] |

- 說明：第 1 個的第 0 列第 0 欄是 −128 × −8 + 127 × 7 = 1024 + 889 = 1913，第 2 個再加 100 × −4 + −3 × 6 = −418，得到 1495。
- 兩個指令的 `CMD_PUSH` 依序是 0x20046 與 0x200CA。

## 12 Command ordering 執行順序與相依性

### 12.1 Issue 的順序

- **ord1** 依接受的順序 issue（in-order issue），每個 cycle 最多 issue 一個。最舊、還沒 issue 的指令不能 issue 時，後面的指令都必須等待。
- **ord2** LOAD、MATMUL、STORE 各有一個執行單元，三個單元可以同時執行。
- **ord3** 每個單元依 issue 的順序執行。LOAD 單元與 STORE 單元最多各放 2 個還沒完成的指令：1 個執行中，1 個等待。
- **ord4** MATMUL 單元最多放 3 個指令：1 個執行中，2 個等待。指令由 issue 起佔用一個位置，開始之後 max(ROWS, 4) cycles 才空出，不必等到完成（「開始」的定義在 14.1 節）。說明：放 3 個，是為了在換到下一個指令的同一個 cycle，就能開始預先載入再下一個 weight tile。
- **ord5** issue 一個指令之前，先和每個較舊、還沒完成的指令比對列的範圍。符合 Table 12-1 的條件時，必須等那個指令完成才能 issue。

### 12.2 相依性

Table 12-1. Dependencies 新的指令必須等哪些較舊的指令完成

| 新的指令 | 較舊的 LOAD | 較舊的 MATMUL | 較舊的 STORE |
|---|---|---|---|
| LOAD | 不用等 | 新 LOAD 寫入的 scratchpad 範圍，和較舊 MATMUL 讀取的 A 或 weight 範圍重疊（WAR） | 不用等 |
| MATMUL | 新 MATMUL 讀取的 A 或 weight 範圍，和較舊 LOAD 寫入的範圍重疊（RAW） | accumulator 範圍重疊，而且兩個 ACC_ADDR 不相同（WAW；新的指令 ACCUM = 1 時還有 RAW，較舊的指令 ACCUM = 1 時還有 WAR） | accumulator 範圍重疊（WAR） |
| STORE | 不用等 | accumulator 範圍重疊（RAW） | 不用等 |

- 說明：括號內是 hazard 的種類。RAW 是 read after write，WAR 是 write after read，WAW 是 write after write。
- 說明：LOAD 與 LOAD、STORE 與 STORE 由同一個單元依序執行，所以不用等。
- WLOAD = 0 的 MATMUL 沒有 weight 範圍。WLOAD = 1 的 weight 範圍是 `DIM` 列。`INT4`、`W4`、`WHI` 不影響相依性。
- 範圍是 [起始列, 起始列 + 列數 − 1]。至少有一列相同才算重疊，相鄰不算。

### 12.3 Completion 完成的定義

- **LOAD：** 最後一列已寫入 scratchpad。
- **MATMUL：** 最後一列已寫入 accumulator，下一個 cycle 就讀得到。
- **STORE：** 最後一個 beat 已傳完。

### 12.4 相同 ACC_ADDR 的連續 MATMUL

兩個 MATMUL 的 `ACC_ADDR` 相同時不用等。同一列前後兩次讀取至少相隔 `MIN_GAP` = 4 cycles，所以 accumulator 的 read-modify-write（讀、加、寫）必須符合：

- **acc1** accumulator 在第 t 個 cycle 接受某一列的讀取命令時，最晚第 t + 3 個 cycle 寫入這一列，第 t + 4 個 cycle 對這一列的讀取必須讀到新值。

說明：寫入晚 1 cycle 時，下一個指令會讀到舊值，累加會少一次，而且不會有錯誤訊息。`ACC_ADDR` 不同但範圍重疊時，間隔可能只有 1 cycle，所以需要等（Table 12-1）。

## 13 State machine 狀態機

MATMUL 單元有一個狀態機，名稱是 `exec_state`，reset 狀態是 `IDLE`。說明：其他單元只有計數器與每個指令的標記，沒有狀態機。

狀態所在的 cycle，以 scratchpad 接受讀取命令的 cycle 為準，不是讀取資料回來的 cycle。「接受」指 SRAM 取樣命令的上升緣（第 10 章）。

SRAM 前面有命令暫存器時，`exec_state`、`nxt`、`w_ok`、`last` 可以一起提早相同的 cycle 數；檢查時把這四個訊號都往後移這個 cycle 數，必須符合 Table 13-1 與 Table 13-2。移動之後的 `nxt` 會比實際的 issue 晚相同的 cycle 數，這是允許的。提早只適用這四個訊號：start、E 與 ord4 的空位時間，仍然用 SRAM 取樣的上升緣計算。

Table 13-1. States 狀態

| State | 動作 | 初始狀態 |
|---|---|---|
| `IDLE` | 沒有要計算的指令；不讀 weight | 是 |
| `WEIGHT_WAIT` | 只讀 weight，每個 cycle 一列；A 還不能開始 | 否 |
| `COMPUTE` | 前 ROWS 個 cycles 每個 cycle 讀一列 A；同時讀下一個指令的 weight（WLOAD = 1 時） | 否 |

條件用到的訊號：

- `nxt`：下一個要計算的指令已經 issue 到這個單元。
- `w_ok`：那個指令的 WLOAD = 0，或 scratchpad 已接受它全部 `DIM` 列 weight 的讀取命令。最後一列在這個 cycle 才被接受也算，不可以等資料讀回才算。
- `last`：這是目前指令的第 max(ROWS, 4) 個 cycle。

Table 13-2. State transitions 狀態轉移，每個 cycle 判斷一次

| Current state | Condition | Next state | 動作 |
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

- 每次在 `COMPUTE` 開始一個新指令時（Figure 13-1 的編號 1、4、6），如果它的 WLOAD = 1，就做 weight swap：PE 的兩個 weight 暫存器交換角色。
- `IDLE` 時不讀 weight，即使 nxt = 1。進入 `WEIGHT_WAIT` 之後，才開始讀這個指令的 weight。說明：這樣會多 1 cycle，tr2a 的上限已經包含。
- 下一個指令的 weight，最早可以在目前指令開始 `COMPUTE` 的同一個 cycle 開始讀。上一條不影響 `COMPUTE` 期間的預先載入。
- 讀 A 與讀 weight 用到同一個 bank 時，讀 A 優先，weight 等待。

![Figure 13-1. exec_state 狀態圖，編號是 Table 13-2 由上往下的順序](figures/fig3_exec_fsm.svg)

## 14 Timing requirements 時序要求

適用 DIM = 16 與 DIM = 64。這一章規定的是 cycle 數，不是 setup time 與 hold time。tr1 到 tr8 都必須達到，每一條都必須有測試。INT8 模式、INT4 模式與 W4 模式的上限相同。

### 14.1 怎麼計算 cycle 數

`clk_i` 的每個上升緣依序編一個號碼。每個事件發生在某一個上升緣，兩個事件相隔的 cycles 是兩個號碼相減。第 t 個 cycle 是在第 t 個上升緣結束的週期，所以在第 t 個上升緣接受的讀取命令，就是在第 t 個 cycle 接受。scratchpad 接受命令的上升緣，是 SRAM 取樣命令的上升緣（第 10 章）。

Table 14-1. Events 事件發生在哪一個上升緣

| 事件 | 上升緣 |
|---|---|
| 接受 accept | 寫 `CMD_PUSH` 的 ACCESS 階段完成，而且指令被接受 |
| 開始 start | scratchpad 接受 MATMUL 第一列 A 的讀取命令 |
| 完成 done | LOAD：最後一列寫進 scratchpad。MATMUL：最後一列寫進 accumulator。STORE：最後一個 beat 傳完 |
| 釋放 release | 這個指令的佇列 entry 釋放；`FREE` 加 1，但同一個上升緣也接受另一個指令時不變 |

**最早 issue 時間 E** 是一個指令最早可以 issue 到執行單元的時間。E 是下列時間中最晚的一個，沒有對應指令的那一項不算。這些時間全部由上表的事件算出，和硬體實際在哪個 cycle issue 無關：

1. 這個指令被接受。
2. 前一個被接受的指令（不分種類）的 E + 1。
3. Table 12-1 規定必須等的每個指令，完成的時間。
4. 執行單元空出位置的時間。這個指令是同類指令中的第 i 個時，LOAD 與 STORE 是第 i − 2 個同類指令的完成時間；MATMUL 是第 i − 3 個 MATMUL 的開始時間 + max(它的 ROWS, 4)。編號只計算被接受的指令。

符號：

- n 是目前的 MATMUL，m 是前一個 MATMUL。start(n) 是 n 的開始時間，E(n) 是 n 的最早 issue 時間，ROWS(m) 是 m 的列數。
- k 是 bank conflict 的列數：m 的 A 之中，和 n 的 weight 位於同一個 scratchpad bank 的列數。完全不同 bank 時 k = 0，完全同一個 bank 時 k = ROWS(m)。這裡的 k 不是 11.1 節的索引 k。
- 沒有前一個 MATMUL 時，tr2a 與 tr2b 的 max( ) 只剩 E(n) 那一項，k = 0。
- **back-to-back 條件：** E(n) 夠早，不影響 start(n) 的上限。n 的 WLOAD = 1 時，條件是 E(n) ≤ start(m) − 6；n 的 WLOAD = 0 時，條件是 E(n) ≤ start(m) + max(ROWS(m), 4) − 6。

<!-- page -->

### 14.2 Timing limits 時序上限

**tr1** LOAD latency：由起點到完成 ≤ ROWS + 8 cycles；\
DIM = 16、ROWS = 16 時 ≤ 24 cycles；\
DIM = 64、ROWS = 64 時 ≤ 72 cycles。

- 起點是下列三個時間中最晚的一個：E、前一個 LOAD 完成、這個 LOAD 的第一個 beat 的 `s_axis_tvalid_i` = 1。
- 前提：由這個 LOAD 的第一個 beat 到最後一個 beat，`s_axis_tvalid_i` 一直是 1，而且沒有和 MATMUL 發生 scratchpad bank conflict。

**tr2a** MATMUL start，n 的 WLOAD = 1：start(n) ≤ max( start(m) + DIM, E(n) + DIM + 6 ) + k；\
DIM = 16 時 start(n) ≤ max( start(m) + 16, E(n) + 22 ) + k；\
DIM = 64 時 start(n) ≤ max( start(m) + 64, E(n) + 70 ) + k。

**tr2b** MATMUL start，n 的 WLOAD = 0：start(n) ≤ max( start(m) + max(ROWS(m), 4), E(n) + 6 )；\
DIM = 16、ROWS(m) = 16 時 start(n) ≤ max( start(m) + 16, E(n) + 6 )；\
DIM = 64、ROWS(m) = 64 時 start(n) ≤ max( start(m) + 64, E(n) + 6 )。

**tr3** MATMUL latency：由開始到完成 ≤ 2 × DIM − 2 + ROWS + 14 cycles；\
DIM = 16、ROWS = 16 時 ≤ 60 cycles，ROWS = 1 時 ≤ 45 cycles；\
DIM = 64、ROWS = 64 時 ≤ 204 cycles，ROWS = 1 時 ≤ 141 cycles。

**tr4** STORE latency：由起點到完成 ≤ beat 數 + 12 cycles；\
DIM = 16、ROWS = 16 時，INT8 ≤ 28 cycles，INT32 ≤ 76 cycles；\
DIM = 64、ROWS = 64 時，INT8 ≤ 76 cycles，INT32 ≤ 268 cycles。

- beat 數：INT8 是 ROWS，INT32 是 4 × ROWS。
- 起點是下列兩個時間中較晚的一個：E、前一個 STORE 完成。
- 前提：`m_axis_tready_i` 一直是 1，而且沒有和 ACCUM = 1 的 MATMUL 發生 accumulator bank conflict。

**tr5** MATMUL read rate：由開始的那個 cycle 起，連續 ROWS 個 cycles，每個 cycle 讀一列 A，不可以中斷；\
DIM = 16、ROWS = 16 時是連續 16 cycles；\
DIM = 64、ROWS = 64 時是連續 64 cycles。

**tr6** Concurrency：LOAD、MATMUL、STORE 用到不同 bank 而同時執行時，tr1 到 tr5 的上限增加 0 cycles；\
DIM = 16 時增加 0 cycles；\
DIM = 64 時增加 0 cycles。

**tr7** Release latency：指令 i 的釋放時間 ≤ max( 完成(i) + 2, 釋放(i−1) + 1 )，i−1 是前一個被接受的指令，沒有時那一項不算；\
DIM = 16、前一個指令已經釋放時 ≤ 完成後 2 cycles；\
DIM = 64、前一個指令已經釋放時 ≤ 完成後 2 cycles。

**tr8** Register update：寫 `CMD_PUSH` 或 `ERROR` 的效果，在之後第 1 筆 APB 傳輸就必須看得到；\
DIM = 16 時是第 1 筆（緊接著的傳輸在寫入完成後 2 cycles 完成）；\
DIM = 64 時是第 1 筆（緊接著的傳輸在寫入完成後 2 cycles 完成）。

- 寫 `CMD_PUSH` 之後，下一筆讀取必須讀到新的 `FREE` 與 `ERROR`，下一次寫 `CMD_PUSH` 也必須用新的值檢查。
- 寫 1 清除 `ERROR` 之後，緊接著送出的指令不會再因為先前的錯誤被拒絕。

<!-- page -->

### 14.3 補充說明

說明：這一節的內容全部由前面的條文推得，沒有另外的要求。

- **tr1 的最大 ROWS：** DIM = 16、ROWS = 2048 時 ≤ 2056 cycles；DIM = 64、ROWS = 8192 時 ≤ 8200 cycles。
- **tr2a 的 bank conflict：** n 滿足 back-to-back 條件時，k = 0 的間隔是 DIM；A 和 weight 完全在同一個 bank、ROWS(m) = DIM 時，間隔是 2 × DIM，DIM = 16 是 32，DIM = 64 是 128。
- **tr2b 的間隔：** DIM = 16 是 4 到 16 cycles，DIM = 64 是 4 到 64 cycles，由 ROWS(m) 決定。
- **不滿足 back-to-back 條件時：** 佇列滿、APB 送得慢、需要等別的指令時，E(n) 變晚，上限跟著變大。所以 tr2a、tr2b 不需要「佇列沒有滿」這種前提。
- 送出一個指令需要寫 1 到 3 個暫存器，每次 2 cycles，所以最多 6 cycles。

**一批 MATMUL 的總時間（由 tr2a、tr2b、tr3 相加）：** 第一個 WLOAD = 1、其餘每一個都滿足 back-to-back 條件、k = 0 時，由第一個的 E 到最後一個完成 ≤ DIM + 間隔的總和 + (2 × DIM − 2 + 最後一個的 ROWS) + 20 cycles。

Table 14-2. Total time 只有一個 MATMUL，WLOAD = 1

| DIM | ROWS | 算式 | 上限（cycles） |
|---|---|---|---|
| 16 | 16 | 16 + (30 + 16) + 20 | 82 |
| 16 | 1 | 16 + (30 + 1) + 20 | 67 |
| 64 | 64 | 64 + (126 + 64) + 20 | 274 |
| 64 | 1 | 64 + (126 + 1) + 20 | 211 |

### 14.4 計算上限的例子

DIM = 16，三個 MATMUL 都是 ROWS = 16、WLOAD = 1，A 與 weight 在不同 bank（k = 0），彼此沒有相依。假設每個指令都剛好在上限完成。結果是第 2 個滿足 back-to-back 條件，間隔是 16；第 3 個送得太晚，由 E 決定。

Table 14-3. Example 上限的計算

| 指令 | 接受 | E | start 的上限 | done 的上限 |
|---|---|---|---|---|
| 第 1 個 | 100 | 100 | 100 + 22 = 122 | 122 + 60 = 182 |
| 第 2 個 | 106 | 106 | max( 122 + 16, 106 + 22 ) = 138 | 138 + 60 = 198 |
| 第 3 個 | 160 | 160 | max( 138 + 16, 160 + 22 ) = 182 | 182 + 60 = 242 |

![Figure 14-1. Two overlapping MATMUL commands 兩個連續 MATMUL 的重疊，DIM = 16](figures/fig4_matmul_timing.svg)

## 15 Stalls and back-pressure 的行為

### 15.1 行為

Table 15-1. Stall behavior 各種 stall 情況的行為

| 情況 | 必須的行為 |
|---|---|
| 輸入資料沒有來 | LOAD 等待。已 issue 而且和它無關的指令繼續執行 |
| LOAD 因 bank conflict 而等待，或沒有 LOAD 可以執行 | 輸入緩衝的 2 個 entries 都滿之後，`s_axis_tready_o` = 0 |
| `m_axis_tready_i` = 0 | 沒有 bank conflict（Table 10-2）時，沒有空間存放更多列，STORE 才停止讀 accumulator；計算空間時，已經讀出、還沒送出的列都算佔用。已讀出的資料必須保留。已 issue 的 MATMUL 繼續執行 |
| 指令佇列滿 | 新的指令被拒絕，`QUEUE_FULL` 設成 1；APB 不等待 |

說明：輸出 stall 時，STORE 單元最多放 2 個指令。第 3 個 STORE 無法 issue，它後面的指令也都會等待。前面只有 2 個 STORE 時，後面無關的 MATMUL 可以照常執行。

### 15.2 輸出緩衝的要求

- **obuf1** `m_axis_tready_i` = 0 時，已經由 accumulator 讀出、還沒送出的每一列，都必須保存，不可以遺失或重複。
- **obuf2** `m_axis_tready_i` 一直是 1、沒有 bank conflict 時，由一個 STORE 的第一個 beat 到最後一個 beat，必須每個 cycle 送一個 beat，並且符合 tr4（DIM = 4 時 tr4 不適用）。
- 說明：緩衝的深度由設計決定。由讀 accumulator 到輸出約 5 cycles 時，只有 2 個 entries 會讓輸出出現 bubble（中間有 cycle 沒有資料），不符合 tr4；5 個 entries 以上就夠。
- 說明：輸出 stall 時，MATMUL 仍可能讀同一個 accumulator bank，所以不能靠 SRAM 的輸出保留資料。

## 16 Verification requirements 驗證要求

### 16.1 比對對象與時機

期望值由獨立於 RTL 開發的參考模型產生，參考模型依指令被接受的順序，一次只執行一個指令，不含 cycle 的概念（untimed）。參考模型的運算結果必須另外和獨立寫成的 64-bit 整數矩陣乘法程式比對，兩者不共用程式碼。

Table 16-1. Comparison points 比對項目與時機

| 比對項目 | 時機 |
|---|---|
| `m_axis_tdata_o` | 每個 beat 傳完時，逐 byte 比對 |
| `CMD_SP`、`CMD_ACC`、`CMD_PUSH` 的 12 個欄位 | 每次讀回時 |
| `ERROR` 的 5 個欄位 | 每次送出指令之後、每次清除之後讀回 |
| `STATUS` 的 `FREE` | 全部完成時；或最舊的指令正在等輸入資料或等 `m_axis_tready_i`，而且其他指令也都無法繼續、`FREE` 不再改變時 |
| `prdata_o`、`pslverr_o` | `prdata_o` 在每一筆讀取時，其中 `FREE` 依上一列的時機；`pslverr_o` 在每一筆 APB 傳輸時 |
| 執行中 reset | 只比 reset 之前已經傳完的 beats；之後 DUT 與參考模型都重新開始，用到的列都重新載入 |

- 5 個暫存器共 18 個欄位，全部必須比對。
- cycle 數不和參考模型比對，必須另外用第 14 章的公式檢查。
- 亂數測試至少 32 個 seed，每個 MATMUL 的 `INT4`、`W4`、`WHI` 各自隨機是 0 或 1。送出指令之前先讀 `FREE`，大於 0 才送出。`QUEUE_FULL` 只在 directed test 比對。

`arch-explore/` 有已經和 Gemmini（UC Berkeley 的開源 systolic array 產生器）RTL 比對過的結果，參考模型的結果必須和它逐 byte 相同。相同只代表這些案例相同，不代表和 Gemmini 完全一致。這些案例全部是 INT8 模式；INT4 模式與 W4 模式沒有 Gemmini 的結果可以比對，只和 64-bit 整數矩陣乘法程式比對。

已知的差別：accumulator 數值的絕對值超過 16777216（2 的 24 次方）時，INT8 結果可能和 Gemmini 不同，因為 Gemmini 先把它轉成 float32 再做 requantization。例如 SHIFT = 18、x = 29229055 時，這份規格的結果是 111，Gemmini 是 112。這時以 11.3 節為準。

Table 16-2. Reference cases 和 Gemmini RTL 結果比對的案例

| DIM | 輸出 | M×K×N 與 SHIFT |
|---|---|---|
| 16 | INT32 | 16×16×16、32×32×32、64×64×64、64×256×64、8×8×32 |
| 16 | INT8 | 8×1024×128（SHIFT = 12）、32×640×128（SHIFT = 11） |
| 16 | INT8，attention 的兩次矩陣乘法 | 4×64×256、4×256×64（SHIFT 都是 10） |
| 64 | INT32 | 64×64×64、1×256×256、128×1024×64 |
| 64 | INT8 | 32×4096×448（SHIFT = 13）、128×2560×512（SHIFT = 12） |

### 16.2 必須涵蓋的測試案例

Table 16-3. Shapes and values 形狀、位址與數值

| 類別 | 案例 |
|---|---|
| 形狀 | ROWS = 1、3、4、DIM−1、DIM；K、N 不滿一個 tile；M、K、N 分別是 1，以及三個同時是 1 |
| 位址 | 剛好用到最後一列；超出 1 列；A、weight、LOAD、STORE 的範圍跨 bank |
| MAC | A、B 全部是 −128 |
| INT4 全部是 −8 | INT4 模式，A、B 全部是 −8，K = 2 × DIM |
| INT4 的正負 | A 與 weight 的低 4 bits、高 4 bits 各自有正有負，包括低正高負、低負高正 |
| INT4 的 K | K 有 2 個以上的 weight tiles；K 是奇數；K 不滿 2 × DIM |
| W4 的 A 與 weight | W4 模式，A 的 256 種數值與 weight 的 16 種數值，每一種組合在低 4 bits、高 4 bits 各一次 |
| W4 的 K | K 是 1；K 不滿 DIM；K 大於 DIM 而且不滿 2 × DIM；K 有 2 個以上的 weight tiles |
| INT32 溢位 | 往正、往負兩個方向，INT8 模式、INT4 模式與 W4 模式各一次；W4 模式包括 WHI = 0 與 WHI = 1 |
| requantization | SHIFT = 0、1、31；剛好一半而且商是奇數、偶數，正數、負數；t = 127、128、−128、−129 |

Table 16-4. Commands and protocol 指令、佇列與協定

| 類別 | 案例 |
|---|---|
| 指令 | 覆寫後累加；累加後覆寫；連續 2 個以上 WLOAD = 0；ROWS = 1、相同 ACC_ADDR 連續累加；ACC_ADDR 部分重疊 |
| INT8 與 INT4 交錯 | INT8 模式與 INT4 模式的 MATMUL 輪流 back-to-back，WLOAD = 1 與 WLOAD = 0 各一次 |
| `INT4` 改變 | WLOAD = 0 的 MATMUL，`INT4` 由 0 變 1、由 1 變 0，結果都依目前指令的 `INT4` |
| W4 交錯 | W4 模式的 MATMUL 和 INT8 模式、INT4 模式輪流 back-to-back，WHI = 0 與 WHI = 1 也輪流，WLOAD = 1 與 WLOAD = 0 各一次 |
| `W4` 或 `WHI` 改變 | WLOAD = 0 的 MATMUL，`INT4`、`W4`、`WHI` 的 8 種組合都用同樣的 weight bytes，結果都依目前指令的欄位；W4 = 1 時 `INT4` 不影響結果，W4 = 0 時 `WHI` 不影響結果 |
| 忽略 `INT4`、`W4`、`WHI` | LOAD 與 STORE 的這三個欄位是 1，資料與都是 0 時相同，`ERROR` 是 0 |
| INT4 = 1、W4 = 1 的合法範圍 | 三種指令都用 INT4 = 1，再都用 W4 = 1，WHI = 0 與 WHI = 1 各一次：ROWS 與位址剛好等於上限時被接受；超出 1 列時是 `BAD_ROWS` 或 `BAD_ADDR`；reset 之後第一個 MATMUL 的 WLOAD = 0 時是 `NO_WEIGHT` |
| 相依性 | Table 12-1 每一個必須等的格子：剛好重疊 1 列、剛好相鄰而不重疊，各一個。和 weight 有關的格子，另外用 INT4 = 1 與 W4 = 1 各做一次 |
| 佇列 | 佔用 0、1、11、12 個 entries。送出 12 個 LOAD 但不給資料，第 13 個指令必須被拒絕 |
| 錯誤 | 每一種 ERROR；同一個指令有兩種同時成立時，只記 Table 9-3 的第一個；出錯之後、清除之前送出的指令都被拒絕；清除之後能繼續 |
| LOAD 被拒絕 | 輸入緩衝已接收 2 個 beats 時 LOAD 被拒絕，修正之後接著送剩下的資料，結果正確 |
| stall | `s_axis_tvalid_i`（遵守 axis2）與 `m_axis_tready_i` 各自隨機拉低；`m_axis_tready_i` 長時間是 0，前面有 2 個與 3 個 STORE |
| 先接收的 beats | 沒有 LOAD 時送 2 個 beats，兩個都必須被接收，之後 `s_axis_tready_o` 變成 0；接著送出 LOAD，資料正確（axis6） |
| 輸出 stall 時的讀取 | `m_axis_tready_i` 變成 0 時輸出緩衝還有空間，STORE 必須繼續讀 accumulator，到沒有空間存放更多列為止（Table 15-1） |
| Reset | 三種指令執行到一半時 reset，之後重做的結果必須正確 |
| Reset deassert 的時間 | `rst_n_i` 在一個 `clk_i` 週期內至少 4 個不同的時間點 deassert，包括緊接在上升緣之前與之後 |
| Reset 之後的第一筆傳輸 | 在第 5 個上升緣就開始 APB 傳輸，並傳送第一個輸入 beat，兩者都必須成功（rst2、rst3） |
| APB | 位址不存在；沒有對齊；`pstrb_i` 不是 0xF，位址存在與不存在各一個；寫入之後緊接著讀回 |
| 參數 | DIM = 4、16、64 都必須驗證功能；3、5、10、15、40、65 必須在 elaboration 失敗 |

### 16.3 植入錯誤

用來確認 checker 抓得到錯誤。每一項都必須讓至少一個測試 FAIL，沒有植入錯誤的 RTL 必須全部 PASS。

Table 16-5. Injected functional errors 植入的功能錯誤

| 植入的錯誤 | 預期會 FAIL 的測試案例 |
|---|---|
| 剛好一半時往正無限大捨入 | requantization，剛好一半 |
| 剛好一半時往遠離 0 的方向捨入 | requantization，剛好一半 |
| 不做捨入（c 固定是 0） | requantization |
| 飽和下限寫成 −127 | requantization，t ≤ −128 |
| `SUM_W` 少 1 bit | A、B 全部是 −128 |
| accumulator 改成飽和 | INT32 溢位 |
| weight 的列順序相反 | INT32 輸出 |
| INT32 四個 beats 的順序錯 | INT32 輸出 |
| WLOAD = 0 時仍做 weight swap | 連續 2 個以上 WLOAD = 0 |
| 忽略 `ACCUM` | 覆寫後累加、累加後覆寫 |
| INT4 模式的 A 或 weight 其中一個，高 4 bits 與低 4 bits 對調 | INT4 的正負 |
| INT4 模式的低 4 bits 當成 unsigned | INT4 的正負 |
| 忽略 `INT4`，一律用 INT8 模式 | INT4 全部是 −8、INT4 的正負 |
| WLOAD = 0 時，沿用載入 weight 的那個指令的 `INT4` | `INT4` 改變 |
| INT4 模式兩個乘積的和只留 8 bits | INT4 全部是 −8 |
| W4 模式低 4 bits 與高 4 bits 選反；忽略 `WHI` | W4 的 A 與 weight、`W4` 或 `WHI` 改變 |
| W4 模式的 weight 當成 unsigned，低 4 bits、高 4 bits 各一次 | W4 的 A 與 weight |
| W4 模式的 A 只用低 4 bits | W4 的 A 與 weight |
| 忽略 `W4`；W4 = 1 時仍然看 `INT4`；W4 = 0 時仍然看 `WHI` | `W4` 或 `WHI` 改變 |
| WLOAD = 0 時，沿用載入 weight 的那個指令的 `W4` 或 `WHI` | `W4` 或 `WHI` 改變 |
| LOAD 或 STORE 用到 `INT4`、`W4` 或 `WHI` | 忽略 `INT4`、`W4`、`WHI` |
| INT4 = 1 或 W4 = 1 時，ROWS 或位址的上限變成兩倍或一半，或不檢查 `NO_WEIGHT` | INT4 = 1、W4 = 1 的合法範圍 |

Table 16-6. Injected control and timing errors 植入的控制與時序錯誤

| 植入的錯誤 | 預期會 FAIL 的測試案例 |
|---|---|
| 不檢查相依性，Table 12-1 每一格各一次 | 相依性案例，加上 stall |
| INT4 = 1 或 W4 = 1 時，相依性比對的 weight 範圍變成一半 | 相依性案例，加上 stall |
| `MIN_GAP` 改成 1；accumulator 晚 1 cycle 寫入 | ROWS = 1 到 4、相同 ACC_ADDR 連續累加 |
| stall 時遺失或重複一個 beat；`tdata` 在等待中改變 | stall 案例、串流協定檢查 |
| issue 時就釋放佇列 entry；佇列深度變成 11 或 13 | 12 個沒有資料的 LOAD |
| `ERROR` 的優先順序錯；出錯之後仍接受指令 | 錯誤案例 |
| 寫 `CMD_PUSH` 之後，`FREE` 或 `ERROR` 晚 1 筆傳輸才更新 | 寫入之後緊接著讀回（tr8） |
| 計算時不預先載入下一個 weight tile；MATMUL 單元只能放 1 個等待的指令；weight 讀回才算預先載入完成 | tr2a |
| 陣列到 accumulator 多 12 cycles | tr3 |
| 輸出緩衝只有 2 個 entries | tr4 |
| 沒有 LOAD 時，只接收 1 個 beat 就把 `s_axis_tready_o` 設成 0 | 先接收的 beats |
| `m_axis_tready_i` 變成 0 時，STORE 立刻停止讀 accumulator | 輸出 stall 時的讀取 |
| LOAD 優先於讀 A | tr5 |
| 三種指令不能同時執行 | tr6 |
| `INT4`、`W4` 或 `WHI` 沒有跟著 A 逐級傳，陣列內全部的 PE 直接用最新一個 MATMUL 的值 | INT8 與 INT4 交錯、W4 交錯 |

- 說明：Table 16-6 中和 cycle 有關的項目，包括最後一項，只能在 RTL 驗證，因為參考模型沒有 cycle。
- 說明：INT4 模式的 A 與 weight 兩個都對調時，結果和沒有對調相同，所以只對調其中一個。

### 16.4 時序的量測

- tr1 到 tr5、tr7 由 testbench 的 monitor 記錄 Table 14-1 的事件，依 14.1 節算出 E 與上限，每個指令都必須檢查。
- tr6 用三種指令同時執行、各用不同 bank 的案例，再檢查 tr1 到 tr5。tr8 用緊接著的 APB 傳輸檢查。
- 量測 ROWS 小於 6 的間隔時，先送出一個不給資料的 LOAD，後面排 11 個需要它的 MATMUL，再給資料。目的是讓每個 MATMUL 都滿足 back-to-back 條件。
- DIM = 64 時，必須測 40 個 WLOAD = 0 的 MATMUL，ROWS = 4 與 13 各一次。
- 不用內部訊號也能確認整批的時間：把 STORE 排在最後一個 MATMUL 後面，由第一個 MATMUL 的 E 到最後一個 beat，不可以超過 14.3 節的總時間加上 tr4。

## 17 Programming guide 使用說明

這一章是給軟體與 testbench 的說明，沒有新的硬體要求。

### 17.1 切塊（tiling）

- 這一節寫的是 INT8 模式。INT4 模式與 W4 模式的 K 方向切法與打包不同，W4 模式的 `WLOAD` 用法也不同，見 17.5 與 17.6 節。
- 沿 K 方向每 `DIM` 切成一塊，每個 weight tile 是 B 的 `DIM` 列 × `DIM` 欄。計算同一組輸出列時，K 方向的第一塊用 ACCUM = 0，之後的各塊用 ACCUM = 1。
- K 不滿 `DIM` 時，A 的多餘欄與 weight 的多餘列補 0。N 不滿 `DIM` 時，weight 的多餘欄補 0。
- M 大於 `DIM` 時，用同一個 weight tile 連續送出多個 MATMUL，第一個 WLOAD = 1，其餘 WLOAD = 0。
- N 大於 `DIM` 時，每 `DIM` 欄分成一塊，各塊分開計算。K 大於 `DIM` 時，A 也要沿 K 方向切塊：scratchpad 內 A 的一列只放目前這一塊的 `DIM` 欄。
- 建議的迴圈順序，由外到內是 N 的每一塊、K 的每一塊、M 的每 `DIM` 列。最內層每次送出一個 MATMUL：M 方向的第一次用 WLOAD = 1，其餘用 WLOAD = 0；K 方向的第一塊用 ACCUM = 0，其餘用 ACCUM = 1。K 的每一塊都送出之後，再送出 STORE。
- 同時放在 accumulator 的列數不可以超過 `ACC_ROWS`。M 超過這個列數時要分批。

### 17.2 錯誤的處理

- **逐一檢查：** 每送出一個指令就讀一次 `ERROR`，多 2 cycles。出錯時清除 `ERROR`，修正這個指令再送出。
- **整批檢查：** 整批指令都送出之後才讀 `ERROR`。出錯時無法得知最先被拒絕的是哪一個指令，只能 reset 重來。
- 修正被拒絕的 LOAD 之後，資料必須由還沒被接收的那個 beat 接著送，不可以從頭重送。要丟掉已經接收的資料，只能 reset。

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

- 值沒有變的暫存器不必重寫。第 4、6 個指令忽略 `CMD_SP`。
- 輸入一共 18 個 beats：B 的第 0 到 2 列各一個 beat，13 個 beats 的 0，再來是 A 的 2 列。B 的第 0 列 [10, −3] 是 `tdata`[15:0] = 0xFD0A，其餘 bits 是 0。

Table 17-2. Expected output 預期的輸出，沒有列出的 bits 都是 0

| beat | 指令與內容 | 數值 | `tdata` 的低位 |
|---|---|---|---|
| 1 | 第 4 個，第 0 列 | −2、−1 | [15:0] = 0xFFFE |
| 2 | 第 4 個，第 1 列 | 91、−128 | [15:0] = 0x805B |
| 3 | 第 6 個，第 0 列第 0 個 beat | −32、−22 | [63:0] = 0xFFFFFFEAFFFFFFE0 |
| 4 到 6 | 第 6 個，第 0 列第 1 到 3 個 beats | 0 | 全部是 0 |
| 7 | 第 6 個，第 1 列第 0 個 beat | 1456、−2534 | [63:0] = 0xFFFFF61A000005B0 |
| 8 到 10 | 第 6 個，第 1 列第 1 到 3 個 beats | 0 | 全部是 0 |

<!-- page -->

### 17.4 送出指令的流程

- 送出每個指令之前先讀 `STATUS`，`FREE` 大於 0 才寫 `CMD_PUSH`。`FREE` = 0 時送出的指令會被拒絕，而且 `ERROR` 清除之前，後面的指令也全部被拒絕（9.4 節）。
- 輸入資料、輸出資料與送出指令必須互相獨立地進行（6.3 節的 axis7）。
- `FREE` = 12 時，已接受的指令全部完成，輸出資料也都已傳完（8.5 節）。

### 17.5 INT4 的切塊與打包

- 沿 K 方向每 2 × DIM 切成一塊，每個 weight tile 是 B 的 2 × DIM 列 × `DIM` 欄。M 與 N 方向的切法、`WLOAD`、`ACCUM` 與迴圈順序，都和 17.1 節相同。
- 最後一塊不滿 2 × DIM 時，A 的多餘欄與 B 的多餘列補 0，再打包。K 是奇數時，A 與 weight 最後一個元素在低 4 bits，高 4 bits 都是 0。
- 例子：DIM = 16、K = 33 時切成 2 塊，第 2 塊只有 1 個元素，在第 0 欄 byte 的低 4 bits。INT8 模式時要切成 3 塊。
- 打包的算式：`byte = (lo & 0xF) | ((hi & 0xF) << 4)`。
- 打包 A 的第 i 列第 k 欄 byte 時，lo 是這一塊的 A[i][2k]，hi 是 A[i][2k+1]。
- 打包 weight tile 的第 k 列第 j 欄 byte 時，lo 是這一塊的 B[2k][j]，hi 是 B[2k+1][j]。
- LOAD 與 STORE 的寫法不變，`INT4` 填 0 就好。只有 MATMUL 的 `CMD_PUSH` 要把 `INT4` 設成 1，`W4` 填 0。例如 11.7 節的例子，WLOAD = 1、ACCUM = 0、ROWS = 2、INT4 = 1 的 `CMD_PUSH` 是 0x20026。
- 需要 INT4 的結果時，由軟體處理 INT8 輸出（1.2 節）。

### 17.6 W4 的切塊與打包

- A 是 INT8，切法和 17.1 節相同，沿 K 方向每 `DIM` 切成一塊，不必打包。
- B 沿 K 方向每 2 × DIM 切成一個 weight tile，不滿時補 0。打包 weight tile 的第 k 列第 j 欄 byte 時，lo 是這一塊的 B[k][j]，hi 是 B[DIM+k][j]，算式和 17.5 節相同。
- A 的偶數塊用 WHI = 0，奇數塊用 WHI = 1，塊由 0 編號。每個 weight tile 只有第一個 MATMUL 用 WLOAD = 1；同一個 tile 的其他 MATMUL，包括換成 WHI = 1 的，都用 WLOAD = 0。
- 計算同一組輸出列時，A 只有第 0 塊用 ACCUM = 0，其他每一塊都用 ACCUM = 1，包括用同一個 weight tile 換成 WHI = 1 的。迴圈順序和 17.1 節相同，K 的每一塊是指 A 的每一塊。
- LOAD 與 STORE 的寫法不變。只有 MATMUL 的 `CMD_PUSH` 要把 `W4` 設成 1。
- INT4 模式與 W4 模式的打包不同，不能共用同一份打包好的 weight。
- 例子：DIM = 16、K = 40 時，A 切成 3 塊，B 切成 2 個 weight tiles；第 2 個 tile 只用 WHI = 0。INT8 模式時要載入 3 個 weight tiles。
- 說明：weight 的儲存量與載入次數約是 INT8 模式的一半，乘加次數和 INT8 模式相同。只有載入 weight 是瓶頸時會變快，例如 M 很小的矩陣。

## Appendix A Sources of numbers 數字的出處

路徑相對於這個 repo 的根目錄。**設計選擇**是這份規格自己決定的值，沒有量測依據。**公式**可以由本文重算。

Table A-1. Decisions and measured values 決策與已有的依據

| 數字 | 性質 | 出處或理由 |
|---|---|---|
| DIM = 16、64 | 專案決策 | `project-plan.md` D18、D25 |
| weight 固定在陣列內（weight-stationary，WS） | 專案決策 | `npu-core/project-plan.md` 第 2 節；`arch-explore/arch-params/arch_spec.csv` 的 `dataflow` 是 WS |
| scratchpad 用單一 port 的 SRAM（single-port） | 專案決策 | `project-plan.md` D24 |
| 指令佇列 12 個 entries，由接受到依序釋放都佔用 | 專案決策 | `project-plan.md` D19、D26 |
| scale 只有 2 的 −SHIFT 次方，SHIFT 0 到 31，四捨六入五取偶 | 專案決策 | `project-plan.md` D26 |
| DIM = 64 的容量 512 與 256 KiB | 模型結果 | `arch-explore/arch-params/arch_spec.csv` 的 `spad_kib_per_array`、`acc_kib_per_array` |
| DIM = 16 的容量 32 與 16 KiB | 等比例縮小 | `arch-explore/rtl-multi/ArchExploreMultiConfigs.scala` 的 `sp_capacity`、`acc_capacity` |
| 4 個與 2 個 bank | 和 Gemmini 相同 | `project-plan.md` 3.6 節「RTL 設定」 |
| MATMUL 最多 `DIM` 列 | 和 Gemmini 相同 | `arch_spec.csv` 的 `max_rows_per_command` |
| `SUM_W`，DIM = 64 是 22 bits | 公式 | `arch_spec.csv` 的 `pe_accumulator_bits` |
| 間隔 DIM 與 max(ROWS, 4) | Gemmini RTL | `project-plan.md` 3.5 節「模型哪些時間會變」 |
| 走過陣列 2 × DIM − 2 + ROWS | 公式，和 RTL 相符 | `arch-explore/rtl-scale/README.md` 的 MatMul 量測說明、`matmul_first_load.csv` |
| A 與 weight 都可以是 INT4，由 `CMD_PUSH` 的 `INT4` 選擇 | 專案決策 | `npu-core/project-plan.md` 第 6 節 |
| INT8 的 A 可以搭配 INT4 weight，由 `CMD_PUSH` 的 `W4` 選擇；每個 PE 每個 cycle 做一次乘加 | 專案決策 | `npu-core/project-plan.md` 第 7 節 |
| scratchpad 接受命令的定義；`IDLE` 不讀 weight | 專案決策 | `npu-core/project-plan.md` 第 6 節 |
| 1000 MHz | 假設值，沒有合成過 | `arch_spec.csv` 的 `clock_ghz` |

Table A-2. Design choices 設計選擇

| 數字或規則 | 理由 |
|---|---|
| DIM 也允許 4 | 只有 16 個 PE，驗證與 EDA flow 檢查比較快 |
| INT32 累加 wrap | 不需要飽和電路；INT8 模式 K ≤ 131071、INT4 模式 K ≤ 33554431、W4 模式 K ≤ 2097151 時不會發生 |
| accumulator 用 1R1W SRAM | 累加每個 cycle 要讀一列並且寫一列 |
| tr2a、tr2b 的 6；tr3 的 14 | 指令 issue，以及 PE 陣列的 pipeline 與 accumulator read-modify-write 的固定延遲，不隨 DIM 變大 |
| tr1 的 8；tr4 的 12；tr7 的 2 | issue、SRAM 讀取、requantization 與輸出的固定延遲，含餘裕 |
| 每個 beat `DIM` bytes | scratchpad 每個 cycle 只能寫一列 |
| INT4 時一個 byte 放兩個元素，編號小的在低 4 bits | 介面、記憶體與相依性都不必改；順序和 little-endian 一致 |
| `INT4`、`W4`、`WHI` 由每個 MATMUL 決定，PE 存原始的 byte | 預先載入 weight 時不必知道是 INT8 或 INT4；三種模式可以 back-to-back |
| 只有 A 與 weight 都是 INT4 時，才做兩次乘加 | 一個 PE 每個 cycle 只有一個 byte 的 A 與一個 byte 的 weight，兩個都是 INT4 才能做兩次乘加 |
| W4 模式的一個 byte 放相隔 `DIM` 列的兩個元素 | A 的排列和 INT8 模式相同；同一個 weight tile 用 `WHI` 選另一半就能接著計算，不必重新載入 |
| 位址與 ROWS 欄位 16 bits | 足以表示 DIM = 64 的 8192 列 |
| 位址區塊 4096 bytes、`paddr_i` 12 bits | 常見的 APB 區塊大小 |
| 不存在的位址讀到 0、不報錯 | 電路簡單；代價是軟體寫錯位址時匯流排不會報錯 |
| rst1 的 4 cycles、rst2 的 4 個上升緣 | 內部用 2 級同步器，留一倍餘裕 |
| rst3 的第 5 個上升緣 | 2 級同步器用 2 個上升緣，deassert 太接近上升緣時多 1 個，`s_axis_tready_o` 的輸出暫存器再 1 個，共 4 個 |
| 輸入緩衝 2 個 entries | valid 與 ready 都用暫存器輸出時，每個 cycle 接收一個 beat 至少要 2 個 entries |
| 單元內多放 1 個或 2 個指令 | 前一個指令結束時，下一個可以馬上開始 |
| 讀取優先於 LOAD 寫入 | 陣列開始計算之後不會 stall，tr5 才成立 |
| 依序 issue、依序釋放 | 控制簡單；最舊的指令 stall 時，`FREE` 只由指令被接受的順序決定，可以和參考模型比對 |
| 出錯時不記錄是哪一個指令 | 不加硬體；軟體的做法見 17.2 節 |
| 建議每個 LOAD 最多約 8 × DIM 列 | LOAD 太長時，後面已經完成的 MATMUL 會一直佔用佇列。只是建議值 |
| 輸出約 5 cycles，緩衝 5 個 entries 以上 | 由讀 accumulator 到輸出的 5 cycles 是估計值。輸出 stall 時，緩衝需要存得下這段時間內讀出的列 |
| 亂數測試至少 32 個 seed | 驗證的份量，沒有量測依據 |
| 測 40 個 MATMUL，ROWS = 4 與 13 | 40 個遠多於佇列的 12 個 entries。DIM = 64 時，ROWS = 4 會讓陣列等佇列，13 大約是不必等的最小列數（估計值） |

Copyright (c) 2026 Arvinsa. Released under the MIT License. Arvinsa 的名稱與 logo 不在這個授權的範圍內。
