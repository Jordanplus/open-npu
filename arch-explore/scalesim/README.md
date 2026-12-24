# SCALE-Sim 預測值（在看到任何 RTL 數字之前產生）

重建：`./run_predictions.sh --fresh`（約 30 秒；中間產物在 `.work/scalesim/runs/`）

SCALE-Sim commit `5d56644a6170931508621eafc68a1c8e641821b0`（main，2026-12-21）。以下檔名都在它的 `scalesim/` 之下。

## 矩陣怎麼對應

C(M×N) = A(M×K) × B(K×N)。SCALE-Sim 的 IFMAP = A、Filter = B、OFMAP = C。
topology 檔的欄位順序是 **M, N, K**（不是 M, K, N），見 `topology_utils.py:102-104`。

| dataflow | 固定在 PE 裡的矩陣 | 陣列的列 R 對應 | 陣列的行 C 對應 | 時間方向 |
|---|---|---|---|---|
| WS | B（Filter） | K | N | M |
| OS | C（OFMAP） | M | N | K |

出處：`compute/systolic_compute_ws.py:106-114`、`compute/systolic_compute_os.py:89-96`。

## compute cycles 怎麼算

矩陣比陣列大時切成多塊，一塊叫一個 fold。SCALE-Sim 一塊做完才開始下一塊，**完全不重疊**。

- WS：`ceil(K/R) × ceil(N/C) × (2R + C + M − 2)`
  - 載入 weight R、送入 A 的 M 列、從最上面的 PE 走到最下面 R−1、從第一行走到最後一行 C−1。
  - 出處：`systolic_compute_ws.py:246-251, 312-329`（A）、`349-396`（B）、`441-479`（C）。
  - weight 載入每塊都算滿 R 拍；最後一塊沒填滿時也一樣。
- OS：`ceil(M/R) × ceil(N/C) × (R + C + K − 2)`
  - 出處：`systolic_compute_os.py:268-298`（A）、`320-348`（B）、`370-432`（C）。
  - **結果移出陣列的時間沒有算足**。C 的寫出從第 K−1 拍開始，但最下面那列 PE 要到第 K+R−2 拍才收到最後一筆 A。
    實例（16×16，32×32×32，第一塊）：C[15][0] 在第 31 拍寫出，它需要的 A[15][31] 第 46 拍才送進陣列。
    若照順序移出，每塊大約再多 R 拍。

### 手算核對

用列數和行數不同的 4×2 陣列，M,K,N = 3,5,2，才分得出 R、C、M、K、N 有沒有放錯：

- WS：K=5 切成 2 塊。每塊：載入 B 4 拍 → A 第 3 列在第 7 拍進第一個 PE → 往下 3 拍到第 10 拍 → 往右 1 拍到第 11 拍。2 × 11 = **22**。
- OS：1 塊。A 的最後一筆在第 5 拍進第一個 PE → 往下 3 拍、往右 1 拍 → 第 **9** 拍。
- 16×16 WS，16×16×16：1 塊，16+16+15+15 = **62**。
- 16×16 OS，32×32×32：4 塊，每塊 32+15+15 = 62，共 **248**。

四個都與工具輸出相同；程式每次執行都會先核對，不符就停止。所有案例也逐一核對工具輸出等於上面的公式。

## 總 cycles（含記憶體）怎麼算

讀 `memory/` 的原始碼得到，解讀結果前要先知道：

1. A、B、C **各有一個獨立的 DRAM 介面**，每個都有完整的 `Bandwidth`（`single_layer_sim.py:264-271`）。Gemmini 的 A、B 讀取共用一條。
2. 開始計算前先把 A、B 讀進 SRAM 的一半容量，這段時間不計入 `Total Cycles`，只計入 `Total Cycles (incl. prefetch)`。CSV 用後者。
3. SRAM 分成兩半輪流使用（`active_buf_frac = 0.5`）。
4. WS 沒有累加器：K 每切一塊，部分和就整份寫到 DRAM 一次，也不讀回來。寫出量是 `M × N × ceil(K/R)`；Gemmini 在晶片內累加，只寫 M × N。**K 大於陣列邊長時，這一項會主導 total cycles**。
5. DRAM 延遲固定 1 拍（沒有開 Ramulator）。真實延遲沒有反映。

### 記憶體設定的依據（Chipyard 1.15.0，`157dd69e`，與 Gemmini RTL 使用的版本相同）

| 項目 | 值 | 出處 |
|---|---|---|
| Gemmini DMA | 128 bit = 16 B/cycle | gemmini `Configs.scala:69` |
| system bus | 128 bit | gemmini `chipyard/GemminiConfigs.scala:13` |
| L2 | 512 KiB、8-way、1 bank | inclusive-cache `Configs.scala:52-53`；rocket-chip `BankedCoherenceParams.scala:39` |
| memory bus | 8 B/cycle、1 個 channel | rocket-chip `subsystem/Configs.scala:50-51`；chipyard `AbstractConfig.scala:80` |
| 時脈 | sbus、mbus 都是 500 MHz | `AbstractConfig.scala:145,147` |
| DRAM model | DRAMSim2 DDR3，尖峰約 21 B/cycle，所以瓶頸是 memory bus | chipyard `variables.mk:301`；testchipip `dramsim2_ini/` |

SRAM：A 128 KiB、B 128 KiB（合計等於 256 KiB scratchpad，各半是假設）；C 16 kB。
SCALE-Sim 每個元素固定算 1 byte，64 KiB 的 int32 accumulator 能放 16 Ki 個元素，所以填 16。C 寫回 DRAM 也以 1 byte 計，等於 Gemmini 預設的 int8 輸出；若 RTL 寫回 int32，資料量是 4 倍。

| Bandwidth（每個介面） | 意思 |
|---|---|
| 8（**主要比較值**） | A、B 同時讀時合計 16 B/cycle = DMA 上限；只有一個矩陣在讀時等於 memory bus 上限 |
| 4 | A、B 合計 8 B/cycle：資料全部從 DRAM 來（L2 miss） |
| 16 | 直接把 DMA 寬度填進去，A、B 合計 32 B/cycle，比硬體樂觀 |
| 1024（high） | 記憶體不構成限制，130 次模擬中的這一組全部沒有 stall |

事先約定：T2 用 `bw8` 比，`bw4`～`bw16` 當作範圍，不在看到 RTL 之後改選。

## predictions.csv 欄位

| 欄位 | 內容 | 對應 |
|---|---|---|
| `scalesim_compute_cycles` | SCALE-Sim 計算時間，不含 stall | T1 |
| `scalesim_total_cycles_bw*` | 含先讀入、stall、最後寫出 | T2 |
| `scalesim_stall_cycles_bw*` | 計算期間的 stall（已含在 total 內） | |
| `scalesim_diag_bw8_no_ofmap_stall` | 診斷用：C 的 SRAM 放大到 4 MiB，從第一次讀取算到最後一個結果離開陣列，不含寫出 | 分離第 4 點的影響 |
| `scalesim_dram_words_*` | `bw8` 的 DRAM 讀寫元素數；讀取含補空位，寫出含少量行尾計數誤差 | |
| `own_overlap_steady_cycles` | **不是 SCALE-Sim**。自己推導，只算每塊 D 拍 | |
| `own_overlap_total_cycles` | **不是 SCALE-Sim**。自己推導，含頭尾 | T1 |

## 自己推導的重疊式估算

Gemmini 的 PE 有兩個暫存器，載入下一塊 weight 和計算目前這塊同時進行（`ExecuteController.scala:599-610` 的 `perform_mul_pre`）。
D 是陣列邊長，塊數 `B = ceil(M/D) × ceil(K/D) × ceil(N/D)`：

- WS：`D + (B−1)·D + r + (2D−1) + 7`；r 是最後一塊 A 的列數，至少 4（`ExecuteController.scala:301`）。
- OS：`D + B·D + D + (2D−1) + 7`；最後多一個 D 是把結果推出陣列。
- 7 = `mesh_output_delay` 1 + `spad_read_delay` 4 + `acc_latency` 2（`GemminiConfigs.scala` 預設值）。

沒有算進去：CPU 發指令與佇列的時間、scratchpad bank 衝突、OS 進入 flush 的幾拍、DMA。這是讀原始碼推導的，還沒有用 RTL 驗證。
