# P4d：加了指令數上限的 ONNXim，可不可以用來比較架構

設計、通過條件與判斷規則在 [`project-plan.md`](../../project-plan.md) §3.4，條件沒有因為結果而放寬。檔案格式見 [`docs/data-structures.md`](../../docs/data-structures.md) §7。

## 結論

**狀態（2026-12-26）：第二次檢驗的預測已固定，還沒有量 RTL。模型目前還不可以用來掃描。**

1. **第一次檢驗：12 點有 3 點沒過（FAIL）。** 先固定預測再量 RTL，沒過的 3 點都是模型低估，13%～19%，門檻是 5%。
2. **原因：模型少算了換 weight 時佔用的時間。** 一塊 weight 的最後一個運算指令，會同時把下一塊 weight 送進陣列。RTL 這時固定送滿 D 列（D 是陣列邊長），模型只算這個指令自己的像素數。
3. **修正後，看過的資料全部符合。** 卷積 60 點誤差 -2.7%～0%，64x64 換 128x128 的加速比誤差最大 +2.3%；56 點有 RTL 減公式的差距可看，其中 37 點剛好都是 5 cycles。
   修正是看過這 12 點才做的，所以這些 PASS **只能當校正，不能當成檢驗通過**。
4. **第二次檢驗用 12 個沒量過的案例，共 24 點。** 預測寫在 `holdout2_predictions.csv`；要先 commit 並 push，才量 RTL。24 點都在 5% 以內才可以掃描。
5. **attention 的疑點已查清楚：4 個 64x64 和 1 個 128x128 幾乎一樣慢，主要是 ONNXim 的寫法造成的等待。** 已拿掉有程式依據的三種等待，4 個 64x64 的 attention 時間在 batch 32（context 1024）少了 54%，1 個 128x128 少了 21%。attention 沒有 RTL 可以對照。
6. 還沒有任何架構結論：Q 要多少、一個指令算幾列、1 個 128x128 或 4 個 64x64，都要等掃描。

Q 是 tag queue 的筆數。tag queue 記錄陣列裡還沒算完的運算指令；Gemmini 是 6 筆，實際最多同時 5 個。

## 依據

| 檢查 | 結果 | 條件 |
|---|---|---|
| 新設定不寫時，和 P4b、P5a 的結果相同 | PASS，218/218 完全相同 | 完全相同 |
| 卷積，P5a 的 44 點 | PASS，-1.94%～-0.01%；加速比 +0.12%～+1.04% | 5% |
| 1x1 改成一長列，4 點 | PASS，-1.34%～-0.36% | 5% |
| 矩陣乘法 36 點 | PASS，和沒有上限時相同；-5.50%～-0.05% | 誤差 10%、加速比 5% |
| prefill 512 tokens（L4）對照 P4b | PASS，差 0.010% | 0.5% |
| 4 個 64x64 各算一個卷積，11 個案例 | PASS，每個陣列都和 1 個 64x64 的公式相同 | 完全相同（不是 RTL） |
| **新案例，第一次檢驗，12 點** | **FAIL，9/12** | 5% |
| 同樣 12 點，用修正後的模型重算 | 12/12 在門檻內，-2.70%～-0.18%；已看過，不算檢驗 | — |
| attention 的 softmax 乘 V，不必等資料時，8 個陣列各算一個 KV head | PASS，和公式相同（64、128；合併 head 與不合併） | 完全相同（不是 RTL） |
| 第二次檢驗的 RTL 功能測試與 negative test，cycle 數遮掉 | 52/52 符合預期 | 逐元素比對；植入的錯誤都要抓到 |
| **第二次檢驗，24 點** | **預測已固定，還沒有量** | 5% |
| negative test | 58/58 符合預期 | 植入的錯誤都要抓到，對照組都要 PASS |

誤差是「模型 ÷ RTL - 1」，負的表示模型低估。

### 第一次檢驗（2026-12-26）

| 案例 | 陣列 | 每塊 weight 幾個指令 | RTL | 當時的預測 | 修正後重算 |
|---|---|---|---|---|---|
| `p4d_3x3_w20` | 64 | 16 | 37,018 | -0.18% | -0.18% |
| | 128 | 16 | 17,616 | -0.37% | -0.37% |
| `p4d_3x3s2_w10` | 64 | 10 | 24,122 | **-16.54%** | -0.65% |
| | 128 | 10 | 12,081 | **-18.95%** | -2.34% |
| `p4d_5x5_w40` | 64 | 12 | 25,462 | -0.32% | -0.32% |
| | 128 | 12 | 11,884 | -1.22% | -1.22% |
| `p4d_3x3_w65` | 64 | 28 | 18,428 | -0.36% | -0.36% |
| | 128 | 14 | 6,302 | -2.06% | -2.06% |
| `p4d_1x1_4x1` | 64 | 4 | 15,336 | -2.45% | -0.37% |
| | 128 | 4 | 7,735 | -2.25% | -0.74% |
| `p4d_1x1_w40` | 64 | 10 | 13,809 | -0.43% | -0.43% |
| | 128 | 10 | 5,825 | **-13.27%**，加速比 +14.80% | -2.70% |

- RTL 每點量兩遍，cycle 數相同，結果逐元素比對都 PASS。
- 預測檔與 SHA-256 保留原樣。`holdout.py report` 會重現當時的 FAIL；negative test 會用修正前的模型重新產生同樣的 12 個預測。
- 限制：預測在量測之前沒有先 commit，時間先後只有本機檔案時間可以證明。

### 原因與修正

- RTL 的依據：`ExecuteController.scala` 的 `total_rows` 只有在沒有同時載入 weight 時才縮短成像素數，否則是 D 列。`MeshWithDelays.scala` 在最後一列（`last_fire`）離開陣列後，才讓出 tag queue 的位置。
- 修正：一塊 weight 的最後一個指令佔用 2D + 1 + max(像素數, D) cycles；其他指令仍是 2D + 1 + max(像素數, 4)。
- 為什麼原本的 44 點沒發現：同時最多 5 個指令，所以每塊 weight 的指令數是 5 的倍數時，漏算最明顯（公式上，剛好 5 個時最多低估約 32%）。指令很短、除以 5 餘 4 時也會累積，但最多只少算約 2%。其他情況（除以 5 餘 1～3）不受影響。44 點沒有 5 的倍數，餘 4 的案例只差幾十到一百多 cycles，都在門檻內。
- **對已發表結論的影響很小（只用公式算）：** P5a 整個 ResNet-50 的時間最多變 0.1%，因為各層的輸出是 56、28、14、7 列，都不是 5 的倍數。§3.4 各設定用搜尋選到的切塊也最多變 0.1%。

### 多陣列的檢查

原本的多陣列檢查只有時間下限，算得太慢時抓不到：讓 4 個陣列共用一個 tag queue，總時間最多變成 3 倍，檢查仍然 PASS。
現在 `calibrate.py` 讓 4 個 64x64 各算一個卷積，每個陣列的 cycles 都要和 1 個 64x64 完全相同；共用 tag queue 的錯誤已加進 negative test，抓得到。

### 第二次檢驗：已固定的預測（2026-12-26 04:58）

案例與理由見 §3.4。單位是只算運算的 cycles；RTL 欄等量測後才填。

| 案例 | 64x64 | 128x128 | 預測的加速比 | RTL |
|---|---|---|---|---|
| `p4d2_1x1_5x28` | 12,504 | 6,312 | 1.98 | 未量 |
| `p4d2_3x3_5x14` | 27,874 | 13,942 | 2.00 | 未量 |
| `p4d2_3x3s2_10x24` | 25,044 | 12,120 | 2.07 | 未量 |
| `p4d2_5x5_15x9` | 23,507 | 13,812 | 1.70 | 未量 |
| `p4d2_1x1_4x6` | 15,437 | 7,722 | 2.00 | 未量 |
| `p4d2_3x3_13x18` | 28,923 | 13,814 | 2.09 | 未量 |
| `p4d2_rand1` | 26,581 | 10,934 | 2.43 | 未量 |
| `p4d2_rand2` | 47,982 | 23,257 | 2.06 | 未量 |
| `p4d2_rand3` | 29,223 | 28,064 | 1.04 | 未量 |
| `p4d2_rand4` | 20,250 | 11,791 | 1.72 | 未量 |
| `p4d2_rand5` | 9,839 | 9,603 | 1.02 | 未量 |
| `p4d2_rand6` | 30,360 | 27,248 | 1.11 | 未量 |

固定當時的 SHA-256。量測完成前，這些檔案都不可以再改：

| 檔案 | SHA-256 |
|---|---|
| `holdout2_predictions.csv` | `561a3104dcd8a71bbedc2b855fce7a9a2940e998060ae5e990b21818cf899086` |
| `patches/tag-queue-loopconv.patch` | `c8b7a907212d6e93dca7b41d00bfa4f8a255ab42507753da74d9c9b4dccc9db9` |
| `p4d.py` | `fb060d9534b684e993155832c29ca28dfb6e82412716a68a5f1fffab6db86977` |
| `holdout.py` | `ec56c1a21f081ec0f61edadc2defc6ff1b20fa09d8cb8678b457f790abc3abc5` |
| Simulator（`variants/base`，重編後可能不同） | `6048b3c003381e55fb22a2d6f62c1e148181bc9f06993318aa77e601aabcf8ca` |

- **寫預測前修了一個檢查。** 第一次執行 `predict 2` 時，`p4d2_rand3`、`p4d2_rand5` 沒通過寫入量檢查，所以沒有寫出預測。錯在手算式：它假設輸出 channel 是 32 的倍數，這兩個案例是 48。現在照 ONNXim 寫出指令的分段逐一數位址，仍要求完全相同；其他案例的期望值不變，cycle 數也不受影響。改完後重跑全部校正與 negative test 才寫預測。

#### 量測前要確認

`measure 2` 只檢查預測檔有沒有 commit、patch 有沒有改過。`p4d.py`、patch 漏了 commit，或還沒有 push，它都不會停止，所以下面 4 項要先做：

1. 預測、patch、程式、校正結果與文件放在**同一個 commit** 並 push。只有預測、沒有產生它的模型，別人就無法重算。
2. `git status --porcelain` 沒有輸出；`git fetch` 之後，`git rev-parse HEAD origin/main` 印出的兩行相同。
3. 在 `arch-explore/arch-params/` 執行 `shasum -a 256 holdout2_predictions.csv patches/tag-queue-loopconv.patch p4d.py holdout.py`，結果和上表相同。
4. 再跑一次 `holdout.py predict 2`，要印出「和已固定的預測相同」。

功能測試的 log（`.work/p4d/rtl/logs/functional/` 的 `p4d2_*`）已遮掉案例的 cycle 數，但結尾還有 Verilator 印的總模擬時間與執行秒數。它們包含載入與程式啟動，不是案例的 cycle 數，仍可能是線索，所以**預測 push 之前不要打開這些 log**。
獨立複查時有人看到 `p4d2_rand5` 在 64x64 的執行秒數（約 25 秒），那時預測已固定，也沒有拿來推算。下次做同類檢驗時，這兩行也要遮掉。

### attention 的等待

context 1024、Q = 6、合併 head、大容量、內建切塊；不是 §3.4 的掃描點。單位是千 cycles。

| | 1 個 128x128 | 4 個 64x64 | 時間比（4 個 ÷ 1 個） |
|---|---|---|---|
| attention，batch 1：修改前 → 後 | 20.8 → 17.3 | 22.2 → 18.0 | 1.07 → 1.04 |
| attention，batch 32：修改前 → 後 | 666.9 → 525.2 | 713.7 → 327.2 | 1.07 → 0.62 |
| 整層，batch 32：修改前 → 後 | 2,400 → 2,259 | 2,109 → 1,710 | 0.88 → 0.76 |
| attention，batch 32：修改後，但不同序列不重疊 | 554.6 | 576.8 | 1.04 |
| 整層，batch 32：修改後，但不同序列不重疊 | 2,288 | 1,959 | 0.86 |
| attention，prefill 384 tokens：修改前 → 後 | 345.0 → 345.3 | 213.7 → 214.2 | 0.62 → 0.62 |

| 等待 | 依據 | 處理 |
|---|---|---|
| softmax 乘 V 的結果寫回輸入的同一個位址，每塊 weight 都要等前一塊算完 | `Attention.cc` 的來源與目的都是 `sram_l_ofs`；同一個模擬器的 `GemmWS.cc` 用不同位址。Gemmini 的輸入在 scratchpad、輸出在 accumulator 累加（`LoopMatmul.scala` 427、440 行） | 已改：只在第一塊 weight 檢查 softmax 是否算完 |
| 上一項改掉後，較早的一塊 attention 會被較晚的一塊卡住，prefill 變慢 | `Core.cc` 的 `tile_rr` 會一直選上次送過指令的那一塊；Gemmini 先送較早的迴圈（`LoopMatmul.scala` 1159 行）。不改時 L4 和 P4b 差 0.72%，超過 0.5% | 已改：先選較早的一塊 |
| 前一個序列的 attention 全部算完，才開始下一個序列 | `Scheduler.cc` 要等前一個 op 完成；但各序列只讀自己的 q、k、v（`LanguageModel.cc`），彼此無關 | 已改：前一個序列的工作都分出去後就開始下一個 |
| 4 個陣列同時讀的 KV head 落在 HBM2 同一個 bank | context 1024 時每個 head 相隔 128 KB，由位址對應推算，bank 每 256 KB 重複一次。真的硬體也會有 | **沒有改**：這是 KV 怎麼擺放的選擇，不是模擬器的錯。錯開位址的試驗中，batch 32 只再快約 4% |

- 三項修改都只在有設 `tag_queue_entries` 或 `merge_rows` 時生效，P4b、P5a 的 218 個結果不變；每一項都有 negative test。
- 第三項假設軟體不在序列之間等待。Gemmini 的 `tiled_matmul` 函式庫每次呼叫結束都會等（`gemmini.h` 的 `gemmini_fence()`），所以要自己寫軟體才做得到。它對 4 個 64x64 的好處遠大於 1 個 128x128：不重疊時，4 個 64x64 的 attention 反而慢 4%。
  **陣列切法的結論要註明這個前提**；掃描時另外跑不重疊的對照（§3.4 的 S1～S8），兩種結果並列。

### ResNet-50 的搜尋切塊

搜尋現在用同一個受限公式估運算時間，不再讓「一個指令一列」的設定吃虧。只用公式算 53 層卷積的運算時間（千 cycles），沒有跑端到端：

| 點 | 改之前 | 現在 | 點 | 改之前 | 現在 |
|---|---|---|---|---|---|
| R1 | 1,033 | 867 | R8 | 1,841 | 1,812 |
| R2 | 1,020 | 819 | R9 | 1,231 | 1,205 |
| R3 | 654 | 585 | R10 | 683 | 463 |
| R4 | 555 | 537 | R11 | 329 | 307 |
| R5 | 551 | 537 | R12 | 523 | 494 |
| R6、R7 | 508 | 492 | R13 | 338 | 324 |

- R2～R7 共用同一組切塊。改用自己的最佳切塊最多只快 0.21%，沒有超過 1%，所以不必多跑。
- 成本完全相同時選搬運量較少的切塊。這條 §3.4 沒有寫；R2 的讀取量不加時是 44.79 MB，加了是 43.40 MB，運算時間相同。
- 讀取量大多減少，只有 R12 多 1.8%，端到端是否真的變快還沒有驗證。各層最忙的陣列最多是平均的 1.145 倍（R13），門檻是 1.15。

## 限制

- 第一次檢驗沒過的 3 點修正後仍差 94～222 cycles（T1 的 0.4%～1.8%），來源不明。
- 多陣列、attention 的指令切法與 HBM2 端到端都沒有 RTL 可以對照。attention 的三項修改依據是讀程式與 RTL 原始碼，不是量測。一個指令算多列、Q 不是 6 時也沒有，因為這個階段不改 Gemmini。
- 陣列因為等資料而閒置後再載入 weight 時，RTL 會多佔一個位置（`ExecuteController.scala` 先單獨算完前一個，再單獨載入 weight），模型沒有算。陣列還沒清空、但下一塊 weight 晚到時，RTL 另外要多花約 D + 15 cycles，模型也沒有算。
  把這兩項都加進試驗版，整體時間只變 -1.0%～+0.5%（context 1024 的整層、L4、P4b 的 ResNet-50 四點），所以不改。R1～R13 沒有試過；用公式推估，多佔的位置最多約 2.3%，平均低於 0.2%。
- KV head 落在同一個 bank 的影響隨 context 改變。§3.4 的 context 是 2049，由位址推算 4 個 head 都在同一個 bank，會比上表的 1024 嚴重；影響多大沒有量，對 4 個 64x64 不利。
- attention 的 softmax 乘 V 沒有另外算輸出要佔的 accumulator。decode 只有幾 KB，prefill 較多；和 P4b「每個 score 只算 1 byte」是同一類限制。
- 16 筆的運算指令佇列沒有模擬，Q 約 14 以上時它可能先滿（推測，見 §3.4）。
- **查 attention 時看到了接近掃描點 O1、O2 的結果。** 有幾次試跑用了 context 2049、batch 1、1 個 token，和 O1、O2 的 attention 部分相近（切塊與存放方式不同）。發現後改用其他 context，修改的依據沒有用到這些數字。O1、O2 本來就只列出、不參與選擇，報告時要註明不是盲測。

## 掃描前還要處理

1. **量第二次檢驗的 RTL**（預測 commit 並 push 之後）。
2. **寫 `sweep.py`、`check.py`。** 除了原本的 34 點，還要跑 §3.4 在掃描前補的 12 個對照點：
   - U1～U4：沒有上限的 LLM。§3.4 原本沿用 P4b 的結果，但它們仍包含上面拿掉的等待，直接比會把模型的差別當成硬體的差別。做法是把 Q 設成 1000：卷積 11 個案例 x 2 種陣列都和不限完全相同；合併 head 的 attention 也和不限完全相同（1 個 64x64，context 1024 的 batch 32 與 prefill 384 tokens）。
   - S1～S8：不同序列的 attention 不重疊。

## 使用方式

```sh
arch-explore/arch-params/setup.sh                       # 建 ONNXim 副本與四個 Simulator；重編約 4 分鐘，機器忙碌時量到 17 分鐘
cd arch-explore/arch-params
PY=../../.work/p4d/onnxim/venv/bin/python
$PY p4d.py selftest             # 只算公式，約 1 分鐘
$PY calibrate.py                # 校正，寫 unchanged.csv、calibration.csv；第一次約 3 分鐘
$PY calibrate.py --check        # 不寫檔，確認 CSV 和由 log 重算的相同
$PY run_negative.py             # negative test；第一次約 11 分鐘，之後約 10 秒
$PY holdout.py report           # 重現第一次檢驗的判斷（FAIL，結束碼 1）
$PY holdout.py selftest         # 測試 holdout.py 本身
# 第二次檢驗，依序：
$PY holdout.py functional 2     # RTL 功能測試與 negative test，cycle 數遮掉
$PY holdout.py predict 2        # 已執行；再跑一次只會確認重算相同。預測要先 commit 並 push
$PY holdout.py measure 2        # 量 RTL；預測檔沒有 commit，或 commit 之後改過，就停止
```

`holdout.py` 的量測與 `selftest` 需要 P5a 的 RTL 模擬器與 log（`.work/gemmini/`、`.work/p5a/`）。第二次檢驗用另一組檔名（`holdout2_*`），不會覆蓋第一次的檔案。

| 檔案 | 內容 |
|---|---|
| `p4d.py` | 共用函式：設定、手算的期望值、多陣列的切塊與檢查 |
| `calibrate.py`、`calibration.csv`、`unchanged.csv` | 校正 |
| `holdout.py`、`holdout_predictions.csv`、`.sha256`、`holdout_measurements.csv` | 兩次檢驗的程式；第一次的預測與 RTL 量測 |
| `holdout2_predictions.csv`、`.sha256` | 第二次檢驗固定的預測，還沒有量測 |
| `run_negative.py`、`negative_tests.csv` | negative test |
| `patches/` | 對 ONNXim 的修改（指令數上限、LoopConv 指令順序、attention 的等待）；`negative/` 是植入的錯誤 |
