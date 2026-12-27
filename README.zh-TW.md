# open-npu

[English](README.md) | 繁體中文

動手研究開源 NPU：盤點現有專案、用虛擬平台在其中一顆上跑影像辨識，再拿真正的 RTL 檢驗 cycle 估算工具準不準。

| 部分 | 內容 | 狀態 |
|---|---|---|
| [`docs/survey/`](docs/survey/) | 盤點 157 個開源 NPU 專案的優缺點、授權與適用場景，其中 28 個有詳細說明 | 完成 |
| [`vp/`](vp/) | 虛擬平台：Arm Cortex-A53（QEMU）＋ Google Coral NPU（指令集模擬器），以 qbox 在 SystemC/TLM-2.0 中連接，用 ResNet-8 辨識 CIFAR-10 影像 | 完成 |
| [`arch-explore/`](arch-explore/) | 用 16×16～128×128 的 Gemmini RTL，檢驗 SCALE-Sim、公式與 ONNXim 的 cycle 估算 | RTL 對照、頻寬估算、HBM2 模擬、大陣列的 RTL 對照與架構參數比較完成；接著決定 RTL 怎麼做 |

## 盤點報告

下載 [HTML 報告](docs/survey/2026-12-24_open_source_npu_survey.html)後用瀏覽器開啟。報告是單一檔案，內容是 2026-12-24 的快照。盤點時沒有編譯或模擬任何 RTL。

## 影像辨識 demo

```sh
QBOX_DIR=/path/to/qbox vp/run_demo.sh         # 10 張影像，編譯完成後約 10 秒
QBOX_DIR=/path/to/qbox vp/run_regression.sh   # regression test，約 1.5 分鐘
vp/run_demo.sh ~/cat.jpg=cat                  # 用自己的圖
```

A53 韌體把影像載入 NPU，NPU 執行編譯好的 RISC-V 程式，完成後發中斷，A53 再讀回結果。

**結果：** regression test 14 項全部 PASS（含 `--full` 的元件測試）。CIFAR-10 test set 前 100 張影像的輸出，每個 byte 都和 TensorFlow Lite Micro 的參考值相同，其中 88 張辨識正確。10 張影像的 demo 答對 9 張是正常結果。

**需要的環境**

- macOS 15 以上、Apple Silicon，不支援其他系統。
- Xcode Command Line Tools、`cmake`、`ninja`、`aarch64-elf-gcc`、`timeout`，以及產生參考值用的 Python 3.11～3.13。
- 已編譯好的 [qbox](https://github.com/qualcomm/qbox)，放在 `../qbox` 或用 `QBOX_DIR` 指定。我們測試的是 v7.3.0 加上本機修改；沒有測過未修改的上游版本。
- 第一次執行約下載 1 GB、占用 4.6 GB，全部放在 `.work/`。

**這是功能模型，不是 RTL。** 畫面上的 `cycles` 是指令數，不能用來推論真實 Coral NPU 的速度。memory map、測試項目與限制請看 [`vp/README.md`](vp/README.md)。

## 架構探討

要回答的問題：比較不同陣列大小時，SCALE-Sim 的估算可以信到什麼程度？我們先固定估算，再用 Gemmini RTL（Verilator）量同一組矩陣乘法。每個 RTL 數字都通過逐元素的結果比對。

| 矩陣（M×K×N），weight-stationary，由 16×16 換成 32×32 的加速比 | RTL | SCALE-Sim |
|---|---|---|
| 128×128×128，只算運算 | 3.81 倍 | 3.14 倍 |
| 128×128×128，端到端，資料從 DRAM 來 | 1.24 倍 | 1.77 倍 |
| 1×256×256（類似 LLM decode 一個 token），只算運算 | 1.94 倍 | 1.98 倍 |
| 1×256×256，端到端，資料從 DRAM 來 | 0.85 倍（變慢） | 1.43 倍 |

- **SCALE-Sim 的原始數字不能直接拿來比較陣列大小。** 13 個案例中，運算時間的加速比只有 5 個誤差在 10% 以內；端到端有 3 個連方向都錯。加速比接近也不代表準：1×256×256 的運算時間，兩個陣列都被高估成 RTL 的 2.8～2.9 倍，只是互相抵銷。
- **運算時間的差異可以修正。** Gemmini 會把載入下一塊 weight 和計算目前這塊重疊，SCALE-Sim 不會。加上重疊的公式，在 26 個主實驗點的誤差不超過 8 cycles；另外 12 個先寫預測再量的點不超過 4 cycles。
- **端到端的好處取決於資料搬運。** 這裡的 memory bus 只有 8 bytes/cycle（500 MHz 時 4 GB/s），32×32 主要卡在搬運。1×256×256 變慢是因為 Gemmini 的一個 DMA 設定讓 32×32 一次只能處理一個載入指令；兩邊設成相同後，速度一樣。

**記憶體頻寬（公式估算，假設 1 GHz、INT8）：** Llama 3 8B 的 decode 在 batch 1 時，每個 cycle 需要的 bytes 約等於陣列邊長：16×16 要 16 GB/s，128×128 要 127 GB/s。所以一個 HBM2 stack（尖峰 256 GB/s）夠一個 128×128 陣列使用，但瓶頸變成把 weight 載入陣列的速度：陣列每加大一級，PE 變 4 倍，decode 只快約 2 倍。詳見 [`arch-explore/bandwidth/README.md`](arch-explore/bandwidth/README.md)。

**HBM2 模擬：** ONNXim 修正兩個地方後，已通過同一份 RTL 的校正：第一次載入 weight 的時間（依 16×16、32×32 的 RTL 設定，後來在 64×64、128×128 也得到證實），以及卷積的記憶體位址。Llama 3 8B 與 ResNet-50（INT8，假設 1 GHz）都已經用 HBM2 模擬過，並和公式估算比較。

- decode 每加大一級陣列快約 2 倍，和估算相同：batch 1 從 16×16 到 128×128 是每秒 2.1、4.2、8.3、16.5 個 token。
- 一個 HBM2 stack 夠一個 128×128 陣列使用：加第二個 stack 並把 DMA 加寬一倍，LLM 快不到 3%，ResNet-50 快 4%～10%。
- accumulator 512 KiB 就夠，和 1 MiB 相差 2.3% 以內。256 KiB 用 ONNXim 內建的切塊方式時，512 tokens 的 prefill 慢 17%，換切塊方式就恢復，所以不能當成需要第二個 stack 的證據。
- DMA 只有 16 bytes/cycle 時，加大陣列對 decode 沒有好處，和估算相同；prefill 到 64×64 都還會變快。
- 公式低估了 prefill：沒有算 softmax，而且假設晶片內的資料重複利用得比 ONNXim 的切塊好。
- ResNet-50 由 64×64 換成 128×128 快多少，取決於硬體怎麼算卷積：kernel 的每個位置各載入一次 weight 時只快 1.5 倍，把 kernel 攤平填滿陣列時快 2.3 倍（公式估算是 2.4～2.7 倍）。兩個數字都不適用於 Gemmini 自己的卷積單元，見下面的 RTL 對照。
- 兩種模型在 128×128 都建議用 256 bytes/cycle 的 DMA：只有 128 時，batch 32 的 decode 慢 14%，ResNet-50 最多慢 12%。
- scratchpad 1 MiB 用 ONNXim 內建的切塊方式就夠，只有 2048 tokens 的 prefill 要換切塊方式。256 KiB 用內建方式要 1.7～2.8 倍的時間；換切塊方式並把 weight 連續存放，是 1.00～1.11 倍。所以這些模擬不能證明硬體至少需要 1 MiB；ONNXim 沒有模擬 scratchpad bank 衝突，也不能證明 256 KiB 就夠。

decode 的絕對時間偏樂觀，prefill 兩個方向的誤差都有。詳見 [`arch-explore/onnxim/README.md`](arch-explore/onnxim/README.md)。

**64×64 與 128×128 的 RTL 對照（只算運算）：** 用沒有修改過的 Gemmini RTL，從 16×16 量到 128×128。預測與通過條件都在量測之前固定。

- **矩陣乘法：估算是對的。** 64×64 與 128×128 的公式誤差在 3.6% 以內，ONNXim 在 1.9% 以內，所以 LLM 結論中運算的部分成立。16×16、32×32 有 3 個很小的案例超過 5%，固定多算 8 cycles，量測前就知道。
- **卷積：原本對 Gemmini 的推估在大陣列是錯的。** 44 個點有 17 個超過 10%，最多低估 61%。Gemmini 的陣列內同時只能進行約 5 個運算指令，而卷積單元一個指令只算一列輸出，所以影像窄時，大陣列有很多時間空著。加入這個上限的公式也是在量測前固定的，44 個點的誤差都在 2% 以內。
- **Gemmini 做 ResNet-50，只算運算：** 1 GHz 時 128×128 一張約 0.88 ms，不是 0.57 ms；比 64×64 約快 2.09 倍，不是 2.44 倍。這是照 Gemmini 自己的 ResNet-50 程式計算：它把 stride 1 的 1×1 層當成矩陣乘法，不受這個上限影響。如果卷積全部交給卷積單元，是 1.06 ms、1.96 倍。這些都是用 RTL 對照過的公式逐層相加，沒有用 RTL 跑過整個模型。
- **這是 Gemmini 現有設計的限制，不是 128×128 陣列本身的限制。** 有兩種 1×1 的層，把影像排成一長列後（效果和當成矩陣乘法相同），同一份 RTL 在 128×128 就快 2.8～3.0 倍。3×3 的層與一個 stride 2 的 1×1 層仍受影響。怎麼解決見下面的架構參數比較。

詳見 [`arch-explore/rtl-scale/README.md`](arch-explore/rtl-scale/README.md)。

**架構參數比較（HBM2 模擬，沒有這個架構的 RTL）：** 把 Gemmini 的指令數上限加進 ONNXim，先用 RTL 檢驗，再比較幾種設計。第一次檢驗 12 點有 3 點沒過；找到原因並修正後，另選 24 個沒量過的點，先公開預測再量 RTL，誤差都在 3.2% 以內。

- **每個陣列每 cycle 只載入一列 weight 時（Gemmini 的做法），4 個 64×64 比 1 個 128×128 好。** PE、記憶體與頻寬的總量相同時，回答 256 個 token 的平均時間是 0.76 倍。decode 快很多，prefill 相同或較慢；ResNet-50 也較快。
- **如果 128×128 改成每 cycle 載入兩列 weight，速度就不能決定要選哪一種。** 這是先公開判斷規則，再模擬 126 個點的結果。兩邊都用 2 MiB／1 MiB 時，加寬的 128×128 快 8.3%，在 10% 門檻以內；都用 1 MiB／512 KiB 時快 22%。前提是它的 scratchpad 每 cycle 也能寫兩列，現有的 Gemmini 做不到；只能寫一列的話，同樣的規則會選 4 個 64×64。
- **我們的建議（看過結果後的判斷，不是規則得出的）：** 繼續改 Gemmini 就用 4 個 64×64，因為資料路徑應該不必改；但要寫軟體讓不同使用者的 attention 重疊執行，不寫就慢 13%～16%。用新的 RTL 產生器，就先決定 HBM2 stack 數與 DMA 寬度：和同樣加寬的 4 個 64×64 比，加寬的 128×128 在 1 個 stack 時快約 7%；2 個 stack、DMA 也加倍時，反而是 4 個 64×64 快約 22%。還沒有定案。
- **容量：** 1 個 HBM2 stack 時，scratchpad 合計 2 MiB、accumulator 合計 1 MiB。前面給 1 個 128×128 的 1 MiB／512 KiB，用在 4 個 64×64 會慢 21.9%。有 2 個 stack 時 1 MiB／512 KiB 就夠；32 個使用者一起 decode 要 11.8 GB，以每個 stack 8 GB 計算（假設值）也要 2 個。
- **指令數上限：** 4 個 64×64 把 tag queue 由 6 筆加到 12 筆就夠。讓一個指令跨多列輸出只再快 2.6%～4.1%，卻要改卷積控制單元，還沒有決定用哪一種。
- 回答很短、記憶體又小時，結果會反過來。這一段比較的時間都只有模型依據；多陣列與 attention 的單一運算後來用 RTL 對照過（見下一段）。每 cycle 載入兩列 weight 的部分，只用改過接線的 Verilog 確認過 16×16 的陣列本身。

詳見 [`arch-explore/arch-params/README.md`](arch-explore/arch-params/README.md)。

**4 個 64×64 的 RTL 對照（HBM2 模型）：** 把 4 個 64×64 的 Gemmini 放進同一個 SoC，先公開預測再量。decode、prefill、attention 的單一運算分別比模型慢 1.7%、0.9%、8.0%，都在事先寫定的 10% 以內。這是第三版設定的結果：前兩版的 decode 都沒過，先後改了資料位址，並把每個陣列同時在途的讀取上限由 128 筆加到 256 筆；通過條件一直沒有放寬。

- **前提是 decode 的資料要照特定方式放。** 4 個陣列的 weight 連續存放時，讀取回覆會在匯流排上互相擋住，decode 慢 16.3%，沒有過關；改成各陣列分用不同的記憶體通道後才通過，RTL 不必改，weight 佔的記憶體變成 1.15 倍。
- **有一項條件沒過：** 4 個陣列各自從 HBM2 讀連續存放的資料時，每 cycle 只有 53.6～57.4 bytes，至少要 57.6。
- 沒有涵蓋：整個模型在 RTL 上執行、其他 decode 形狀，以及 4 個陣列開始時間差很多的情況。

詳見 [`arch-explore/rtl-multi/README.md`](arch-explore/rtl-multi/README.md)。

**限制：** 32×32 以上，RTL 只量過運算時間，以及 64×64 的幾個單一運算（用 HBM2 模型）。整個模型的端到端時間與 softmax 都沒有對照過 RTL；RTL 的端到端數字不能套用到 HBM 等高頻寬設計。完整結果與原因見 [`arch-explore/README.md`](arch-explore/README.md)。

## 專案文件

| 文件 | 內容 |
|---|---|
| [`project-plan.md`](project-plan.md) | 目標、決策、階段、目錄結構 |
| [`status.md`](status.md) | 目前進度與下一步 |
| [`toolchain.md`](toolchain.md) | 工具與版本 |
| [`docs/data-structures.md`](docs/data-structures.md) | 各階段之間的檔案格式 |

## 授權

本專案自己寫的程式碼採用 [MIT License](LICENSE)。取自或改寫自其他專案的檔案維持原授權，標示在檔頭，例如 `vp/fw/npu/npu_resnet8.cc` 與 `vp/qbox-module/include/coralnpu_simulator.h` 是 Apache-2.0，`vp/platform/base.lua` 是 BSD-3-Clause。上游版本與授權清單見 [`vp/README.md`](vp/README.md)。
