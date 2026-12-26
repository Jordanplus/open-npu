# 專案狀態

> 每完成一個階段、或下一步改變時更新。決策與理由在 [`project-plan.md`](project-plan.md)。

## 目前進度（2026-12-26）

| 階段 | 狀態 |
|---|---|
| P1 盤點 | **完成**：157 個專案，28 個詳細說明 |
| P2 虛擬平台 demo | **完成**：regression test 14/14 PASS（`--full`），100 張影像輸出全部與 golden 逐 byte 相同（答對 88 張） |
| P3 小陣列校正 | **完成**：RTL 量測 26/26 PASS，加測 90/90 PASS；獨立驗證提出的 8 項問題都已修正。結論見 [`arch-explore/README.md`](arch-explore/README.md) |
| P4a 頻寬需求 | **完成**（公式估算；矩陣乘法的運算時間後來由 P5a 的 RTL 確認到 128×128，ResNet-50 由 P5a 更正）：checker 11 項、negative test 30 項 PASS。結論見 [`arch-explore/bandwidth/README.md`](arch-explore/bandwidth/README.md) |
| P4b HBM2 模擬 | **完成**（端到端與 attention 沒有 RTL 驗證；ResNet-50 對 Gemmini 的結論由 P5a 更正）：校正 9 個案例全部通過；LLM 113 點、ResNet-50 60 點都通過 checker；獨立驗證與複查的意見都已處理。結論見 [`arch-explore/onnxim/README.md`](arch-explore/onnxim/README.md) |
| P4c 虛擬平台接 HBM | 延到 P5b 之後（D13），開始前再問使用者 |
| P5a 64×64 與卷積的 RTL 對照 | **完成**：184 個正式量測都在本機完成，結果比對全部通過；兩位獨立複查者由原始 log 重算並重跑 6 個點，cycle 數完全相同，提出的問題都已處理。§3.2 的條件有兩項判 FAIL：矩陣乘法 5%（16×16、32×32 的 3 個小案例，量測前就知道）與卷積 10%（44 點有 17 點）。矩陣乘法的估算在 64×64、128×128 成立；卷積在大陣列最多低估 61%，已找到原因並更正 P4 的結論。見 [`arch-explore/rtl-scale/README.md`](arch-explore/rtl-scale/README.md) |
| P4d 架構參數探討 | **完成**（多陣列、attention 與 HBM2 端到端只有模型依據）：建議 4 個 64×64，回答 256 tokens 的平均時間是 1 個 128×128 的 0.76 倍；1 個 HBM2 stack 時合計 scratchpad 2 MiB、accumulator 1 MiB。模型第一次檢驗 FAIL，修正後第二次 24 點全部 PASS。正式掃描 58 點經兩位獨立複查；依複查意見加的事後對照 31 點也都 PASS。追加評估「1 個 128×128、每 cycle 載入兩列 weight」（D16）也已完成：126 點全部 PASS，依事先寫定的規則，速度不能決定要選哪一種。結論、前提與限制見 [`arch-explore/arch-params/README.md`](arch-explore/arch-params/README.md) |
| P5b 多陣列 RTL | **步驟 0（只用模型）通過；步驟 1（4 個 16×16 的 RTL）沒通過，停在這裡等使用者決定。** 步驟 0：T(256) 是 1 個 128×128（每 cycle 兩列）的 0.961 倍，條件是不超過 1.10。步驟 1：功能測試 52 個、negative test、Mac 對 Modal、資料供應、記憶體模型的驗收與 C 縮小版都通過；B 縮小版是 9,604 cycles，上限 9,574（依 scratchpad 列數）或 9,011（依 §3.6 的公式）。這些是 16×16 的數字，不能當成 64×64 的結果；64×64 的 RTL 沒有編譯、沒有模擬。兩位獨立複查者由原始輸出重算，數字相同。見 [`arch-explore/rtl-multi/README.md`](arch-explore/rtl-multi/README.md) |

## 卡住的事

**P5b 步驟 1 的 B 縮小版沒過，依 §3.6 不可以進步驟 2。** 已查到的原因：超過的部分主要是開頭與結尾的固定時間（1 個陣列時，最後一筆資料到達後還要 664 cycles 算完並寫回）。1 個陣列把 K 加長 4 倍後，降到下限的 1.019 倍，4 個一起是 1.055 倍。換成固定延遲的記憶體也差不多，所以不是 HBM2 造成的；和下面說的寫入回覆也無關。

要記得的限制：

- 4 個 64×64 的優勢，來自合計每 cycle 載入的 weight 是 1 個 128×128 的兩倍。128×128 也改成載入兩列後，同容量時反而快 8.3%。
- 這個 8.3% 的前提是 128×128 每 cycle 能寫兩列進 scratchpad，現有的 Gemmini 做不到。只能寫一列時，仍是 4 個 64×64 較快。
- 檢驗的 24 點都是單一陣列的卷積。attention、多陣列與 HBM2 端到端沒有 RTL 可以對照。每 cycle 載入兩列 weight，只用改過接線的 Verilog 確認過 16×16 的陣列本身。

## 下一步

1. 條件已寫定並公開（`project-plan.md` §3.6、`arch-explore/rtl-multi/README.md`）。
2. 步驟 0 已完成：D18 依據的切塊有些放不下，改用放得下、A 與 weight 不在同一個 bank 的切塊後，比值 0.961，沒有超過 1.10。獨立核對者重算並重跑 10 點，數字相同。只有模型依據。
3. 步驟 1 已跑完，B 縮小版沒過。**接著要使用者決定**（見「待使用者決定」），決定之前不做步驟 2。
   進步驟 2 要先做：開放 64×64 的編譯與功能測試（`build_rtl.sh`、`run.py` 現在都拒絕），讓 ELF 重編後 SHA-256 不變。步驟 3 要先做：attention 的 ONNXim 模型值與位址比對。
4. 步驟 2～5：1 個 64×64，再 4 個 64×64。先固定並公開預測，才看 cycle 數。
   之後寫 Q = 12 的 patch，重跑功能測試與 B4、C4、D2，cycle 數要和 Q = 6 相差 1% 以內（D19）。單 port 與雙 port 的 SRAM 面積粗估也在這時做，供使用者決定。
5. 步驟 6：不論過不過，都用量到的差距重算整體時間；比 1 個 128×128 慢超過 10% 就交給使用者。
6. Modal 的 cycle 數和 Mac 完全相同，已在 16×16、128×128 與 ONNXim 驗證（D17）；64×64 要先重跑 P5a 至少 3 點。P5b 第一步估計約 2～3 美元，超過 20 美元就停下來回報。

## 待使用者決定

- **P5b 步驟 1 的 B 沒過，怎麼往下走。** 選項：接受已查到的原因，進步驟 2（64×64 的條件不變，照樣判斷）；或先改軟體、把步驟 1 全部重跑。
  要注意：結尾的時間如果跟著陣列邊長變成 4 倍，64×64 的 B 對物理下限仍會接近 1.10 倍（推測）。
- **匯流排的寫入回覆要不要修**，不擋步驟 2，但要在固定預測（步驟 3）之前決定。rocket-chip 把匯流排轉成 AXI 的電路，會讓寫入回覆等很久，attention（D2）因此由約 19,300 變成 24,593 cycles（16×16、HBM2）。選項：先不改，由步驟 5 看 64×64 會不會也這樣；或現在就改這個計數，重新產生 RTL，步驟 1 全部重跑。64×64 的影響可能小很多，這是推測。

- **scratchpad 用雙 port 或單 port**，不擋第一步：兩份都會量。Gemmini 預設是單 port（同一個 bank 一個 cycle 只能讀或寫），16×16 的試驗中，邊載入邊運算因此慢 9%～36%；模型沒有算這件事。使用者同意先用雙 port 判斷，等 4 個 64×64 的數字與面積粗估都有了，再決定要不要接受較大的 SRAM（D19）。

HBM2 stack、DMA 寬度、陣列切法與 RTL 路線已決定（D18），指令數用 Q = 12、一個指令一列（D19）；當時比較過的選項見 [`arch-explore/arch-params/README.md`](arch-explore/arch-params/README.md)。

（2026-12-25 使用者決定：本專案的結果驗證後都可以公開。）

## 檔案結構

以 [`project-plan.md`](project-plan.md) §4 為準。入口：

| 想做的事 | 位置 |
|---|---|
| 看開源 NPU 比較 | `docs/survey/2026-12-24_open_source_npu_survey.html` |
| 跑影像辨識 demo | `vp/run_demo.sh`（約 10 秒） |
| 跑 regression test | `vp/run_regression.sh`（約 1.5 分鐘） |
| 看架構探討的結論 | `arch-explore/README.md` |

## 已完成里程碑

| 日期 | 里程碑 |
|---|---|
| 2026-12-24 | P1 盤點報告完成 |
| 2026-12-24 | P2 demo 完成，獨立驗證發現的 6 個問題都已修正 |
| 2026-12-24 | P3 的 Gemmini 16×16、32×32 模擬器可在 macOS 原生執行；26 列 SCALE-Sim 預測在量 RTL 之前固定 |
| 2026-12-24 | `vp/` 的 A53 平台與開機程式改以 qbox 官方範例為基礎重寫，regression test 14/14 PASS |
| 2026-12-24 | 建立 git repo，以 MIT 授權公開到 `github.com/Jordanplus/open-npu`；中英文 README |
| 2026-12-25 | P3 完成：找到 SCALE-Sim 與 RTL 不同的原因，得到誤差 8 cycles 以內的 T1 修正公式（只在 16×16、32×32 驗證過） |
| 2026-12-25 | P4a 頻寬需求掃描完成；ONNXim 可在 macOS 原生執行 |
| 2026-12-25 | ONNXim 校正通過；Llama 3 8B 的 HBM2 掃描完成（113 個設定），並和 P4a 的預測逐點比較 |
| 2026-12-25 | ResNet-50 的 HBM2 掃描完成；修正 ONNXim 卷積的切塊錯誤與殘差相加的讀取量；完成 LLM 與 ResNet-50 的比較 |
| 2026-12-25 | P4b 完成：獨立驗證找到的錯誤（attention 向量運算、accumulator 與 scratchpad 的結論）修正後重跑，再經一次獨立複查 |
| 2026-12-25 | P5a 完成：RTL 確認矩陣乘法的推估到 128×128；發現 Gemmini 同時進行的運算指令數有上限，更正 ResNet-50 的結論 |
| 2026-12-26 | P4d 完成：模型通過第二次檢驗；掃描 58 點，提出架構規格建議（4 個 64×64） |
| 2026-12-26 | P4d 追加評估完成：每 cycle 載入兩列 weight 的 128×128，126 點全部 PASS；速度不能決定，由使用者決定 |
| 2026-12-24 | 補建專案文件與目錄結構（應該在開頭就建，當時漏了） |
