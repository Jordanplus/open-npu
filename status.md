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
| P5b 決定 RTL 路線 | **等使用者決定**，見「待使用者決定」 |

## 卡住的事

沒有技術上的問題，等使用者決定下面幾件事。

要記得的限制：

- 4 個 64×64 的優勢，來自合計每 cycle 載入的 weight 是 1 個 128×128 的兩倍。128×128 也改成載入兩列後，同容量時反而快 8.3%。
- 這個 8.3% 的前提是 128×128 每 cycle 能寫兩列進 scratchpad，現有的 Gemmini 做不到。只能寫一列時，仍是 4 個 64×64 較快。
- 檢驗的 24 點都是單一陣列的卷積。attention、多陣列與 HBM2 端到端沒有 RTL 可以對照。每 cycle 載入兩列 weight，只用改過接線的 Verilog 確認過 16×16 的陣列本身。

## 下一步

1. 使用者決定下面幾件事。
2. P5b 的第一步，依決定的路線：
   - 繼續改 Gemmini：產生 4 個 64×64 的 RTL，量每個陣列能不能持續每 cycle 收 64 bytes。`max_in_flight_mem_reqs` 要先由 16 加大。
   - 用自家 RTL 產生器：先驗證每 cycle 載入兩列 weight 與寫兩列進 scratchpad。

## 待使用者決定

1. **HBM2 stack 的容量、個數與 DMA 寬度，請先決定這項**，它會影響後面的選擇。32 個使用者一起 decode、context 2048 時要 11.8 GB。

   | 選項 | 晶片內記憶體（4 個 64×64） | 影響 |
   |---|---|---|
   | 1 個 stack，DMA 256 | 2 MiB／1 MiB | 每個 stack 要 16 GB 以上才放得下 |
   | 2 個 stack，DMA 維持 256 | 2 MiB／1 MiB | 只為了容量。4 個 64×64 和加寬的 128×128 一樣快（事後試跑） |
   | 2 個 stack，DMA 512 | 1 MiB／512 KiB 就夠（加寬的 4 個 64×64 只跑過 2 MiB／1 MiB） | 最快，但兩種切法都要改 scratchpad 的寫入與 DMA |

2. **P5b 的路線與陣列切法**（D5、D14、D16）。速度不能決定，以下建議是看過結果後的判斷，不是規則得出的：

   | 選項 | 建議的陣列 | 好處 | 代價 |
   |---|---|---|---|
   | A：繼續改 Gemmini | 4 個 64×64，每個陣列 DMA 64 | 陣列、scratchpad、DMA 的資料路徑應該不必改 | 1 個 stack 時慢 5.5%～8.3%；要自己寫軟體讓不同使用者的 attention 重疊執行，不寫就慢 13%～16% |
   | B：用自家 RTL 產生器 | 1 個 stack：每 cycle 載入兩列 weight 的 1 個 128×128。2 個 stack、DMA 512：同樣加寬的 4 個 64×64 | 前者快約 7%，軟體較簡單；後者快 22.5% | 都是新設計，沒有 RTL 對照 |

3. **指令數上限或多列**（`arch_spec.csv` 目前留空）。用 4 個 64×64 時建議前者：一個指令一列、Q 加到 12，只改參數；或一個指令跨多列、Q 維持 6，再快 2.6%～4.1%，要改 LoopConv。選 1 個 128×128 時，後者的好處較大（ResNet-50 520 對 618 千 cycles）。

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
