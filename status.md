# 專案狀態

> 每完成一個階段、或下一步改變時更新。決策與理由在 [`project-plan.md`](project-plan.md)。

## 目前進度（2026-12-25）

| 階段 | 狀態 |
|---|---|
| P1 盤點 | **完成**：157 個專案，28 個詳細說明 |
| P2 虛擬平台 demo | **完成**：regression test 14/14 PASS（`--full`），100 張影像輸出全部與 golden 逐 byte 相同（答對 88 張） |
| P3 小陣列校正 | **完成**：RTL 量測 26/26 PASS，加測 90/90 PASS；獨立驗證提出的 8 項問題都已修正。結論見 [`arch-explore/README.md`](arch-explore/README.md) |
| P4a 頻寬需求 | **完成**（公式估算；矩陣乘法的運算時間後來由 P5a 的 RTL 確認到 128×128，ResNet-50 由 P5a 更正）：checker 11 項、negative test 30 項 PASS。結論見 [`arch-explore/bandwidth/README.md`](arch-explore/bandwidth/README.md) |
| P4b HBM2 模擬 | **完成**（端到端與 attention 沒有 RTL 驗證；ResNet-50 對 Gemmini 的結論由 P5a 更正）：校正 9 個案例全部通過；LLM 113 點、ResNet-50 60 點都通過 checker；獨立驗證與複查的意見都已處理。結論見 [`arch-explore/onnxim/README.md`](arch-explore/onnxim/README.md) |
| P4c 虛擬平台接 HBM | 延到 P5b 之後（D13），開始前再問使用者 |
| P5a 64×64 與卷積的 RTL 對照 | **完成**：184 個正式量測都在本機完成，結果比對全部通過；兩位獨立複查者由原始 log 重算並重跑 6 個點，cycle 數完全相同，提出的問題都已處理。§3.2 的條件有兩項判 FAIL：矩陣乘法 5%（16×16、32×32 的 3 個小案例，量測前就知道）與卷積 10%（44 點有 17 點）。矩陣乘法的估算在 64×64、128×128 成立；卷積在大陣列最多低估 61%，已找到原因並更正 P4 的結論。見 [`arch-explore/rtl-scale/README.md`](arch-explore/rtl-scale/README.md) |
| P4d 架構參數探討 | **進行中**：設計已依獨立審查修正，接著修改模型並校正：問題見 `project-plan.md` §3.3，模型修改、校正條件、34 個掃描點與判斷規則見 §3.4 |
| P5b 決定 RTL 路線 | 延到 P4d 的架構規格定案之後（D14） |

## 卡住的事

目前沒有。

## 下一步

1. P4d（`project-plan.md` §3.4）：把同時進行的指令數上限加進 ONNXim 的副本，重現 P5a 的 RTL，再用 6 個新案例檢驗；通過才掃描。

## 待使用者決定

- P4d 掃描前：1 個 128×128 或 4 個 64×64，用「問 512 tokens、回答 N 個 token」的總時間來選，**N 要用多少**（§3.4 先假設 256）。粗估 N = 64 會選 1 個 128×128，N = 256 會選 4 個 64×64。
- 同上：以 8B LLM 為準，ResNet-50 只列出（§3.4 的建議）。
- P5b（RTL 路線）等 P4d 的架構規格。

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
| 2026-12-24 | 補建專案文件與目錄結構（應該在開頭就建，當時漏了） |
