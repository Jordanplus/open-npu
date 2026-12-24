# 專案狀態

> 每完成一個階段、或下一步改變時更新。決策與理由在 [`project-plan.md`](project-plan.md)。

## 目前進度（2026-12-24）

| 階段 | 狀態 |
|---|---|
| P1 盤點 | **完成**：157 個專案，28 個詳細說明 |
| P2 虛擬平台 demo | **完成**：regression test 14/14 PASS（`--full`），100 張影像輸出全部與 golden 逐 byte 相同（答對 88 張） |
| P3 小陣列校正 | **進行中**：環境與 SCALE-Sim 預測完成；RTL 量測程式試跑中，**還沒有任何 RTL cycle 數** |
| P4 大陣列探索 | 未開始，要等 P3 的結論 |
| P5 決定 RTL 路線 | 未開始 |

## 卡住的事

目前沒有。

## 下一步

1. P3：完成 RTL 量測 → 分析差異 → 獨立驗證 → 修正。
2. 有了 `measurements.csv` 後，補齊 [`docs/data-structures.md`](docs/data-structures.md) §4.4、§4.5 的欄位。
3. 依 P3 結論決定要不要做 64×64 與 128×128。

## 待使用者決定（不急）

目前沒有。

## 檔案結構

以 [`project-plan.md`](project-plan.md) §4 為準。入口：

| 想做的事 | 位置 |
|---|---|
| 看開源 NPU 比較 | `docs/survey/2026-12-24_open_source_npu_survey.html` |
| 跑影像辨識 demo | `vp/run_demo.sh`（約 10 秒） |
| 跑 regression test | `vp/run_regression.sh`（約 1.5 分鐘） |
| 看架構探討的預測值 | `arch-explore/scalesim/predictions.csv` |

## 已完成里程碑

| 日期 | 里程碑 |
|---|---|
| 2026-12-24 | P1 盤點報告完成 |
| 2026-12-24 | P2 demo 完成，獨立驗證發現的 6 個問題都已修正 |
| 2026-12-24 | P3 的 Gemmini 16×16、32×32 模擬器可在 macOS 原生執行；26 列 SCALE-Sim 預測在量 RTL 之前固定 |
| 2026-12-24 | `vp/` 的 A53 平台與開機程式改以 qbox 官方範例為基礎重寫，regression test 14/14 PASS |
| 2026-12-24 | 建立 git repo，以 MIT 授權公開到 `github.com/Jordanplus/open-npu`；中英文 README |
| 2026-12-24 | 補建專案文件與目錄結構（應該在開頭就建，當時漏了） |
