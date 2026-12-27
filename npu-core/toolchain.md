# npu-core 工具

2026-12-28 在本機（Apple Silicon Mac）查到的版本。

| 工具 | 版本 | 用途 | 狀態 |
|---|---|---|---|
| SystemC（Homebrew） | 3.0.2 | 模型 | 已安裝 |
| Apple clang | 21.0.0 | 編譯模型 | 已安裝 |
| CMake | 4.2.3 | 建置（如果需要） | 已安裝 |
| Verilator | 5.054 | 流程比對 RTL 與模型；取 Gemmini RTL 的輸出 | 已安裝 |
| Google Chrome | 用本機已安裝的版本 | 規格書的 HTML 轉 PDF | 已安裝，還沒試過 |

**不採用：** pandoc、Typst、WeasyPrint。本機沒有安裝，Chrome 就能轉 PDF，不必多裝。
