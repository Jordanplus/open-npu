# npu-core 工具

2026-12-28 在本機（Apple Silicon Mac）查到的版本。「已使用」是這個目錄的程式實際跑過。

| 工具 | 版本 | 用途 | 狀態 |
|---|---|---|---|
| SystemC（Homebrew） | 3.0.2 | 模型 | 已使用 |
| Apple clang | 21.0.0 | 編譯模型 | 已使用 |
| llvm-profdata、llvm-cov（Apple 開發工具，用 `xcrun` 執行） | 21.0.0 | 模型的分支覆蓋率 | 已使用 |
| Python | 3.15.2 | `spec/make_pdf.py`、`spec/check_lang.py`、`model/tests/run_tests.py`，只用標準函式庫 | 已使用 |
| Python 加 numpy | 3.13.12、numpy 2.5.5 | `model/tests/cases.py` 產生測試向量。用環境變數 `NPU_PYTHON` 指定 | 已使用 |
| CMake | 4.2.3 | 目前用不到，模型由 `model/build.sh` 直接編譯 | 已安裝，沒有使用 |
| Verilator | 5.054 | 流程比對 RTL 與模型；取 Gemmini RTL 的輸出 | 已安裝，這個目錄還沒有使用 |
| Google Chrome | 159.0.8154.113 | 規格書的 HTML 轉 PDF | 已使用 |
| poppler 的 `pdftotext` | 26.04.0 | 核對 PDF 的文字層 | 已使用 |
| Graphviz | 14.1.3 | 規格書其中 4 張圖的排版 | 已使用 |
| 字型 LiHei Pro、Lantinghei TC、Arial、Arial Unicode MS、Menlo | macOS 附帶 | 規格書 PDF 的字型。換字型要重跑 `make_pdf.py --check`，有些中文字型轉出的文字層會有錯字 | 已使用 |

**不採用：** pandoc、Typst、WeasyPrint。本機沒有安裝，Chrome 就能轉 PDF，不必多裝。
