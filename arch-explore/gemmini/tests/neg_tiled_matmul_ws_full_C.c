// Negative test：沿用 gemmini-rocc-tests 的 tiled_matmul_ws_full_C.c，但在 Gemmini 計算前
// 把期望值的一個元素 gold[17][11] 加 1。checker 若有效，這支測試必須 FAIL（exit code 1）。
#ifndef BAREMETAL
#error "bare-metal only"
#endif
#include "include/gemmini_testutils.h"
#define tiled_matmul_auto(...)          \
  do {                                  \
    gold[17][11] += 1;                  \
    (tiled_matmul_auto)(__VA_ARGS__);   \
  } while (0)
#include "bareMetalC/tiled_matmul_ws_full_C.c"
