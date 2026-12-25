// 功能測試：用上游 gemmini.h 的 tiled_matmul_auto() 算一個矩陣乘法並逐元素比對。不量時間。
// 目的是確認 64x64、128x128 的標頭檔（尤其 MAX_BLOCK_LEN）與硬體迴圈（LOOP_WS）能配合上游函式庫；matmul_t1.c 沒有用到它們。
// 128x128 的一列是 128 bytes，超過一筆 DMA 的 64 bytes，也會走到 Gemmini 拆成多筆的路徑。
// 編譯參數同 matmul_t1.c；INJECT=1 是 negative test（期望值改錯 1 bit）。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#ifndef INJECT
#define INJECT 0
#endif
#define M CASE_M
#define K CASE_K
#define N CASE_N
#define INCBIN(sym, file) \
  asm(".pushsection .data\n.balign 4096\n.globl " #sym "\n" #sym ":\n.incbin \"" DATA_DIR "/" file "\"\n.balign 64\n.popsection\n")
INCBIN(A, "A.bin");
INCBIN(B, "B.bin");
INCBIN(gold, "gold.bin");
extern elem_t A[M][K], B[K][N];
extern acc_t gold[M][N];
static acc_t C[M][N] __attribute__((aligned(4096)));
_Static_assert(MAX_BLOCK_LEN >= 1 && MAX_BLOCK_LEN_ACC >= 1, "upstream loops need at least one block per mvin");

int main(void) {
#if INJECT == 1
  gold[M / 2][N / 2] ^= 1;
#endif
  gemmini_flush(0);
  tiled_matmul_auto(M, N, K, (elem_t *)A, (elem_t *)B, NULL, C, K, N, N, N,
                    MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                    NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false, false, false, true, false, 0, WS);
  gemmini_fence();
  int bad = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) bad += C[i][j] != gold[i][j];
  printf("AE lib M=%d K=%d N=%d DIM=%d inject=%d mismatches=%d/%d\n", M, K, N, DIM, INJECT, bad, M * N);
  printf("AE result %s\n", bad ? "FAIL" : "PASS");
  exit(bad != 0);
}
