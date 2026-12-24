// 說明性測試（不是驗收項目）：找出 WS 與 OS 能正確累加的最大值。
// A、B 全部為 -128，所以每個輸出元素應為 K * 16384。K = 16、32、64。
// 20-bit 有號數上限是 524287，K = 32 時的 524288 剛好超出。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#define MN 32
#define KMAX 64
static elem_t A[MN][KMAX] row_align(1);
static elem_t B[KMAX][MN] row_align(1);
static acc_t C[MN][MN] row_align_acc(1);

int main(void) {
  gemmini_flush(0);
  for (int i = 0; i < MN; i++) for (int k = 0; k < KMAX; k++) { A[i][k] = -128; B[k][i] = -128; }
  for (int k = 16; k <= KMAX; k *= 2)
    for (int df = 0; df < 2; df++) {
      tiled_matmul_auto(MN, MN, k, (elem_t *)A, (elem_t *)B, NULL, C, KMAX, MN, MN, MN,
                        MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                        NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false, false, false,
                        true, false, 0, df ? OS : WS);
      gemmini_fence();
      int bad = 0;
      for (int i = 0; i < MN; i++) for (int j = 0; j < MN; j++) bad += C[i][j] != k * 16384;
      printf("DIM=%d %s K=%d expect=%d got C[0][0]=%d mismatches=%d/%d\n",
             DIM, df ? "OS" : "WS", k, k * 16384, C[0][0], bad, MN * MN);
    }
  exit(0);
}
