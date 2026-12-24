// 冒煙測試：64x64x64、完整 int8 範圍（-128..127）、int32 結果，同一份 RTL 依序跑 WS 與 OS。
// 上游測試的運算元只有 0/1，抓不到位寬或符號問題，所以另外補這一支。
// 印出的 cycles 只供確認有在動，不是正式量測值。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"

#define M 64
#define K 64
#define N 64

static elem_t A[M][K] row_align(1);
static elem_t B[K][N] row_align(1);
static acc_t C[M][N] row_align_acc(1);
static acc_t gold[M][N];

static uint32_t seed = 0x12345678;
static elem_t rnd8(void) {
  seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
  return (elem_t)(seed >> 11);
}

static int run(enum tiled_matmul_type_t df, const char *name) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) C[i][j] = 0x5a5a5a5a;
  uint64_t t0 = read_cycles();
  tiled_matmul_auto(M, N, K, (elem_t *)A, (elem_t *)B, NULL, C, K, N, N, N,
                    MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                    NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false, false, false,
                    true, false, 0, df);
  gemmini_fence();
  uint64_t t1 = read_cycles();
  int bad = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      if (C[i][j] != gold[i][j]) {
        if (bad < 4) printf("  mismatch C[%d][%d]=%d gold=%d\n", i, j, C[i][j], gold[i][j]);
        bad++;
      }
  printf("%s DIM=%d %s cycles=%d mismatches=%d/%d\n", name, DIM, bad ? "FAIL" : "PASS",
         (int)(t1 - t0), bad, M * N);
  return bad;
}

int main(void) {
  gemmini_flush(0);
  for (int i = 0; i < M; i++) for (int k = 0; k < K; k++) A[i][k] = rnd8();
  for (int k = 0; k < K; k++) for (int j = 0; j < N; j++) B[k][j] = rnd8();
  int maxabs = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)A[i][k] * B[k][j];
      gold[i][j] = s;
      int a = s < 0 ? -s : s;
      if (a > maxabs) maxabs = a;
    }
  printf("max |gold| = %d\n", maxabs);
  int bad = run(WS, "WS");
  bad += run(OS, "OS");
  exit(bad ? 1 : 0);
}
