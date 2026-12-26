// tag queue 筆數（Q）有沒有作用。§3.6 的工作負載都不受 Q 影響，所以另外寫這一支，由 ../tagq_test.py 編譯與執行。
// 1x1 卷積，輸入與輸出都是 D 個 channel。LoopConv 每個運算指令只算一列輸出：影像越窄，一個指令越短，陣列裡同時沒算完的指令越多，Q 不夠時後面的要等。
// 做法同 ../../rtl-scale/conv_bench.c：先帶位址呼叫一次，把資料載入 scratchpad；第二次位址給 NULL，只剩運算，才計時。只由 hart 0 執行，DMA 經過 L2，由 CPU 逐元素比對。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
void printstr(const char *s);
volatile uint64_t p5b_args[8] __attribute__((aligned(64), section(".data"))) = {0};
#define MAX_PIXELS 128
#define KINDS 32                                       // 只有 32 種像素，其餘重複，期望值才不用算太久
#define ACC(px) ((1u << 31) | (uint32_t)(px))
static elem_t in[MAX_PIXELS][DIM] __attribute__((aligned(64))), w[DIM][DIM] __attribute__((aligned(64)));
static acc_t zero[DIM] __attribute__((aligned(64))), out[MAX_PIXELS][DIM] __attribute__((aligned(64))), want[KINDS][DIM];

static __attribute__((noinline, aligned(64))) void conv(int rows, int cols, const elem_t *a, const elem_t *wt) {
  sp_tiled_conv(1, rows, cols, DIM, DIM, rows, cols, rows, cols, 1, 0, 1, 1, DIM, DIM, DIM, 1, 1, 0, 1, rows, cols, DIM, 1, 1, DIM, 0, 0, 0, 0, 0, 0, 0, 0,
                a, wt, NULL, NULL, NO_ACTIVATION, ACC_SCALE_IDENTITY, false, false, false, false, false, true, true, false, false, false, 1, 2);
}
static void clear(int pixels) {                         // LoopConv 的結果一律累加，所以每次之前都要把 accumulator 填 0
  gemmini_extended_config_ld(0, MVIN_SCALE_IDENTITY);
  for (int px = 0; px < pixels; px += DIM) gemmini_extended_mvin(zero, ACC(px), DIM, DIM);
  gemmini_fence();
  gemmini_extended3_config_ex(WEIGHT_STATIONARY, 0, 0, 0, 1, 1, false, false, false);
  gemmini_fence();
}

int main(void) {
  static const int shape[][2] = {{32, 1}, {32, 2}, {32, 4}, {8, DIM}};
  static char text[1024]; char *d = text; int total = 0; uint32_t x = 1;
  for (int i = 0; i < KINDS; i++) for (int j = 0; j < DIM; j++) { x = x * 1103515245 + 12345; in[i][j] = x >> 16; }
  for (int i = KINDS; i < MAX_PIXELS; i++) for (int j = 0; j < DIM; j++) in[i][j] = in[i - KINDS][j];
  for (int i = 0; i < DIM; i++) for (int j = 0; j < DIM; j++) { x = x * 1103515245 + 12345; w[i][j] = x >> 16; }
  for (int i = 0; i < KINDS; i++) for (int j = 0; j < DIM; j++) { int32_t s = 0; for (int k = 0; k < DIM; k++) s += in[i][k] * w[k][j]; want[i][j] = s; }
  gemmini_flush(0);
  for (int t = 0; t < 4; t++) {
    const int rows = shape[t][0], cols = shape[t][1], pixels = rows * cols; int bad = 0;
    clear(pixels); conv(rows, cols, in[0], w[0]); gemmini_fence();
    clear(pixels);
    const uint64_t start = read_cycles();
    conv(rows, cols, NULL, NULL); gemmini_fence();
    const uint64_t cycles = read_cycles() - start;
    gemmini_extended_config_st(DIM * sizeof(acc_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
    for (int px = 0; px < pixels; px += DIM) gemmini_extended_mvout(out[px], ACC(px) | (1u << 29), DIM, DIM);
    gemmini_fence();
    for (int px = 0; px < pixels; px++) for (int j = 0; j < DIM; j++) { bad += out[px][j] != want[px % KINDS][j]; out[px][j] = 0x5a5a5a5a; }
    total += bad;
    d += sprintf(d, "AE tagq rows=%d cols=%d cycles=%d mismatches=%d\n", rows, cols, (int)cycles, bad);
  }
  printstr(text); exit(total != 0);
}
