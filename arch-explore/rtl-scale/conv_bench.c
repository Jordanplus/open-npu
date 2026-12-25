// 量測一個卷積案例「只算運算」的時間（T1）：由 Gemmini 自己的 LoopConv 硬體展開指令（bare-metal，跑在 Rocket + Gemmini RTL 上）。
//
// 做法（讀 LoopConv.scala 確認）：activation、weight、bias、輸出的主記憶體位址是 0 時，LoopConv 不發對應的 mvin／mvout，
// 只剩 LoopConvExecute 發 preload 與 compute。所以先帶位址呼叫一次，把資料載入 scratchpad；之後用位址 0 再呼叫，量到的就只有運算。
// 呼叫的是上游 gemmini.h 的 sp_tiled_conv()，kernel 同一列合併幾個像素（max_pixels_per_row）也由它決定。
//
// T1：t0 在 sp_tiled_conv() 之前讀，t1 在 fence 之後讀；fence 會等到最後一列結果寫入 accumulator、Gemmini 不再 busy。
//     和 matmul_bench.c 的 T1 相同，差別是第一個運算指令之前多了 7 個 LoopConv 設定指令。
//     ex_busy 是 Gemmini counter MAIN_EX_CYCLES，不受 CPU 計時影響，用來交叉確認。
// 量測期間 load、store controller 與讀取 DMA 忙碌的 cycles 都必須是 0，否則判 FAIL。Gemmini 的 MAIN_*_CYCLES 是「只有這幾個 controller 同時忙碌」的
// cycles（Controller.scala），MAIN_LD、MAIN_ST 不含和運算重疊的部分，所以四種重疊的 counter 也要看。
//
// 逐元素比對有兩種做法：
//   CPU 比對（預設）：mvout 到主記憶體，由 Rocket 比對。功能測試用。
//   HOST_CHECK=1    ：不 mvout，由 conv_monitor.sv 把 accumulator 的內容交給 host 比對（conv_run.py）。正式量測用，因為 CPU 比對在大陣列上要跑幾小時。
//                     此時 ELF 裡沒有期望值，只量一次，只印一行。
// LoopConv 的結果永遠是累加上去的，所以每次量測前都把 accumulator 重新填成 bias，前一次的結果不會殘留；
// 主記憶體的結果緩衝區在比對後填成錯誤值。
//
// 編譯參數：CC CM CK CS CP HR HC OR OC DS（見 conv_cases.py）、DATA_DIR；
//   HIDE_CYCLES=1（CPU 比對時）不印任何 cycle 數，功能測試用。
// INJECT（negative test）：1 期望值改錯 1 bit、2 stride 給錯、3 padding 給錯（影像偏一行）、4 漏算 kernel 的最後一個位置、5 量測時漏發運算
//   6 是 4 的對照組：同樣分兩次算但沒有漏，必須 PASS，證明 4 的 FAIL 是因為漏算，不是因為分兩次
//   7 量測期間夾帶一筆和運算重疊的寫回：結果仍正確，必須由「沒有記憶體搬移」的檢查抓到（HOST_CHECK 用）
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#include "include/gemmini_counter.h"

#ifndef INJECT
#define INJECT 0
#endif
#ifndef HOST_CHECK
#define HOST_CHECK 0
#endif
#ifndef HIDE_CYCLES
#define HIDE_CYCLES 0
#endif
#define REPS 2
#define NPIX (OR * OC)
#define SPLIT (INJECT == 4 || INJECT == 6)
#define STRIDE (INJECT == 2 ? 3 - CS : CS)

#define INCBIN(sym, file) \
  asm(".pushsection .data\n.balign 4096\n.globl " #sym "\n" #sym ":\n.incbin \"" DATA_DIR "/" file "\"\n.balign 64\n.popsection\n")
INCBIN(in, "in.bin");
INCBIN(w, "w.bin");
INCBIN(bias, "bias.bin");
extern elem_t in[HR][HC][CC], w[CK][CK][CC][CM];
extern acc_t bias[CM];
#define ACC(m, px) ((1u << 31) | (uint32_t)((m) / DIM * NPIX + (px)))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// 算 kernel 的 [kr0, kr0 + krows) 列、[kc0, kc0 + kcols) 行；一般是整個 kernel。
// padding 的算法照 gemmini.h 的 tiled_conv()。a、wt、b 是 NULL 時不載入，直接用 scratchpad／accumulator 裡的資料。
static __attribute__((noinline, aligned(64))) void conv(const elem_t *a, const elem_t *wt, const acc_t *b, int kr0, int krows, int kc0, int kcols) {
  const int irow = kr0 - CP, icol = kc0 - CP;
  const int irows = OR * STRIDE + krows - 1, icols = OC * STRIDE + kcols - 1;
  int up = irow < 0 ? -irow : 0, dn = irow + irows > HR ? irow + irows - HR : 0;
  int lf = icol < 0 ? -icol : 0, rt = icol + icols > HC ? icol + icols - HC : 0;
#if INJECT == 3
  lf--; rt++;
#endif
  if (a) a += ((irow < 0 ? 0 : irow) * HC + (icol < 0 ? 0 : icol)) * CC;
  if (wt) wt += (kr0 * CK + kc0) * CC * CM;
  sp_tiled_conv(1, HR, HC, CC, CM, OR, OC, OR, OC, STRIDE, CP, CK, 1, CC, CM, CM,
                1, 1, 0, 1, OR, OC, CM, krows, kcols, CC, lf, rt, up, dn, 0, 0, 0, 0,
                a, wt, NULL, b, NO_ACTIVATION, ACC_SCALE_IDENTITY,
                false, false, false, false, false, b == NULL, true, DS && INJECT != 2, false, false,
                1, 2);          // a_spad_id = 1：A 從 scratchpad 開頭放；b_spad_id = 2：B 靠最高位址放
}
static void config_ex(void) {
  gemmini_extended3_config_ex(WEIGHT_STATIONARY, 0, 0, 0, 1, STRIDE >> (DS && INJECT != 2), false, false, false);
}
static void fill_bias(void) {
  gemmini_extended_config_ld(0, MVIN_SCALE_IDENTITY);          // stride 0：每個像素都讀同一列 bias
  for (int m = 0; m < CM; m += DIM)
    for (int px = 0; px < NPIX; px += DIM)
      gemmini_extended_mvin(bias + m, ACC(m, px), MIN(DIM, CM - m), MIN(DIM, NPIX - px));
  gemmini_fence();
}
static const uint8_t events[8] = {MAIN_EX_CYCLES, MAIN_LD_CYCLES, MAIN_ST_CYCLES, MAIN_LD_ST_CYCLES,
                                  MAIN_LD_EX_CYCLES, MAIN_ST_EX_CYCLES, MAIN_LD_ST_EX_CYCLES, RDMA_ACTIVE_CYCLE};
static int memory_busy(const uint32_t c[8]) {          // 第 0 個是運算，其他都必須是 0
  uint32_t s = 0;
  for (int i = 1; i < 8; i++) s |= c[i];
  return s != 0;
}

// 第 0 次：由 LoopConv 載入 bias、activation、weight 並算一次。也讓指令快取先載入 conv()
static void load_and_run(void) {
  config_ex();
#if SPLIT                             // 分兩次算；INJECT=4 時第二次少算最後一個 kernel 位置
  conv(in[0][0], w[0][0][0], bias, 0, CK - 1, 0, CK);
  gemmini_fence();
  conv(in[0][0], w[0][0][0], NULL, CK - 1, 1, 0, CK - (INJECT == 4));
#else
  conv(in[0][0], w[0][0][0], bias, 0, CK, 0, CK);
#endif
  gemmini_fence();
}
static uint32_t measure(uint32_t cnt[8]) {
  fill_bias();
  config_ex();
  for (int i = 0; i < 8; i++) counter_configure(i, events[i]);
#if INJECT == 7
  static elem_t sink[DIM] __attribute__((aligned(64)));
  gemmini_extended_config_st(DIM, NO_ACTIVATION, ACC_SCALE_IDENTITY);
#endif
  counter_reset();                    // monitor 的區間開始
  gemmini_fence();
  uint64_t t0 = read_cycles();
#if SPLIT && HOST_CHECK         // 不是計時，只是讓 monitor 看到漏算的結果
  load_and_run();
#else
  if (INJECT != 5) conv(NULL, NULL, NULL, 0, CK, 0, CK);
#endif
#if INJECT == 7
  gemmini_extended_mvout(sink, 0, DIM, 1);
#endif
  gemmini_fence();
  uint64_t t1 = read_cycles();
  for (int i = 0; i < 8; i++) cnt[i] = counter_read(i);         // monitor 的區間在第一個 counter_read 結束
  return t1 - t0;
}

#if HOST_CHECK
int main(void) {
  uint32_t c[8];
  gemmini_flush(0);
  load_and_run();
  uint32_t t1 = measure(c);
  // 一個 printf 要約 13,000 cycles，所以只印一行。idle 是量測期間 load、store controller 與讀取 DMA 都沒有忙碌
  printf("AE DIM=%d inject=%d idle=%d T1=%d ex=%d\n", DIM, INJECT, !memory_busy(c), t1, c[0]);
  exit(0);
}
#else
INCBIN(gold, "gold.bin");
extern acc_t gold[NPIX][CM];
static acc_t C[NPIX][CM] __attribute__((aligned(4096)));
static void store_result(void) {
  gemmini_extended_config_st(CM * sizeof(acc_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
  for (int px = 0; px < NPIX; px += DIM)
    for (int m = 0; m < CM; m += DIM)
      gemmini_extended_mvout(&C[px][m], ACC(m, px) | (1u << 29), MIN(DIM, CM - m), MIN(DIM, NPIX - px));
  gemmini_fence();
}
static int compare(void) {
  int bad = 0;
  const uint32_t *g = (const uint32_t *)gold[0], *end = (const uint32_t *)gold[NPIX];
  uint32_t *c = (uint32_t *)C[0];
  for (; g != end && ((uintptr_t)g & 7); g++, c++) { bad += *g != *c; *c = 0x5a5a5a5a; }
  for (; end - g >= 2; g += 2, c += 2) {
    uint64_t x = *(const uint64_t *)g ^ *(uint64_t *)c;
    if (x) bad += ((uint32_t)x != 0) + ((x >> 32) != 0);
    *(uint64_t *)c = 0x5a5a5a5a5a5a5a5aull;
  }
  for (; g != end; g++, c++) { bad += *g != *c; *c = 0x5a5a5a5a; }
  return bad;
}

int main(void) {
#if INJECT == 1
  gold[NPIX / 2][CM / 2] ^= 1;
#endif
  uint32_t t1[REPS], cnt[REPS][8];
  int bad[REPS + 1], total = 0, memory = 0;
  gemmini_flush(0);

  load_and_run();
  store_result();
  total += bad[0] = compare();

  // 之後：資料已在 scratchpad，只量運算
  for (int r = 0; r < REPS && !SPLIT; r++) {
    t1[r] = measure(cnt[r]);
    memory += memory_busy(cnt[r]);
    store_result();
    total += bad[r + 1] = compare();
  }

  // 小案例另外由 Rocket 重算期望值，確認 host 算的沒有錯
  int recheck = -1;
#if OR * OC * CK * CK * CC * CM <= 65536 && INJECT == 0
  recheck = 0;
  for (int r = 0; r < OR; r++) for (int c = 0; c < OC; c++) for (int m = 0; m < CM; m++) {
    int32_t s = bias[m];
    for (int i = 0; i < CK; i++) for (int j = 0; j < CK; j++) {
      int y = r * CS + i - CP, x = c * CS + j - CP;
      if (y >= 0 && y < HR && x >= 0 && x < HC) for (int k = 0; k < CC; k++) s += (int32_t)in[y][x][k] * w[i][j][k][m];
    }
    recheck += s != gold[r * OC + c][m];
  }
#endif

  printf("AE conv C=%d M=%d k=%d s=%d p=%d in=%dx%d out=%dx%d DIM=%d inject=%d\n", CC, CM, CK, CS, CP, HR, HC, OR, OC, DIM, INJECT);
  printf("AE gold_recheck %d\n", recheck);
  printf("AE load+run %s mismatches=%d/%d\n", bad[0] ? "FAIL" : "PASS", bad[0], NPIX * CM);
  for (int r = 0; r < REPS && !SPLIT; r++) {
    printf("AE run rep=%d %s mismatches=%d/%d", r, bad[r + 1] ? "FAIL" : "PASS", bad[r + 1], NPIX * CM);
#if !HIDE_CYCLES
    if (!bad[r + 1]) {
      printf(" T1=%d cnt=", t1[r]);
      for (int i = 0; i < 8; i++) printf("%d%s", cnt[r][i], i < 7 ? "," : "");
    }
#endif
    printf("\n");
  }
  printf("AE memory_idle %s\n", memory ? "FAIL" : "PASS");
  bool ok = total == 0 && memory == 0 && recheck <= 0;
  printf("AE result %s\n", ok ? "PASS" : "FAIL");
  exit(ok ? 0 : 1);
}
#endif
