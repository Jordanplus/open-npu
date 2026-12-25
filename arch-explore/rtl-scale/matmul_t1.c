// 只量 T1（只算運算、WS）的 bare-metal 程式，給 16x16～128x128 用。
//
// 由 ../gemmini/measure/matmul_bench.c 精簡而來。沒有改的：T1 的定義與計時點、指令的順序、A／B 的 bank 配置、
// 每次之後逐元素比對整個結果、量測前把 accumulator 與 C 填成錯誤值、一次暖機加三次重複。
// 為了在大陣列上跑得完而改的（都不在計時區間內）：
//   - 不量 T2、載入頻寬與多塞 nop 的版本。
//   - 只把會用到的 accumulator 列填錯誤值；C 改由 Gemmini 的 mvout 填，填完由 CPU 抽查每列頭尾。
//   - 四次重複各有自己的 C，全部量完才一起比對，gold 只要讀一遍；一次讀 8 bytes，有任何不同才逐元素數不符的個數。
//   - 所有輸出先排進一個字串，最後一次送出。
// 這份程式在 P3 的 16x16、32x32 RTL 上必須得到和 ../gemmini/measurements.csv 相同的 T1（run_matmul.py selftest）。
//
// C(MxN) = A(MxK) x B(KxN)，A、B 是 int8，C 是 int32。
// 編譯參數：CASE_M CASE_K CASE_N DATA_DIR；INJECT=1（期望值改錯 1 bit）、2（漏發最後一個 block）是 negative test。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#include "include/gemmini_counter.h"
void printstr(const char *s);           // riscv-tests 的 syscalls.c：整個字串一次送出

#ifndef INJECT
#define INJECT 0
#endif
#define M CASE_M
#define K CASE_K
#define N CASE_N
#define BLK(x) (((x) + DIM - 1) / DIM)
#define MB BLK(M)
#define KB BLK(K)
#define NB BLK(N)
#define LEN(x, b) ((b) == BLK(x) - 1 ? (x) - (b) * DIM : DIM)

#define INCBIN(sym, file) \
  asm(".pushsection .data\n.balign 4096\n.globl " #sym "\n" #sym ":\n.incbin \"" DATA_DIR "/" file "\"\n.balign 64\n.popsection\n")
INCBIN(A, "A.bin");
INCBIN(B, "B.bin");
INCBIN(gold, "gold.bin");
extern elem_t A[M][K], B[K][N];
extern acc_t gold[M][N];
#define REPS 4
static acc_t C[REPS][M][N] __attribute__((aligned(4096)));
static acc_t poison_row[DIM] __attribute__((aligned(64)));
#define POISON 0x5a5a5a5a

// A 放 bank 0-1、B 放 bank 2-3
#define B_BASE (2 * BANK_ROWS)
_Static_assert(MB * KB * DIM <= 2 * BANK_ROWS, "A does not fit in scratchpad banks 0-1");
_Static_assert(KB * NB * DIM <= 2 * BANK_ROWS, "B does not fit in scratchpad banks 2-3");
_Static_assert(MB * NB * DIM <= ACC_ROWS, "C does not fit in the accumulator");
_Static_assert((M % DIM == 0 || MB == 1) && (K % DIM == 0 || KB == 1) && (N % DIM == 0 || NB == 1), "unsupported size");
_Static_assert(M * N % 2 == 0, "compare() reads two elements at a time");
#define A_SP(i, k) ((uint32_t)(((i) * KB + (k)) * DIM))
#define B_SP(k, j) ((uint32_t)(B_BASE + ((k) * NB + (j)) * DIM))
#define ACC_ADDR (1u << 31)
#define ACC_ACCUM (1u << 30)
#define ACC_FULL (1u << 29)
#define C_ACC(i, j) (ACC_ADDR | (uint32_t)(((i) * NB + (j)) * DIM))

static void counters_start(void) {
  counter_configure(0, MAIN_EX_CYCLES);
  counter_reset();                      // RTL monitor 以這個指令當作區間開始
  gemmini_fence();
}

// 逐元素比對每一次重複的整個結果，bad[r] 是第 r 次不符的元素數。
static void compare_all(int bad[REPS]) {
  const uint64_t *g = (const uint64_t *)gold;
  const uint64_t *c0 = (const uint64_t *)C[0], *c1 = (const uint64_t *)C[1], *c2 = (const uint64_t *)C[2], *c3 = (const uint64_t *)C[3];
  uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  for (size_t i = 0; i < (size_t)M * N / 2; i++) {
    uint64_t x = g[i];
    d0 |= c0[i] ^ x; d1 |= c1[i] ^ x; d2 |= c2[i] ^ x; d3 |= c3[i] ^ x;
  }
  const uint64_t diff[REPS] = {d0, d1, d2, d3};
  for (int r = 0; r < REPS; r++) {
    bad[r] = 0;
    if (diff[r])
      for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) bad[r] += C[r][i][j] != gold[i][j];
  }
}

// ---------- T1（和 matmul_bench.c 相同） ----------
#define RS(rows, cols, addr) (((uint64_t)(rows) << 48) | ((uint64_t)(cols) << 32) | (uint32_t)(addr))
#define PRELOAD(rs1, rs2) do { ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_PRELOAD); } while (0)
#define COMPUTE_FLIP(rs1, rs2) do { ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_COMPUTE_PRELOADED); } while (0)
#define COMPUTE_STAY(rs1, rs2) do { ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_COMPUTE_ACCUMULATE); } while (0)
#define GARBAGE_BLK RS(DIM, DIM, GARBAGE_ADDR)
#define LEN0(x) ((x) < DIM ? (x) : DIM)
#define LAST_SKIPPED(cond) (INJECT == 2 && (cond))

static inline __attribute__((always_inline)) void issue_ws(uint64_t g, uint64_t a0, uint64_t bd, uint64_t c0) {
  for (int k = 0; k < KB; k++, a0 += DIM) {
    uint64_t cj = c0;
    for (int j = 0; j < NB; j++, bd += DIM, cj += DIM) {
      uint64_t a = a0, c = cj;
      if (LAST_SKIPPED(MB == 1 && k == KB - 1 && j == NB - 1)) break;
      PRELOAD(bd, c);
      COMPUTE_FLIP(a, g);
      for (int i = 1; i < MB; i++) {
        a += KB * DIM; c += NB * DIM;
        if (LAST_SKIPPED(k == KB - 1 && j == NB - 1 && i == MB - 1)) break;
        PRELOAD(g, c);
        COMPUTE_STAY(a, g);
      }
    }
    c0 |= ACC_ACCUM;
  }
}
static __attribute__((noinline, aligned(64))) void t1_plain(uint64_t *cyc, uint64_t *iss) {
  uint64_t g = GARBAGE_BLK;
  uint64_t a = RS(LEN0(M), LEN0(K), A_SP(0, 0));
  uint64_t b = RS(LEN0(K), LEN0(N), B_SP(0, 0));
  uint64_t c = RS(LEN0(M), LEN0(N), C_ACC(0, 0));
  /* 強迫編譯器在 t0 之前就把這些常數放進暫存器 */
  asm volatile("" : "+r"(g), "+r"(a), "+r"(b), "+r"(c));
  gemmini_fence();
  uint64_t t0 = read_cycles();
  issue_ws(g, a, b, c);
  uint64_t ti = read_cycles();
  gemmini_fence();
  uint64_t t1 = read_cycles();
  *cyc = t1 - t0; *iss = ti - t0;
}

static void load_operands(void) {
  gemmini_extended_config_ld(K * sizeof(elem_t), MVIN_SCALE_IDENTITY);
  for (int i = 0; i < MB; i++)
    for (int k = 0; k < KB; k += MAX_BLOCK_LEN) {
      int cols = K - k * DIM < MAX_BLOCK_LEN * DIM ? K - k * DIM : MAX_BLOCK_LEN * DIM;
      gemmini_extended_mvin((elem_t *)A + (i * K + k) * DIM, A_SP(i, k), cols, LEN(M, i));
    }
  gemmini_extended_config_ld(N * sizeof(elem_t), MVIN_SCALE_IDENTITY);
  for (int k = 0; k < KB; k++)
    for (int j = 0; j < NB; j += MAX_BLOCK_LEN) {
      int cols = N - j * DIM < MAX_BLOCK_LEN * DIM ? N - j * DIM : MAX_BLOCK_LEN * DIM;
      gemmini_extended_mvin((elem_t *)B + (k * N + j) * DIM, B_SP(k, j), cols, LEN(K, k));
    }
  gemmini_fence();
}
static void poison_accumulator(void) {
  gemmini_extended_config_ld(0, MVIN_SCALE_IDENTITY);
  for (int r = 0; r < MB * NB * DIM; r += DIM) gemmini_extended_mvin(poison_row, ACC_ADDR | r, DIM, DIM);
  gemmini_fence();
}
static void store_result(int r) {
  gemmini_extended_config_st(N * sizeof(acc_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
  for (int i = 0; i < MB; i++)
    for (int j = 0; j < NB; j++)
      gemmini_extended_mvout((acc_t *)C[r] + (i * N + j) * DIM, C_ACC(i, j) | ACC_FULL, LEN(N, j), LEN(M, i));
  gemmini_fence();
}

int main(void) {
  static uint32_t cycles[REPS], issue[REPS], ex_busy[REPS];
  static char out[1024];
  int poison_bad = 0, total_bad = 0, bad[REPS];
  for (int i = 0; i < DIM; i++) poison_row[i] = POISON;
#if INJECT == 1
  gold[M / 2][N / 2] ^= 1;
#endif
  gemmini_flush(0);
  load_operands();
  // rep 0 是暖機（指令快取是冷的），照樣比對與印出，但不列入統計
  for (int r = 0; r < REPS; r++) {
    uint64_t cyc, iss;
    poison_accumulator();
    store_result(r);
    for (int i = 0; i < M; i++) poison_bad += (C[r][i][0] != POISON) + (C[r][i][N - 1] != POISON);
    gemmini_extended_config_ex(WEIGHT_STATIONARY, 0, 0, 1, false, false);
    counters_start();
    t1_plain(&cyc, &iss);
    ex_busy[r] = counter_read(0);       // RTL monitor 以這個指令當作區間結束
    cycles[r] = cyc; issue[r] = iss;
    store_result(r);
  }
  compare_all(bad);
  char *p = out;
  p += sprintf(p, "AE case M=%d K=%d N=%d DIM=%d df=WS inject=%d poison_bad=%d\n", M, K, N, DIM, INJECT, poison_bad);
  for (int r = 0; r < REPS; r++) {
    total_bad += bad[r];
    if (bad[r]) p += sprintf(p, "AE rec T1 rep=%d FAIL mismatches=%d/%d\n", r, bad[r], M * N);
    else p += sprintf(p, "AE rec T1 rep=%d PASS cycles=%d issue=%d ex_busy=%d\n", r, cycles[r], issue[r], ex_busy[r]);
  }
  bool ok = total_bad == 0 && poison_bad == 0;
  p += sprintf(p, "AE result %s\n", ok ? "PASS" : "FAIL");
  printstr(out);
  exit(ok ? 0 : 1);
}
