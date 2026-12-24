// 量測一個 case 在一種 dataflow 下的 T1 與 T2（bare-metal，跑在 Rocket + Gemmini RTL 上）。
//
// C(MxN) = A(MxK) x B(KxN)，A、B 為 int8，C 為 int32。
//
// T1（只算計算）：A、B 已在 scratchpad。t0 在第一個 preload 之前讀，t1 在 fence 之後讀；
//                 fence 會等到最後一列結果寫入 accumulator、Gemmini 不再 busy。
// T2（端到端）  ：A、B、C 都在主記憶體，用 Gemmini 自己的 tiled_matmul_outer()（tile 大小事先算好）。
//   T2C：A、B、C 都不在 L2（量測前逐 line flush 到 DRAM）。這是主要的 T2。
//   T2W：A、B 已在 L2，C 不在
//   T2H：A、B、C 的 line 都已在 L2（沒有任何 DRAM 存取）
//   T2A：同 T2C，但改呼叫 tiled_matmul_auto()，多了 CPU 上搜尋 tile 大小的時間
//   T2S：tiled_matmul_outer() 給 M=0，迴圈一次都不跑，只剩 CPU 上的除法與設定指令。沒有結果矩陣可比對。
// LDC / LDW   ：只把 A、B 載入 scratchpad（分別從 DRAM、從 L2），用來得到這個記憶體系統實際的讀取頻寬。
//               載入後接著跑一次 T1 並比對結果，確認載入的資料正確。
// 注意：結果寫到 L2 就算完成，沒有等它寫回 DRAM。
//
// 每一次量測之後都比對整個結果矩陣；比對不過就印 FAIL，不印 cycle 數。
// 每次量測前把 accumulator 與 C 緩衝區填成錯誤值，避免前一次的正確結果殘留而誤判 PASS。
//
// 編譯參數：CASE_M CASE_K CASE_N DF_WS(1=WS,0=OS) DATA_DIR；INJECT=1/2/3 為 negative test。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#include "include/gemmini_counter.h"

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
// 第 b 個 block 實際的列數／行數（最後一個 block 可能不滿 DIM）
#define LEN(x, b) ((b) == BLK(x) - 1 ? (x) - (b) * DIM : DIM)

#define INCBIN(sym, file) \
  asm(".pushsection .data\n.balign 4096\n.globl " #sym "\n" #sym ":\n.incbin \"" DATA_DIR "/" file "\"\n.balign 64\n.popsection\n")
INCBIN(A, "A.bin");
INCBIN(B, "B.bin");
INCBIN(gold, "gold.bin");
extern elem_t A[M][K], B[K][N];
extern acc_t gold[M][N];
static acc_t C[M][N] __attribute__((aligned(4096)));
static acc_t poison_row[DIM] __attribute__((aligned(64)));
#define POISON 0x5a5a5a5a

// ---------- scratchpad / accumulator 配置 ----------
// A 放 bank 0-1、B 放 bank 2-3：每個 cycle 都要同時讀 A 與 B，分開放才不會搶同一個 single-port bank。
#define B_BASE (2 * BANK_ROWS)
_Static_assert(MB * KB * DIM <= 2 * BANK_ROWS, "A does not fit in scratchpad banks 0-1");
_Static_assert(KB * NB * DIM <= 2 * BANK_ROWS, "B does not fit in scratchpad banks 2-3");
_Static_assert(MB * NB * DIM <= ACC_ROWS, "C does not fit in the accumulator");
#define A_SP(i, k) ((uint32_t)(((i) * KB + (k)) * DIM))
#define B_SP(k, j) ((uint32_t)(B_BASE + ((k) * NB + (j)) * DIM))
#define ACC_ADDR (1u << 31)
#define ACC_ACCUM (1u << 30)
#define ACC_FULL (1u << 29)
#define C_ACC(i, j) (ACC_ADDR | (uint32_t)(((i) * NB + (j)) * DIM))

// ---------- 快取控制 ----------
// SiFive InclusiveCache 的 Flush64 暫存器：寫入位址後把該 line 寫回 DRAM 並從 L2（含 L1）移除。
#define L2_FLUSH64 (*(volatile uint64_t *)0x2010200)
static void flush_range(const void *p, size_t bytes) {
  asm volatile("fence");
  for (uintptr_t a = (uintptr_t)p & ~63ul; a < (uintptr_t)p + bytes; a += 64) L2_FLUSH64 = a;
  asm volatile("fence");
}

// ---------- Gemmini counter ----------
// SET_EX 看 execute controller；SET_MAIN 把時間分成 LD/ST/EX 各自忙碌的組合；SET_MEM 看 DMA。
enum { SET_EX, SET_MAIN, SET_MEM, SET_SPAN, NSETS };
static const uint8_t counter_sets[NSETS][8] = {
  {MAIN_EX_CYCLES, EXE_ACTIVE_CYCLE, EXE_FLUSH_CYCLE, EXE_PRELOAD_HAZ_CYCLE,
   EXE_OVERLAP_HAZ_CYCLE, EXE_CONTROL_Q_BLOCK_CYCLE, RESERVATION_STATION_ACTIVE_CYCLES, MAIN_LD_CYCLES},
  {MAIN_LD_CYCLES, MAIN_ST_CYCLES, MAIN_EX_CYCLES, MAIN_LD_ST_CYCLES,
   MAIN_LD_EX_CYCLES, MAIN_ST_EX_CYCLES, MAIN_LD_ST_EX_CYCLES, EXE_ACTIVE_CYCLE},
  {RDMA_BYTES_REC, WDMA_BYTES_SENT, RDMA_TL_WAIT_CYCLES, WDMA_TL_WAIT_CYCLES,
   RDMA_ACTIVE_CYCLE, WDMA_ACTIVE_CYCLE, DMA_TLB_MISS_CYCLE, RDMA_TOTAL_LATENCY},
  {RESERVATION_STATION_ACTIVE_CYCLES, LOOP_MATMUL_ACTIVE_CYCLES, WDMA_TOTAL_LATENCY, WDMA_ACTIVE_CYCLE,
   STORE_ACTIVE_CYCLE, STORE_DMA_WAIT_CYCLE, STORE_SCRATCHPAD_WAIT_CYCLE, RESERVATION_STATION_FULL_CYCLES},
};
static void counters_start(int set) {
  for (int i = 0; i < 8; i++) counter_configure(i, counter_sets[set][i]);
  counter_reset();
  gemmini_fence();
}

// ---------- 量測紀錄：全部跑完才印，避免 printf 影響後面的量測 ----------
typedef struct { const char *kind; int rep, set, bad; uint32_t cycles, issue, cnt[8]; } rec_t;
static rec_t recs[48];
static int nrecs;
static int total_bad;

static int compare(void) {
  int bad = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) bad += C[i][j] != gold[i][j];
  return bad;
}
static void record(const char *kind, int rep, int set, uint64_t cycles, uint64_t issue) {
  rec_t *r = &recs[nrecs++];
  r->kind = kind; r->rep = rep; r->set = set; r->cycles = cycles; r->issue = issue;
  for (int i = 0; i < 8; i++) r->cnt[i] = counter_read(i);
}
static void check_last(void) { total_bad += recs[nrecs - 1].bad = compare(); }

static void poison_c(void) {
  uint64_t *p = (uint64_t *)C;
  for (size_t i = 0; i < sizeof(C) / 8; i++) p[i] = ((uint64_t)POISON << 32) | POISON;
  if (sizeof(C) & 4) C[M - 1][N - 1] = POISON;
  flush_range(C, sizeof(C));
}

// ---------- T1 ----------
#define RS(rows, cols, addr) (((uint64_t)(rows) << 48) | ((uint64_t)(cols) << 32) | (uint32_t)(addr))
#define PRELOAD(rs1, rs2) do { ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_PRELOAD); } while (0)
#define COMPUTE_FLIP(rs1, rs2) do { ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_COMPUTE_PRELOADED); } while (0)
#define COMPUTE_STAY(rs1, rs2) do { ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_COMPUTE_ACCUMULATE); } while (0)
#define NOPS(n) asm volatile(".rept %0\nnop\n.endr" :: "i"(n))
#define GARBAGE_BLK RS(DIM, DIM, GARBAGE_ADDR)
// 每一維不是 DIM 的倍數，就是只有一個（不滿的）block，所以整個迴圈的 block 大小是固定的
#define LEN0(x) ((x) < DIM ? (x) : DIM)
_Static_assert((M % DIM == 0 || MB == 1) && (K % DIM == 0 || KB == 1) && (N % DIM == 0 || NB == 1), "unsupported size");
// negative test：漏發最後一個 block
#define LAST_SKIPPED(cond) (INJECT == 2 && (cond))

// 位址都用累加的方式算，讓每個 block 在 CPU 上只需要兩個 RoCC 指令加上少數幾個加法。
// nops：每個 block 額外插入的指令數，用來測試 CPU 發指令還有多少餘裕。

// WS：i 在最內層，同一塊 weight 連續給所有 A block 用；下一塊 weight 的 preload 與前一塊的計算重疊。
static inline __attribute__((always_inline)) void issue_ws(uint64_t g, uint64_t a0, uint64_t bd, uint64_t c0, const int nops) {
  for (int k = 0; k < KB; k++, a0 += DIM) {
    uint64_t cj = c0;
    for (int j = 0; j < NB; j++, bd += DIM, cj += DIM) {
      uint64_t a = a0, c = cj;
      if (LAST_SKIPPED(MB == 1 && k == KB - 1 && j == NB - 1)) break;
      PRELOAD(bd, c);
      COMPUTE_FLIP(a, g);
      if (nops) NOPS(nops);
      for (int i = 1; i < MB; i++) {
        a += KB * DIM; c += NB * DIM;
        if (LAST_SKIPPED(k == KB - 1 && j == NB - 1 && i == MB - 1)) break;
        PRELOAD(g, c);
        COMPUTE_STAY(a, g);
        if (nops) NOPS(nops);
      }
    }
    c0 |= ACC_ACCUM;
  }
}
// OS：k 在最內層，整個內積累加在 PE 內，最後一個 k 才把結果送到 accumulator。
static inline __attribute__((always_inline)) void issue_os(uint64_t g, uint64_t a0, uint64_t b00, uint64_t c, const int nops) {
  for (int i = 0; i < MB; i++, a0 += KB * DIM) {
    uint64_t b0 = b00;
    for (int j = 0; j < NB; j++, b0 += DIM, c += DIM) {
      uint64_t a = a0, b = b0;
      if (LAST_SKIPPED(i == MB - 1 && j == NB - 1)) break;
      PRELOAD(g, KB == 1 ? c : g);
      COMPUTE_FLIP(a, b);
      if (nops) NOPS(nops);
      for (int k = 1; k < KB; k++) {
        a += DIM; b += NB * DIM;
        PRELOAD(g, k == KB - 1 ? c : g);
        COMPUTE_STAY(a, b);
        if (nops) NOPS(nops);
      }
    }
  }
}

#define DEFINE_T1(name, nops)                                              \
  static __attribute__((noinline, aligned(64))) void name(uint64_t *cyc, uint64_t *iss) { \
    uint64_t g = GARBAGE_BLK;                                              \
    uint64_t a = RS(LEN0(M), LEN0(K), A_SP(0, 0));                         \
    uint64_t b = RS(LEN0(K), LEN0(N), B_SP(0, 0));                         \
    uint64_t c = RS(LEN0(M), LEN0(N), C_ACC(0, 0));                        \
    /* 強迫編譯器在 t0 之前就把這些常數放進暫存器 */                       \
    asm volatile("" : "+r"(g), "+r"(a), "+r"(b), "+r"(c));                 \
    gemmini_fence();                                                       \
    uint64_t t0 = read_cycles();                                           \
    if (DF_WS) issue_ws(g, a, b, c, nops); else issue_os(g, a, b, c, nops); \
    uint64_t ti = read_cycles();                                           \
    gemmini_fence();                                                       \
    uint64_t t1 = read_cycles();                                           \
    *cyc = t1 - t0; *iss = ti - t0;                                        \
  }
DEFINE_T1(t1_plain, 0)
DEFINE_T1(t1_nop4, 4)
DEFINE_T1(t1_nop16, 16)
typedef void (*t1_fn)(uint64_t *, uint64_t *);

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
  for (int r = 0; r < ACC_ROWS; r += DIM) gemmini_extended_mvin(poison_row, ACC_ADDR | r, DIM, DIM);
  gemmini_fence();
}
static void store_result(void) {
  gemmini_extended_config_st(N * sizeof(acc_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
  for (int i = 0; i < MB; i++)
    for (int j = 0; j < NB; j++)
      gemmini_extended_mvout((acc_t *)C + (i * N + j) * DIM, C_ACC(i, j) | ACC_FULL, LEN(N, j), LEN(M, i));
  gemmini_fence();
}
static void run_t1(const char *kind, t1_fn fn, int rep) {
  uint64_t cyc, iss;
  poison_accumulator();
  poison_c();
  gemmini_extended_config_ex(DF_WS ? WEIGHT_STATIONARY : OUTPUT_STATIONARY, 0, 0, 1, false, false);
  counters_start(SET_EX);
  fn(&cyc, &iss);
  record(kind, rep, SET_EX, cyc, iss);
  store_result();
  check_last();
}

// ---------- 載入頻寬 ----------
static void poison_scratchpad(void) {
  gemmini_extended_config_ld(0, MVIN_SCALE_IDENTITY);
  for (int r = 0; r < BANK_NUM * BANK_ROWS; r += DIM) gemmini_extended_mvin(poison_row, r, DIM, DIM);
  gemmini_fence();
}
static void run_load(const char *kind, bool in_l2, int rep) {
  uint64_t cyc, iss;
  flush_range(A, M * K);
  flush_range(B, K * N);
  if (in_l2) load_operands();
  poison_scratchpad();
  poison_accumulator();
  poison_c();
  gemmini_extended_config_ex(DF_WS ? WEIGHT_STATIONARY : OUTPUT_STATIONARY, 0, 0, 1, false, false);
  counters_start(SET_MEM);
  uint64_t t0 = read_cycles();
  load_operands();
  cyc = read_cycles() - t0;
  record(kind, rep, SET_MEM, cyc, 0);
  t1_plain(&cyc, &iss);
  store_result();
  check_last();
}

// ---------- T2 ----------
static size_t tI, tJ, tK;
// 與 gemmini.h 的 tiled_matmul_auto() 相同的 tile 搜尋（該函式沒有把搜尋與執行分開）。
static void pick_tiles(void) {
  const size_t spad = DF_WS ? BANK_NUM * BANK_ROWS / 2 : BANK_NUM * BANK_ROWS;
  const size_t acc = DF_WS ? ACC_ROWS / 2 : ACC_ROWS;
  const size_t max_ij = (size_t)sqrt(acc / DIM);
  // 上游兩種 dataflow 的 K 上限都再除以 2（db_partition_rows、partition_rows）
  const size_t max_k = (spad / 2 / DIM) / max_ij;
  tI = MB < max_ij ? MB : max_ij;
  tJ = NB < max_ij ? NB : max_ij;
  tK = KB < max_k ? KB : max_k;
  for (bool more = true; more;) {
    more = false;
    if (tiled_matmul_total_spad_rows(tI, tJ + 1, tK) <= spad && tiled_matmul_total_acc_rows(tI, tJ + 1) <= acc && tJ + 1 <= NB) { tJ++; more = true; }
    if (tiled_matmul_total_spad_rows(tI + 1, tJ, tK) <= spad && tiled_matmul_total_acc_rows(tI + 1, tJ) <= acc && tI + 1 <= MB) { tI++; more = true; }
    if (tiled_matmul_total_spad_rows(tI, tJ, tK + 1) <= spad && tK + 1 <= KB) { tK++; more = true; }
  }
}
static __attribute__((noinline, aligned(64))) uint64_t t2_loop(size_t m) {
  gemmini_fence();
  uint64_t t0 = read_cycles();
  tiled_matmul_outer(m, N, K, (elem_t *)A, (elem_t *)B, NULL, C, K, N, N, N,
                     MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, tI, tJ, tK,
                     NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false, false, false, true, false, 0,
                     DF_WS ? WEIGHT_STATIONARY : OUTPUT_STATIONARY);
  gemmini_fence();
  return read_cycles() - t0;
}
static __attribute__((noinline, aligned(64))) uint64_t t2_auto(size_t m) {
  gemmini_fence();
  uint64_t t0 = read_cycles();
  tiled_matmul_auto(m, N, K, (elem_t *)A, (elem_t *)B, NULL, C, K, N, N, N,
                    MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
                    NO_ACTIVATION, ACC_SCALE_IDENTITY, 0, false, false, false, true, false, 0,
                    DF_WS ? WS : OS);
  gemmini_fence();
  return read_cycles() - t0;
}
enum { IN_DRAM, AB_IN_L2, ABC_IN_L2 };
static void run_t2(const char *kind, uint64_t (*fn)(size_t), int where, int set, int rep) {
  poison_c();
  flush_range(A, M * K);
  flush_range(B, K * N);
  // 經由 Gemmini 的 DMA 讀寫一遍，line 就會留在 L2 而不進 L1
  if (where >= AB_IN_L2) load_operands();
  if (where >= ABC_IN_L2) { poison_accumulator(); store_result(); }
  counters_start(set);
  uint64_t cyc = fn(M);
  record(kind, rep, set, cyc, 0);
  check_last();
}

int main(void) {
  for (int i = 0; i < DIM; i++) poison_row[i] = POISON;
#if INJECT == 1
  gold[M / 2][N / 2] ^= 1;            // 期望值改錯 1 bit
#endif
  gemmini_flush(0);

  // 量測本身的成本：同樣的 fence + rdcycle，中間不發任何指令
  uint32_t empty[4];
  for (int i = 0; i < 4; i++) {
    gemmini_fence();
    uint64_t t0 = read_cycles();
    gemmini_fence();
    empty[i] = read_cycles() - t0;
  }

  load_operands();
  // rep 0 是暖機（指令快取是冷的），照樣比對與印出，但不列入統計
  for (int r = 0; r < 4; r++) run_t1("T1", t1_plain, r);
  for (int r = 0; r < 3; r++) run_t1("T1N4", t1_nop4, r);
  for (int r = 0; r < 3; r++) run_t1("T1N16", t1_nop16, r);

  for (int r = 0; r < 3; r++) run_load("LDC", false, r);
  for (int r = 0; r < 3; r++) run_load("LDW", true, r);

  pick_tiles();
#if INJECT == 3
  A[0][0] ^= 1;                       // 只影響 T2：T1 的運算元已經載入 scratchpad
#endif
  for (int r = 0; r < 6; r++) run_t2("T2C", t2_loop, IN_DRAM, SET_MAIN, r);
  run_t2("T2C", t2_loop, IN_DRAM, SET_MEM, 6);
  run_t2("T2C", t2_loop, IN_DRAM, SET_SPAN, 7);
  run_t2("T2C", t2_loop, IN_DRAM, SET_SPAN, 8);
  for (int r = 0; r < 3; r++) run_t2("T2W", t2_loop, AB_IN_L2, SET_MAIN, r);
  for (int r = 0; r < 3; r++) run_t2("T2H", t2_loop, ABC_IN_L2, SET_MAIN, r);
  for (int r = 3; r < 5; r++) run_t2("T2H", t2_loop, ABC_IN_L2, SET_SPAN, r);
  for (int r = 0; r < 3; r++) run_t2("T2A", t2_auto, IN_DRAM, SET_MEM, r);
  for (int r = 0; r < 3; r++) {
    counters_start(SET_MAIN);
    record("T2S", r, SET_MAIN, t2_loop(0), 0);
    recs[nrecs - 1].bad = -1;
  }

  // 小 case 另外由 Rocket 重算一次期望值，確認 host 算的 gold 沒有錯
  int gold_bad = -1;
#if CASE_M * CASE_K * CASE_N <= 65536
  gold_bad = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      int32_t s = 0;
      for (int k = 0; k < K; k++) s += (int32_t)A[i][k] * B[k][j];
      gold_bad += s != gold[i][j];
    }
#endif

  printf("AE case M=%d K=%d N=%d DIM=%d df=%s inject=%d\n", M, K, N, DIM, DF_WS ? "WS" : "OS", INJECT);
  printf("AE empty %d %d %d %d\n", empty[0], empty[1], empty[2], empty[3]);
  printf("AE tile I=%d J=%d K=%d\n", (int)tI, (int)tJ, (int)tK);
  printf("AE gold_recheck %d\n", gold_bad);
  for (int n = 0; n < nrecs; n++) {
    rec_t *r = &recs[n];
    if (r->bad > 0) { printf("AE rec %s rep=%d FAIL mismatches=%d/%d\n", r->kind, r->rep, r->bad, M * N); continue; }
    printf("AE rec %s rep=%d %s cycles=%d issue=%d set=%d cnt=", r->kind, r->rep, r->bad ? "NOCHECK" : "PASS", r->cycles, r->issue, r->set);
    for (int i = 0; i < 8; i++) printf("%d%s", r->cnt[i], i < 7 ? "," : "\n");
  }
  bool ok = total_bad == 0 && gold_bad <= 0;
  printf("AE result %s\n", ok ? "PASS" : "FAIL");
  exit(ok ? 0 : 1);
}
