// P5b 的測試程式：A（只載入）、B／C（矩陣乘法）、D（attention），案例由 cases.py 產生的 CASE_H 決定。
// 每個陣列直接發 LoopMatmul 或 mvin，不呼叫上游的 tiled_matmul_*()（它每次都 fence、每塊都重新設定）。規則見 project-plan.md §3.6「軟體規則」。
// CPU 不碰資料區（植入錯誤 6 除外），所以不比對結果；結果由 host 用 monitor 與 DRAM 的內容比對。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#include CASE_H
#ifndef ORDER
#define ORDER -1                        // 只有 D 有：0、1、2 是 D0、D1、D2
#endif

// ---------- 執行參數：記憶體模型在載入 ELF 之後寫進來，功能測試、量測、植入錯誤才能用同一個 ELF ----------
#ifndef P5B_ARGS
#define P5B_ARGS {0}
#endif
volatile uint64_t p5b_args[8] __attribute__((aligned(64), section(".data"))) = P5B_ARGS;
#define MEASURE p5b_args[0]
#define ACTIVE ((int)p5b_args[1])
#define INJECT ((int)p5b_args[2])
enum { NONE, SKIP_BLOCK, WRONG_INPUT, IDLE_ARRAY, NO_BARRIER, L2_ADDRESS, CPU_OUTPUT };

// ---------- 資料區 ----------
asm(".pushsection .p5b_data,\"aw\",@progbits\n.globl p5b_data_start,p5b_data_end,p5b_out_start,p5b_out_end,p5b_sync\n"
    "p5b_data_start:\n.incbin \"" CASE_BIN "\"\np5b_data_end:\n"
    ".set p5b_out_start, p5b_data_start + " STR(OUT_OFF) "\n.set p5b_out_end, p5b_out_start + " STR(OUT_BYTES) "\n.set p5b_sync, p5b_data_start + " STR(SYNC_OFF) "\n.popsection\n");
extern uint8_t p5b_data_start[], p5b_sync[];
#define L2_ALIAS 0x1000000000ul        // 同一塊 DRAM 不經過 L2 的位址
static uint64_t dma_base;              // p5b_data_start 的 DMA 位址
#define AT(off) (dma_base + (off))
#define EACH __attribute__((aligned(64)))

// ---------- barrier ----------
static volatile uint32_t bar_count EACH, bar_sense EACH;
static struct { uint32_t sense; } EACH own[NHARTS];
static __attribute__((noinline)) void barrier(int h) {
  uint32_t s = own[h].sense ^= 1;
  asm volatile("fence" ::: "memory");
  if (__sync_fetch_and_add(&bar_count, 1) == NHARTS - 1) { bar_count = 0; asm volatile("fence" ::: "memory"); bar_sense = s; }
  else while (bar_sense != s) ;
  asm volatile("fence" ::: "memory");
}

// ---------- Gemmini ----------
#define MVIN(dram, local, cols, rows) ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, dram, ((uint64_t)(rows) << 48) | ((uint64_t)(cols) << 32) | (uint32_t)(local), k_MVIN)
#define MVOUT(dram, local, cols, rows) ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, dram, ((uint64_t)(rows) << 48) | ((uint64_t)(cols) << 32) | (uint32_t)(local), k_MVOUT)
// 列距：A 用 config_ld 的 id 0，weight 用 id 1。縮放倍率一律 1.0，其他倍率每 cycle 只能處理 4 個元素
static inline void configure(size_t a_stride, size_t w_stride, size_t out_stride, float scale) {
  gemmini_extended_config_ex(WEIGHT_STATIONARY, 0, 0, 1, false, false);
  gemmini_extended_config_st(out_stride, NO_ACTIVATION, scale);
  gemmini_extended3_config_ld(a_stride, MVIN_SCALE_IDENTITY, false, 0);
  gemmini_extended3_config_ld(w_stride, MVIN_SCALE_IDENTITY, false, 1);
}
#define BLK(x) (((x) + DIM - 1) / DIM)
#define PAD(x) (BLK(x) * DIM - (x))
// 一塊 LoopMatmul：out(m x n) = 或 += a(m x k) x w(k x n)。out = 0：還有下一段要累加，結果留在 accumulator。
static inline __attribute__((always_inline)) void block(uint64_t a, size_t a_stride, uint64_t w, size_t w_stride, uint64_t out, size_t out_stride, int m, int k, int n, bool first) {
  gemmini_loop_ws(BLK(m), BLK(n), BLK(k), PAD(m), PAD(n), PAD(k), a, w, 0, out, a_stride, w_stride, 0, out_stride, 0, 0, 0, 0, !first, NO_ACTIVATION, 0, 0, 0);
}
// 植入錯誤用，h 是這個陣列。平常 skip = -1、cpu = false
struct bug { int skip, count; bool cpu; int input; };
#define SKIPPED(b) ((b)->count++ == (b)->skip)

#if CASE_KIND == 'A'
// ---------- A、AI、ACHK、AICHK：連續位址的 mvin，每個 DIM 列、每列 64 bytes ----------
#define ROW 64
#if TO_ACC                              // int32 載入 accumulator；寫回時要讀完整的 32 bits
#define COLS (ROW / 4)
#define LOCAL (1u << 31)
#define LOCAL_OUT (1u << 31 | 1u << 29)
#define LOCAL_ROWS ACC_ROWS
#else
#define COLS ROW
#define LOCAL 0
#define LOCAL_OUT 0
#define LOCAL_ROWS (BANK_NUM * BANK_ROWS)
#endif
#define STEP (BLK(COLS) * DIM)          // 一個 mvin 佔幾列
#define FULL (LOCAL_ROWS / STEP)        // 幾個 mvin 放滿
#define BYTES (DIM * ROW)
_Static_assert(MVINS % FULL == 0, "the last fill must cover the whole memory");
#ifndef IN_STRIDE
#define IN_AT(offset) (offset)
static void setup(void) { configure(ROW, ROW, ROW, 1.0f); }
static __attribute__((noinline)) void load(uint64_t from, int n) {
  uint32_t row = 0;
  for (int i = 0; i < n; i++, from += BYTES) {
    MVIN(from, LOCAL | row, COLS, DIM);
    row += STEP; if (row == LOCAL_ROWS) row = 0;
  }
}
#define LOAD(in, first, n) load(AT((in) + (first) * BYTES), n)
#else
// 分開放的輸入（§3.9）：一列 IN_COLS 個 mvin 並排，相鄰兩列隔 IN_STRIDE bytes。IN_AT：連續存放時的第幾個 byte，實際在哪裡
#define IN_AT(offset) ((offset) / BYTES / IN_COLS * (DIM * IN_STRIDE) + (offset) / BYTES % IN_COLS * ROW + (offset) % BYTES / ROW * IN_STRIDE + (offset) % ROW)
static void setup(void) { configure(IN_STRIDE, ROW, ROW, 1.0f); }
static __attribute__((noinline)) void load(uint64_t in, int first, int n) {
  uint64_t from = in + IN_AT(first * BYTES);
  uint32_t row = 0;
  for (int i = 0, col = first % IN_COLS; i < n; i++) {
    MVIN(from, LOCAL | row, COLS, DIM);
    from += ROW; if (++col == IN_COLS) { col = 0; from += DIM * IN_STRIDE - IN_COLS * ROW; }
    row += STEP; if (row == LOCAL_ROWS) row = 0;
  }
}
#define LOAD(in, first, n) load(AT(in), first, n)
#endif
static __attribute__((noinline)) void store(int h, int part, uint64_t from, bool cpu) {      // from：這一批的第一個 byte，用連續存放時的位置算
  uint32_t to = OUT[h] + part * FULL * BYTES;
  for (int i = 0; i < FULL - cpu; i++) MVOUT(AT(to + i * BYTES), LOCAL_OUT | i * STEP, COLS, DIM);
  gemmini_fence();
  if (cpu) for (int i = (FULL - 1) * BYTES; i < FULL * BYTES; i++) p5b_data_start[to + i] = p5b_data_start[IN[h] + IN_AT(from - IN[h] + i)];
}
static void work(int h, struct bug *b) {
#if CHECK_ALL                           // 每載滿一次就全部寫回，載入的每個 byte 都比對得到
  for (int p = 0; p < MVINS / FULL; p++) {
    LOAD(IN[b->input], p * FULL, FULL - (b->skip >= 0 && p == MVINS / FULL - 1)); gemmini_fence();
    store(h, p, IN[h] + p * FULL * BYTES, b->cpu && p == MVINS / FULL - 1);
  }
#else
  LOAD(IN[b->input], 0, MVINS - (b->skip >= 0));
#endif
}
static void after(int h, struct bug *b) {
#if !CHECK_ALL
  store(h, 0, IN[h] + (MVINS - FULL) * BYTES, b->cpu);
#endif
}

#else
// ---------- 植入錯誤 6：最後一塊輸出改由 CPU 寫到經過 L2 的位址，正確的值會留在快取，DRAM 是舊的 ----------
asm(".pushsection .data\nlast_gold:\n.incbin \"" CASE_LAST "\"\n.popsection\n");
extern const uint8_t last_gold[];
static void cpu_output(void) {
  for (int i = 0; i < LAST_ROWS; i++)
    for (int j = 0; j < LAST_COLS; j++) ((volatile uint8_t *)p5b_data_start)[LAST_OFF + i * LAST_STRIDE + j] = last_gold[i * LAST_COLS + j];
}
static void after(int h, struct bug *b) { if (b->cpu) cpu_output(); }
#endif

#if CASE_KIND == 'B'
// ---------- B、C：C(MxN) = A(MxK) x W(KxN)，全部的塊連續排入，中間不 fence、不重新設定 ----------
#ifndef A_STRIDE
#define A_STRIDE K                      // A 的列距；每列多留 64 bytes 的案例由標頭檔定義（§3.7）
#endif
#ifndef W_STRIDE
#define W_STRIDE TN                     // weight 的列距；分用記憶體通道的案例由標頭檔定義（§3.9）
#endif
static void setup(void) { configure(A_STRIDE, W_STRIDE, N, SCALE); }
static __attribute__((noinline)) void work(int h, struct bug *b) {
  const uint64_t a = AT(ACT[b->input]), out = AT(OUT[h]);
  uint64_t w = AT(WEIGHT[h]);            // weight 依切塊連續存放
  for (int n = 0; n < N; n += TN)
    for (int k = 0; k < K; k += TK, w += TK * W_STRIDE) {
      const bool last = k + TK == K;
      if (SKIPPED(b)) continue;
      block(a + k, A_STRIDE, w, W_STRIDE, last && !(b->cpu && n + TN == N) ? out + n : 0, N, M, TK, TN, k == 0);
    }
}
#endif

#if CASE_KIND == 'D'
// ---------- D：一個 KV head 是兩段矩陣乘法。第一段 S = Q x K 轉置（切 N），第二段 O = S x V（切 K，累加）----------
// S 寫回記憶體再讀回來，中間一定要 fence：Gemmini 不檢查記憶體位址的相依性。
#define S_ROW (Q * CTX)                 // 一個 head 的 bytes
static void setup(void) { configure(DK, TS, CTX, S_SCALE); }
static void setup2(void) { configure(CTX, DK, DK, O_SCALE); }
static inline __attribute__((always_inline)) void stage1(int u, int head, struct bug *b) {
  for (int c = 0; c < CTX; c += TS)
    if (!SKIPPED(b)) block(AT(QUERY[b->input >= 0 ? b->input : u] + head * Q * DK), DK, AT(KEY[u] + (head * CTX + c) * DK), TS, AT(LOGIT[u] + head * S_ROW + c), CTX, Q, DK, TS, true);
}
static inline __attribute__((always_inline)) void stage2(int u, int head, struct bug *b, bool last_head) {
  for (int c = 0; c < CTX; c += TS)
    if (!SKIPPED(b)) block(AT(LOGIT[u] + head * S_ROW + c), CTX, AT(VALUE[u] + (head * CTX + c) * DK), DK,
                           c + TS == CTX && !(b->cpu && last_head) ? AT(OUT[u] + head * Q * DK) : 0, DK, Q, TS, DK, c == 0);
}
static __attribute__((noinline)) void work(int h, struct bug *b) {
#if ORDER == 2                          // D2：全部 head 的第一段，fence 一次，再做第二段。每個陣列一個使用者
  for (int i = 0; i < HEADS; i++) stage1(h, i, b);
  gemmini_fence(); setup2();
  for (int i = 0; i < HEADS; i++) stage2(h, i, b, i == HEADS - 1);
#elif ORDER == 1                        // D1：4 個陣列合做一個使用者，每個陣列 2 個 head，做完 barrier 再換下一個使用者
  const int n = HEADS / NHARTS;
  for (int u = 0; u < NHARTS; u++) {
    if (u) { gemmini_fence(); barrier(h); setup(); }
    for (int i = h * n; i < (h + 1) * n; i++) stage1(u, i, b);
    gemmini_fence(); setup2();
    for (int i = h * n; i < (h + 1) * n; i++) stage2(u, i, b, u == NHARTS - 1 && i == HEADS - 1);
  }
#else                                   // D0：分工同 D2，但照上游函式庫，每一段都 fence 並重新設定
  for (int i = 0; i < HEADS; i++) {
    if (i) { gemmini_fence(); setup(); }
    stage1(h, i, b);
    gemmini_fence(); setup2();
    stage2(h, i, b, i == HEADS - 1);
  }
#endif
}
#endif

// ---------- 和 monitor 核對時間起點 ----------
// 把各 CPU 的 mcycle 對齊。mcycle 在 wfi 時會停（rocket-chip CSR.scala 595、1163 行），而 bootrom 是一個一個叫醒 CPU，
// 所以一開始各差幾十 cycles。做法：全部停在 wfi，由同一個 timer 時刻一起叫醒，醒來就歸零。之後到印出結果為止都不再用 wfi。
#define MTIME (*(volatile uint64_t *)0x200bff8)
#define MTIMECMP(h) (((volatile uint64_t *)0x2004000)[h])
static __attribute__((noinline)) void align_mcycle(int h) {
  static volatile uint64_t wake EACH;
  uint64_t pending;
  asm volatile("csrci mstatus, 8");      // 只要被叫醒，不要進中斷處理
  barrier(h); if (h == 0) wake = MTIME + 3; barrier(h);
  MTIMECMP(h) = wake;
  asm volatile("csrw mie, %1\nfence\n.balign 64\n1: wfi\ncsrr %0, mip\nandi %0, %0, 0x80\nbeqz %0, 1b\ncsrw mcycle, x0\ncsrw mie, x0" : "=&r"(pending) : "r"(0x80ul));
  MTIMECMP(h) = -1ul;
}
// 讀 mcycle 與發 mvin 放在同一條指令快取 line，兩者之間才不會隔一次快取 miss
static __attribute__((noinline)) uint64_t sync_mark(int h) {
  uint64_t t;
  gemmini_extended3_config_ld(64, MVIN_SCALE_IDENTITY, false, 0);
  gemmini_fence();
  asm volatile(".balign 64\ncsrr %0, mcycle\n.insn r CUSTOM_3, 3, " STR(k_MVIN) ", x0, %1, %2\n"
               : "=&r"(t) : "r"(AT(SYNC_OFF) + 64 * h), "r"(1ul << 48 | 64ul << 32));
  gemmini_fence();
  return t;
}

// ---------- 主程式 ----------
static struct { uint64_t sync; struct { uint64_t start, issued, end, barrier; } rep[REPS]; } EACH t[NHARTS];
static volatile uint32_t turn EACH;     // 植入錯誤 4：輪到誰
// 全部的輸出排成一個字串，最後送一次：每送一次都要等模擬器由序列埠讀走，要一萬多 cycles
void printstr(const char *s);
static char text[4096], *end_of_text = text;
#define PRINT(...) (end_of_text += sprintf(end_of_text, __VA_ARGS__))
static void print_cycle(const char *name, uint64_t v) {      // 沒有量測時不可以輸出 cycle 數
  if (MEASURE) PRINT(" %s=%ld", name, v); else PRINT(" %s=-", name);
}
void thread_entry(int h, int nc) {
  const int active = ACTIVE, inject = INJECT;
  const bool last = h == active - 1, on = h < active;
  if (active < 1 || active > NHARTS || inject > CPU_OUTPUT || (CASE_KIND == 'D' && active != NHARTS) || (ORDER == 1 && inject == NO_BARRIER)
      || (inject == CPU_OUTPUT && active != NHARTS)) {      // D 的分工固定用 4 個陣列；D1 的工作中間還有 barrier，不能先後執行；last_gold 是最後一個陣列的
    if (h == 0) { printstr("P5B error: bad arguments\n"); exit(2); }
    while (1) ;
  }
  dma_base = (uint64_t)p5b_data_start + (inject == L2_ADDRESS ? 0 : L2_ALIAS);      // 每個 CPU 寫同一個值
  if (h == 0) PRINT("P5B args measure=%d active=%d inject=%d harts=%d dim=%d case=%s\n", (int)MEASURE, active, inject, NHARTS, DIM, CASE_NAME);
  gemmini_flush(0);
  align_mcycle(h);
  t[h].sync = sync_mark(h);
  for (int r = 0; r < REPS; r++) {
    struct bug b = {.skip = inject == SKIP_BLOCK && last ? BLOCKS - 2 : -1, .cpu = inject == CPU_OUTPUT && last,
                    .input = inject == WRONG_INPUT && h == 1 ? 0 : CASE_KIND == 'D' ? -1 : h};
    setup(); gemmini_fence();
    t[h].rep[r].barrier = read_cycles();
    if (inject != NO_BARRIER) barrier(h);
    else if (on) while (turn != r * active + h) ;
    uint64_t start = read_cycles(), issued = start, end = start;
    if (on && !(inject == IDLE_ARRAY && last)) {
      work(h, &b);
      issued = read_cycles();
      gemmini_fence();
      end = read_cycles();
      after(h, &b);
    }
    if (inject == NO_BARRIER && on) turn = r * active + h + 1;
    t[h].rep[r].start = start; t[h].rep[r].issued = issued; t[h].rep[r].end = end;
  }
  barrier(h);
  if (h) while (1) asm volatile("wfi");
  for (int i = 0; i < NHARTS; i++) { PRINT("P5B sync hart=%d", i); print_cycle("cpu", t[i].sync); PRINT("\n"); }
  for (int r = 0; r < REPS; r++)
    for (int i = 0; i < active; i++) {
      PRINT("P5B rep=%d hart=%d", r + 1, i);
      print_cycle("start", t[i].rep[r].start); print_cycle("issued", t[i].rep[r].issued); print_cycle("end", t[i].rep[r].end); print_cycle("barrier", t[i].rep[r].barrier);
      PRINT("\n");
    }
  PRINT("P5B done\n");
  printstr(text);
  exit(0);
}
int main(void) { return 0; }
