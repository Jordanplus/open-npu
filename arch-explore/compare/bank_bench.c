// 單獨測試「scratchpad bank 衝突會不會讓計算變慢」。case 固定 128x128x128、WS，A 全部在 bank 0。
// 每一組的 preload／compute 指令數完全相同；BNK2 與 BNK3 的 mvin 指令、來源與資料量也完全相同，只差寫入哪個 bank。
//   BNK0：B 在 bank 2（與正式的 T1 相同，沒有衝突）
//   BNK1：B 與 A 同在 bank 0（Gemmini 的 tiled matmul 把 A、B 放在同半個 scratchpad 的頭尾，會出現這種情況）
//   BNK2：B 在 bank 2，計算期間 DMA 從 L2 載入不相干的資料到 bank 1（沒有人用）
//   BNK3：同 BNK2，但寫到 bank 0 的空閒區（與 A 的讀取搶同一個 bank）
// 每次都逐元素比對結果。INJECT=1：期望值改錯 1 bit。
#define main unused_base_main
#include "../gemmini/measure/matmul_bench.c"
#undef main
_Static_assert(DF_WS && M == 128 && K == 128 && N == 128, "this test uses 128x128x128 WS only");
_Static_assert(MB * KB * DIM * 4 <= BANK_ROWS, "A, B and the dummy area must share one bank");
#define A_ROWS (MB * KB * DIM)
#define DUMMY_ROWS (2 * DIM)
static elem_t dummy[DIM][MAX_BLOCK_LEN * DIM] __attribute__((aligned(4096)));

static void load_b(uint32_t base) {
  gemmini_extended_config_ld(N, MVIN_SCALE_IDENTITY);
  for (int k = 0; k < KB; k++)
    for (int j = 0; j < NB; j += MAX_BLOCK_LEN)
      gemmini_extended_mvin((elem_t *)B + (k * N + j) * DIM, base + (k * NB + j) * DIM, MAX_BLOCK_LEN * DIM, DIM);
  gemmini_fence();
}
static __attribute__((noinline, aligned(64))) uint64_t timed(uint32_t bbase, uint32_t dma, int with_dma) {
  uint64_t g = GARBAGE_BLK, bd = RS(DIM, DIM, bbase), a0 = RS(DIM, DIM, A_SP(0, 0)), c0 = RS(DIM, DIM, C_ACC(0, 0));
  gemmini_extended_config_ld(MAX_BLOCK_LEN * DIM, MVIN_SCALE_IDENTITY);
  gemmini_fence();
  uint64_t t0 = read_cycles();
  for (int k = 0; k < KB; k++, a0 += DIM) {
    uint64_t cj = c0;
    for (int j = 0; j < NB; j++, bd += DIM, cj += DIM) {
      uint64_t a = a0, c = cj;
      if (with_dma) gemmini_extended_mvin(dummy, dma, MAX_BLOCK_LEN * DIM, DIM);
      PRELOAD(bd, c);
      COMPUTE_FLIP(a, g);
      for (int i = 1; i < MB; i++) { a += KB * DIM; c += NB * DIM; PRELOAD(g, c); COMPUTE_STAY(a, g); }
    }
    c0 |= ACC_ACCUM;
  }
  gemmini_fence();
  return read_cycles() - t0;
}
int main(void) {
  static const char *const names[] = {"BNK0", "BNK1", "BNK2", "BNK3"};
  for (int i = 0; i < DIM; i++) poison_row[i] = POISON;
#if INJECT == 1
  gold[M / 2][N / 2] ^= 1;
#endif
  gemmini_flush(0);
  load_operands();
  for (int r = 0; r < 4; r++)
    for (int v = 0; v < 4; v++) {
      uint32_t bbase = v == 1 ? A_ROWS : B_BASE;
      load_b(bbase);
      poison_accumulator();
      poison_c();
      gemmini_extended_config_ex(WEIGHT_STATIONARY, 0, 0, 1, false, false);
      counters_start(SET_EX);
      uint64_t cyc = timed(bbase, v == 3 ? 2 * A_ROWS : BANK_ROWS, v >= 2);
      record(names[v], r, SET_EX, cyc, 0);
      store_result();
      check_last();
    }
  printf("AE case M=%d K=%d N=%d DIM=%d df=WS inject=%d\n", M, K, N, DIM, INJECT);
  for (int n = 0; n < nrecs; n++) {
    rec_t *r = &recs[n];
    if (r->bad > 0) { printf("AE rec %s rep=%d FAIL mismatches=%d/%d\n", r->kind, r->rep, r->bad, M * N); continue; }
    printf("AE rec %s rep=%d PASS cycles=%d issue=0 set=0 cnt=", r->kind, r->rep, r->cycles);
    for (int i = 0; i < 8; i++) printf("%d%s", r->cnt[i], i < 7 ? "," : "\n");
  }
  printf("AE result %s\n", total_bad == 0 ? "PASS" : "FAIL");
  exit(total_bad == 0 ? 0 : 1);
}
