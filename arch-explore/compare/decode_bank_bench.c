// 一個 token 的 decode（1x256x256，WS）：分開「記憶體頻寬」與「scratchpad bank port」兩個限制。
// 同一組 mvin／preload／compute 指令、同樣的資料量與順序，只改兩件事：B 放哪個 bank、B 從 DRAM 還是 L2 來。
//   ONE ：B 全部放 bank 2（Gemmini 的 tiled matmul 在 16x16 也是把 B 全部放在同一個 bank）
//   ROT2：每個 mvin 的 B 輪流放 bank 2、3
//   ROT3：每個 mvin 的 B 輪流放 bank 1、2、3
//   字尾 _D：A、B 只在 DRAM；_L：A、B 已在 L2。A 一律在 bank 0。
// 每次都逐元素比對結果。INJECT=1：期望值改錯 1 bit。
#define main unused_base_main
#include "../gemmini/measure/matmul_bench.c"
#undef main
_Static_assert(DF_WS && M == 1 && K == 256 && N == 256, "this test uses 1x256x256 WS only");
_Static_assert(BANK_NUM == 4 && KB * NB * DIM <= BANK_ROWS, "B must fit in one bank");
enum { ONE, ROT2, ROT3, NLAY };
static uint32_t b_addr(int lay, int g) {   // 第 g 個 mvin 的 B 放在哪裡
  const int nb = lay == ONE ? 1 : lay == ROT2 ? 2 : 3, first = lay == ROT3 ? 1 : 2;
  return (first + g % nb) * BANK_ROWS + g / nb * MAX_BLOCK_LEN * DIM;
}
// B 的位址事先算好：b_addr() 有除法，放在計時區間內會讓 CPU 發指令變慢，影響結果。
static uint32_t addr[KB * NB / MAX_BLOCK_LEN];
static __attribute__((noinline, aligned(64))) uint64_t timed(int lay) {
  uint64_t gb = GARBAGE_BLK;
  for (int g = 0; g < KB * NB / MAX_BLOCK_LEN; g++) *(volatile uint32_t *)&addr[g] = b_addr(lay, g);
  gemmini_extended_config_ld(N, MVIN_SCALE_IDENTITY);
  gemmini_fence();
  uint64_t t0 = read_cycles();
  for (int q = 0; q < KB; q += MAX_BLOCK_LEN) gemmini_extended_mvin((elem_t *)A + q * DIM, A_SP(0, q), MAX_BLOCK_LEN * DIM, 1);
  for (int k = 0, g = 0; k < KB; k++)
    for (int j = 0; j < NB; j += MAX_BLOCK_LEN, g++) {
      uint32_t s = addr[g];
      gemmini_extended_mvin((elem_t *)B + (k * N + j) * DIM, s, MAX_BLOCK_LEN * DIM, DIM);
      for (int q = 0; q < MAX_BLOCK_LEN; q++) {
        PRELOAD(RS(DIM, DIM, s + q * DIM), RS(1, DIM, C_ACC(0, j + q) | (k ? ACC_ACCUM : 0)));
        COMPUTE_FLIP(RS(1, DIM, A_SP(0, k)), gb);
      }
    }
  gemmini_fence();
  return read_cycles() - t0;
}
int main(void) {
  static const char *const names[2][NLAY] = {{"ONE_D", "ROT2_D", "ROT3_D"}, {"ONE_L", "ROT2_L", "ROT3_L"}};
  for (int i = 0; i < DIM; i++) poison_row[i] = POISON;
#if INJECT == 1
  gold[M / 2][N / 2] ^= 1;
#endif
  gemmini_flush(0);
  for (int r = 0; r < 6; r++)
    for (int l2 = 0; l2 < 2; l2++)
      for (int lay = 0; lay < NLAY; lay++) {
        flush_range(A, M * K);
        flush_range(B, K * N);
        if (l2) load_operands();
        poison_scratchpad();
        poison_accumulator();
        poison_c();
        gemmini_extended_config_ex(WEIGHT_STATIONARY, 0, 0, 1, false, false);
        counters_start(SET_MAIN);
        uint64_t cyc = timed(lay);
        record(names[l2][lay], r, SET_MAIN, cyc, 0);
        store_result();
        check_last();
      }
  printf("AE case M=%d K=%d N=%d DIM=%d df=WS inject=%d\n", M, K, N, DIM, INJECT);
  for (int n = 0; n < nrecs; n++) {
    rec_t *r = &recs[n];
    if (r->bad > 0) { printf("AE rec %s rep=%d FAIL mismatches=%d/%d\n", r->kind, r->rep, r->bad, M * N); continue; }
    printf("AE rec %s rep=%d PASS cycles=%d issue=0 set=1 cnt=", r->kind, r->rep, r->cycles);
    for (int i = 0; i < 8; i++) printf("%d%s", r->cnt[i], i < 7 ? "," : "\n");
  }
  printf("AE result %s\n", total_bad == 0 ? "PASS" : "FAIL");
  exit(total_bad == 0 ? 0 : 1);
}
