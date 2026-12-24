// 找出 T1、T2 差異原因用的加測程式。直接沿用 gemmini/measure/matmul_bench.c 的配置、計時與比對，只換掉 main()。
//
// 新增的量測（每一次都逐元素比對結果；比對不過就不印 cycle 數）：
//   T1S：同 T1，但每個 fold 結束就 fence，下一塊 weight 不會與前一塊的計算重疊（= SCALE-Sim 的假設）
//   STC：只把 C（int32）從 accumulator 寫出去，C 不在 L2
//   T8C：同 T2C，但 C 以 int8 輸出（乘 2^-s、四捨六入五成雙、飽和），C 不在 L2。只有 WS
// INJECT=1：期望值改錯（int32 與 int8 都改）；INJECT=2：T1、T1S 漏發最後一個 block。
#define main unused_base_main
#include "../gemmini/measure/matmul_bench.c"
#undef main

static elem_t C8[M][N] __attribute__((aligned(4096)));
static elem_t gold8[M][N] __attribute__((aligned(4096)));
static int shift8;

// ---------- T1S ----------
static __attribute__((noinline, aligned(64))) void t1_serial(uint64_t *cyc, uint64_t *iss) {
  uint64_t g = GARBAGE_BLK;
  gemmini_fence();
  uint64_t t0 = read_cycles();
  if (DF_WS) {
    for (int k = 0; k < KB; k++)
      for (int j = 0; j < NB; j++) {
        for (int i = 0; i < MB; i++) {
          if (LAST_SKIPPED(k == KB - 1 && j == NB - 1 && i == MB - 1)) break;
          PRELOAD(i ? g : RS(LEN0(K), LEN0(N), B_SP(k, j)), RS(LEN0(M), LEN0(N), C_ACC(i, j) | (k ? ACC_ACCUM : 0)));
          if (i) COMPUTE_STAY(RS(LEN0(M), LEN0(K), A_SP(i, k)), g);
          else COMPUTE_FLIP(RS(LEN0(M), LEN0(K), A_SP(i, k)), g);
        }
        gemmini_fence();
      }
  } else {
    for (int i = 0; i < MB; i++)
      for (int j = 0; j < NB; j++) {
        if (LAST_SKIPPED(i == MB - 1 && j == NB - 1)) break;
        for (int k = 0; k < KB; k++) {
          PRELOAD(g, k == KB - 1 ? RS(LEN0(M), LEN0(N), C_ACC(i, j)) : g);
          if (k) COMPUTE_STAY(RS(LEN0(M), LEN0(K), A_SP(i, k)), RS(LEN0(K), LEN0(N), B_SP(k, j)));
          else COMPUTE_FLIP(RS(LEN0(M), LEN0(K), A_SP(i, k)), RS(LEN0(K), LEN0(N), B_SP(k, j)));
        }
        gemmini_fence();
      }
  }
  uint64_t t1 = read_cycles();
  *cyc = t1 - t0; *iss = 0;
}

// ---------- STC ----------
static void run_store(int rep) {
  uint64_t cyc, iss;
  poison_accumulator();
  gemmini_extended_config_ex(DF_WS ? WEIGHT_STATIONARY : OUTPUT_STATIONARY, 0, 0, 1, false, false);
  t1_plain(&cyc, &iss);
  poison_c();
  counters_start(SET_MAIN);
  uint64_t t0 = read_cycles();
  store_result();
  record("STC", rep, SET_MAIN, read_cycles() - t0, 0);
  check_last();
}

// ---------- T8C ----------
static void make_gold8(void) {
  int32_t peak = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) { int32_t v = gold[i][j] < 0 ? -gold[i][j] : gold[i][j]; if (v > peak) peak = v; }
  shift8 = 1;
  while ((peak >> shift8) > 127) shift8++;
  int32_t half = 1 << (shift8 - 1);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      int32_t v = gold[i][j], q = v >> shift8, r = v - (q << shift8);
      if (r > half || (r == half && (q & 1))) q++;
      gold8[i][j] = q > 127 ? 127 : q < -128 ? -128 : q;
    }
#if INJECT == 1
  gold8[M / 2][N / 2] ^= 1;
#endif
}
static __attribute__((noinline, aligned(64))) uint64_t t2_int8(void) {
  union { uint32_t u; float f; } scale = {.u = (uint32_t)(127 - shift8) << 23};   // 2^-shift8
  gemmini_fence();
  uint64_t t0 = read_cycles();
  tiled_matmul_outer(M, N, K, (elem_t *)A, (elem_t *)B, NULL, C8, K, N, N, N,
                     MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, tI, tJ, tK,
                     NO_ACTIVATION, scale.f, 0, false, false, false, false, false, 0, WEIGHT_STATIONARY);
  gemmini_fence();
  return read_cycles() - t0;
}
static void run_t2_int8(int rep) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) C8[i][j] = gold8[i][j] ^ 0x55;
  flush_range(C8, sizeof(C8));
  flush_range(A, M * K);
  flush_range(B, K * N);
  counters_start(SET_MAIN);
  record("T8C", rep, SET_MAIN, t2_int8(), 0);
  int bad = 0;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) bad += C8[i][j] != gold8[i][j];
  total_bad += recs[nrecs - 1].bad = bad;
}

int main(void) {
  for (int i = 0; i < DIM; i++) poison_row[i] = POISON;
#if INJECT == 1
  gold[M / 2][N / 2] ^= 1;
#endif
  gemmini_flush(0);
  load_operands();
  // rep 0 是暖機，照樣比對，不列入統計
  for (int r = 0; r < 3; r++) run_t1("T1", t1_plain, r);
  for (int r = 0; r < 3; r++) run_t1("T1S", t1_serial, r);
  for (int r = 0; r < 4; r++) run_load("LDC", false, r);
  for (int r = 0; r < 4; r++) run_store(r);
  pick_tiles();
  for (int r = 0; r < 6; r++) run_t2("T2C", t2_loop, IN_DRAM, SET_MAIN, r);
  for (int r = 6; r < 8; r++) run_t2("T2C", t2_loop, IN_DRAM, SET_SPAN, r);
  for (int r = 0; r < 4; r++) run_t2("T2H", t2_loop, ABC_IN_L2, SET_MAIN, r);
  if (DF_WS) {
    make_gold8();
    for (int r = 0; r < 6; r++) run_t2_int8(r);
  }
  printf("AE case M=%d K=%d N=%d DIM=%d df=%s inject=%d\n", M, K, N, DIM, DF_WS ? "WS" : "OS", INJECT);
  printf("AE tile I=%d J=%d K=%d\n", (int)tI, (int)tJ, (int)tK);
  printf("AE shift8 %d\n", shift8);
  for (int n = 0; n < nrecs; n++) {
    rec_t *r = &recs[n];
    if (r->bad > 0) { printf("AE rec %s rep=%d FAIL mismatches=%d/%d\n", r->kind, r->rep, r->bad, M * N); continue; }
    printf("AE rec %s rep=%d PASS cycles=%d issue=%d set=%d cnt=", r->kind, r->rep, r->cycles, r->issue, r->set);
    for (int i = 0; i < 8; i++) printf("%d%s", r->cnt[i], i < 7 ? "," : "\n");
  }
  printf("AE result %s\n", total_bad == 0 ? "PASS" : "FAIL");
  exit(total_bad == 0 ? 0 : 1);
}
