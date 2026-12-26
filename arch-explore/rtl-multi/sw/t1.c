// T：P5a 的 MatMul（資料已在 scratchpad，只算運算），只由 hart 0 執行。直接包住 P5a 的原始檔，量測的程式才會完全相同。
// 只多做兩件事：看 p5b_args；沒有量測時把輸出裡的 cycle 數換成 -。它的 DMA 經過 L2，由 CPU 逐元素比對。
#define main t1_main
#define printstr t1_print
#include "../../rtl-scale/matmul_t1.c"
#undef main
#undef printstr
void printstr(const char *s);
#ifndef P5B_ARGS
#define P5B_ARGS {0}
#endif
volatile uint64_t p5b_args[8] __attribute__((aligned(64), section(".data"))) = P5B_ARGS;

void t1_print(const char *s) {
  static const char *const hide[] = {"cycles=", "issue=", "ex_busy="};
  static char out[1536]; char *d = out;        // 只送一次，理由同 p5b.c
  d += sprintf(d, "P5B args measure=%d active=1 inject=0 harts=%d dim=%d case=T_%dx%dx%d\n", (int)p5b_args[0], NHARTS, DIM, M, K, N);
  while (*s) {
    bool hit = false;
    for (int i = 0; i < 3 && !hit && !p5b_args[0]; i++) {
      int n = 0;                       // 沒有連結 C 函式庫，自己比
      while (hide[i][n] && s[n] == hide[i][n]) n++;
      if (!hide[i][n]) { d += sprintf(d, "%s-", hide[i]); s += n; while (*s >= '0' && *s <= '9') s++; hit = true; }
    }
    if (!hit) *d++ = *s++;
  }
  sprintf(d, "P5B done\n");
  printstr(out);
}
int main(void) {
  if (p5b_args[1] != 1 || p5b_args[2]) { printstr("P5B error: bad arguments\n"); exit(2); }
  return t1_main();
}
