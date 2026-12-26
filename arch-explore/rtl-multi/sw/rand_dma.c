// 記憶體模型 M2 的驗收用（project-plan.md §3.6「記憶體模型分兩層」）：4 個陣列同時對隨機位址讀寫，給 +mem_trace 錄請求。
// 現有的案例都是連續或固定列距，沒有隨機位址。不是量測，不檢查資料內容；位址由固定的亂數產生，host 可以重算（../memory/accept_m2.py）。
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "include/gemmini_testutils.h"
#define REGION 0x1082000000ul               // DRAM 的 0x8200_0000 起 128 MiB，走 L2 別名
#define MASK ((1ul << 26) - 64)             // 起點 64 bytes 對齊；加上 15 個列距仍在 128 MiB 以內
#define CMD(addr, rows, local, f) ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, (uint64_t)(addr), ((uint64_t)(rows) << 48) | (64ul << 32) | (uint32_t)(local), f)
static volatile uint32_t ready[NHARTS] __attribute__((aligned(64)));
void thread_entry(int h, int nc) {
  uint64_t x = 0x9e3779b97f4a7c15ul * (h + 1);
  gemmini_flush(0);
  gemmini_extended_config_st(LD_STRIDE, NO_ACTIVATION, 1.0f);
  gemmini_extended3_config_ld(LD_STRIDE, MVIN_SCALE_IDENTITY, false, 0);
  ready[h] = 1; for (int i = 0; i < NHARTS; i++) while (!ready[i]) ;
  // 先是一個指令 1 列（每筆的位址都是隨機的，在途的筆數少），再來是一個指令 16 列、很大的列距（在途的筆數多）。每 4 個指令有 1 個是寫
  for (int i = 0; i < ONE_ROW + MANY_ROWS; i++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    const int rows = i < ONE_ROW ? 1 : 16;
    if (i % 4 == 3) { CMD(REGION + (x & MASK), rows, 0, k_MVOUT); } else { CMD(REGION + (x & MASK), rows, 64 * (1 + i % 4), k_MVIN); }
  }
  gemmini_fence();
  ready[h] = 2; for (int i = 0; i < NHARTS; i++) while (ready[i] != 2) ;
  if (h) while (1) asm volatile("wfi");
  printf("P5B done\n"); exit(0);
}
int main(void) { return 0; }
