# 多核心啟動碼：NHARTS 個 CPU 進入 syscalls.c 的 _init()，再到 thread_entry(hart, NHARTS)。
# 上游的 crt.S 只放行 1 個 CPU。這裡只留需要的：全域指標、浮點與 Gemmini 的開關、例外處理、每個 CPU 自己的堆疊。
#include "encoding.h"
  .section ".text.init"
  .globl _start
_start:
  li t0, MSTATUS_FS | MSTATUS_XS      # XS：允許 Gemmini 的指令
  csrs mstatus, t0
  la t0, trap_entry
  csrw mtvec, t0
.option push
.option norelax
  la gp, __global_pointer$
.option pop
  csrr a0, mhartid
  li a1, NHARTS
park:
  bgeu a0, a1, park
  la tp, _end + 63                    # 堆疊由 _end 往上，一個 CPU 128 KiB。p5b.ld 會檢查沒有蓋到資料區
  and tp, tp, -64
  slli t0, a0, 17
  add tp, tp, t0
  li t0, 1 << 17
  add sp, tp, t0
  j _init

  .align 2
trap_entry:                           # 不應該發生。handle_trap() 會以 1337 結束模擬
  csrr a0, mcause
  csrr a1, mepc
  mv a2, sp
  j handle_trap

  .section ".tohost","aw",@progbits
  .align 6
  .globl tohost
tohost: .dword 0
  .align 6
  .globl fromhost
fromhost: .dword 0
