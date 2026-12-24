# 後端 negative test。用 -DCASE=n 選擇情境，每一種都不應該回報正常停止。
#   1 非法指令 -> trap handler -> ebreak，預期 FAULT，mepc = 非法指令位址
#     （ebreak 會把 mcause 改成 25；MPACT 也把 mtval 改成 ebreak 的位址，RTL 則是 0）
#   2 直接執行 ebreak，預期 FAULT
#   3 無窮迴圈，預期 npu_run 以 LIMIT 結束
#   4 wfi，預期停止但沒有 halted
#   5 寫到 DTCM 之外，預期 --check-range 抓到
#   6 沒有設定 mtvec 就執行非法指令：觀察用
#   7 在 mstatus.VS=Off 時執行向量指令：觀察用
#   8 寫到 ITCM：MPACT 會寫進去，RTL 會回錯誤，預期 --check-range 抓到
        .option norelax
        .text
        .globl _start
_start:
#if CASE != 6
        la      t0, on_trap
        csrw    mtvec, t0
#endif
#if CASE == 1 || CASE == 6
        nop
        .globl bad
bad:    .word   0xffffffff
#elif CASE == 2
        ebreak
#elif CASE == 3
spin:   j       spin
#elif CASE == 4
        wfi
#elif CASE == 5
        li      t0, 0x00300000
        li      t1, 0x12345678
        sw      t1, 0(t0)
        lw      t2, 0(t0)
        la      t3, seen
        sw      t2, 0(t3)
#elif CASE == 7
        li      t0, 0x600
        csrc    mstatus, t0
        vsetivli zero, 4, e32, m1, ta, ma
        vmv.v.i v1, 3
#elif CASE == 8
        li      t0, 0x00001000
        li      t1, 0x12345678
        sw      t1, 0(t0)
        lw      t2, 0(t0)
        la      t3, seen
        sw      t2, 0(t3)
#endif
        .word   0x08000073              # mpause
hang:   j       hang
        .balign 4
on_trap:
        ebreak
        j       on_trap

        .bss
        .balign 4
        .globl  seen
        .type   seen, @object
seen:   .space  4
        .size   seen, 4
