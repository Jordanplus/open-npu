/* open-npu 虛擬平台：Cortex-A53 裸機啟動碼與例外向量表（EL3，MMU 關閉） */

    .macro LOAD_ADDR reg, symbol
    adrp \reg, \symbol
    add  \reg, \reg, :lo12:\symbol
    .endm

    .section .reset, "ax", %progbits
    .globl _start
_start:
    LOAD_ADDR x9, fw_stack_top
    mov  sp, x9

    LOAD_ADDR x9, vectors
    msr  vbar_el3, x9
    /* SCR_EL3：NS=0，IRQ/FIQ/EA 全部送到 EL3，下層為 AArch64 */
    mov  x9, #(0x30 | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 10))
    msr  scr_el3, x9
    isb

    /* loader 只載入檔案裡有的內容，DDR 其餘部分的初值不定，所以 .bss 要自己清成 0 */
    LOAD_ADDR x9, fw_bss_start
    LOAD_ADDR x10, fw_bss_end
    sub  x10, x10, x9               /* 剩餘 byte 數，是 16 的倍數 */
.Lclear_bss:
    cbz  x10, .Lenter_main
    stp  xzr, xzr, [x9], #16
    sub  x10, x10, #16
    b    .Lclear_bss

.Lenter_main:
    bl   main
    bl   platform_power_off         /* 不會返回 */

    .text
    /* 每個向量 128 bytes：存 caller-saved 暫存器，呼叫 C，回傳值寫回 ELR */
    .macro VEC kind
    .balign 128
    stp x0, x1, [sp, #-176]!
    mov x0, #\kind
    b   exc_common
    .endm

    .balign 2048
vectors:
    VEC 0
    VEC 1
    VEC 2
    VEC 3
    VEC 0           /* Current EL with SPx：Synchronous */
    VEC 1           /* IRQ */
    VEC 2           /* FIQ（GIC Group 0 走這裡） */
    VEC 3           /* SError */
    VEC 0
    VEC 1
    VEC 2
    VEC 3
    VEC 0
    VEC 1
    VEC 2
    VEC 3

    .balign 128
exc_common:
    stp x2,  x3,  [sp, #16]
    stp x4,  x5,  [sp, #32]
    stp x6,  x7,  [sp, #48]
    stp x8,  x9,  [sp, #64]
    stp x10, x11, [sp, #80]
    stp x12, x13, [sp, #96]
    stp x14, x15, [sp, #112]
    stp x16, x17, [sp, #128]
    stp x18, x29, [sp, #144]
    str x30,      [sp, #160]
    mrs x1, esr_el3
    mrs x2, elr_el3
    mrs x3, far_el3
    bl  exc_handler
    msr elr_el3, x0
    ldr x30,      [sp, #160]
    ldp x18, x29, [sp, #144]
    ldp x16, x17, [sp, #128]
    ldp x14, x15, [sp, #112]
    ldp x12, x13, [sp, #96]
    ldp x10, x11, [sp, #80]
    ldp x8,  x9,  [sp, #64]
    ldp x6,  x7,  [sp, #48]
    ldp x4,  x5,  [sp, #32]
    ldp x2,  x3,  [sp, #16]
    ldp x0,  x1,  [sp], #176
    eret
