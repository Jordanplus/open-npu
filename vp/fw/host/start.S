/*
 * open-npu 虛擬平台：Cortex-A53 裸機啟動碼與例外向量表（EL3，MMU 關閉）
 * 重置入口與 .bss 清零的寫法取自 arvinsa-virtual-sim/examples/canfd-demo/fw/start.S
 */
    .section .text.boot, "ax"
    .globl _start
_start:
    ldr x0, =__stack_top
    mov sp, x0
    /* qbox loader 只寫 ELF 的 filesz，DDR 其餘內容未初始化，.bss 必須自己清 */
    ldr x0, =__bss_start
    ldr x1, =__bss_end
1:  cmp x0, x1
    b.hs 2f
    str xzr, [x0], #8
    b   1b
2:  ldr x0, =vectors
    msr vbar_el3, x0
    /* SCR_EL3：NS=0，IRQ/FIQ/EA 全部送到 EL3，下層為 AArch64 */
    mov x0, #(0x30 | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 10))
    msr scr_el3, x0
    isb
    bl  main
    bl  platform_power_off
3:  b   3b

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
