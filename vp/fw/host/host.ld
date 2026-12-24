/* rvbar = 0x80000000，_start 必須排第一。DDR 0x88000000 以上留給 NPU 映像檔與影像包。
 * SECTIONS 的寫法取自 arvinsa-virtual-sim/examples/canfd-demo/fw/canfd_demo.ld */
ENTRY(_start)
SECTIONS
{
    . = 0x80000000;
    .text   : { *(.text.boot) *(.text*) }
    .rodata : { *(.rodata*) }
    .data   : { *(.data*) }
    .bss    : {
        . = ALIGN(8);
        __bss_start = .;
        *(.bss*) *(COMMON)
        . = ALIGN(8);
        __bss_end = .;
    }
    ASSERT(. < 0x87F00000, "主機韌體太大，會撞到堆疊")
    __stack_top = 0x88000000;
}
