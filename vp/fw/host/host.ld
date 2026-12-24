/*
 * A53 主機韌體的記憶體配置。
 * DDR 的前 128 MB 給主機韌體使用，最後 1 MB 是堆疊；0x88000000 以上是 NPU 映像與影像包。
 * 韌體超過 FW 的大小時，linker 會直接報錯。
 */
ENTRY(_start)

MEMORY
{
    FW    (rwx) : ORIGIN = 0x80000000, LENGTH = 127M
    STACK (rw)  : ORIGIN = 0x87F00000, LENGTH = 1M
}

/* 程式與資料分成兩個 segment；不列 FILEHDR，所以 ELF 檔頭不會被載入 DDR */
PHDRS
{
    code PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
}

SECTIONS
{
    /* A53 重置後從 0x80000000 開始執行，重置程式必須在最前面 */
    .reset  : { KEEP(*(.reset)) }             > FW :code
    .text   : { *(.text .text.*) }            > FW :code
    .rodata : { *(.rodata .rodata.*) }        > FW :code

    .data   : ALIGN(16) { *(.data .data.*) }  > FW :data
    .bss    : ALIGN(16)
    {
        fw_bss_start = .;
        *(.bss .bss.* COMMON)
        . = ALIGN(16);                        /* start.S 每次清 16 bytes */
        fw_bss_end = .;
    } > FW :data
}

fw_stack_top = ORIGIN(STACK) + LENGTH(STACK);
ASSERT(ADDR(.reset) == ORIGIN(FW) && SIZEOF(.reset) > 0, "重置程式不在 0x80000000")
