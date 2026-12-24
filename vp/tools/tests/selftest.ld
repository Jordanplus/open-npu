/* 後端自我測試用的 linker script：ITCM 1 MB @0x0，DTCM 1 MB @0x100000（highmem 配置） */
ENTRY(_start)
MEMORY {
  ITCM (rx) : ORIGIN = 0x00000000, LENGTH = 1024K
  DTCM (rw) : ORIGIN = 0x00100000, LENGTH = 1024K
}
SECTIONS {
  .text : { *(.text) } > ITCM
  .data : { *(.data) } > DTCM
  .bss  : { *(.bss) } > DTCM
}
