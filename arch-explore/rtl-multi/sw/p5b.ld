/* 由上游 riscv-tests 的 test.ld 改：資料區固定在 0x8100_0000，和 cases.py 算的位址相同。
   _end 在資料區之前定義，因為 crt.S 由 _end 往上放 4 份 128 KiB 的堆疊。 */
OUTPUT_ARCH("riscv")
ENTRY(_start)
SECTIONS
{
  . = 0x80000000;
  .text.init : { *(.text.init) }
  . = ALIGN(0x1000);
  .tohost : { *(.tohost) }
  . = ALIGN(0x1000);
  .text : { *(.text .text.*) }
  .data : { *(.data .data.*) *(.rodata .rodata.*) }
  .sdata : {
    __global_pointer$ = . + 0x800;
    *(.srodata .srodata.*) *(.sdata .sdata.*)
  }
  .sbss : { *(.sbss .sbss.*) *(.scommon) }
  .bss : { *(.bss .bss.*) *(COMMON) }
  .tdata : { _tdata_begin = .; *(.tdata) _tdata_end = .; }
  .tbss : { *(.tbss) _tbss_end = .; }
  _end = .;
  ASSERT(_end + 4 * 0x20000 + 64 <= 0x81000000, "program and stacks overlap the data region")
  . = 0x81000000;
  .p5b_data : { KEEP(*(.p5b_data)) }
}
