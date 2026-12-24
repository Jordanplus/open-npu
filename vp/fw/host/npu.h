/*
 * Coral NPU 主機端驅動（A53 裸機）
 * 暫存器定義出處：google-coral/coralnpu doc/integration_guide.md 與
 * hdl/chisel/src/coralnpu/CoreTlulCSR.scala；視窗起點 0x70000000 由本平台決定。
 */
#ifndef NPU_H
#define NPU_H

#include "platform.h"

#define NPU_WINDOW      0x70000000UL
#define NPU_ITCM        0x000000u
#define NPU_DTCM        0x100000u
#define NPU_CSR         0x200000u

#define NPU_RESET_CONTROL (NPU_WINDOW + NPU_CSR + 0x000)
#define NPU_PC_START      (NPU_WINDOW + NPU_CSR + 0x004)
#define NPU_STATUS        (NPU_WINDOW + NPU_CSR + 0x008)
#define NPU_CSR_PC        (NPU_WINDOW + NPU_CSR + 0x100)
#define NPU_CSR_MEPC      (NPU_WINDOW + NPU_CSR + 0x104)
#define NPU_CSR_MTVAL     (NPU_WINDOW + NPU_CSR + 0x108)
#define NPU_CSR_MCAUSE    (NPU_WINDOW + NPU_CSR + 0x10C)
#define NPU_CSR_MCYCLE    (NPU_WINDOW + NPU_CSR + 0x110)
#define NPU_CSR_MCYCLEH   (NPU_WINDOW + NPU_CSR + 0x114)

#define NPU_RESET       1u
#define NPU_CLOCK_GATE  2u
#define NPU_HALTED      1u
#define NPU_FAULT       2u
#define NPU_SPI         40u

/* 中斷處理函式留下的紀錄 */
struct npu_irq_record {
    volatile u32 done;       /* 中斷已處理 */
    volatile u32 count;      /* 累計次數 */
    u32 status;              /* 拉回重置之前讀到的 STATUS */
    u32 mcause, mepc, mtval;
    u64 cycles;
};
extern struct npu_irq_record npu_irq;

static inline u64 npu_host_addr(u32 npu_addr) { return NPU_WINDOW + npu_addr; }

void npu_copy_in(u32 npu_addr, const void *src, u32 len);
void npu_copy_out(void *dst, u32 npu_addr, u32 len);
void npu_hold_reset(void);
void npu_start(u32 pc);

#endif
