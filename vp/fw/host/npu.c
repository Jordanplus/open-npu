/* Coral NPU 主機端驅動（A53 裸機） */
#include "npu.h"

struct npu_irq_record npu_irq;

/* 視窗是 Device memory：盡量用 64-bit 存取，減少匯流排交易數。src/dst 需 8-byte 對齊才走快速路徑。 */
void npu_copy_in(u32 npu_addr, const void *src, u32 len)
{
    u64 d = npu_host_addr(npu_addr);
    const u8 *s = src;
    if (((d | (u64)s) & 7u) == 0)
        for (; len >= 8; len -= 8, d += 8, s += 8) wr64(d, *(const u64 *)(const void *)s);
    for (; len; len--, d++, s++) wr8(d, *s);
}

void npu_copy_out(void *dst, u32 npu_addr, u32 len)
{
    u64 s = npu_host_addr(npu_addr);
    u8 *d = dst;
    for (; len; len--, d++, s++) *d = rd8(s);
}

void npu_hold_reset(void)
{
    wr32(NPU_RESET_CONTROL, NPU_RESET | NPU_CLOCK_GATE);
}

/* integration_guide.md「Booting CoralNPU」：PC_START → 開 clock（寫 1）→ 放開重置（寫 0） */
void npu_start(u32 pc)
{
    npu_irq.done = 0;
    wr32(NPU_PC_START, pc);
    wr32(NPU_RESET_CONTROL, NPU_RESET);
    (void)rd32(NPU_RESET_CONTROL);      /* 確保寫入已到達，並讓 clock 至少跑一個 cycle */
    wr32(NPU_RESET_CONTROL, 0);
}

/*
 * 中斷是 level：HALTED 或 FAULT 成立期間一直為 high。這裡先記下 STATUS 與診斷用 CSR，
 * 再把 NPU 拉回重置讓中斷線放下，否則 EOI 之後會立刻再進來。重置不影響 TCM 內容。
 */
void spi_handler(u32 spi)
{
    if (spi != NPU_SPI) {
        uart_puts("\nFAIL: 未預期的 SPI ");
        uart_put_dec(spi);
        uart_puts("\n");
        platform_power_off();
    }
    npu_irq.status = rd32(NPU_STATUS);
    npu_irq.mcause = rd32(NPU_CSR_MCAUSE);
    npu_irq.mepc   = rd32(NPU_CSR_MEPC);
    npu_irq.mtval  = rd32(NPU_CSR_MTVAL);
    npu_irq.cycles = rd32(NPU_CSR_MCYCLE) | ((u64)rd32(NPU_CSR_MCYCLEH) << 32);
    npu_hold_reset();
    npu_irq.count++;
    npu_irq.done = 1;
}
