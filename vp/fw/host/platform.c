/* open-npu 虛擬平台：UART、GICv3、timer、例外處理（A53 EL3 裸機） */
#include "platform.h"

/* ---------------------------------------------------------------- UART */
#define UART_DR      (UART_BASE + 0x00)
#define UART_FR      (UART_BASE + 0x18)
#define UART_FR_TXFF (1u << 5)
#define UART_FR_BUSY (1u << 3)

void uart_putc(char c)
{
    while (rd32(UART_FR) & UART_FR_TXFF) { }
    wr32(UART_DR, (u32)(u8)c);
}

void uart_puts(const char *s)
{
    while (*s) uart_putc(*s++);
}

void uart_put_dec(u32 v)
{
    char b[11];
    int i = 10;
    b[i] = '\0';
    do { b[--i] = (char)('0' + v % 10u); v /= 10u; } while (v);
    uart_puts(&b[i]);
}

void uart_put_sdec(int v)
{
    if (v < 0) { uart_putc('-'); v = -v; }
    uart_put_dec((u32)v);
}

void uart_put_hex(u32 v, int digits)
{
    for (int i = (digits - 1) * 4; i >= 0; i -= 4)
        uart_putc("0123456789ABCDEF"[(v >> i) & 0xFu]);
}

/* --------------------------------------------------------------- GICv3 */
#define GICD_CTLR          (GICD_BASE + 0x0000)
#define GICD_IGROUPR(n)    (GICD_BASE + 0x0080 + 4 * (n))
#define GICD_ISENABLER(n)  (GICD_BASE + 0x0100 + 4 * (n))
#define GICD_IPRIORITYR(i) (GICD_BASE + 0x0400 + (i))
#define GICD_IGRPMODR(n)   (GICD_BASE + 0x0D00 + 4 * (n))
#define GICD_IROUTER(i)    (GICD_BASE + 0x6000 + 8 * (i))
#define GICD_CTLR_RWP      (1u << 31)
#define GICR_WAKER         (GICR_BASE + 0x0014)
#define GICR_SGI           (GICR_BASE + 0x10000)
#define GICR_IGROUPR0      (GICR_SGI + 0x0080)
#define GICR_ISENABLER0    (GICR_SGI + 0x0100)
#define GICR_IPRIORITYR(i) (GICR_SGI + 0x0400 + (i))
#define GICR_IGRPMODR0     (GICR_SGI + 0x0D00)

#define INTID_TIMER 29u          /* EL3 secure physical timer（PPI 13） */

static volatile u32 g_timer_fired;

void platform_init(void)
{
    /* 開 system register 介面，之後才能存取 ICC_* */
    __asm__ volatile("msr S3_6_C12_C12_5, %0\n isb" : : "r"(0xFUL));   /* ICC_SRE_EL3 */
    __asm__ volatile("msr S3_0_C12_C12_5, %0\n isb" : : "r"(0x7UL));   /* ICC_SRE_EL1 */

    wr32(GICD_CTLR, 0x30u);                       /* ARE_S | ARE_NS */
    while (rd32(GICD_CTLR) & GICD_CTLR_RWP) { }
    wr32(GICD_CTLR, 0x31u);                       /* + EnableGrp0 */
    while (rd32(GICD_CTLR) & GICD_CTLR_RWP) { }

    wr32(GICR_WAKER, rd32(GICR_WAKER) & ~2u);
    while (rd32(GICR_WAKER) & 4u) { }

    wr32(GICR_IGROUPR0, rd32(GICR_IGROUPR0) & ~(1u << INTID_TIMER));
    wr32(GICR_IGRPMODR0, rd32(GICR_IGRPMODR0) & ~(1u << INTID_TIMER));
    wr8(GICR_IPRIORITYR(INTID_TIMER), 0x80);
    wr32(GICR_ISENABLER0, 1u << INTID_TIMER);

    __asm__ volatile("msr S3_0_C4_C6_0, %0" : : "r"(0xFFUL));          /* ICC_PMR_EL1 */
    __asm__ volatile("msr S3_0_C12_C12_6, %0\n isb" : : "r"(1UL));     /* ICC_IGRPEN0_EL1 */
    __asm__ volatile("msr daifclr, #5\n isb");                          /* 開 SError 與 FIQ */
}

void irq_enable_spi(u32 spi)
{
    u32 id = spi + 32u;
    u32 bit = 1u << (id % 32u);
    wr32(GICD_IGROUPR(id / 32u), rd32(GICD_IGROUPR(id / 32u)) & ~bit);
    wr32(GICD_IGRPMODR(id / 32u), rd32(GICD_IGRPMODR(id / 32u)) & ~bit);
    wr8(GICD_IPRIORITYR(id), 0x80);
    wr64(GICD_IROUTER(id), 0);                    /* 送到 affinity 0.0.0.0 */
    wr32(GICD_ISENABLER(id / 32u), bit);
    while (rd32(GICD_CTLR) & GICD_CTLR_RWP) { }
}

/* --------------------------------------------------------------- timer */
u64 timer_now(void)
{
    u64 v;
    __asm__ volatile("isb\n mrs %0, cntpct_el0" : "=r"(v));
    return v;
}

u64 timer_freq(void)
{
    u64 v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static void timer_stop(void)
{
    __asm__ volatile("msr S3_7_C14_C2_1, xzr\n isb");                  /* CNTPS_CTL_EL1 */
}

bool wait_event_or_timeout(volatile u32 *flag, u32 timeout_ms)
{
    u64 end = timer_now() + timer_freq() * timeout_ms / 1000u;
    g_timer_fired = 0;
    __asm__ volatile("msr S3_7_C14_C2_2, %0" : : "r"(end));            /* CNTPS_CVAL_EL1 */
    __asm__ volatile("msr S3_7_C14_C2_1, %0\n isb" : : "r"(1UL));

    for (;;) {
        /* 遮住 FIQ 再檢查條件，避免「檢查後、WFI 前」中斷進來而睡死；
         * WFI 不受 PSTATE.F 影響，仍會被 pending 中斷叫醒。 */
        __asm__ volatile("msr daifset, #1");
        bool done = flag && *flag;
        bool expired = g_timer_fired != 0;
        if (!done && !expired) __asm__ volatile("dsb sy\n wfi");
        __asm__ volatile("msr daifclr, #1\n isb");
        if (done || expired) {
            timer_stop();
            return done;
        }
    }
}

/* ----------------------------------------------------------- exceptions */
static volatile u32 g_probe_active;
static volatile u32 g_probe_abort;

u64 exc_handler(u64 kind, u64 esr, u64 elr, u64 far)
{
    if (kind == 1 || kind == 2) {
        u64 id;
        __asm__ volatile("mrs %0, S3_0_C12_C8_0" : "=r"(id));          /* ICC_IAR0_EL1 */
        if (id >= 1020) return elr;                                     /* spurious */
        if (id == INTID_TIMER) {
            timer_stop();
            g_timer_fired = 1;
        } else if (id >= 32) {
            spi_handler((u32)id - 32u);
        }
        __asm__ volatile("dsb sy\n msr S3_0_C12_C8_1, %0\n isb" : : "r"(id)); /* ICC_EOIR0_EL1 */
        return elr;
    }

    /* EC 0x25 = 同一 EL 的 data abort；只有 probe_* 進行中才算預期 */
    if (kind == 0 && g_probe_active && ((esr >> 26) & 0x3F) == 0x25) {
        g_probe_abort = 1;
        return elr + 4;
    }

    uart_puts("\nFAIL: 未預期的例外 kind=");
    uart_put_dec((u32)kind);
    uart_puts(" ESR=0x");
    uart_put_hex((u32)esr, 8);
    uart_puts(" ELR=0x");
    uart_put_hex((u32)elr, 8);
    uart_puts(" FAR=0x");
    uart_put_hex((u32)far, 8);
    uart_puts("\n");
    platform_power_off();
}

#define PROBE_BEGIN() do { g_probe_abort = 0; g_probe_active = 1; __asm__ volatile("dsb sy\n isb"); } while (0)
#define PROBE_END()   do { __asm__ volatile("dsb sy\n isb"); g_probe_active = 0; } while (0)

bool probe_rd32(u64 a, u32 *v) { PROBE_BEGIN(); u32 t = 0; __asm__ volatile("ldr %w0, [%1]" : "+r"(t) : "r"(a)); PROBE_END(); *v = t; return g_probe_abort; }
bool probe_rd8(u64 a, u8 *v)   { PROBE_BEGIN(); u32 t = 0; __asm__ volatile("ldrb %w0, [%1]" : "+r"(t) : "r"(a)); PROBE_END(); *v = (u8)t; return g_probe_abort; }
bool probe_rd64(u64 a, u64 *v) { PROBE_BEGIN(); u64 t = 0; __asm__ volatile("ldr %0, [%1]" : "+r"(t) : "r"(a)); PROBE_END(); *v = t; return g_probe_abort; }
bool probe_wr32(u64 a, u32 v)  { PROBE_BEGIN(); __asm__ volatile("str %w0, [%1]" : : "r"(v), "r"(a) : "memory"); PROBE_END(); return g_probe_abort; }
bool probe_wr64(u64 a, u64 v)  { PROBE_BEGIN(); __asm__ volatile("str %0, [%1]" : : "r"(v), "r"(a) : "memory"); PROBE_END(); return g_probe_abort; }

/* 沒有用到 SPI 的韌體不必自己定義 */
__attribute__((weak)) void spi_handler(u32 spi)
{
    uart_puts("\nFAIL: 未預期的 SPI ");
    uart_put_dec(spi);
    uart_puts("\n");
    platform_power_off();
}

/* ------------------------------------------------------------ power off */
void platform_power_off(void)
{
    while (rd32(UART_FR) & UART_FR_BUSY) { }
    register u64 x0 __asm__("x0") = 0x84000008UL;                       /* PSCI SYSTEM_OFF */
    __asm__ volatile("hvc #0" : : "r"(x0));
    for (;;) __asm__ volatile("wfi");
}
