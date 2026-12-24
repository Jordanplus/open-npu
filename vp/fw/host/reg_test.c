/*
 * Coral NPU 暫存器 regression test（A53 裸機）。
 * NPU 端只用單一指令的小程式（mpause、ebreak、j .、wfi），不需要 NPU 韌體，
 * 因此同一份測試可以在 STUB 後端與正式後端上執行。
 * 期望值出處：CoreTlulCSR.scala、CoreAxi.scala、Csr.scala（google-coral/coralnpu）。
 */
#include "npu.h"

#define INSN_MPAUSE 0x08000073u
#define INSN_EBREAK 0x00100073u
#define INSN_LOOP   0x0000006Fu
#define INSN_WFI    0x10500073u

#define PROG_MPAUSE 0x000u
#define PROG_EBREAK 0x100u
#define PROG_LOOP   0x200u
#define PROG_WFI    0x300u

#define GICD_ISPENDR2 (GICD_BASE + 0x208)
#define SPI40_BIT     (1u << ((NPU_SPI + 32u) % 32u))

static u32 g_pass, g_fail;

static void check(const char *name, u64 got, u64 want)
{
    bool ok = got == want;
    if (ok) g_pass++; else g_fail++;
    uart_puts(ok ? "PASS " : "FAIL ");
    uart_puts(name);
    if (!ok) {
        uart_puts("  實際=0x");
        uart_put_hex((u32)(got >> 32), 8);
        uart_put_hex((u32)got, 8);
        uart_puts(" 期望=0x");
        uart_put_hex((u32)(want >> 32), 8);
        uart_put_hex((u32)want, 8);
    }
    uart_puts("\n");
}

static bool irq_line(void) { return (rd32(GICD_ISPENDR2) & SPI40_BIT) != 0; }

/* 不開中斷，用輪詢等 STATUS 變成非 0 */
static u32 poll_status(u32 ms)
{
    u64 end = timer_now() + timer_freq() * ms / 1000u;
    u32 s;
    do s = rd32(NPU_STATUS); while (s == 0 && timer_now() < end);
    return s;
}

int main(void)
{
    u32 v32 = 0;
    u64 v64 = 0;
    u8 v8 = 0;
    platform_init();
    uart_puts("\n=== Coral NPU 暫存器 regression test ===\n");

    /* 1. 重置值 */
    check("reset value RESET_CONTROL=3", rd32(NPU_RESET_CONTROL), 3);
    check("reset value PC_START=0", rd32(NPU_PC_START), 0);
    check("reset value STATUS=0", rd32(NPU_STATUS), 0);
    check("reset value 中斷線為 low", irq_line(), 0);

    /* 2. 重置中存取 TCM：8/32/64-bit，ITCM 與 DTCM 的頭尾 */
    wr32(npu_host_addr(PROG_MPAUSE), INSN_MPAUSE);
    wr32(npu_host_addr(PROG_EBREAK), INSN_EBREAK);
    wr32(npu_host_addr(PROG_LOOP), INSN_LOOP);
    wr32(npu_host_addr(PROG_WFI), INSN_WFI);
    check("重置中 ITCM 32-bit 讀寫", rd32(npu_host_addr(PROG_MPAUSE)), INSN_MPAUSE);
    wr64(npu_host_addr(0x0FFFF8), 0x1122334455667788UL);
    check("重置中 ITCM 尾端 64-bit 讀寫", rd64(npu_host_addr(0x0FFFF8)), 0x1122334455667788UL);
    wr64(npu_host_addr(0x100000), 0xA5A5A5A5DEADBEEFUL);
    wr8(npu_host_addr(0x100001), 0x00);
    check("重置中 DTCM 8-bit 寫入只改一個 byte", rd64(npu_host_addr(0x100000)), 0xA5A5A5A5DEAD00EFUL);
    wr8(npu_host_addr(0x1FFFFF), 0x5A);
    check("重置中 DTCM 最後一個 byte", rd8(npu_host_addr(0x1FFFFF)), 0x5A);

    /* 3. PC_START 可讀寫；STATUS 唯讀，寫入回 bus error 而且不改變任何暫存器 */
    wr32(NPU_PC_START, 0x12345678);
    check("PC_START 讀寫", rd32(NPU_PC_START), 0x12345678);
    check("寫 STATUS 產生 external abort", probe_wr32(NPU_STATUS, 3), 1);
    check("寫 STATUS 之後 STATUS 不變", rd32(NPU_STATUS), 0);
    check("寫 STATUS 之後 RESET_CONTROL 不變", rd32(NPU_RESET_CONTROL), 3);

    wr32(NPU_RESET_CONTROL, 0xABCD0003);
    check("RESET_CONTROL 高位元原樣讀回（依 RTL，與 integration_guide 不同）", rd32(NPU_RESET_CONTROL), 0xABCD0003);
    wr32(NPU_RESET_CONTROL, NPU_RESET | NPU_CLOCK_GATE);

    /* 4. 存取大小：讀取起始位址要剛好是暫存器；64-bit 可以同時存取兩個暫存器 */
    check("64-bit 讀 0x0 無錯誤", probe_rd64(NPU_RESET_CONTROL, &v64), 0);
    check("64-bit 讀 0x0 = {PC_START, RESET_CONTROL}", v64, 0x1234567800000003UL);
    check("64-bit 寫 0x0 無錯誤", probe_wr64(NPU_RESET_CONTROL, 0x0000010000000003UL), 0);
    check("64-bit 寫 0x0 更新 PC_START", rd32(NPU_PC_START), PROG_EBREAK);
    check("64-bit 寫 0x8（只有 STATUS）產生 external abort", probe_wr64(NPU_STATUS, 0), 1);
    check("8-bit 讀 0x0 無錯誤", probe_rd8(NPU_RESET_CONTROL, &v8), 0);
    check("8-bit 讀 0x0 的值", v8, 3);
    check("8-bit 讀 0x1（非暫存器起點）產生 external abort", probe_rd8(NPU_RESET_CONTROL + 1, &v8), 1);

    /* 5. 非法位址 */
    check("讀 CSR 0x00C 產生 external abort", probe_rd32(NPU_WINDOW + NPU_CSR + 0x00C, &v32), 1);
    check("寫 CSR 0x104（mepc 唯讀）產生 external abort", probe_wr32(NPU_CSR_MEPC, 0), 1);
    check("讀 CSR 區塊之後 0x201000 產生 external abort", probe_rd32(NPU_WINDOW + 0x201000, &v32), 1);

    /* 6. 開機順序：每一步之前核心都不可以執行 */
    wr32(NPU_PC_START, PROG_MPAUSE);
    wr32(NPU_RESET_CONTROL, NPU_RESET);
    check("只開 clock、仍在重置：10 ms 內不停止", poll_status(10), 0);
    wr32(NPU_RESET_CONTROL, NPU_RESET | NPU_CLOCK_GATE);
    wr32(NPU_RESET_CONTROL, NPU_CLOCK_GATE);
    check("放開重置但 clock 關閉：10 ms 內不停止", poll_status(10), 0);
    wr32(NPU_RESET_CONTROL, 0);
    check("clock 與重置都放開後 HALTED", poll_status(5000), NPU_HALTED);

    /* 7. 中斷線：HALTED 期間維持 high，拉回重置後放下 */
    check("HALTED 時中斷線 high", irq_line(), 1);
    check("HALTED 時 mcause=0", rd32(NPU_CSR_MCAUSE), 0);
    check("HALTED 時 mcycle 不為 0", rd32(NPU_CSR_MCYCLE) != 0, 1);
    wr32(NPU_RESET_CONTROL, NPU_RESET);
    check("拉回重置後 STATUS=0", rd32(NPU_STATUS), 0);
    check("拉回重置後中斷線 low", irq_line(), 0);
    check("重置不清除 TCM", rd32(npu_host_addr(PROG_MPAUSE)), INSN_MPAUSE);

    /* 8. FAULT：ebreak 之後 HALTED 與 FAULT 同時成立 */
    npu_start(PROG_EBREAK);
    check("ebreak 後 STATUS=HALTED|FAULT", poll_status(5000), NPU_HALTED | NPU_FAULT);
    check("FAULT 時中斷線 high", irq_line(), 1);
    check("FAULT 時 mcause=25（usage fault）", rd32(NPU_CSR_MCAUSE), 25);
    check("FAULT 時 mtval=0（ebreak 不提供位址，依 RTL 的 Bru.scala）", rd32(NPU_CSR_MTVAL), 0);
    npu_hold_reset();

    /* 9. 執行中存取、逾時、執行中拉回重置，之後還能再啟動 */
    npu_start(PROG_LOOP);
    check("無窮迴圈程式不會停止", poll_status(200), 0);
    check("執行中讀 TCM 無錯誤", probe_rd32(npu_host_addr(PROG_LOOP), &v32), 0);
    check("執行中讀 TCM 的值", v32, INSN_LOOP);
    wr32(NPU_PC_START, PROG_MPAUSE);
    check("執行中寫 PC_START 不影響目前執行", poll_status(50), 0);
    npu_hold_reset();
    /* 用 WFI 延遲而不是輪詢：A53 閒置時 SystemC 時間才不會被 qbox 的 quantum keeper 卡住，
     * 確定 NPU 程式已經執行完那道 wfi 才檢查 */
    npu_start(PROG_WFI);
    (void)wait_event_or_timeout(NULL, 100);
    check("wfi 不算 HALTED", rd32(NPU_STATUS), 0);
    check("wfi 後 pc CSR 已更新（確認核心真的執行過）", rd32(NPU_CSR_PC) != 0, 1);
    check("wfi 時中斷線 low", irq_line(), 0);
    npu_hold_reset();

    /* 10. 經過 GIC 的完整中斷路徑，連續兩次 */
    irq_enable_spi(NPU_SPI);
    for (u32 i = 1; i <= 2; i++) {
        npu_start(PROG_MPAUSE);
        check("WFI 等到 NPU 中斷", wait_event_or_timeout(&npu_irq.done, 5000), 1);
        check("中斷處理時 STATUS=HALTED", npu_irq.status, NPU_HALTED);
        check("中斷次數", npu_irq.count, i);
        check("處理後中斷線 low", irq_line(), 0);
    }

    uart_puts("REG_SUMMARY pass=");
    uart_put_dec(g_pass);
    uart_puts(" fail=");
    uart_put_dec(g_fail);
    uart_puts(g_fail ? "\nREG_TEST: FAIL\n" : "\nREG_TEST: PASS\n");
    return 0;
}
