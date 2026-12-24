/* 最小冒煙測試：證明既有的 qbox build 能執行我們自己的平台與韌體。 */
#include "platform.h"

int main(void)
{
    uart_puts("HELLO: A53 bare-metal 啟動成功，CurrentEL=");
    u64 el;
    __asm__ volatile("mrs %0, CurrentEL" : "=r"(el));
    uart_put_dec((u32)(el >> 2) & 3u);
    uart_puts("\n");

    /* 用 EL3 secure physical timer 驗證 GICv3 中斷路徑 */
    platform_init();
    u64 t0 = timer_now();
    bool fired = wait_event_or_timeout(NULL, 10);
    u32 ms = (u32)((timer_now() - t0) * 1000u / timer_freq());
    uart_puts("HELLO: timer 中斷 ");
    uart_puts(!fired && ms >= 10 ? "PASS" : "FAIL");
    uart_puts("，等待 ms=");
    uart_put_dec(ms);
    uart_puts("\n");
    return 0;
}
