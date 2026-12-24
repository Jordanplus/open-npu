/*
 * open-npu 虛擬平台：A53 裸機韌體共用定義
 * 記憶體配置與 vp/platform/platform.lua 相同。
 */
#ifndef PLATFORM_H
#define PLATFORM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef uint8_t  u8;
typedef int8_t   s8;
typedef uint32_t u32;
typedef uint64_t u64;

#define GICD_BASE 0x08000000UL
#define GICR_BASE 0x080A0000UL
#define UART_BASE 0x09000000UL

static inline u32  rd32(u64 a) { return *(volatile u32 *)a; }
static inline void wr32(u64 a, u32 v) { *(volatile u32 *)a = v; }
static inline u64  rd64(u64 a) { return *(volatile u64 *)a; }
static inline void wr64(u64 a, u64 v) { *(volatile u64 *)a = v; }
static inline u8   rd8(u64 a) { return *(volatile u8 *)a; }
static inline void wr8(u64 a, u8 v) { *(volatile u8 *)a = v; }

/* UART */
void uart_putc(char c);
void uart_puts(const char *s);
void uart_put_dec(u32 v);
void uart_put_sdec(int v);
void uart_put_hex(u32 v, int digits);

/* GICv3 與 timer；中斷一律設為 Group 0，在 EL3 以 FIQ 送達 */
void platform_init(void);
void irq_enable_spi(u32 spi);
u64  timer_now(void);
u64  timer_freq(void);

/* SPI 中斷處理函式由各韌體提供（spi 為 SPI 編號，不是 INTID） */
void spi_handler(u32 spi);

/*
 * WFI 等待 *flag 變成非 0，或等到 timeout_ms。
 * 回傳 true 表示 flag 成立，false 表示逾時。flag 可為 NULL（純延遲）。
 * 注意：A53 的 generic timer 走 QEMU virtual clock（接近主機實際時間），
 * 與 SystemC 模擬時間不同步，所以逾時要以「主機跑模擬要多久」來設定。
 */
bool wait_event_or_timeout(volatile u32 *flag, u32 timeout_ms);

/* 執行一次可能被 bus error 打斷的存取；回傳 true 表示發生 external abort */
bool probe_rd32(u64 addr, u32 *val);
bool probe_wr32(u64 addr, u32 val);
bool probe_rd8(u64 addr, u8 *val);
bool probe_rd64(u64 addr, u64 *val);
bool probe_wr64(u64 addr, u64 val);

void platform_power_off(void) __attribute__((noreturn));

#endif
