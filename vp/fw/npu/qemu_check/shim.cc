// 只用於 QEMU virt 機器上的功能檢查，不會連結進交付的 NPU ELF。
//
// QEMU 不認得 Coral NPU 的 mpause (0x08000073)，會產生 illegal instruction
// 例外並進入這裡；此 handler 把結果印到 UART，再透過 sifive_test 裝置結束 QEMU。
// 這是一般 RISC-V 指令集模擬，不是 Coral NPU 模型。
#include <cstdint>

extern "C" {
extern volatile int8_t inference_status;
extern int8_t inference_output[10];
extern uint32_t inference_arena_used;
}

namespace {
volatile uint8_t* const kUart = reinterpret_cast<volatile uint8_t*>(0x10000000);
volatile uint32_t* const kTestDev = reinterpret_cast<volatile uint32_t*>(0x100000);

void Puts(const char* s) {
  while (*s) *kUart = *s++;
}
void Hex(uint32_t v, int digits) {
  for (int i = digits - 1; i >= 0; --i) *kUart = "0123456789abcdef"[(v >> (4 * i)) & 15];
}
}  // namespace


extern "C" __attribute__((aligned(4))) void coralnpu_exception_handler() {
  uint32_t mcause, mepc, mtval, instret;
  asm volatile("csrr %0, minstret" : "=r"(instret));
  asm volatile("csrr %0, mcause" : "=r"(mcause));
  asm volatile("csrr %0, mepc" : "=r"(mepc));
  asm volatile("csrr %0, mtval" : "=r"(mtval));
  const bool mpause =
      mcause == 2 && *reinterpret_cast<const uint32_t*>(mepc) == 0x08000073;
  Puts(mpause ? "QEMU_CHECK mpause" : "QEMU_CHECK fault");
  Puts(" status=");  Hex(static_cast<uint8_t>(inference_status), 2);
  Puts(" output=");
  for (int i = 0; i < 10; ++i) Hex(static_cast<uint8_t>(inference_output[i]), 2);
  Puts(" arena=");   Hex(inference_arena_used, 8);
  Puts(" instret="); Hex(instret, 8);
  Puts(" mcause=");  Hex(mcause, 8);
  Puts(" mepc=");    Hex(mepc, 8);
  Puts(" mtval=");   Hex(mtval, 8);
  Puts("\n");
  *kTestDev = mpause ? 0x5555 : 0x13333;
  while (1) {}
}
