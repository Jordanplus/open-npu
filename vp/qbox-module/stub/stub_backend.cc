/*
 * STUB 後端：只用來測試 coral_npu 模組與主機韌體，**不是** NPU 模擬器，不做任何推論。
 *
 * 實作與正式後端相同的 CoralNPUSimulator 介面。只看起始 PC 的第一個 word：
 *   0x08000073 mpause  → 正常停止
 *   0x00100073 ebreak  → HALTED + FAULT（mcause=25、mtval=ebreak 位址，與 mpact 的 usage fault 相同）
 *   0x10500073 wfi     → 停在 WFI，不是 HALTED
 *   0x0000006f j .     → 永遠不停止
 *   0x42555453 "STUB"  → 假程式，後面接參數（見 struct FakeProgram），輸出是假資料
 *   其他               → 視為 ebreak，並印出不支援
 * 前四種是真的 RISC-V／Coral NPU 指令，所以同一份暫存器測試也能在正式後端上執行。
 */
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "coralnpu_simulator.h"

namespace {

constexpr size_t MEM_BYTES = 0x200000;

/* 由 gen_stub_images.py 產生，欄位順序必須一致 */
struct FakeProgram {
    uint32_t magic;
    uint32_t input, output, status; /* NPU 位址 */
    uint32_t guard;                 /* .data 裡的一個 word，模擬「執行後已初始化資料被改掉」 */
    uint32_t cycles;                /* 要回報的假 cycle 數 */
    uint32_t host_ms;               /* 假裝後端要跑多久 */
};
constexpr uint32_t GUARD_FRESH = 0x600DDA7A;
constexpr uint32_t GUARD_USED  = 0xBADDA7A0;

struct Banner {
    Banner()
    {
        for (FILE* f : { stdout, stderr }) {
            std::fprintf(f, "[STUB 後端] 這是測試用的假後端，沒有執行 NPU 程式，所有推論結果都是假資料\n");
            std::fflush(f);
        }
    }
} g_banner;

class StubSimulator final : public CoralNPUSimulator
{
    std::vector<char> m_mem = std::vector<char>(MEM_BYTES, 0);
    CoralNPUMailbox m_mailbox;
    CoralNPUCoreState m_state;
    uint64_t m_cycles = 0;

    bool in_range(uint32_t addr, size_t size) const { return addr <= MEM_BYTES && size <= MEM_BYTES - addr; }
    uint32_t rd32(uint32_t a)
    {
        uint32_t v = 0;
        ReadMem(a, 4, reinterpret_cast<char*>(&v));
        return v;
    }
    void stop(bool halted, bool fault, uint32_t cycles, uint32_t mcause = 0)
    {
        m_state.halted = halted;
        m_state.fault = fault;
        m_state.mcause = mcause;
        m_state.minstret = cycles;
        m_cycles += cycles;
    }

    void run_fake()
    {
        FakeProgram p;
        ReadMem(m_state.pc, sizeof p, reinterpret_cast<char*>(&p));
        std::fprintf(stderr, "[STUB 後端] 產生假的推論輸出\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(p.host_ms));

        const bool fresh = rd32(p.guard) == GUARD_FRESH;
        WriteMem(p.guard, 4, reinterpret_cast<const char*>(&GUARD_USED));

        /* 假規則：預測類別 = 第一個輸入 byte 除以 10 的餘數，其餘輸出為 -128 */
        uint8_t first = 0;
        ReadMem(p.input, 1, reinterpret_cast<char*>(&first));
        int8_t out[10];
        std::memset(out, -128, sizeof out);
        out[first % 10] = 100;
        const int8_t status = fresh ? 0 : 1;
        if (fresh) WriteMem(p.output, sizeof out, reinterpret_cast<const char*>(out));
        WriteMem(p.status, 1, reinterpret_cast<const char*>(&status));
        stop(true, false, p.cycles);
    }

public:
    void ReadMem(uint32_t addr, size_t size, char* data) override
    {
        if (in_range(addr, size)) std::memcpy(data, &m_mem[addr], size);
        else std::fprintf(stderr, "[STUB 後端] 讀取位址超出範圍 0x%08x\n", addr);
    }
    void WriteMem(uint32_t addr, size_t size, const char* data) override
    {
        if (in_range(addr, size)) std::memcpy(&m_mem[addr], data, size);
        else std::fprintf(stderr, "[STUB 後端] 寫入位址超出範圍 0x%08x\n", addr);
    }
    const CoralNPUMailbox& ReadMailbox() override { return m_mailbox; }
    void WriteMailbox(const CoralNPUMailbox& m) override { m_mailbox = m; }
    void Run(uint32_t start_addr) override
    {
        m_state = {};
        m_state.pc = start_addr;
    }
    bool WaitForTermination(int) override
    {
        const uint32_t insn = rd32(m_state.pc);
        switch (insn) {
        case 0x08000073: stop(true, false, 1); break;
        case 0x00100073:
            stop(true, true, 1, 25);
            m_state.mtval = m_state.pc;
            break;
        case 0x10500073: stop(false, false, 1); break;
        case 0x0000006f:
            for (;;) std::this_thread::sleep_for(std::chrono::seconds(1));
        case 0x42555453: run_fake(); break;
        default:
            std::fprintf(stderr, "[STUB 後端] 不支援的指令 0x%08x\n", insn);
            stop(true, true, 1, 25);
        }
        return true;
    }
    uint64_t GetCycleCount() const override { return m_cycles; }
    bool ReadCoreState(CoralNPUCoreState* s) override
    {
        *s = m_state;
        return true;
    }
};

} // namespace

extern "C" CoralNPUSimulator* coralnpu_simulator_mpact_create(void) { return new StubSimulator(); }
