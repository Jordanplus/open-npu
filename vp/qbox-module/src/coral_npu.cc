/*
 * coral_npu：Google Coral NPU（RvvCoreMiniHighmemAxi 組態）的 qbox TLM 模型
 *
 * 對主機（A53）呈現 Coral NPU 的 AXI slave 視窗；核心本身由執行期載入的模擬後端
 * （CoralNPUSimulator 介面，正式後端為 coralnpu-mpact）執行。
 *
 * 視窗內位移（等於 NPU 位址；出處：coralnpu hdl/chisel/src/coralnpu/Parameters.scala
 * 的 MemoryRegions.highmem）：
 *   0x000000  ITCM 1 MB      0x100000  DTCM 1 MB      0x200000  CSR 4 KB
 *
 * ── CSR 行為（出處：hdl/chisel/src/coralnpu/CoreTlulCSR.scala）─────────────
 *   0x000 RESET_CONTROL  RW，重置值 3。RTL 會存下全部 32 bits 並原樣讀回，
 *                        integration_guide.md 寫的「31:2 讀回 0」與 RTL 不同，這裡依 RTL。
 *   0x004 PC_START       RW，重置值 0。執行中也可以寫，下次離開重置才生效；
 *                        取指時忽略 bits 1:0（UncachedFetch.scala）。
 *   0x008 STATUS         RO，bit0 HALTED、bit1 FAULT。寫入回 SLVERR。
 *   0x100..0x120         RO，核心 CSR：pc mepc mtval mcause mcycle(l/h) minstret(l/h) mcontext0
 *   0x800..0x814         Debug Module 介面。**本模型沒有實作**，存取回錯誤（RTL 會回 OKAY）。
 *   其他位移             SLVERR。
 *   讀取：起始位址必須剛好是某個暫存器，大小不限（1～16 bytes），同一條 16-byte bus line
 *         內沒有對應暫存器的 lane 讀回 0。
 *   寫入（≤4 bytes）：起始位址必須剛好是可寫暫存器。RTL 不看 byte strobe，會把整個
 *         32-bit lane 存進暫存器；TLM 交易沒有帶到的 bytes 在這裡視為 0。
 *   寫入（>4 bytes）：每個有 strobe 的可寫 lane 各自更新；一個都沒有命中就回 SLVERR。
 *
 * ── TCM 存取 ─────────────────────────────────────────────────────────────
 *   RTL 的 AXI slave 不受核心重置與 clock gate 影響，因此重置中、執行中都可以存取。
 *   模型自己保存 TCM 內容，放開重置時整份交給後端，核心停止時整份取回。結果是：
 *     - 執行中讀取：看到「開始執行那一刻」的內容（加上主機之後的寫入），停止後才看到結果。
 *     - 執行中寫入：主機讀得回來，停止後也保留，但**正在執行的核心看不到**（會印警告）。
 *     - 執行中被主機拉回重置：TCM 保持開始執行前的內容（RTL 會留下執行到一半的內容）。
 *   重置不清除 TCM。模型的初始值為 0；真實 SRAM 上電內容未定義。
 *
 * ── 執行與時間 ───────────────────────────────────────────────────────────
 *   每次放開重置都建立新的後端 instance（等同 RTL 的 core_reset：暫存器與 CSR 全部回到
 *   初始值，也避開後端可能保留舊指令解碼結果的問題），在獨立的 host thread 執行。
 *   後端執行期間以 sc_suspend_all() 停住 SystemC 時間，但 SystemC kernel 仍可處理主機的
 *   MMIO；後端完成後才讓模擬時間前進「cycle 數 × clock period」，再設定 STATUS 與中斷。
 *   只有「開始執行」到「停止」這一段等於 cycle 數 × clock period，與後端跑多久無關。
 *   兩次執行之間的模擬時間跟著 Mac 的實際時間走（SystemC 停住時 QEMU 仍在執行，恢復後 SystemC
 *   會追上），會隨主機負載改變，不可用來比較整個 SoC 的時間。
 *   CLOCK_GATE 在執行中設 1 會停住剩餘時間，清 0 後繼續。
 *
 * ── DMI ─────────────────────────────────────────────────────────────────
 *   不提供。CSR 有副作用；TCM 若交出指標，執行中的主機寫入會繞過上面的規則。
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>

#include <cci_configuration>
#include <systemc>
#include <tlm>
#include <tlm_utils/simple_target_socket.h>

#include <async_event.h>
#include <module_factory_registery.h>
#include <ports/initiator-signal-socket.h>
#include <scp/report.h>
#include <tlm_sockets_buswidth.h>

#include "coralnpu_simulator.h"

namespace {

constexpr uint64_t TCM_BYTES  = 0x200000; /* ITCM 與 DTCM 相鄰，各 1 MB */
constexpr uint64_t BANK_BYTES = 0x100000;
constexpr uint64_t CSR_BASE   = 0x200000;
constexpr uint64_t CSR_BYTES  = 0x1000;
constexpr uint32_t BUS_BYTES  = 16;       /* axi2DataBits = 128 */

constexpr uint32_t REG_RESET_CONTROL = 0x000;
constexpr uint32_t REG_PC_START      = 0x004;
constexpr uint32_t REG_STATUS        = 0x008;
constexpr uint32_t REG_CORE_CSR      = 0x100;
constexpr uint32_t CORE_CSR_COUNT    = 9;

constexpr uint32_t RST_RESET      = 1u << 0;
constexpr uint32_t RST_CLOCK_GATE = 1u << 1;
constexpr uint32_t ST_HALTED      = 1u << 0;
constexpr uint32_t ST_FAULT       = 1u << 1;
constexpr uint32_t MCAUSE_USAGE_FAULT = 25; /* ebreak，Bru.scala：24 + 1 */

using backend_factory_t = CoralNPUSimulator* (*)();

/* 一次執行的工作，由 SystemC 端與 worker thread 共同持有。
 * 主機中途把 NPU 拉回重置時，SystemC 端直接放棄這份工作；後端介面沒有提供中止方法，
 * 所以 worker 會自行跑完（或跑到行程結束），但不會再碰到模組。 */
struct Job {
    backend_factory_t factory = nullptr;
    uint32_t pc = 0;
    std::vector<uint8_t> tcm;

    bool run_ok = false;
    bool has_state = false;
    CoralNPUCoreState state;
    uint64_t cycles = 0;
    double host_seconds = 0;

    std::mutex lock;                 /* 保護 owner */
    gs::async_event* owner = nullptr; /* 被放棄時清成 nullptr */
    std::atomic<bool> done{ false };
};

void run_job(std::shared_ptr<Job> job)
{
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::unique_ptr<CoralNPUSimulator> sim(job->factory());
        char* mem = reinterpret_cast<char*>(job->tcm.data());
        sim->WriteMem(0, BANK_BYTES, mem);
        sim->WriteMem(BANK_BYTES, BANK_BYTES, mem + BANK_BYTES);
        const uint64_t c0 = sim->GetCycleCount();
        sim->Run(job->pc);
        job->run_ok = sim->WaitForTermination(0);
        job->cycles = sim->GetCycleCount() - c0;
        job->has_state = sim->ReadCoreState(&job->state);
        sim->ReadMem(0, BANK_BYTES, mem);
        sim->ReadMem(BANK_BYTES, BANK_BYTES, mem + BANK_BYTES);
    }
    job->host_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> g(job->lock);
    job->done = true;
    if (job->owner) job->owner->async_notify();
}

} // namespace

class coral_npu : public sc_core::sc_module
{
    SCP_LOGGER();

public:
    tlm_utils::simple_target_socket<coral_npu, DEFAULT_TLM_BUSWIDTH> target_socket;
    InitiatorSignalSocket<bool> irq_out;

    cci::cci_param<std::string> p_backend_path;
    cci::cci_param<double> p_clock_period_ns;
    cci::cci_param<bool> p_verbose;

    explicit coral_npu(const sc_core::sc_module_name& n)
        : sc_core::sc_module(n)
        , target_socket("target_socket")
        , irq_out("irq_out")
        , p_backend_path("backend_path", "", "模擬後端動態函式庫的完整路徑")
        , p_clock_period_ns("clock_period_ns", 10.0, "NPU clock period（ns）")
        , p_verbose("verbose", true, "每次執行開始與結束時在 stderr 印一行")
        , m_tcm(TCM_BYTES, 0)
        , m_backend_done(false) /* 只有後端執行中才 attach，閒置時不影響 kernel 結束條件 */
        , m_sc_thread(std::this_thread::get_id())
    {
        target_socket.register_b_transport(this, &coral_npu::b_transport);
        target_socket.register_transport_dbg(this, &coral_npu::transport_dbg);
        SC_THREAD(core_thread);
        load_backend();
        if (!(p_clock_period_ns.get_value() > 0)) SCP_FATAL(()) << "clock_period_ns 必須大於 0";
    }

    ~coral_npu() override { abandon_job(); }

private:
    /* RELEASED：已放開重置，但 clock 還沒打開或 core_thread 還沒開始執行 */
    enum class Core { IN_RESET, RELEASED, RUNNING, WFI, HALTED };

    std::vector<uint8_t> m_tcm;
    uint32_t m_reset_control = RST_RESET | RST_CLOCK_GATE;
    uint32_t m_pc_start = 0;
    uint32_t m_status = 0;
    std::array<uint32_t, CORE_CSR_COUNT> m_core_csr{};

    Core m_core = Core::IN_RESET;
    uint32_t m_epoch = 0;             /* 每次進出重置加 1，用來辨認過期的執行結果 */
    sc_core::sc_time m_start_offset;  /* 讓核心開始執行的那筆交易的 local time offset */
    sc_core::sc_event m_ctl_ev;       /* RESET_CONTROL 有變化 */
    gs::async_event m_backend_done;
    std::shared_ptr<Job> m_job;

    struct HostWrite { uint32_t addr; std::vector<uint8_t> data; };
    std::vector<HostWrite> m_writes_while_running;

    backend_factory_t m_factory = nullptr;
    std::thread::id m_sc_thread;

    /* 訊息走 stderr，不和 stdout 上的 UART 輸出混在同一行。
     * 不用 SCP_ERR：它預設會丟例外並結束模擬，而這裡的錯誤要讓主機韌體看得到。 */
    void vprint(const char* tag, const char* fmt, va_list ap)
    {
        char buf[512];
        std::vsnprintf(buf, sizeof buf, fmt, ap);
        std::fprintf(stderr, "[coral_npu] t=%s %s%s\n", sc_core::sc_time_stamp().to_string().c_str(), tag, buf);
    }
    void log(const char* fmt, ...) __attribute__((format(printf, 2, 3)))
    {
        if (!p_verbose.get_value()) return;
        va_list ap;
        va_start(ap, fmt);
        vprint("", fmt, ap);
        va_end(ap);
    }
    void warn(const char* fmt, ...) __attribute__((format(printf, 2, 3)))
    {
        va_list ap;
        va_start(ap, fmt);
        vprint("警告：", fmt, ap);
        va_end(ap);
    }

    void load_backend()
    {
        const std::string path = p_backend_path.get_value();
        if (path.empty()) SCP_FATAL(()) << "沒有設定 backend_path";
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) SCP_FATAL(()) << "無法載入模擬後端：" << dlerror();
        m_factory = reinterpret_cast<backend_factory_t>(dlsym(h, "coralnpu_simulator_mpact_create"));
        if (!m_factory) SCP_FATAL(()) << path << " 沒有 coralnpu_simulator_mpact_create";
        log("後端：%s", path.c_str());
    }

    /* ------------------------------------------------------------ 核心執行 */

    void set_status(uint32_t v)
    {
        m_status = v;
        if (irq_out.size()) irq_out->write((v & (ST_HALTED | ST_FAULT)) != 0);
    }

    void abandon_job()
    {
        if (!m_job) return;
        std::lock_guard<std::mutex> g(m_job->lock);
        m_job->owner = nullptr;
        if (!m_job->done) {
            std::fprintf(stderr, "[coral_npu] 警告：後端仍在執行就被放棄（介面沒有中止方法），"
                                 "該 host thread 會繼續跑到自行結束\n");
        }
        m_job.reset();
    }

    void write_reset_control(uint32_t v, const sc_core::sc_time& offset)
    {
        const uint32_t old = m_reset_control;
        m_reset_control = v;
        if (v & RST_RESET) {
            if (m_core != Core::IN_RESET) {
                if (m_core == Core::RUNNING) log("執行中被主機拉回重置，本次結果丟棄");
                m_core = Core::IN_RESET;
                ++m_epoch;
                m_writes_while_running.clear();
                m_core_csr.fill(0);
                set_status(0);
            }
        } else if (m_core == Core::IN_RESET) {
            if (old & RST_CLOCK_GATE) {
                warn("放開重置之前 clock 沒有先打開；integration_guide.md 要求先寫 1 再寫 0");
            }
            m_core = Core::RELEASED;
            ++m_epoch;
        }
        if (m_core == Core::RELEASED) m_start_offset = offset;
        if (v != old) m_ctl_ev.notify(sc_core::SC_ZERO_TIME);
    }

    bool gated() const { return (m_reset_control & RST_CLOCK_GATE) != 0; }

    void core_thread()
    {
        for (;;) {
            while (m_core != Core::RELEASED || gated()) wait(m_ctl_ev);
            m_core = Core::RUNNING;
            execute(m_epoch);
        }
    }

    void execute(const uint32_t epoch)
    {
        auto job = std::make_shared<Job>();
        job->factory = m_factory;
        job->pc = m_pc_start & ~3u; /* RTL 在離開重置後的第一個 clock 才取用 PC_START */
        job->tcm = m_tcm;
        job->owner = &m_backend_done;
        m_job = job;
        m_writes_while_running.clear();
        log("開始執行，PC=0x%08x", job->pc);

        /* 後端執行期間停住模擬時間；MMIO 仍由 runonsysc 以 delta cycle 處理 */
        m_backend_done.async_attach_suspending();
        sc_core::sc_suspend_all();
        std::thread(run_job, job).detach();
        while (!job->done && m_epoch == epoch) wait(m_backend_done | m_ctl_ev);
        sc_core::sc_unsuspend_all();
        m_backend_done.async_detach_suspending();
        if (m_epoch != epoch) {
            abandon_job();
            return;
        }
        m_job.reset();

        /* 讓模擬時間前進 cycles × period */
        const sc_core::sc_time busy(job->cycles * p_clock_period_ns.get_value(), sc_core::SC_NS);
        sc_core::sc_time left = m_start_offset + busy;
        while (left > sc_core::SC_ZERO_TIME && m_epoch == epoch) {
            if (gated()) {
                wait(m_ctl_ev);
                continue;
            }
            const sc_core::sc_time t0 = sc_core::sc_time_stamp();
            wait(left, m_ctl_ev);
            left -= sc_core::sc_time_stamp() - t0;
        }
        if (m_epoch != epoch) return;
        finish(*job, busy);
    }

    void finish(Job& job, const sc_core::sc_time& busy)
    {
        m_tcm.swap(job.tcm);
        for (const auto& w : m_writes_while_running) std::memcpy(&m_tcm[w.addr], w.data.data(), w.data.size());
        m_writes_while_running.clear();

        const CoralNPUCoreState& s = job.state;
        /* ebreak（usage fault）：RTL 把 mtval 寫成 0（Bru.scala 的 mtval.bits 預設值），MPACT 則寫成
         * ebreak 的位址，這裡依 RTL。 */
        const uint32_t mtval = s.fault && s.mcause == MCAUSE_USAGE_FAULT ? 0 : s.mtval;
        m_core_csr = { s.pc, s.mepc, mtval, s.mcause,
                       uint32_t(job.cycles), uint32_t(job.cycles >> 32),
                       uint32_t(s.minstret), uint32_t(s.minstret >> 32), 0 };

        uint32_t status;
        if (!job.run_ok) {
            /* RTL 沒有對應情況。以 HALTED|FAULT 回報，主機才不會把它當成正常結束。 */
            warn("模擬後端執行失敗（不是 NPU 程式的 fault），以 HALTED|FAULT 回報");
            status = ST_HALTED | ST_FAULT;
        } else if (!job.has_state) {
            warn("後端不支援 ReadCoreState，無法得知 FAULT，僅回報 HALTED");
            status = ST_HALTED;
        } else if (s.fault) {
            status = ST_HALTED | ST_FAULT; /* RTL 的 assert：fault 必定同時 halted */
        } else if (s.halted) {
            status = ST_HALTED;
        } else {
            /* 核心停在 wfi。本平台沒有接 NPU 的中斷輸入，永遠不會醒來。 */
            log("核心進入 WFI（pc=0x%08x），STATUS 保持 0", s.pc);
            m_core = Core::WFI;
            return;
        }
        m_core = Core::HALTED;
        set_status(status);
        log("停止：status=%u cycles=%llu minstret=%llu busy=%s host=%.3fs mcause=%u mepc=0x%08x mtval=0x%08x",
            status, (unsigned long long)job.cycles, (unsigned long long)s.minstret, busy.to_string().c_str(),
            job.host_seconds, s.mcause, s.mepc, mtval);
    }

    /* ---------------------------------------------------------------- CSR */

    bool csr_peek(uint32_t off, uint32_t& v) const
    {
        switch (off) {
        case REG_RESET_CONTROL: v = m_reset_control; return true;
        case REG_PC_START:      v = m_pc_start; return true;
        case REG_STATUS:        v = m_status; return true;
        default: break;
        }
        if (off >= REG_CORE_CSR && off < REG_CORE_CSR + 4 * CORE_CSR_COUNT && (off & 3) == 0) {
            v = m_core_csr[(off - REG_CORE_CSR) / 4]; /* 只在核心停止後有效，執行中與重置中為 0 */
            return true;
        }
        return false;
    }

    bool csr_read(uint32_t off, uint8_t* data, uint32_t len) const
    {
        uint32_t v;
        if (!csr_peek(off, v)) return false;
        for (uint32_t i = 0; i < len; i += 4) {
            if (!csr_peek(off + i, v)) v = 0;
            std::memcpy(data + i, &v, std::min<uint32_t>(4, len - i));
        }
        return true;
    }

    void csr_store(uint32_t off, uint32_t v, const sc_core::sc_time& t)
    {
        if (off == REG_PC_START) m_pc_start = v;
        else write_reset_control(v, t);
    }

    bool csr_write(uint32_t off, const uint8_t* data, uint32_t len, const sc_core::sc_time& t)
    {
        bool hit = false;
        /* PC_START 先寫：一筆 8 bytes 交易同時寫兩個暫存器時，RTL 在同一個 cycle 更新 */
        for (uint32_t reg : { REG_PC_START, REG_RESET_CONTROL }) {
            if (reg < off || reg >= off + len) continue;
            uint32_t v = 0;
            std::memcpy(&v, data + (reg - off), std::min<uint32_t>(4, len - (reg - off)));
            csr_store(reg, v, t);
            hit = true;
        }
        return hit;
    }

    /* ---------------------------------------------------------------- TLM */

    static bool in_tcm(uint64_t addr, uint64_t len)
    {
        return addr < TCM_BYTES && len <= TCM_BYTES && addr / BANK_BYTES == (addr + len - 1) / BANK_BYTES;
    }

    void tcm_write(uint64_t addr, const uint8_t* data, uint32_t len)
    {
        std::memcpy(&m_tcm[addr], data, len);
        if (m_core != Core::RUNNING) return;
        if (m_writes_while_running.empty()) {
            warn("NPU 執行中寫入 TCM 0x%06llx：正在執行的核心看不到這筆寫入", (unsigned long long)addr);
        }
        m_writes_while_running.push_back({ uint32_t(addr), std::vector<uint8_t>(data, data + len) });
    }

    void b_transport(tlm::tlm_generic_payload& trans, sc_core::sc_time& delay)
    {
        const uint64_t addr = trans.get_address();
        const uint32_t len = trans.get_data_length();
        uint8_t* data = trans.get_data_ptr();
        trans.set_dmi_allowed(false);

        if (std::this_thread::get_id() != m_sc_thread) {
            /* qbox 對 exclusive access 會直接在 vCPU thread 呼叫，這裡沒有鎖，不能處理 */
            std::fprintf(stderr, "[coral_npu] 錯誤：不支援 exclusive access，位移 0x%llx\n", (unsigned long long)addr);
            trans.set_response_status(tlm::TLM_GENERIC_ERROR_RESPONSE);
            return;
        }
        if (trans.is_read() == trans.is_write()) { /* TLM_IGNORE_COMMAND */
            trans.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (trans.get_byte_enable_ptr()) {
            trans.set_response_status(tlm::TLM_BYTE_ENABLE_ERROR_RESPONSE);
            return;
        }
        if (len == 0 || trans.get_streaming_width() < len) {
            trans.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
            return;
        }

        if (in_tcm(addr, len)) {
            if (trans.is_read()) std::memcpy(data, &m_tcm[addr], len);
            else tcm_write(addr, data, len);
            trans.set_response_status(tlm::TLM_OK_RESPONSE);
            return;
        }
        if (addr >= CSR_BASE && addr < CSR_BASE + CSR_BYTES) {
            const uint32_t off = uint32_t(addr - CSR_BASE);
            /* 單一 AXI beat：2 的冪次、自然對齊、不超過 bus 寬度 */
            if ((len & (len - 1)) != 0 || len > BUS_BYTES || off % len != 0) {
                trans.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
                return;
            }
            const bool ok = trans.is_read() ? csr_read(off, data, len) : csr_write(off, data, len, delay);
            if (!ok) {
                log("CSR 錯誤回應：%s 位移 0x%03x，%u bytes%s", trans.is_read() ? "讀" : "寫", off, len,
                    off >= 0x800 && off <= 0x814 ? "（Debug Module 未實作）" : "");
            }
            trans.set_response_status(ok ? tlm::TLM_OK_RESPONSE : tlm::TLM_GENERIC_ERROR_RESPONSE);
            return;
        }
        log("位址錯誤：%s 位移 0x%llx，%u bytes", trans.is_read() ? "讀" : "寫", (unsigned long long)addr, len);
        trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);
    }

    unsigned int transport_dbg(tlm::tlm_generic_payload& trans)
    {
        const uint64_t addr = trans.get_address();
        const uint32_t len = trans.get_data_length();
        if (len == 0 || !in_tcm(addr, len)) return 0; /* CSR 不開放 debug 存取 */
        if (trans.is_read()) std::memcpy(trans.get_data_ptr(), &m_tcm[addr], len);
        else if (trans.is_write()) tcm_write(addr, trans.get_data_ptr(), len);
        trans.set_response_status(tlm::TLM_OK_RESPONSE);
        return len;
    }
};

extern "C" void module_register();
void module_register() { GSC_MODULE_REGISTER_C(coral_npu); }
