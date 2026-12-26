// 模擬用的記憶體模型，由 p5b_simdram.v 經 DPI 呼叫；一個實例是一個 32 bytes 寬的通道，16 個實例共用同一塊內容。
//   +mem_model=m1：讀取與寫入回覆固定延後 +mem_latency 個 cycles，每 cycle 各 1 個 beat
//   +mem_model=m2：ONNXim 用的同一份 ramulator2（+mem_config 是它的 YAML），一筆 64 bytes 拆成兩筆 32 bytes
// 執行參數、輸出的行、檔案格式見 docs/data-structures.md §8。單元測試是 test.py。
#include <svdpi.h>
#include <vpi_user.h>
#include <sys/mman.h>
#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <fesvr/elfloader.h>
#include <fesvr/memif.h>
#include <spdlog/spdlog.h>
#include "ramulator2.hh"

namespace {
constexpr int CHANNELS = 16, BEAT = 32, LINE = 64, IDS = 64;
constexpr size_t DEPTH = 1024;        // 在途上限。4 個陣列最多 512 筆讀取，不會碰到；ONNXim 的佇列也沒有上限
constexpr uint64_t INJECT_TICK = 1000;

[[noreturn]] void fail(const char* fmt, ...) {
  va_list a; va_start(a, fmt); printf("MEM Error: "); vprintf(fmt, a); printf("\n"); va_end(a);
  fflush(stdout); abort();
}

std::string sha256_12(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open %s", path.c_str());
  std::string m{std::istreambuf_iterator<char>(f), {}};
  auto frac = [](double x) { return (uint32_t)((x - (uint64_t)x) * 4294967296.0); };
  uint32_t k[64], h[8];
  for (int n = 0, p = 2; n < 64; p++) {                      // 常數是前 64 個質數的立方根、前 8 個的平方根的小數部分
    bool prime = true;
    for (int d = 2; d * d <= p; d++) prime &= p % d != 0;
    if (!prime) continue;
    if (n < 8) h[n] = frac(__builtin_sqrt(p));
    k[n++] = frac(__builtin_cbrt(p));
  }
  uint64_t bits = m.size() * 8;
  m += '\x80'; while (m.size() % 64 != 56) m += '\0';
  for (int i = 7; i >= 0; i--) m += (char)(bits >> (8 * i));
  auto rr = [](uint32_t x, int n) { return x >> n | x << (32 - n); };
  for (size_t o = 0; o < m.size(); o += 64) {
    uint32_t w[64], v[8]; memcpy(v, h, sizeof h);
    for (int i = 0; i < 64; i++)
      if (i < 16) w[i] = (uint8_t)m[o + 4 * i] << 24 | (uint8_t)m[o + 4 * i + 1] << 16 | (uint8_t)m[o + 4 * i + 2] << 8 | (uint8_t)m[o + 4 * i + 3];
      else w[i] = w[i - 16] + (rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ w[i - 2] >> 10);
    for (int i = 0; i < 64; i++) {
      uint32_t a = v[7] + (rr(v[4], 6) ^ rr(v[4], 11) ^ rr(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      uint32_t b = (rr(v[0], 2) ^ rr(v[0], 13) ^ rr(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      memmove(v + 1, v, 28); v[4] += a; v[0] = a + b;
    }
    for (int i = 0; i < 8; i++) h[i] += v[i];
  }
  char s[17]; snprintf(s, sizeof s, "%08x%08x", h[0], h[1]);
  return std::string(s, 12);
}

struct Memory : memif_t {                                    // 所有通道共用的內容；load_elf() 經 write() 寫進來
  uint8_t* data; uint64_t base, size;
  Memory(uint64_t b, uint64_t s) : memif_t(nullptr), base(b), size(s) {
    data = (uint8_t*)mmap(nullptr, s, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (data == MAP_FAILED) fail("mmap");
  }
  uint8_t* at(uint64_t addr, uint64_t n) {
    if (addr < base || addr + n > base + size) fail("address %llx outside memory", (unsigned long long)addr);
    return data + (addr - base);
  }
  void write(addr_t a, size_t n, const void* p) override { memcpy(at(a, n), p, n); }
  void read(addr_t a, size_t n, void* p) override { memcpy(p, at(a, n), n); }
  endianness_t get_target_endianness() const override { return endianness_little; }
};

struct Txn {                                                 // 一筆 AXI 讀取或寫入
  int id, beats; uint64_t off;
  int received = 0, dram_done = 0;                           // 收到幾個 W beat、DRAM 做完幾筆 32 bytes
  uint64_t due = 0, done = 0; bool complete = false; uint8_t data[LINE];
};
struct Request { Txn* txn; uint64_t off, sent; bool write; };        // 一筆 32 bytes 的 DRAM 請求

struct Channel;
struct Global {
  std::map<std::string, std::string> arg;
  bool m2, measure; uint64_t latency = 0; int inject = 0;
  std::unique_ptr<Memory> mem; std::map<std::string, uint64_t> sym;
  FILE* trace = nullptr;
  std::vector<Channel*> all; Channel* owner[CHANNELS] = {}; size_t finals = 0; bool printed = false;

  Global(uint64_t base, uint64_t size) : mem(new Memory(base, size)) {
    s_vpi_vlog_info info;
    if (!vpi_get_vlog_info(&info)) fail("vpi_get_vlog_info");
    for (int i = 1; i < info.argc; i++) {
      std::string a = info.argv[i]; size_t eq = a.find('=');
      if (a.rfind("+mem_", 0) == 0 || a.rfind("+p5b_", 0) == 0 || a.rfind("+loadmem=", 0) == 0) arg[a.substr(1, eq == a.npos ? eq : eq - 1)] = eq == a.npos ? "" : a.substr(eq + 1);
    }
    for (auto& [k, v] : arg)
      if (k.rfind("mem_", 0) == 0 && k != "mem_model" && k != "mem_latency" && k != "mem_config" && k != "mem_dump" && k != "mem_trace" && k != "mem_inject") fail("unknown +%s", k.c_str());
    if (arg["mem_model"] != "m1" && arg["mem_model"] != "m2") fail("+mem_model must be m1 or m2");
    m2 = arg["mem_model"] == "m2"; measure = arg.count("p5b_measure"); inject = number("mem_inject");
    if (m2 ? arg["mem_config"].empty() || arg.count("mem_latency") : !(latency = number("mem_latency")) || arg.count("mem_config")) fail("m1 needs only +mem_latency, m2 needs only +mem_config");
    if (inject < 0 || inject > 4 || (inject == 2 && !m2)) fail("+mem_inject=%d is not supported", inject);
    if (inject == 3 && !m2) latency--;
    spdlog::set_level(spdlog::level::err);                   // ramulator2 每隔一段時間會印統計
    if (!arg["loadmem"].empty()) { reg_t entry; for (auto& [k, v] : load_elf(arg["loadmem"].c_str(), mem.get(), &entry, 0)) sym[k] = v; }
    if (sym.count("p5b_args")) {
      uint64_t v[8] = {measure, (uint64_t)number("p5b_active"), (uint64_t)number("p5b_inject")};
      mem->write(sym["p5b_args"], sizeof v, v);
    } else printf("MEM args=missing\n");
    if (!arg["mem_dump"].empty() && !(sym.count("p5b_out_start") && sym.count("p5b_out_end"))) fail("+mem_dump needs symbols p5b_out_start and p5b_out_end");
    if (!arg["mem_trace"].empty()) {
      if (!measure) fail("+mem_trace has cycle numbers and needs +p5b_measure");
      if (!(trace = fopen(arg["mem_trace"].c_str(), "w"))) fail("cannot write %s", arg["mem_trace"].c_str());
    }
  }
  long number(const std::string& k) {
    auto& s = arg[k]; char* e; long v = strtol(s.c_str(), &e, 10);
    if (*e) fail("+%s=%s is not a number", k.c_str(), s.c_str());
    return v;
  }
  void header() {
    printed = true;
    std::string lat = m2 ? "-" : arg["mem_latency"], sha = m2 ? sha256_12(arg["mem_config"]) : "-";
    printf("MEM model=%s latency=%s channels=%zu beat=%d id_bits=6 config_sha256=%s inject=%d\n", m2 ? "m2" : "m1", lat.c_str(), all.size(), BEAT, sha.c_str(), inject);
  }
  void finish();
};
std::unique_ptr<Global> g;

struct Channel {
  int ch = -1; uint64_t tick = 0, clk = 0, reads = 0, writes = 0, order_wait = 0;      // clk 只給 m1 用；沒有植入錯誤時和 tick 相同
  bool injected = false;
  bool ar_ready = false, aw_ready = false, w_ready = false, b_valid = false;      // 上一個 tick 給對方的輸出
  std::deque<Txn*> aw, order_r[IDS], order_w[IDS], ready_r, ready_w, timed_r, timed_w;
  std::deque<Request*> fifo; std::map<uint64_t, Request*> in_dram;      // in_dram 以送進去的 tick 為 key：一個 tick 最多送 1 筆
  Txn* cur = nullptr; int beat = 0;                          // 正在送的讀取回覆
  std::unique_ptr<NDPSim::Ramulator2> dram;

  Channel() { if (g->m2) dram = std::make_unique<NDPSim::Ramulator2>(g->all.size(), CHANNELS, g->arg["mem_config"], "Ramulator2", 1000000, 1); }

  Txn* accept(uint64_t addr, int id, int size, int len, bool write) {
    uint64_t off = addr - g->mem->base; int c = off / LINE % CHANNELS;
    if (size > 5 || len > 1 || (len && (size != 5 || off % LINE)) || id >= IDS) fail("unsupported AXI request addr=%llx size=%d len=%d id=%d", (unsigned long long)addr, size, len, id);
    if (ch < 0) { if (g->owner[c]) fail("two memory ports use channel %d", c); g->owner[c] = this; ch = c; }
    if (c != ch) fail("address %llx belongs to channel %d but arrived at channel %d", (unsigned long long)addr, c, ch);
    auto* t = new Txn{id, len + 1, off / BEAT * BEAT};
    uint8_t* p = g->mem->at(g->mem->base + t->off, t->beats * BEAT);
    if (!write) memcpy(t->data, p, t->beats * BEAT);         // 收下的當下就讀出，所以少了 fence 的程式會讀到舊的值
    return t;
  }
  void send(Txn* t, int beat, bool write) {
    (write ? writes : reads)++;
    if (g->m2) fifo.push_back(new Request{t, t->off + beat * BEAT, 0, write});
    else if (g->trace) log(tick, write, t->off + beat * BEAT, "-");
  }
  void log(uint64_t sent, bool write, uint64_t off, const char* done) { fprintf(g->trace, "%llu %d %c %llx %s\n", (unsigned long long)sent, ch, "RW"[write], (unsigned long long)off, done); }

  void complete(Txn* t, bool write) {                        // DRAM 做完；同一個 ID 前面的都做完才可以回覆
    t->complete = true; t->done = tick;
    if (g->inject == 4 && !write) { ready_r.push_front(t); return; }
    auto& q = (write ? order_w : order_r)[t->id];
    for (; !q.empty() && q.front()->complete; q.pop_front()) {
      if (!write) order_wait += tick - q.front()->done;
      (write ? ready_w : ready_r).push_back(q.front());
    }
  }

  void advance_m1() {
    for (; !timed_r.empty() && timed_r.front()->due <= clk; timed_r.pop_front()) complete(timed_r.front(), false);
    for (; !timed_w.empty() && timed_w.front()->due <= clk; timed_w.pop_front()) complete(timed_w.front(), true);
    if (g->inject != 1 || !inject_now(timed_r.size())) clk++;
  }

  // 一個 tick 的順序和 ONNXim 的 Simulator::cycle() 相同：DRAM 推進 → 送進 1 筆 → 取出 1 筆
  void advance_m2() {
    bool now = inject_now(in_dram.size());
    if (!(now && g->inject == 1)) dram->cycle();
    if (now && g->inject == 3) dram->cycle();
    if (!fifo.empty() && !dram->full()) {
      Request* r = fifo.front(); fifo.pop_front(); r->sent = tick; in_dram[tick] = r;
      uint64_t in_channel = g->inject == 2 ? r->off : r->off / (LINE * CHANNELS) * LINE + r->off % LINE;
      dram->push(new NDPSim::mem_fetch{in_channel, r->write, true, r, BEAT});
    }
    if (auto* m = dram->return_queue_top()) {
      dram->return_queue_pop();
      auto* r = (Request*)m->origin_data; in_dram.erase(r->sent);
      if (g->trace) log(r->sent, r->write, r->off, std::to_string(tick).c_str());
      if (++r->txn->dram_done == r->txn->beats) complete(r->txn, r->write);
      delete r; delete m;
    }
  }
  bool inject_now(size_t busy) { return !injected && tick >= INJECT_TICK && busy >= 2 && (injected = true); }      // 有請求在途時才植入，否則看不出差別
};

void Global::finish() {
  if (!printed) header();
  for (int c = 0; c < CHANNELS; c++) {
    Channel* o = owner[c];
    std::string wait = measure ? std::to_string(o ? o->order_wait : 0) : "-";
    printf("MEM channel=%d reads=%llu writes=%llu order_wait=%s\n", c, (unsigned long long)(o ? o->reads : 0), (unsigned long long)(o ? o->writes : 0), wait.c_str());
    if (trace && o) for (auto& [_, r] : o->in_dram) o->log(r->sent, r->write, r->off, "-");      // 結束時還沒做完的，重播也要送，才不會影響其他筆
  }
  if (trace) fclose(trace);
  if (!arg["mem_dump"].empty()) {
    uint64_t a = sym["p5b_out_start"], n = sym["p5b_out_end"] - a;
    FILE* f = fopen(arg["mem_dump"].c_str(), "wb");
    if (!f || fwrite(mem->at(a, n), 1, n, f) != n || fclose(f)) fail("cannot write %s", arg["mem_dump"].c_str());
  }
  fflush(stdout);
}

uint8_t* bytes(const svOpenArrayHandle h) {                  // Verilator 的 byte 陣列在記憶體裡是連續的
  auto* p = (uint8_t*)svGetArrElemPtr1(h, 0);
  if (svSize(h, 1) != BEAT || (uint8_t*)svGetArrElemPtr1(h, BEAT - 1) != p + BEAT - 1) fail("data bus must be %d bytes", BEAT);
  return p;
}
}  // namespace

extern "C" void* p5b_mem_init(int, long long mem_size, long long word_size, long long line_size, long long id_bits, long long, long long mem_base, int addr_bits) {
  uint64_t base = mem_base & ((1ull << addr_bits) - 1);      // 上游的註解：32 bits 的參數傳進 longint 可能變成負數
  if (word_size != BEAT || line_size != LINE || 1 << id_bits != IDS) fail("unexpected SimDRAM parameters");
  if (!g) g = std::make_unique<Global>(base, mem_size);
  auto* c = new Channel; g->all.push_back(c);
  return c;
}

extern "C" void p5b_mem_tick(void* channel, unsigned char,
    unsigned char ar_valid, unsigned char* ar_ready, long long ar_addr, int ar_id, int ar_size, int ar_len,
    unsigned char aw_valid, unsigned char* aw_ready, long long aw_addr, int aw_id, int aw_size, int aw_len,
    unsigned char w_valid, unsigned char* w_ready, int w_strb, const svOpenArrayHandle w_data, unsigned char w_last,
    unsigned char* r_valid, unsigned char r_ready, int* r_id, int* r_resp, const svOpenArrayHandle r_data, unsigned char* r_last,
    unsigned char* b_valid, unsigned char b_ready, int* b_id, int* b_resp) {
  auto& c = *(Channel*)channel;
  if (c.tick == 1 && !g->printed) g->header();               // 第 0 個 tick 時還不知道總共有幾個通道
  // 這個 posedge 的交握：對方看到的是上一個 tick 的輸出
  if (c.cur && r_ready && ++c.beat == c.cur->beats) { delete c.cur; c.cur = nullptr; }
  if (c.b_valid && b_ready) { delete c.ready_w.front(); c.ready_w.pop_front(); }
  if (ar_valid && c.ar_ready) {
    Txn* t = c.accept(ar_addr, ar_id, ar_size, ar_len, false);
    for (int i = 0; i < t->beats; i++) c.send(t, i, false);
    if (g->inject != 4) c.order_r[ar_id].push_back(t);
    if (!g->m2) { t->due = c.clk + g->latency - 1; c.timed_r.push_back(t); }
  }
  if (w_valid && c.w_ready) {                                // W 照 AW 的順序到
    Txn* t = c.aw.front(); int beat = t->received++; const uint8_t* d = bytes(w_data);
    uint8_t* p = g->mem->at(g->mem->base + t->off + beat * BEAT, BEAT);
    for (int i = 0; i < BEAT; i++) if ((uint32_t)w_strb >> i & 1) p[i] = d[i];
    c.send(t, beat, true);
    if (w_last != (t->received == t->beats)) fail("wlast does not match awlen");
    if (w_last) {
      c.aw.pop_front();
      if (!g->m2) { t->due = c.clk + g->latency - 1; c.timed_w.push_back(t); }
    }
  }
  if (aw_valid && c.aw_ready) { Txn* t = c.accept(aw_addr, aw_id, aw_size, aw_len, true); c.aw.push_back(t); c.order_w[aw_id].push_back(t); }
  if (g->m2) c.advance_m2(); else c.advance_m1();
  c.tick++;

  if (!c.cur && !c.ready_r.empty()) { c.cur = c.ready_r.front(); c.ready_r.pop_front(); c.beat = 0; }
  *r_valid = c.cur != nullptr; *r_resp = 0;
  if (c.cur) { *r_id = c.cur->id; *r_last = c.beat == c.cur->beats - 1; memcpy(bytes(r_data), c.cur->data + c.beat * BEAT, BEAT); }
  *b_valid = c.b_valid = !c.ready_w.empty(); *b_resp = 0;
  if (c.b_valid) *b_id = c.ready_w.front()->id;
  *ar_ready = c.ar_ready = c.fifo.size() < DEPTH && c.timed_r.size() + c.ready_r.size() < DEPTH;
  *aw_ready = c.aw_ready = c.aw.size() < DEPTH;
  *w_ready = c.w_ready = !c.aw.empty() && c.fifo.size() < DEPTH;
}

extern "C" void p5b_mem_final(void*) { if (++g->finals == g->all.size()) g->finish(); }
