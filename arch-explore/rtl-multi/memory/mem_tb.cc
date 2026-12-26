// 記憶體模型的單元測試：16 個 AXI master 送請求，checker 只看 AXI 訊號，不看模型內部。由 test.py 編譯與執行。
//   +tb_pattern=lat|seq|stride|quad|rw|rand|ids  +tb_n=<筆數>  +tb_image=<測試區的初始內容>  +tb_ref=<結束時應有的內容>
//   +tb_latency=<L>：對方一直 ready 時，每一筆回覆的 cycle 都要等於固定延遲的公式（m1）
//   +tb_split=<n>：通道改由位址的第 n 個 bit 起決定（正確是 6），只給 negative test 用
//   +tb_flip=id|last|data|mask：把看到的一個 beat（或期望值的一次寫入遮罩）改掉，確認 checker 抓得到
// 檢查：同一個 ID 照順序、一筆的兩個 beat 連續、每個 byte 的值、last、還沒交握前訊號不變、沒有漏掉的回覆。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "Vmem_tb.h"
#include "verilated.h"

constexpr uint32_t BASE = 0x80000000, REGION = 0x01000000;   // 測試區的位址，同 test.py 產生的 ELF
struct Op { bool write; uint32_t off; int id, size, len; uint32_t strb[2]; uint8_t data[64]; uint64_t t = 0; int beat = 0; };
struct Port {
  std::deque<Op*> todo, w;                                   // 還沒送出、AW 已排定但 W 還沒送完
  Op *ar = nullptr, *aw = nullptr;                           // 正在 valid 的
  std::deque<Op*> rd[64], wr[64];                            // 等回覆的，一個 ID 一個佇列
  int reads = 0, writes = 0, burst = -1;
  uint64_t last_r = 0, last_b = 0, first_r = 0, first_w = 0, last_w = 0, r_beats = 0, w_beats = 0;
  bool held = false; uint32_t h_id; bool h_last; uint8_t h_data[32];
};

int main(int argc, char** argv) {
  auto ctx = std::make_unique<VerilatedContext>(); ctx->commandArgs(argc, argv);
  auto arg = [&](const char* k, const char* d) { const char* m = ctx->commandArgsPlusMatch(k); const char* e = *m ? strchr(m, '=') : nullptr; return std::string(e ? e + 1 : d); };
  const std::string pattern = arg("tb_pattern=", "seq");
  const uint64_t n = std::stoull(arg("tb_n=", "1000")); const long latency = std::stol(arg("tb_latency=", "-1")), split = std::stol(arg("tb_split=", "6"));
  std::ifstream f(arg("tb_image=", ""), std::ios::binary);
  std::vector<uint8_t> ref{std::istreambuf_iterator<char>(f), {}};
  if (ref.empty()) { printf("TB no image\n"); return 2; }
  std::mt19937_64 rng(1);
  const bool noisy = pattern == "rand" || pattern == "ids", single = pattern == "lat";
  const int limit = single ? 1 : 256;                        // 一個通道最多幾筆讀取在途
  const std::string flip = arg("tb_flip=", ""); uint64_t seen = 0;
  uint64_t errors = 0, cycle = 0, left = n, min_lat = ~0ull, max_lat = 0;
  auto bad = [&](int c, const char* what) { if (errors++ < 5) printf("TB Error: channel %d cycle %llu: %s\n", c, (unsigned long long)cycle, what); };

  const uint32_t lines = ref.size() / 64;
  Port p[16];
  for (uint64_t i = 0; i < n; i++) {
    auto* o = new Op{}; uint64_t r = rng();
    uint32_t line = i % lines; o->size = 5; o->len = 1;
    if (pattern == "stride") line = (i / 64 * 4096 + i / 4096 * 64 + i % 64) % lines;      // 讀 4 KiB 就跳 256 KiB：一直換 DRAM 的 row
    if (pattern == "quad") { o->write = i / 4 % 8 == 7; line = i % 4 * (lines / 4) + i / 4 % (lines / 4); }      // 4 個陣列各自連續，每 8 筆寫 1 筆
    if (pattern == "rw") { o->write = i & 1; line = (i / 2 + (o->write ? lines / 2 : 0)) % lines; }
    if (single) { o->write = i / 16 & 1; }
    if (noisy) { line = r % lines; o->write = (r >> 32) % 3 == 0; }
    o->off = line * 64; o->id = pattern == "ids" ? (r >> 40) % 4 : (r >> 40) % 64;
    for (auto& s : o->strb) s = ~0u;
    if (noisy && (r >> 48) % 4 == 0) { o->len = 0; o->size = (r >> 50) % 6; o->off += (r >> 53) % 64 >> o->size << o->size; }      // 1～32 bytes
    if (o->write) {
      for (auto& d : o->data) d = rng();
      if (o->len == 0) o->strb[0] = (o->size == 5 ? ~0u : (1u << (1 << o->size)) - 1) << o->off % 32;
      if (noisy && (r >> 60) % 2) for (auto& s : o->strb) s &= rng();
    }
    p[o->off >> split & 15].todo.push_back(o);
  }

  auto dut = std::make_unique<Vmem_tb>(ctx.get());
  std::map<uint32_t, int> busy;                              // 一條 line 在途的讀取（正）或寫入（-1）。AXI 不保證讀寫的先後，測試自己避開
  auto step = [&] { dut->clock = 1; dut->eval(); ctx->timeInc(1); dut->clock = 0; dut->eval(); ctx->timeInc(1); };
  auto bit = [](auto& sig, int c, bool v) { sig = (sig & ~(1u << c)) | (unsigned)v << c; };
  dut->reset = 1; for (int i = 0; i < 5; i++) step();
  dut->reset = 0; step();

  uint64_t idle = 0;
  while (left && idle < 100000) {
    // 1. 決定這個 cycle 的輸入
    for (int c = 0; c < 16; c++) {
      Port& q = p[c];
      if (!q.todo.empty() && (!noisy || rng() % 4)) {
        Op* o = q.todo.front(); int& b = busy[o->off / 64]; bool free = o->write ? b == 0 : b >= 0;
        if (free && !(single && q.reads + q.writes) && (o->write ? !q.aw && q.writes < limit : !q.ar && q.reads < limit)) {
          q.todo.pop_front(); b += o->write ? -1 : 1;
          if (o->write) { q.aw = o; q.writes++; q.w.push_back(o); } else { q.ar = o; q.reads++; }
        }
      }
      bit(dut->ar_valid, c, q.ar); bit(dut->aw_valid, c, q.aw);
      if (q.ar) { dut->ar_addr[c] = BASE + REGION + q.ar->off; dut->ar_id[c] = q.ar->id; dut->ar_size[c] = q.ar->size; dut->ar_len[c] = q.ar->len; }
      if (q.aw) { dut->aw_addr[c] = BASE + REGION + q.aw->off; dut->aw_id[c] = q.aw->id; dut->aw_size[c] = q.aw->size; dut->aw_len[c] = q.aw->len; }
      if (!(dut->w_valid >> c & 1) && !q.w.empty() && (!noisy || rng() % 4)) {
        Op* o = q.w.front(); bit(dut->w_valid, c, 1); bit(dut->w_last, c, o->beat == o->len); dut->w_strb[c] = o->strb[o->beat];
        memcpy(&dut->w_data[c * 8], o->data + 32 * o->beat, 32);
      }
      bit(dut->r_ready, c, !noisy || rng() % 4); bit(dut->b_ready, c, !noisy || rng() % 4);
    }
    dut->eval();
    // 2. 這個 posedge 的交握
    idle++;
    for (int c = 0; c < 16; c++) {
      Port& q = p[c]; auto on = [&](auto& v, auto& r) { return (v & r) >> c & 1; };
      if (dut->r_valid >> c & 1) {
        uint32_t id = dut->r_id[c]; bool last = dut->r_last >> c & 1; auto* d = (uint8_t*)&dut->r_data[c * 8];
        if (++seen > 5000 && q.burst >= 0 && !q.held && !errors) { if (flip == "id") id ^= 1; if (flip == "last") last = !last; if (flip == "data") d[31] ^= 1; }
        if (q.held && (id != q.h_id || last != q.h_last || memcmp(d, q.h_data, 32))) bad(c, "R changed before ready");
        q.held = !on(dut->r_valid, dut->r_ready); q.h_id = id; q.h_last = last; memcpy(q.h_data, d, 32);
        if (!q.held) {
          idle = 0;
          if (q.burst >= 0 && (int)id != q.burst) { bad(c, "another ID between the two beats"); q.burst = -1; }
          if (q.rd[id].empty()) bad(c, "R without request");
          else {
            Op* o = q.rd[id].front(); uint32_t a = o->off / 32 * 32 + 32 * o->beat;
            if (o->beat == 0) {
              uint64_t lat = cycle - o->t; min_lat = std::min(min_lat, lat); max_lat = std::max(max_lat, lat);
              if (latency >= 0 && !noisy && cycle != std::max(o->t + latency, q.r_beats ? q.last_r + 1 : 0)) bad(c, "R at the wrong cycle");
            }
            uint32_t lo = o->len ? 0 : o->off % 32, hi = o->len ? 32 : lo + (1 << o->size);      // 小於 32 bytes 的讀取只看要的 bytes
            if (memcmp(d + lo, &ref[a + lo], hi - lo)) bad(c, "R data");
            if (last != (o->beat == o->len)) bad(c, "R last");
            if (!q.r_beats++) q.first_r = cycle;
            q.last_r = cycle; q.burst = last ? -1 : id;
            if (o->beat++ == o->len) { q.rd[id].pop_front(); busy[o->off / 64]--; q.reads--; left--; delete o; }
          }
        }
      } else if (q.held || q.burst >= 0) { bad(c, "R valid dropped inside a transaction"); q.held = false; q.burst = -1; }
      if (on(dut->b_valid, dut->b_ready)) {
        idle = 0; auto& l = q.wr[dut->b_id[c]];
        if (l.empty() || l.front()->beat <= l.front()->len) bad(c, "B without finished write");
        else {
          Op* o = l.front(); l.pop_front();
          if (latency >= 0 && !noisy && cycle != std::max(o->t + latency, q.last_b + 1)) bad(c, "B at the wrong cycle");
          q.last_b = cycle; busy[o->off / 64]++; q.writes--; left--; delete o;
        }
      }
      if (on(dut->w_valid, dut->w_ready)) {
        Op* o = q.w.front(); uint32_t a = o->off / 32 * 32 + 32 * o->beat;
        for (int i = 0; i < 32; i++) if (o->strb[o->beat] >> i & 1 || (flip == "mask" && left / 1000 == n / 2000)) ref[a + i] = o->data[32 * o->beat + i];
        if (!q.w_beats++) q.first_w = cycle;
        q.last_w = cycle; if (o->beat++ == o->len) { o->t = cycle; q.w.pop_front(); }
      }
      if (on(dut->ar_valid, dut->ar_ready)) { q.ar->t = cycle; q.rd[q.ar->id].push_back(q.ar); q.ar = nullptr; }
      if (on(dut->aw_valid, dut->aw_ready)) { q.wr[q.aw->id].push_back(q.aw); q.aw = nullptr; }
    }
    auto w_done = dut->w_valid & dut->w_ready;
    step(); cycle++;
    dut->w_valid &= ~w_done;
  }
  if (left) { errors++; printf("TB Error: %llu requests have no response\n", (unsigned long long)left); }
  uint64_t rb = 0, wb = 0, r_gap = 0, w_gap = 0;             // gap：第一個到最後一個 beat 之間，沒有 beat 的 cycles
  for (auto& q : p) { rb += q.r_beats; wb += q.w_beats; if (q.r_beats) r_gap += q.last_r - q.first_r + 1 - q.r_beats; if (q.w_beats) w_gap += q.last_w - q.first_w + 1 - q.w_beats; }
  printf("TB pattern=%s requests=%llu read_beats=%llu write_beats=%llu cycles=%llu min_latency=%llu max_latency=%llu read_gap=%llu write_gap=%llu errors=%llu\n", pattern.c_str(), (unsigned long long)n,
         (unsigned long long)rb, (unsigned long long)wb, (unsigned long long)cycle, (unsigned long long)min_lat, (unsigned long long)max_lat, (unsigned long long)r_gap, (unsigned long long)w_gap, (unsigned long long)errors);
  if (auto o = arg("tb_ref=", ""); !o.empty()) std::ofstream(o, std::ios::binary).write((char*)ref.data(), ref.size());
  dut->final();
  return errors != 0;
}
