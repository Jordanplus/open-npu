// TLToAXI4 的 testbench，由 tltoaxi4_test.py 編譯與執行。只有一個由 Chipyard 產生的 TLToAXI4，兩端由這裡扮演：
//   TileLink 端：送 1～64 bytes 的讀取與寫入，依設定的樣式決定哪些 cycle 收回覆（in_d_ready）
//   AXI 端：記憶體。讀取、寫入各隔幾個 cycles 才有回覆；同一筆讀取的 2 個 beat 連續
// 檢查：每個回覆的種類、來源、大小、資料；一筆讀取的 beat 中間不可以插入別的回覆；AXI 收到的位址、資料、遮罩；每筆都剛好回覆一次；
//       寫入回覆在最前面等了幾個 cycles（有效但沒有被收走的 cycles）。TLMonitor 在模組裡面，協定錯誤會直接停止。
// 參數：+cycles +seed +period +phase（0 以上：每 period 個 cycles 只在第 phase 個收；-1：隨機，但最久 period 個 cycles 會收一次）
//       +writes（寫入的百分比）+gap（一筆讀取的 2 個 beat 之間最多隔幾個 cycles）+busy（1：一直有讀取回覆在等）
#include <verilated.h>
#include VTOP_H
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <random>
#include <string>
using std::string;
static uint64_t cyc, errors;
double sc_time_stamp() { return cyc; }
static void bad(const string& s) { if (errors++ < 5) printf("TB Error: cycle %llu %s\n", (unsigned long long)cyc, s.c_str()); }
static long arg(const char* n) { string s = Verilated::commandArgsPlusMatch((string(n) + "=").c_str()); if (s.empty()) { printf("TB Error: 沒有參數 +%s\n", n); exit(2); } return atol(s.c_str() + strlen(n) + 2); }

struct Beat { uint32_t w[8]; uint32_t strb; bool last; };
struct Req { bool write; int size, beats, len; uint32_t addr; bool partial; };
struct Rsp { int src, size, left; uint32_t addr; uint64_t due; };
static uint32_t word(uint32_t addr, int i) { return (addr & ~31u) * 2654435761u + 0x9e3779b9u * (i + 1); }      // 讀取的資料由位址決定
static uint32_t lanes(uint32_t addr, int size) { return size >= 5 ? ~0u : ((1u << (1 << size)) - 1) << (addr & 31); }

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv); VTOP t; std::mt19937 rng(arg("seed"));
  const long cycles = arg("cycles"), period = arg("period"), phase = arg("phase"), writes = arg("writes"), gap = arg("gap"), busy = arg("busy");
  auto rnd = [&](int n) { return int(rng() % n); };
  std::map<int, Req> live; std::deque<int> idle; for (int i = 0; i < 512; i++) idle.push_back(i);
  std::deque<Req> want_aw, want_ar; std::deque<int> want_aw_src, want_ar_src; std::deque<Beat> want_w;
  std::deque<Rsp> rq, bq, wait_w; int w_done = 0; Rsp r{}, b{}; bool rv = false, bv = false; int rgap = 0;
  bool av = false; Req a{}; int asrc = 0, abeat = 0; Beat ab{}; int hold_src = -1, hold_left = 0; long last_ready = 0;
  uint64_t reads = 0, wrote = 0, wait = 0, max_wait = 0, b_busy = 0, r_beats = 0;
  t.reset = 1; t.clock = 0; long end = cycles + 20000;
  for (cyc = 0; long(cyc) < end; cyc++) {
    const bool on = cyc >= 10, traffic = on && long(cyc) < cycles; t.reset = !on;
    // ---- 輸入 ----
    if (!av && traffic && !idle.empty() && (busy ? live.size() < 200 : rnd(3) > 0)) {
      a.write = rnd(100) < writes; a.size = rnd(4) ? 6 : rnd(6); a.beats = a.size == 6 ? 2 : 1; a.partial = a.write && rnd(2); asrc = idle.front(); idle.pop_front(); abeat = 0; av = true;
      a.addr = 0x80000000u | uint32_t(rnd(1 << 18)) << 10 | (uint32_t(rnd(64)) >> a.size << a.size);                  // 通道 0：位址 [9:6] 是 0
      for (auto& w : ab.w) w = rng();
      ab.strb = lanes(a.addr, a.size); if (a.partial) ab.strb &= rng();
    }
    t.auto_in_a_valid = av; t.auto_in_a_bits_opcode = a.write ? (a.partial ? 1 : 0) : 4; t.auto_in_a_bits_param = 0; t.auto_in_a_bits_size = a.size; t.auto_in_a_bits_source = asrc; t.auto_in_a_bits_address = a.addr;
    t.auto_in_a_bits_mask = a.write ? ab.strb : lanes(a.addr, a.size); memcpy(t.auto_in_a_bits_data.data(), ab.w, 32); t.auto_in_a_bits_corrupt = 0;
    if (!rv && !rq.empty()) for (size_t i = 0; i < rq.size(); i++) if (rq[i].due <= cyc) { r = rq[i]; rq.erase(rq.begin() + i); rv = true; rgap = 0; break; }
    if (!bv && !bq.empty()) for (size_t i = 0; i < bq.size(); i++) if (bq[i].due <= cyc) { b = bq[i]; bq.erase(bq.begin() + i); bv = true; break; }
    const bool rvalid = rv && !rgap; if (rgap) rgap--;
    t.auto_out_r_valid = rvalid; t.auto_out_r_bits_id = r.src; t.auto_out_r_bits_resp = 0; t.auto_out_r_bits_last = r.left == 1; t.auto_out_r_bits_echo_tl_state_size = r.size; t.auto_out_r_bits_echo_tl_state_source = r.src;
    for (int i = 0; i < 8; i++) t.auto_out_r_bits_data[i] = word(r.addr, i);
    t.auto_out_b_valid = bv; t.auto_out_b_bits_id = b.src; t.auto_out_b_bits_resp = 0; t.auto_out_b_bits_echo_tl_state_size = b.size; t.auto_out_b_bits_echo_tl_state_source = b.src;
    t.auto_out_ar_ready = busy || rnd(4); t.auto_out_aw_ready = busy || rnd(4); t.auto_out_w_ready = busy || rnd(4);
    const bool dr = !on ? false : phase >= 0 ? long(cyc % period) == phase : rnd(period) == 0 || long(cyc) - last_ready >= period;
    t.auto_in_d_ready = dr; if (dr) last_ready = cyc;
    t.eval();
    // ---- 收下這個 cycle 的交握，在 clock 上升之前看 ----
    const bool a_fire = on && t.auto_in_a_valid && t.auto_in_a_ready, d_valid = on && t.auto_in_d_valid, d_fire = d_valid && dr;
    const bool r_fire = on && rvalid && t.auto_out_r_ready, b_fire = on && bv && t.auto_out_b_ready;
    if (r_fire && b_fire) bad("讀取與寫入的回覆同時被收走");
    if (d_fire != (r_fire || b_fire)) bad("TileLink 端與 AXI 端收走的回覆不一致");
    if (d_valid && hold_left && (t.auto_in_d_bits_opcode != 1 || int(t.auto_in_d_bits_source) != hold_src)) bad("一筆讀取的 beat 中間插入別的回覆");
    if (d_fire) {
      const int s = t.auto_in_d_bits_source; auto it = live.find(s);
      if (it == live.end()) bad("沒有這筆請求的回覆，來源 " + std::to_string(s));
      else {
        Req& q = it->second;
        if (int(t.auto_in_d_bits_opcode) != !q.write || int(t.auto_in_d_bits_size) != q.size || t.auto_in_d_bits_denied || t.auto_in_d_bits_corrupt) bad("回覆的種類或大小不對，來源 " + std::to_string(s));
        if (!q.write) {
          r_beats++; const uint32_t ad = (q.addr & ~31u) + 32 * (q.len++); for (int i = 0; i < 8; i++) if (t.auto_in_d_bits_data[i] != word(ad, i)) { bad("讀取的資料不對，來源 " + std::to_string(s)); break; }
          hold_src = s; hold_left = q.beats - q.len;
        }
        if (q.write || q.len == q.beats) { (q.write ? wrote : reads)++; live.erase(it); idle.push_back(s); }
      }
    }
    if (on && bv) {
      if (b_fire) { if (wait > max_wait) max_wait = wait; wait = 0; bv = false; if (traffic) b_busy++; }
      else if (++wait > max_wait) max_wait = wait;                    // 一直沒有送出的也要算進去
    }
    if (r_fire) { r.addr = (r.addr & ~31u) + 32; if (--r.left == 0) rv = false; else rgap = gap ? rnd(gap + 1) : 0; }
    // 模組的佇列可以在同一個 cycle 直接送到 AXI 端，所以先記下剛收的請求，再核對 AXI 端
    if (a_fire) {
      if (!abeat) { Req q = a; q.len = 0; live[asrc] = q; (a.write ? want_aw : want_ar).push_back(a); (a.write ? want_aw_src : want_ar_src).push_back(asrc); }
      if (a.write) { ab.last = abeat == a.beats - 1; want_w.push_back(ab); }
      if (!a.write || ++abeat == a.beats) av = false;
      else { for (auto& w : ab.w) w = rng(); ab.strb = a.partial ? uint32_t(rng()) : ~0u; }
    }
    if (on && t.auto_out_ar_valid && t.auto_out_ar_ready) {
      if (want_ar.empty()) bad("多了一筆 AXI 讀取");
      else {
        Req q = want_ar.front(); int s = want_ar_src.front(); want_ar.pop_front(); want_ar_src.pop_front();
        if (t.auto_out_ar_bits_addr != q.addr || int(t.auto_out_ar_bits_len) != q.beats - 1 || int(t.auto_out_ar_bits_size) != (q.size > 5 ? 5 : q.size) || int(t.auto_out_ar_bits_echo_tl_state_source) != s) bad("AXI 讀取的位址、長度或來源不對");
        rq.push_back({s, q.size, q.beats, q.addr, cyc + 1 + (busy ? 3 : rnd(40))});
      }
    }
    if (on && t.auto_out_aw_valid && t.auto_out_aw_ready) {
      if (want_aw.empty()) bad("多了一筆 AXI 寫入");
      else {
        Req q = want_aw.front(); int s = want_aw_src.front(); want_aw.pop_front(); want_aw_src.pop_front();
        if (t.auto_out_aw_bits_addr != q.addr || int(t.auto_out_aw_bits_len) != q.beats - 1 || int(t.auto_out_aw_bits_echo_tl_state_source) != s) bad("AXI 寫入的位址、長度或來源不對");
        wait_w.push_back({s, q.size, 0, q.addr, 0});
      }
    }
    if (on && t.auto_out_w_valid && t.auto_out_w_ready) {
      if (want_w.empty()) bad("多了一個 AXI 寫入 beat");
      else { Beat& w = want_w.front(); if (memcmp(t.auto_out_w_bits_data.data(), w.w, 32) || t.auto_out_w_bits_strb != w.strb || bool(t.auto_out_w_bits_last) != w.last) bad("AXI 寫入的資料、遮罩或 last 不對"); w_done += w.last; want_w.pop_front(); }
    }
    while (w_done && !wait_w.empty()) { Rsp x = wait_w.front(); wait_w.pop_front(); w_done--; x.due = cyc + 1 + (busy ? 3 : rnd(40)); bq.push_back(x); }
    t.clock = 1; t.eval(); t.clock = 0; t.eval();
    if (Verilated::gotFinish()) { bad("模擬中途停止"); break; }
    if (long(cyc) > cycles && live.empty() && !av) break;
  }
  if (!live.empty() || av) bad("結束時還有 " + std::to_string(live.size()) + " 筆沒有回覆");
  printf("TB reads=%llu read_beats=%llu writes=%llu max_b_wait=%llu b_during_traffic=%llu errors=%llu\n", (unsigned long long)reads, (unsigned long long)r_beats, (unsigned long long)wrote, (unsigned long long)max_wait, (unsigned long long)b_busy, (unsigned long long)errors);
  t.final(); return errors != 0;
}
