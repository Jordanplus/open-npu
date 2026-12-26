// 把記憶體模型 M2 錄下的請求（+mem_trace）在同樣的 tick 送進 ONNXim 的 DramRamulator2，逐筆比對通道與完成的 tick。
// 用法：mem_replay <ONNXim 設定.json> <YAML> <trace>
// 每個 tick 的順序照 Simulator::cycle()：DRAM 推進 → 每個通道送進最多 1 筆 → 取出最多 1 筆。通道由 ONNXim 的 get_channel_id() 決定，不看 trace。
// 印一行 REPLAY ...；有任何一筆不同就回傳 1。
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "Dram.h"

struct Row { uint64_t sent, off, done; uint32_t ch; bool write, finished; uint64_t got = 0; };

int main(int argc, char** argv) {
  if (argc != 4) { fprintf(stderr, "用法：mem_replay <config.json> <yaml> <trace>\n"); return 2; }
  spdlog::set_level(spdlog::level::err);
  json j; std::ifstream(argv[1]) >> j;
  SimulationConfig cfg = initialize_config(j); cfg.dram_config_path = argv[2];
  std::vector<Row> rows; std::string line; std::ifstream f(argv[3]);
  uint64_t end = 0;
  while (std::getline(f, line)) {
    std::istringstream s(line); Row r; char rw = 0; std::string done, extra;
    if (!(s >> r.sent >> r.ch >> rw >> std::hex >> r.off >> done) || s >> extra || (rw != 'R' && rw != 'W')) { fprintf(stderr, "trace 格式錯誤：%s\n", line.c_str()); return 2; }
    r.write = rw == 'W'; r.finished = done != "-"; r.done = r.finished ? std::stoull(done) : 0;      // "-"：錄到最後還沒做完
    end = std::max(end, r.done); rows.push_back(r);
  }
  if (!end) { fprintf(stderr, "trace 是空的，或是固定延遲（M1）錄的\n"); return 2; }
  std::vector<Row*> order; for (auto& r : rows) order.push_back(&r);
  std::stable_sort(order.begin(), order.end(), [](Row* a, Row* b) { return a->sent < b->sent; });
  DramRamulator2 dram(cfg);
  uint64_t channel = 0, cycle = 0, reads = 0; size_t next = 0;
  for (uint64_t t = 0; t <= end; t++) {
    dram.cycle();
    for (; next < order.size() && order[next]->sent == t; next++) {
      Row* r = order[next];
      auto* a = new MemoryAccess{.id = (uint32_t)next, .dram_address = r->off, .size = cfg.dram_req_size, .write = r->write, .request = true, .buffer_id = 0};
      a->start_cycle = next;                                 // 完成時用來找回是哪一筆
      uint32_t c = dram.get_channel_id(a);
      channel += c != r->ch; dram.push(c, a);
    }
    for (uint32_t c = 0; c < cfg.dram_channels; c++)
      if (!dram.is_empty(c)) { MemoryAccess* a = dram.top(c); dram.pop(c); order[a->start_cycle]->got = t + 1; delete a; }      // +1：0 表示沒有完成
  }
  for (Row* r : order) {
    reads += !r->write;
    if (r->got == (r->finished ? r->done + 1 : 0)) continue;
    if (cycle++ < 3) printf("REPLAY differ sent=%llu ch=%u %c %llx recorded=%lld onnxim=%lld\n", (unsigned long long)r->sent, r->ch, "RW"[r->write], (unsigned long long)r->off, r->finished ? (long long)r->done : -1, (long long)r->got - 1);
  }
  printf("REPLAY requests=%zu reads=%llu writes=%llu ticks=%llu channel_mismatch=%llu cycle_mismatch=%llu\n", rows.size(), (unsigned long long)reads, (unsigned long long)(rows.size() - reads),
         (unsigned long long)end, (unsigned long long)channel, (unsigned long long)cycle);
  return channel || cycle;
}
