// 只測 DRAM 模型的頻寬：不經過 NPU core 與 interconnect，直接對 ONNXim 的 DramRamulator2 送要求。
// 用法：bw_test <config.json> <MiB> <seq|rand> [write 比例，0～100]
//   seq：位址連續；每個 DRAM cycle 盡量送，直到目標 channel 的佇列滿為止。
// 輸出一行：BW_TEST ...（單位 bytes 與 DRAM cycle）。換算成 GB/s 與 PASS/FAIL 由 run_bandwidth.py 處理。
#include <cstdio>
#include <fstream>
#include <random>
#include <string>

#include "Dram.h"

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "用法：bw_test <config.json> <MiB> <seq|rand> [write%%]\n"); return 2; }
  spdlog::set_level(spdlog::level::warn);
  std::ifstream f(argv[1]);
  if (!f) { fprintf(stderr, "開不了 %s\n", argv[1]); return 2; }
  json j; f >> j;
  SimulationConfig cfg = initialize_config(j);
  if (cfg.dram_type != DramType::RAMULATOR2) { fprintf(stderr, "只支援 ramulator2\n"); return 2; }
  const std::string pattern = argv[3];
  const int wr_pct = argc > 4 ? std::stoi(argv[4]) : 0;
  const uint64_t req = cfg.dram_req_size, total = std::stoull(argv[2]) * 1024 * 1024 / req;

  // ONNXim 的 main 以 $ONNXIM_HOME/configs/ 為起點找 YAML，這裡照做
  const char* home = std::getenv("ONNXIM_HOME");
  cfg.dram_config_path = std::string(home ? home : ".") + "/configs/" + cfg.dram_config_path;
  DramRamulator2 dram(cfg);

  std::mt19937_64 rng(1);
  auto make = [&](uint64_t i) {
    uint64_t line = pattern == "rand" ? rng() % ((1ull << 32) / req) : i;
    return new MemoryAccess{.id = (uint32_t)i, .dram_address = line * req, .size = req,
                            .write = (int)(rng() % 100) < wr_pct, .request = true};
  };
  // 穩態區間：完成 10% 到 90% 之間，避開開頭的延遲與結尾的排空
  const uint64_t lo = total / 10, hi = total - total / 10;
  uint64_t cycle = 0, sent = 0, done = 0, t_lo = 0, t_hi = 0;
  MemoryAccess* head = make(0);
  while (done < total) {
    while (head && !dram.is_full(dram.get_channel_id(head), head)) {
      dram.push(dram.get_channel_id(head), head);
      head = ++sent < total ? make(sent) : nullptr;
    }
    dram.cycle();
    cycle++;
    for (uint32_t ch = 0; ch < cfg.dram_channels; ch++)
      while (!dram.is_empty(ch)) {
        MemoryAccess* a = dram.top(ch);
        dram.pop(ch);
        delete a;
        done++;
        if (done == lo) t_lo = cycle;
        if (done == hi) t_hi = cycle;
      }
  }
  printf("BW_TEST pattern=%s write_pct=%d channels=%u req_bytes=%llu dram_freq=%u bytes=%llu cycles=%llu steady_bytes=%llu steady_cycles=%llu\n",
         pattern.c_str(), wr_pct, cfg.dram_channels, (unsigned long long)req, cfg.dram_freq,
         (unsigned long long)(total * req), (unsigned long long)cycle,
         (unsigned long long)((hi - lo) * req), (unsigned long long)(t_hi - t_lo));
  if (std::getenv("BW_TEST_STATS")) dram.print_stat();  // 印 ramulator2 的統計，並讓 CommandCounter plugin 寫檔
  return 0;
}
