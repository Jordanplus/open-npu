// Copyright (c) 2026 Arvinsa. Released under the MIT License.
// 把測試向量（docs/data-structures.md §4）送進模型並逐項比對。
// 用法：player <DIM> <目錄> <案例>...　　每個案例印一行：ok|bad <案例> <比對的 byte 與讀回次數> [第一個不同的地方]
// player <DIM>：只建立模型，確認 DIM 合不合法
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

#include "npu_core_vp.h"

static std::vector<uint8_t> slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("讀不到 " + path);
  return {std::istreambuf_iterator<char>(f), {}};
}

static bool play(npu_core_vp& dut, unsigned dim, const std::string& dir, const std::string& name) {
  std::ifstream ops(dir + "/" + name + ".txt");
  if (!ops) throw std::runtime_error("讀不到 " + name);
  const auto in = slurp(dir + "/" + name + ".in.bin"), out = slurp(dir + "/" + name + ".out.bin");
  size_t ip = 0, op = 0, checks = 0, line_no = 0, bad = 0;
  std::string line, first;
  auto expect = [&](const char* what, uint32_t got, uint32_t want) {
    ++checks;
    if (got == want || bad++) return;
    char buf[160];
    snprintf(buf, sizeof buf, "第 %zu 行 %s：得到 %x，期望 %x", line_no, what, got, want);
    first = buf;
  };
  while (std::getline(ops, line)) {
    ++line_no;
    std::istringstream s(line);
    char k = '#';
    uint32_t a = 0, d = 0, x = 0, y = 0;
    s >> k;
    if (k == '#' || k == 'Q') continue;
    std::vector<uint8_t> beat(dim);
    if (k == 'W') { s >> std::hex >> a >> d >> x >> y; expect("pslverr", dut.apb_write(a, d, x), y); }
    else if (k == 'P') { s >> std::hex >> d; expect("pslverr", dut.apb_write(0x8, d), 0); }
    else if (k == 'R') { s >> std::hex >> a >> d; expect("prdata", dut.apb_read(a), d); }
    else if (k == 'X') dut.reset();
    else if (k == 'N') expect("多出的輸出", dut.m_axis_beat(beat), 0);
    else if (k == 'I') {
      for (s >> d; d--; ip += dim) dut.s_axis_beat({in.begin() + ip, in.begin() + ip + dim});
    } else if (k == 'O') {
      for (s >> d; d--; op += dim) {
        const bool valid = dut.m_axis_beat(beat);
        expect("tvalid", valid, 1);
        for (unsigned j = 0; valid && j < dim; ++j) {
          if (beat[j] == out.at(op + j)) ++checks;
          else expect(("tdata 第 " + std::to_string(op / dim) + " 拍第 " + std::to_string(j) + " byte").c_str(), beat[j], out[op + j]);
        }
      }
    } else throw std::runtime_error("不認識的操作：" + line);
    if (!s) throw std::runtime_error("格式不對：" + line);
  }
  if (ip != in.size() || op != out.size()) throw std::runtime_error(name + "：向量檔的資料沒有用完");
  printf("%s %s %zu %s%s\n", bad ? "bad" : "ok", name.c_str(), checks, first.c_str(), bad ? ("，共 " + std::to_string(bad) + " 處").c_str() : "");
  fflush(stdout);  // 之後的案例當掉時，已經有的結果不可以遺失
  return !bad;
}

int sc_main(int argc, char** argv) {
  bool ok = true;
  try {
    const unsigned dim = std::stoul(argv[1]);
    npu_core_vp dut("dut", dim);
    for (int i = 3; i < argc; ++i) ok &= play(dut, dim, argv[2], argv[i]);
  } catch (const std::exception& e) {
    printf("error %s\n", e.what());
    return 2;
  }
  return !ok;
}
