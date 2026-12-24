// npu_run：單獨執行 Coral NPU 程式的命令列工具（不經過 QEMU / qbox）
//
// 用 dlopen 載入 MPACT 後端 (libcoral_mpact.dylib)，把 RISC-V ELF 載入 NPU 記憶體，
// 需要時再把檔案寫到指定的 symbol 或位址，執行到核心停止，最後讀回記憶體。
//
// 編譯：
//   clang++ -std=c++17 -O2 -I <mpact>/include npu_run.cc -o npu_run
//
// 結束碼（exit code）：
//   0  核心以 mpause 正常停止，而且所有 --expect 都相符
//   1  使用方式錯誤、檔案或 ELF 錯誤、後端載入失敗
//   2  核心停在 FAULT
//   3  超過 --max-instr 或 --timeout-s，核心沒有停止
//   4  核心停在 wfi，沒有進入 halted
//   5  --expect 比對不符
//   6  --check-range 發現 RTL 不允許的記憶體存取

#include <dlfcn.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "coralnpu_simulator.h"

namespace {

enum ExitCode {
  kOk = 0,
  kUsage = 1,
  kFault = 2,
  kLimit = 3,
  kWfi = 4,
  kMismatch = 5,
  kRange = 6,
};

struct Symbol {
  uint32_t addr = 0;
  uint32_t size = 0;
};

struct Elf {
  uint32_t entry = 0;
  std::map<std::string, Symbol> symbols;
};

[[noreturn]] void Die(const std::string& msg) {
  std::fprintf(stderr, "npu_run：錯誤：%s\n", msg.c_str());
  std::exit(kUsage);
}

void PrintUsage(FILE* out) {
  std::fprintf(
      out,
      "用法：npu_run [選項] <程式.elf>\n"
      "  --lib <檔案>            MPACT 後端 dylib（預設讀環境變數 CORAL_MPACT_LIB）\n"
      "  --entry <位址>          起始 PC（預設用 ELF 的 entry point）\n"
      "  --write <位置>=<檔案>   執行前把檔案內容寫到該位置，可重複\n"
      "  --dump <位置>[:<長度>]  停止後以十六進位印出，可重複\n"
      "  --dump-i8 <位置>[:<長度>]   同上，以 int8 十進位印出\n"
      "  --dump-file <位置>[:<長度>]=<檔案>  停止後存成檔案，可重複\n"
      "  --expect <位置>=<十六進位位元組>    停止後比對，例如 out=0a0b0c0d\n"
      "  --max-instr <N>         指令數上限（預設 2000000000；0 表示不限制）\n"
      "  --timeout-s <秒>        實際時間上限（預設 600；0 表示不限制）\n"
      "  --check-range           檢查每次資料存取：讀取要在 ITCM / DTCM 內，寫入要在 DTCM 內\n"
      "                          （MPACT 本身不檢查；開啟後執行較慢）\n"
      "  --itcm <起始:大小>      預設 0x0:0x100000\n"
      "  --dtcm <起始:大小>      預設 0x100000:0x100000\n"
      "  --trace <N>             印出前 N 個指令的 PC 與反組譯\n"
      "  <位置> 是 symbol、symbol+位移 或數值位址；省略長度時用 symbol 的大小\n");
}

uint64_t ParseNum(const std::string& s) {
  char* end = nullptr;
  errno = 0;
  uint64_t v = std::strtoull(s.c_str(), &end, 0);
  if (s.empty() || *end != '\0' || errno != 0) Die("不是有效的數值：" + s);
  return v;
}

std::vector<char> ReadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) Die("無法開啟檔案：" + path);
  return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

// 讀出 little-endian 的欄位，並檢查邊界。
template <typename T>
T Get(const std::vector<char>& b, size_t off) {
  if (off > b.size() || b.size() - off < sizeof(T)) Die("ELF 檔案不完整");
  T v;
  std::memcpy(&v, b.data() + off, sizeof(T));
  return v;
}

Elf LoadElf(const std::string& path, CoralNPUSimulator* sim) {
  const std::vector<char> b = ReadFile(path);
  if (b.size() < 52 || std::memcmp(b.data(), "\x7f" "ELF", 4) != 0)
    Die("不是 ELF 檔案：" + path);
  if (b[4] != 1 || b[5] != 1) Die("只支援 32-bit little-endian ELF");
  if (Get<uint16_t>(b, 18) != 243) Die("ELF 的 machine 不是 RISC-V");

  Elf elf;
  elf.entry = Get<uint32_t>(b, 24);
  const uint32_t phoff = Get<uint32_t>(b, 28);
  const uint32_t shoff = Get<uint32_t>(b, 32);
  const uint16_t phentsize = Get<uint16_t>(b, 42);
  const uint16_t phnum = Get<uint16_t>(b, 44);
  const uint16_t shentsize = Get<uint16_t>(b, 46);
  const uint16_t shnum = Get<uint16_t>(b, 48);

  for (uint32_t i = 0; i < phnum; ++i) {
    const size_t p = phoff + size_t{i} * phentsize;
    if (Get<uint32_t>(b, p) != 1) continue;  // PT_LOAD
    const uint32_t offset = Get<uint32_t>(b, p + 4);
    // 用 physical address，與 objcopy -O binary 產生的映像一致。
    const uint32_t paddr = Get<uint32_t>(b, p + 12);
    const uint32_t filesz = Get<uint32_t>(b, p + 16);
    const uint32_t memsz = Get<uint32_t>(b, p + 20);
    if (offset > b.size() || b.size() - offset < filesz || memsz < filesz)
      Die("ELF 的 segment 超出檔案範圍");
    if (filesz > 0) sim->WriteMem(paddr, filesz, b.data() + offset);
    if (memsz > filesz) {
      const std::vector<char> zero(memsz - filesz, 0);
      sim->WriteMem(paddr + filesz, zero.size(), zero.data());
    }
    std::printf("載入 segment：0x%08x，檔案 %u bytes，記憶體 %u bytes\n", paddr,
                filesz, memsz);
  }

  for (uint32_t i = 0; i < shnum; ++i) {
    const size_t s = shoff + size_t{i} * shentsize;
    if (Get<uint32_t>(b, s + 4) != 2) continue;  // SHT_SYMTAB
    const uint32_t symoff = Get<uint32_t>(b, s + 16);
    const uint32_t symsize = Get<uint32_t>(b, s + 20);
    const uint32_t link = Get<uint32_t>(b, s + 24);
    const size_t strsec = shoff + size_t{link} * shentsize;
    const uint32_t stroff = Get<uint32_t>(b, strsec + 16);
    const uint32_t strsize = Get<uint32_t>(b, strsec + 20);
    if (stroff > b.size() || b.size() - stroff < strsize)
      Die("ELF 的字串表超出檔案範圍");
    for (uint32_t o = 0; o + 16 <= symsize; o += 16) {
      const uint32_t name = Get<uint32_t>(b, symoff + o);
      if (name == 0 || name >= strsize) continue;
      const char* str = b.data() + stroff + name;
      const std::string n(str, strnlen(str, strsize - name));
      elf.symbols[n] = {Get<uint32_t>(b, symoff + o + 4),
                        Get<uint32_t>(b, symoff + o + 8)};
    }
  }
  return elf;
}

// 解析 symbol、symbol+位移、數值位址。
Symbol Resolve(const Elf& elf, const std::string& text) {
  if (!text.empty() && std::isdigit(static_cast<unsigned char>(text[0])))
    return {static_cast<uint32_t>(ParseNum(text)), 0};
  const size_t plus = text.find('+');
  const std::string name = text.substr(0, plus);
  const auto it = elf.symbols.find(name);
  if (it == elf.symbols.end()) Die("ELF 裡找不到 symbol：" + name);
  Symbol s = it->second;
  if (plus != std::string::npos) {
    const uint32_t off = static_cast<uint32_t>(ParseNum(text.substr(plus + 1)));
    s.addr += off;
    s.size = s.size > off ? s.size - off : 0;
  }
  return s;
}

// 解析 <位置>[:<長度>]。
Symbol ResolveRange(const Elf& elf, const std::string& text) {
  const size_t colon = text.find(':');
  Symbol s = Resolve(elf, text.substr(0, colon));
  if (colon != std::string::npos)
    s.size = static_cast<uint32_t>(ParseNum(text.substr(colon + 1)));
  if (s.size == 0) Die("需要指定長度：" + text);
  return s;
}

std::pair<std::string, std::string> SplitEq(const std::string& text) {
  const size_t eq = text.find('=');
  if (eq == std::string::npos || eq == 0 || eq + 1 == text.size())
    Die("格式應為 <位置>=<值>：" + text);
  return {text.substr(0, eq), text.substr(eq + 1)};
}

std::vector<uint8_t> ParseHex(const std::string& s) {
  if (s.empty() || s.size() % 2 != 0) Die("十六進位字串長度必須是偶數：" + s);
  std::vector<uint8_t> out;
  for (size_t i = 0; i < s.size(); i += 2) {
    if (!std::isxdigit(static_cast<unsigned char>(s[i])) ||
        !std::isxdigit(static_cast<unsigned char>(s[i + 1])))
      Die("不是十六進位字串：" + s);
    out.push_back(
        static_cast<uint8_t>(std::stoul(s.substr(i, 2), nullptr, 16)));
  }
  return out;
}

struct Region {
  uint32_t base;
  uint32_t size;
  bool Contains(uint32_t addr, uint32_t len) const {
    return addr >= base && uint64_t{addr} + len <= uint64_t{base} + size;
  }
};

Region ParseRegion(const std::string& s) {
  const size_t colon = s.find(':');
  if (colon == std::string::npos) Die("格式應為 <起始:大小>：" + s);
  return {static_cast<uint32_t>(ParseNum(s.substr(0, colon))),
          static_cast<uint32_t>(ParseNum(s.substr(colon + 1)))};
}

}  // namespace

int main(int argc, char** argv) {
  const char* env_lib = std::getenv("CORAL_MPACT_LIB");
  std::string lib = env_lib ? env_lib : "";
  std::string elf_path, entry_text;
  std::vector<std::string> writes, expects;
  // 依命令列順序輸出：種類 'x' 十六進位、'd' int8、'f' 檔案。
  std::vector<std::pair<char, std::string>> dumps;
  uint64_t max_instr = 2000000000ull, timeout_s = 600, trace_count = 0;
  bool check_range = false;
  Region itcm{0x0, 0x100000}, dtcm{0x100000, 0x100000};

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (++i >= argc) Die("選項缺少參數：" + a);
      return argv[i];
    };
    if (a == "--lib") lib = next();
    else if (a == "--entry") entry_text = next();
    else if (a == "--write") writes.push_back(next());
    else if (a == "--dump") dumps.emplace_back('x', next());
    else if (a == "--dump-i8") dumps.emplace_back('d', next());
    else if (a == "--dump-file") dumps.emplace_back('f', next());
    else if (a == "--expect") expects.push_back(next());
    else if (a == "--max-instr") max_instr = ParseNum(next());
    else if (a == "--timeout-s") timeout_s = ParseNum(next());
    else if (a == "--check-range") check_range = true;
    else if (a == "--itcm") itcm = ParseRegion(next());
    else if (a == "--dtcm") dtcm = ParseRegion(next());
    else if (a == "--trace") trace_count = ParseNum(next());
    else if (a == "-h" || a == "--help") { PrintUsage(stdout); return kOk; }
    else if (!a.empty() && a[0] == '-') Die("不認得的選項：" + a);
    else if (elf_path.empty()) elf_path = a;
    else Die("只能指定一個 ELF：" + a);
  }
  if (elf_path.empty() || lib.empty()) {
    PrintUsage(stderr);
    Die(elf_path.empty() ? "沒有指定 ELF" : "沒有指定 --lib 或 CORAL_MPACT_LIB");
  }

  void* handle = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) Die(std::string("dlopen 失敗：") + dlerror());
  using CreateFn = CoralNPUSimulator* (*)();
  auto create = reinterpret_cast<CreateFn>(
      dlsym(handle, "coralnpu_simulator_mpact_create"));
  if (!create) Die("後端沒有 coralnpu_simulator_mpact_create");
  // 程式結束前不釋放：逾時的情況下模擬執行緒可能仍在執行。
  CoralNPUSimulator* sim = create();

  const Elf elf = LoadElf(elf_path, sim);
  for (const std::string& w : writes) {
    const auto [where, file] = SplitEq(w);
    const Symbol s = Resolve(elf, where);
    const std::vector<char> data = ReadFile(file);
    if (s.size != 0 && data.size() > s.size)
      Die("檔案 " + file + " 比 symbol " + where + " 大");
    sim->WriteMem(s.addr, data.size(), data.data());
    std::printf("寫入 %s：0x%08x，%zu bytes\n", file.c_str(), s.addr,
                data.size());
  }
  // 先解析輸出位置，拼錯 symbol 時不必等模擬結束才知道。
  for (const auto& [kind, text] : dumps)
    ResolveRange(elf, kind == 'f' ? SplitEq(text).first : text);
  for (const std::string& e : expects) {
    const auto [where, hex] = SplitEq(e);
    Resolve(elf, where);
    ParseHex(hex);
  }

  uint64_t traced = 0;
  if (trace_count > 0 &&
      !sim->SetTraceCallback(
          [&](uint32_t pc, uint32_t insn, std::string& disasm) {
            if (traced++ < trace_count)
              std::printf("trace 0x%08x: %08x  %s\n", pc, insn, disasm.c_str());
          },
          true))
    Die("後端不支援 trace");

  uint64_t range_errors = 0;
  if (check_range &&
      !sim->SetMemoryAccessCallback(
          [&](uint32_t addr, uint32_t size, bool is_store) {
            // RTL 的 ITCM 對核心的 load/store 只接受讀取，寫入會回錯誤
            // （coralnpu CoreAxi.scala 的 masterRouteFn）；MPACT 會直接寫進去。
            const bool in_itcm = itcm.Contains(addr, size);
            if (dtcm.Contains(addr, size) || (in_itcm && !is_store)) return;
            if (range_errors++ < 10)
              std::printf("%s：0x%08x，%u bytes\n",
                          in_itcm    ? "寫入 ITCM（RTL 不允許）"
                          : is_store ? "超出範圍的寫入"
                                     : "超出範圍的讀取",
                          addr, size);
          }))
    Die("後端不支援記憶體存取檢查");

  const uint32_t entry =
      entry_text.empty() ? elf.entry : Resolve(elf, entry_text).addr;
  std::printf("開始執行：PC=0x%08x\n", entry);
  std::fflush(stdout);

  // WaitForTermination 會一直執行到核心停止，而且 MPACT 忽略 timeout 參數，
  // 所以上限由另一個執行緒檢查；超過時直接結束行程。
  const auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
  };
  std::atomic<bool> done{false};
  std::thread watchdog([&] {
    while (!done.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      const uint64_t n = sim->GetCycleCount();
      const bool too_many = max_instr != 0 && n > max_instr;
      const bool too_long = timeout_s != 0 && elapsed() > double(timeout_s);
      if ((too_many || too_long) && !done.load()) {
        std::printf("結果：LIMIT，超過%s，核心沒有停止（count=%" PRIu64
                    "，%.2f 秒）\n",
                    too_many ? "指令數上限" : "時間上限", n, elapsed());
        std::fflush(stdout);
        _exit(kLimit);
      }
    }
  });

  sim->Run(entry);
  const bool stopped = sim->WaitForTermination(0);
  done = true;
  watchdog.join();
  const double seconds = elapsed();

  CoralNPUCoreState st;
  if (!stopped || !sim->ReadCoreState(&st)) Die("模擬器執行失敗");
  const uint64_t count = sim->GetCycleCount();
  int rc = kOk;
  const char* verdict = "HALTED";
  if (st.fault) {
    verdict = "FAULT";
    rc = kFault;
  } else if (!st.halted) {
    verdict = "WFI（核心等待中斷，沒有 halted）";
    rc = kWfi;
  }
  std::printf("結果：%s halted=%d fault=%d pc=0x%08x mcause=0x%x mepc=0x%08x "
              "mtval=0x%x\n",
              verdict, st.halted, st.fault, st.pc, st.mcause, st.mepc,
              st.mtval);
  std::printf("GetCycleCount=%" PRIu64 " minstret=%" PRIu64
              " 執行時間=%.3f 秒（%.2f M count/s）\n",
              count, st.minstret, seconds,
              seconds > 0 ? count / seconds / 1e6 : 0.0);

  for (const auto& [kind, text] : dumps) {
    std::string where = text, file;
    if (kind == 'f') std::tie(where, file) = SplitEq(text);
    const Symbol s = ResolveRange(elf, where);
    std::vector<char> data(s.size);
    sim->ReadMem(s.addr, data.size(), data.data());
    if (kind == 'f') {
      std::ofstream f(file, std::ios::binary);
      f.write(data.data(), data.size());
      f.close();
      if (!f) Die("無法寫入檔案：" + file);
      std::printf("已存檔 %s：0x%08x，%u bytes\n", file.c_str(), s.addr, s.size);
      continue;
    }
    std::printf("記憶體 %s：0x%08x，%u bytes", where.c_str(), s.addr, s.size);
    for (size_t i = 0; i < data.size(); ++i) {
      if (i % 16 == 0) std::printf("\n  %08zx:", s.addr + i);
      if (kind == 'x') std::printf(" %02x", static_cast<uint8_t>(data[i]));
      else std::printf(" %4d", static_cast<int8_t>(data[i]));
    }
    std::printf("\n");
  }

  if (range_errors > 0) {
    std::printf("記憶體範圍檢查：FAIL，共 %" PRIu64 " 次不允許的存取\n",
                range_errors);
    if (rc == kOk) rc = kRange;
  } else if (check_range) {
    std::printf("記憶體範圍檢查：PASS\n");
  }

  for (const std::string& e : expects) {
    const auto [where, hex] = SplitEq(e);
    const std::vector<uint8_t> want = ParseHex(hex);
    std::vector<uint8_t> got(want.size());
    sim->ReadMem(Resolve(elf, where).addr, got.size(),
                 reinterpret_cast<char*>(got.data()));
    const bool same = got == want;
    std::printf("比對 %s：%s", where.c_str(), same ? "PASS" : "FAIL");
    if (!same) {
      std::printf("，預期 %s，實際 ", hex.c_str());
      for (uint8_t v : got) std::printf("%02x", v);
      if (rc == kOk) rc = kMismatch;
    }
    std::printf("\n");
  }
  std::fflush(stdout);
  _exit(rc);
}
