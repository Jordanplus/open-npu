// 後端介面測試：檢查 TLM 模組會用到的行為。
//   - 同一個 instance 可以重複執行，GetCycleCount 會累加
//   - 兩次執行之間用 WriteMem 改寫 ITCM，新的指令會生效
//   - fault 之後再執行正常程式，狀態會清掉
//   - 執行中可以從另一個執行緒讀 GetCycleCount
//   - 兩個 instance 的記憶體互相獨立；1 MB 區塊讀寫正確
//   - CSR 位址 0x00200000 在 MPACT 裡只是一般記憶體
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "coralnpu_simulator.h"

static int failures = 0;
static void Check(bool ok, const char* name) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
  if (!ok) ++failures;
}

static void Load(CoralNPUSimulator* s, const std::vector<uint32_t>& code) {
  s->WriteMem(0, code.size() * 4, reinterpret_cast<const char*>(code.data()));
}

static CoralNPUCoreState RunToStop(CoralNPUSimulator* s) {
  CoralNPUCoreState st;
  s->Run(0);
  Check(s->WaitForTermination(0) && s->ReadCoreState(&st), "執行到停止");
  return st;
}

static uint32_t Read32(CoralNPUSimulator* s, uint32_t addr) {
  uint32_t v = 0;
  s->ReadMem(addr, 4, reinterpret_cast<char*>(&v));
  return v;
}

int main(int argc, char** argv) {
  if (argc != 2) { std::fprintf(stderr, "用法：backend_api_test <dylib>\n"); return 1; }
  void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "%s\n", dlerror()); return 1; }
  auto create = reinterpret_cast<CoralNPUSimulator* (*)()>(
      dlsym(h, "coralnpu_simulator_mpact_create"));
  if (!create) return 1;
  CoralNPUSimulator* a = create();
  CoralNPUSimulator* b = create();

  constexpr uint32_t kMpause = 0x08000073, kEbreak = 0x00100073;
  // lui t0,0x100 ; li t1,N ; sw t1,0(t0) ; mpause
  auto store_n = [&](uint32_t n) {
    return std::vector<uint32_t>{0x001002b7, 0x00000313 | (n << 20), 0x0062a023,
                                 kMpause};
  };
  Load(a, store_n(11));
  CoralNPUCoreState st = RunToStop(a);
  Check(st.halted && !st.fault && Read32(a, 0x100000) == 11, "第一次執行");
  Check(a->GetCycleCount() == 4, "4 個指令 -> count = 4");
  RunToStop(a);
  Check(a->GetCycleCount() == 8, "再執行一次 -> count 累加為 8");
  Load(a, store_n(22));
  RunToStop(a);
  Check(Read32(a, 0x100000) == 22, "改寫 ITCM 後執行新指令");
  Check(Read32(b, 0x100000) == 0, "另一個 instance 的記憶體不受影響");

  Load(a, {kEbreak});
  st = RunToStop(a);
  Check(st.halted && st.fault, "ebreak -> halted + fault");
  Load(a, store_n(33));
  st = RunToStop(a);
  Check(st.halted && !st.fault && Read32(a, 0x100000) == 33,
        "fault 之後重新執行，fault 清除");

  // li t0,1 ; slli t0,t0,24 ; 1: addi t0,t0,-1 ; bnez t0,1b ; mpause
  Load(b, {0x00100293, 0x01829293, 0xfff28293, 0xfe029ee3, kMpause});
  std::atomic<bool> done{false};
  std::thread worker([&] { b->Run(0); b->WaitForTermination(1); done = true; });
  uint64_t last = 0, increases = 0;
  while (!done) {
    const uint64_t n = b->GetCycleCount();
    if (n > last && !done) ++increases;
    last = n;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  worker.join();
  Check(increases > 2, "執行中從另一個執行緒讀到遞增的 count");
  Check(b->GetCycleCount() == 2 + 2 * (1u << 24) + 1,
        "WaitForTermination(1) 仍執行到停止（忽略 timeout）");

  std::vector<char> w(1 << 20), r(1 << 20);
  for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<char>(i * 31 + (i >> 8));
  a->WriteMem(0x100000, w.size(), w.data());
  a->ReadMem(0x100000, r.size(), r.data());
  Check(w == r, "DTCM 1 MB 一次讀寫");

  const uint32_t v = 1;
  a->WriteMem(0x200000, 4, reinterpret_cast<const char*>(&v));
  a->WriteMem(0x200008, 4, reinterpret_cast<const char*>(&v));
  Check(Read32(a, 0x200000) == 1 && Read32(a, 0x200008) == 1,
        "CSR 區塊只是一般記憶體，要由 TLM 模組實作");
  delete a;
  delete b;
  std::printf("backend_api_test：%s\n", failures ? "FAIL" : "PASS");
  return failures != 0;
}
