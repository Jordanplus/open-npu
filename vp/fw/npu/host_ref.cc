// 在 host 上用同一份 TFLite Micro reference kernel 跑影像包，輸出每張 10 bytes 結果。
//
// 桌面版 TFLite 與 TFLite Micro 的 FULLY_CONNECTED 取整方式不同 (前者一次取整、
// 後者兩次取整)，少數影像的輸出會差 1 個以上的 LSB；這支程式提供 NPU 端應該
// 逐 byte 相符的參考值。它不含 RISC-V、RVV 或 NPU 的程式碼。
//
// 用法：host_ref <模型.tflite> <影像包> <輸出檔>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static std::vector<char> ReadFile(const char* path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

int main(int argc, char** argv) {
  if (argc != 4) return std::fprintf(stderr, "用法：host_ref <模型> <影像包> <輸出檔>\n"), 1;
  const std::vector<char> model_file = ReadFile(argv[1]), pack = ReadFile(argv[2]);
  uint32_t count = 0;
  if (pack.size() >= 4) std::memcpy(&count, pack.data(), 4);
  if (model_file.empty() || count == 0 || pack.size() != 4 + size_t{count} * 3076)
    return std::fprintf(stderr, "host_ref：模型或影像包無法讀取，或大小不對\n"), 1;

  alignas(16) static uint8_t model[256 * 1024], arena[256 * 1024];
  if (model_file.size() > sizeof(model)) return std::fprintf(stderr, "host_ref：模型太大\n"), 1;
  std::memcpy(model, model_file.data(), model_file.size());

  tflite::MicroMutableOpResolver<6> r;
  r.AddConv2D(); r.AddAdd(); r.AddAveragePool2D(); r.AddReshape(); r.AddFullyConnected(); r.AddSoftmax();
  tflite::MicroInterpreter interp(tflite::GetModel(model), r, arena, sizeof(arena));
  if (interp.AllocateTensors() != kTfLiteOk) return std::fprintf(stderr, "host_ref：AllocateTensors 失敗\n"), 1;

  std::ofstream out(argv[3], std::ios::binary);
  for (uint32_t i = 0; i < count; ++i) {
    std::memcpy(interp.input(0)->data.int8, pack.data() + 4 + size_t{i} * 3076 + 4, 3072);
    if (interp.Invoke() != kTfLiteOk) return std::fprintf(stderr, "host_ref：第 %u 張 Invoke 失敗\n", i), 1;
    out.write(interp.output(0)->data.raw, 10);
  }
  return out.good() ? 0 : 1;
}
