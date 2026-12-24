// Coral NPU 上的 ResNet-8 (CIFAR-10, int8) 推論程式。
//
// 改寫自 google-coral/coralnpu 的 tests/npusim_examples/run_full_mobilenet_v1.cc
// Copyright 2026 Google LLC, Apache License 2.0
// (http://www.apache.org/licenses/LICENSE-2.0)。
//
// 與 host 的介面 (位址見 build 產生的 npu_symbols.h)：
//   inference_input  int8[3072]  32x32x3，HWC、RGB 順序，值 = 像素(0..255) - 128
//   inference_output int8[10]    softmax 輸出，機率 = (值 + 128) / 256
//   inference_status int8        -1 執行中，0 完成；正值為錯誤碼 (見 Status)
// 成功時由 crt 執行 mpause 停機 (HALTED=1, FAULT=0)；
// 失敗時 main 傳回非零值，crt 執行 ebreak (FAULT=1)。
//
// 本程式不使用 heap，因此換下一張影像時 host 只要覆寫 inference_input，
// 再重新做一次 reset 流程即可，不必重新載入 ITCM/DTCM。

#include <cstdint>
#include <cstring>

#include "conv_select.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

enum Status : int8_t {
  kRunning = -1,
  kOk = 0,
  kErrSchema = 1,
  kErrOpResolver = 2,
  kErrAllocateTensors = 3,
  kErrTensorShape = 4,
  kErrInvoke = 5,
};

constexpr size_t kInputBytes = 32 * 32 * 3;
constexpr size_t kOutputBytes = 10;
constexpr size_t kTensorArenaSize = NPU_ARENA_KB * 1024;

using OpResolver = tflite::MicroMutableOpResolver<6>;

TfLiteStatus RegisterOps(OpResolver& r) {
  TF_LITE_ENSURE_STATUS(r.AddConv2D(npu_fw::RegisterSelectedConv2D()));
  TF_LITE_ENSURE_STATUS(r.AddAdd());
  TF_LITE_ENSURE_STATUS(r.AddAveragePool2D());
  TF_LITE_ENSURE_STATUS(r.AddReshape());
  TF_LITE_ENSURE_STATUS(r.AddFullyConnected());
  TF_LITE_ENSURE_STATUS(r.AddSoftmax());
  return kTfLiteOk;
}

alignas(16) uint8_t tensor_arena[kTensorArenaSize]
    __attribute__((section(".noinit")));

}  // namespace

extern "C" {
// 模型本體由 model.S 以 .incbin 放進 DTCM。
extern const uint8_t resnet8_model_data[];

// 放在 .data 而不是 .bss：crt 會清除 .bss，host 先寫入的影像會不見。
volatile int8_t inference_status __attribute__((section(".data"))) = kRunning;
int8_t inference_input[kInputBytes]
    __attribute__((section(".data"), aligned(16))) = {0};
int8_t inference_output[kOutputBytes]
    __attribute__((section(".data"), aligned(16))) = {0};
// 實際用掉的 tensor arena 位元組數，供檢查記憶體餘裕。
uint32_t inference_arena_used __attribute__((section(".data"))) = 0;
}

static int Finish(Status s) {
  inference_status = s;
  return s;
}

int main(int, char**) {
  inference_status = kRunning;
  std::memset(inference_output, 0, sizeof(inference_output));

  const tflite::Model* model = tflite::GetModel(resnet8_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return Finish(kErrSchema);

  OpResolver resolver;
  if (RegisterOps(resolver) != kTfLiteOk) return Finish(kErrOpResolver);

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                       kTensorArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    return Finish(kErrAllocateTensors);
  }
  inference_arena_used = interpreter.arena_used_bytes();

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input == nullptr || output == nullptr || input->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8 || input->bytes != kInputBytes ||
      output->bytes != kOutputBytes) {
    return Finish(kErrTensorShape);
  }

  std::memcpy(input->data.int8, inference_input, kInputBytes);
  if (interpreter.Invoke() != kTfLiteOk) return Finish(kErrInvoke);
  std::memcpy(inference_output, output->data.int8, kOutputBytes);

  return Finish(kOk);
}
