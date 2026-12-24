// 依 build.sh 的 CONV_KERNEL 選擇 CONV_2D kernel。
#ifndef NPU_FW_CONV_SELECT_H_
#define NPU_FW_CONV_SELECT_H_

#include "tensorflow/lite/micro/kernels/conv.h"
#if defined(CONV_KERNEL_CORALNPU)
#include "sw/opt/litert-micro/conv.h"
#elif defined(CONV_KERNEL_RVV)
#include "conv_rvv.h"
#endif

namespace npu_fw {
inline TFLMRegistration RegisterSelectedConv2D() {
#if defined(CONV_KERNEL_CORALNPU)
  return coralnpu_v2::opt::litert_micro::Register_CONV_2D();
#elif defined(CONV_KERNEL_RVV)
  return RegisterConv2DRvv();
#else
  return tflite::Register_CONV_2D();
#endif
}
}  // namespace npu_fw

#endif  // NPU_FW_CONV_SELECT_H_
