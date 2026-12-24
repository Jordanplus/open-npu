#ifndef NPU_FW_CONV_RVV_H_
#define NPU_FW_CONV_RVV_H_

#include "tensorflow/lite/micro/micro_common.h"

namespace npu_fw {
// int8 CONV_2D，任意 filter 大小；見 conv_rvv.cc。
TFLMRegistration RegisterConv2DRvv();
}  // namespace npu_fw

#endif  // NPU_FW_CONV_RVV_H_
