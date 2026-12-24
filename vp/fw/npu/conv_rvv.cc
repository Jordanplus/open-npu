// 以 RVV (Zve32x) 指令實作的 int8 CONV_2D。
//
// 為什麼需要：google-coral/coralnpu 的 sw/opt/litert-micro/conv.cc 只有 4x4 filter
// 走 RVV，ResNet-8 的 3x3 與 1x1 filter 都會退回 reference kernel。
//
// 作法：輸入與 filter 都是 HWC 排列，filter 的一列 (寬 x 深度) 在記憶體中連續，
// 所以每一列直接做向量內積；重新量化 (requantization) 沿用 TFLite 的純量函式，
// 因此結果與 reference kernel 逐位元相同。
// dilation 或 group convolution 不處理，直接交給 reference kernel。

#include "conv_rvv.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace npu_fw {
namespace {

// 累加 rows 列、每列 len bytes 的 (in + in_offset) * filter。
inline int32_t DotRows(const int8_t* in, int in_stride, const int8_t* filter, int filter_stride,
                       int rows, size_t len, int16_t in_offset) {
  const size_t vlmax = __riscv_vsetvlmax_e32m8();
  vint32m8_t acc = __riscv_vmv_v_x_i32m8(0, vlmax);
  for (int r = 0; r < rows; ++r, in += in_stride, filter += filter_stride) {
    size_t vl;
    for (size_t i = 0; i < len; i += vl) {
      vl = __riscv_vsetvl_e8m2(len - i);
      const vint16m4_t x = __riscv_vadd_vx_i16m4(
          __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(in + i, vl), vl), in_offset, vl);
      const vint16m4_t w = __riscv_vsext_vf2_i16m4(__riscv_vle8_v_i8m2(filter + i, vl), vl);
      // tail undisturbed：vl 較小的最後一段不能破壞前面累加的元素
      acc = __riscv_vwmacc_vv_i32m8_tu(acc, x, w, vl);
    }
  }
  const vint32m1_t zero = __riscv_vmv_s_x_i32m1(0, 1);
  return __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m8_i32m1(acc, zero, vlmax));
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, tflite::kConvInputTensor);
  const TfLiteEvalTensor* filter = tflite::micro::GetEvalInput(context, node, tflite::kConvWeightsTensor);
  const TfLiteEvalTensor* bias =
      tflite::NumInputs(node) == 3 ? tflite::micro::GetEvalInput(context, node, tflite::kConvBiasTensor)
                                   : nullptr;
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, tflite::kConvOutputTensor);
  const auto& p = *static_cast<const TfLiteConvParams*>(node->builtin_data);
  const auto& data = *static_cast<const tflite::OpDataConv*>(node->user_data);

  const int in_d = input->dims->data[3];
  if (input->type != kTfLiteInt8 || filter->type != kTfLiteInt8 || filter->dims->data[3] != in_d ||
      p.dilation_width_factor != 1 || p.dilation_height_factor != 1) {
    return tflite::Register_CONV_2D().invoke(context, node);
  }

  const int batches = input->dims->data[0];
  const int in_h = input->dims->data[1], in_w = input->dims->data[2];
  const int f_h = filter->dims->data[1], f_w = filter->dims->data[2];
  const int out_h = output->dims->data[1], out_w = output->dims->data[2], out_d = output->dims->data[3];
  const int in_row = in_w * in_d, f_row = f_w * in_d, f_size = f_h * f_row;
  const int16_t in_offset = static_cast<int16_t>(-data.input_zero_point);

  const int8_t* in_data = tflite::micro::GetTensorData<int8_t>(input);
  const int8_t* f_data = tflite::micro::GetTensorData<int8_t>(filter);
  const int32_t* bias_data = tflite::micro::GetOptionalTensorData<int32_t>(bias);
  int8_t* out = tflite::micro::GetTensorData<int8_t>(output);

  for (int b = 0; b < batches; ++b, in_data += in_h * in_row) {
    for (int oy = 0; oy < out_h; ++oy) {
      const int y0 = oy * p.stride_height - data.padding.height;
      const int fy0 = std::max(0, -y0), fy1 = std::min(f_h, in_h - y0);
      for (int ox = 0; ox < out_w; ++ox) {
        const int x0 = ox * p.stride_width - data.padding.width;
        const int fx0 = std::max(0, -x0), fx1 = std::min(f_w, in_w - x0);
        const int8_t* in = in_data + (y0 + fy0) * in_row + (x0 + fx0) * in_d;
        const int8_t* f = f_data + fy0 * f_row + fx0 * in_d;
        for (int oc = 0; oc < out_d; ++oc, f += f_size) {
          int32_t acc = DotRows(in, in_row, f, f_row, fy1 - fy0, (fx1 - fx0) * in_d, in_offset);
          if (bias_data) acc += bias_data[oc];
          acc = tflite::MultiplyByQuantizedMultiplier(acc, data.per_channel_output_multiplier[oc],
                                                      data.per_channel_output_shift[oc]);
          acc += data.output_zero_point;
          acc = std::max(acc, data.output_activation_min);
          acc = std::min(acc, data.output_activation_max);
          *out++ = static_cast<int8_t>(acc);
        }
      }
    }
  }
  return kTfLiteOk;
}

}  // namespace

TFLMRegistration RegisterConv2DRvv() {
  TFLMRegistration r = tflite::Register_CONV_2D();
  r.invoke = Eval;
  return r;
}

}  // namespace npu_fw
