// Copyright (c) 2026 Arvinsa. Released under the MIT License.
#include "npu_core_vp.h"

using namespace npu_core;

static unsigned legal_dim(unsigned dim) {
  if (dim != 4 && dim != 16 && dim != 64) SC_REPORT_ERROR("npu_core_vp", "DIM must be 4, 16 or 64");
  return dim;
}

npu_core_vp::npu_core_vp(const sc_core::sc_module_name& name, unsigned dim)
    : sc_core::sc_module(name), geo_(legal_dim(dim)) {
  sp_.resize(geo_.sp_rows * dim);
  acc_.resize(geo_.acc_rows * dim);
  weight_.resize(dim * dim);
  reset();
}

void npu_core_vp::reset() {
  cmd_sp_ = cmd_acc_ = cmd_push_ = error_ = 0;
  weight_valid_ = false;
  queue_.clear();
  beats_ = 0;
  input_.clear();
}

bool npu_core_vp::apb_write(uint32_t paddr, uint32_t pwdata, uint32_t pstrb) {
  if (pstrb != 0xF) return true;
  switch (paddr) {
    case CMD_SP: cmd_sp_ = pwdata; break;
    case CMD_ACC: cmd_acc_ = pwdata & CMD_ACC_MASK; break;
    case CMD_PUSH: cmd_push_ = pwdata & CMD_PUSH_MASK; push_command(); break;
    case ERROR: error_ &= ~pwdata; break;
    default: break;  // STATUS 是唯讀；其他位址不存在
  }
  return false;
}

uint32_t npu_core_vp::apb_read(uint32_t paddr) const {
  switch (paddr) {
    case CMD_SP: return cmd_sp_;
    case CMD_ACC: return cmd_acc_;
    case CMD_PUSH: return cmd_push_;
    case STATUS: return QDEPTH - queue_.size();
    case ERROR: return error_;
    default: return 0;
  }
}

void npu_core_vp::push_command() {
  if (error_ != 0) return;  // 出錯後，清除 ERROR 之前都不收
  const Command c = decode(cmd_sp_, cmd_acc_, cmd_push_);
  error_ = check(c, geo_, weight_valid_, QDEPTH - queue_.size());
  if (error_ != 0) return;
  if (c.op == MATMUL) weight_valid_ = true;  // 走到這裡時，WLOAD = 1 或原本就有 weight
  queue_.push_back(c);
  run();
}

void npu_core_vp::s_axis_beat(const std::vector<uint8_t>& tdata) {
  input_.push_back(tdata);
  run();
}

void npu_core_vp::run() {
  while (!queue_.empty()) {
    const Command& c = queue_.front();
    if (c.op == STORE) return;  // 由 m_axis_beat() 一拍一拍收走
    if (c.op == MATMUL) {
      matmul(c);
    } else {
      for (; beats_ < c.rows; ++beats_) {
        if (input_.empty()) return;
        for (unsigned j = 0; j < geo_.dim; ++j)
          sp_[(c.sp_addr + beats_) * geo_.dim + j] = static_cast<int8_t>(input_.front().at(j));
        input_.pop_front();
      }
    }
    retire();
  }
}

void npu_core_vp::matmul(const Command& c) {
  const unsigned d = geo_.dim;
  if (c.wload) std::copy_n(&sp_[c.w_addr * d], d * d, weight_.begin());
  for (unsigned i = 0; i < c.rows; ++i)
    for (unsigned j = 0; j < d; ++j) {
      int32_t& acc = acc_[(c.acc_addr + i) * d + j];
      acc = accumulate(c.accum, acc, array_sum(c.int4, &sp_[(c.sp_addr + i) * d], weight_.data(), geo_, j));
    }
}

bool npu_core_vp::m_axis_beat(std::vector<uint8_t>& tdata) {
  if (queue_.empty() || queue_.front().op != STORE) return false;
  const Command& c = queue_.front();
  const unsigned d = geo_.dim;
  const unsigned beats_per_row = c.fmt ? 4 : 1;
  const int32_t* row = &acc_[(c.acc_addr + beats_ / beats_per_row) * d];
  tdata.resize(d);
  for (unsigned i = 0; i < d; ++i) {
    if (c.fmt) {  // INT32：第 b 拍放第 b×DIM/4 欄起的 DIM/4 個元素，little-endian
      const uint32_t x = static_cast<uint32_t>(row[beats_ % 4 * d / 4 + i / 4]);
      tdata[i] = static_cast<uint8_t>(x >> (8 * (i % 4)));
    } else {
      tdata[i] = static_cast<uint8_t>(requant(row[i], c.shift));
    }
  }
  if (++beats_ == c.rows * beats_per_row) {
    retire();
    run();
  }
  return true;
}

void npu_core_vp::retire() {
  queue_.pop_front();
  beats_ = 0;
}
