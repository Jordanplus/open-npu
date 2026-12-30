// Copyright (c) 2026 Arvinsa. Released under the MIT License.
// npu_core 的指令檢查與運算，全部是純函式，和時間無關。
#pragma once

#include <algorithm>
#include <cstdint>

namespace npu_core {

constexpr unsigned QDEPTH = 12;   // 指令佇列的筆數

// 暫存器的 byte 位址
constexpr uint32_t CMD_SP = 0x0;
constexpr uint32_t CMD_ACC = 0x4;
constexpr uint32_t CMD_PUSH = 0x8;
constexpr uint32_t STATUS = 0xC;
constexpr uint32_t ERROR = 0x10;

// 有欄位的 bits；其他 bits 讀到 0，寫入忽略
constexpr uint32_t CMD_ACC_MASK = 0x0000FFFF;
constexpr uint32_t CMD_PUSH_MASK = 0xFFFF1FFF;

// ERROR 的欄位
constexpr uint32_t BAD_OP = 1u << 0;
constexpr uint32_t BAD_ROWS = 1u << 1;
constexpr uint32_t BAD_ADDR = 1u << 2;
constexpr uint32_t NO_WEIGHT = 1u << 3;
constexpr uint32_t QUEUE_FULL = 1u << 4;

enum Op : uint32_t { LOAD = 1, MATMUL = 2, STORE = 3 };   // 0 不合法

// 由 DIM 算出的常數；記憶體以「列」為單位
struct Geometry {
  unsigned dim, sp_rows, acc_rows, sum_w;
  explicit Geometry(unsigned d) : dim(d), sp_rows(128 * d), acc_rows(16 * d), sum_w(16 + __builtin_ctz(d)) {}
};

struct Command {
  uint32_t op, rows, sp_addr, w_addr, acc_addr, shift;
  bool wload, accum, fmt, int4, w4, whi;
};

inline Command decode(uint32_t cmd_sp, uint32_t cmd_acc, uint32_t cmd_push) {
  Command c;
  c.op = cmd_push & 0x3;
  c.wload = (cmd_push >> 2) & 1;
  c.accum = (cmd_push >> 3) & 1;
  c.fmt = (cmd_push >> 4) & 1;
  c.int4 = (cmd_push >> 5) & 1;
  c.w4 = (cmd_push >> 6) & 1;
  c.whi = (cmd_push >> 7) & 1;
  c.shift = (cmd_push >> 8) & 0x1F;
  c.rows = cmd_push >> 16;
  c.sp_addr = cmd_sp & 0xFFFF;
  c.w_addr = cmd_sp >> 16;
  c.acc_addr = cmd_acc & 0xFFFF;
  return c;
}

// 指令檢查，只回報第一個成立的錯誤；回傳 ERROR 的值，0 表示可以收下。
// weight_valid：reset 之後已收下過 WLOAD = 1 的 MATMUL。free：STATUS.FREE。
inline uint32_t check(const Command& c, const Geometry& g, bool weight_valid, unsigned free) {
  if (c.op == 0) return BAD_OP;
  const uint32_t max_rows[] = {0, g.sp_rows, g.dim, g.acc_rows};
  if (c.rows == 0 || c.rows > max_rows[c.op]) return BAD_ROWS;
  if (c.op != STORE && c.sp_addr + c.rows > g.sp_rows) return BAD_ADDR;
  if (c.op == MATMUL && c.wload && c.w_addr + g.dim > g.sp_rows) return BAD_ADDR;
  if (c.op != LOAD && c.acc_addr + c.rows > g.acc_rows) return BAD_ADDR;
  if (c.op == MATMUL && !c.wload && !weight_valid) return NO_WEIGHT;
  if (free == 0) return QUEUE_FULL;
  return 0;
}

// 取 v 的低 bits 個 bit，當成二補數的有號數
inline int64_t wrap(int64_t v, unsigned bits) {
  const uint64_t half = uint64_t{1} << (bits - 1);
  return static_cast<int64_t>((static_cast<uint64_t>(v) + half) & (2 * half - 1)) - static_cast<int64_t>(half);
}

// 一個 byte 裡的兩個有號 INT4
inline int32_t low4(int8_t b) { return static_cast<int32_t>(wrap(b, 4)); }
inline int32_t high4(int8_t b) { return b >> 4; }

// 一個 PE 的結果。INT8：一個乘積；INT4：低 4 bits 相乘，加上高 4 bits 相乘；
// W4：INT8 的 A 乘 weight 的低或高 4 bits，由 WHI 選擇，不看 INT4
inline int32_t pe(const Command& c, int8_t a, int8_t w) {
  if (c.w4) return a * (c.whi ? high4(w) : low4(w));
  return c.int4 ? low4(a) * low4(w) + high4(a) * high4(w) : a * w;
}

// 陣列第 j 欄的輸出：一列 A 乘 weight 的第 j 欄。a、w 是原始的 bytes，w 是 DIM×DIM，row-major
inline int32_t array_sum(const Command& c, const int8_t* a, const int8_t* w, const Geometry& g, unsigned j) {
  int32_t sum = 0;
  for (unsigned k = 0; k < g.dim; ++k) sum += pe(c, a[k], w[k * g.dim + j]);
  return static_cast<int32_t>(wrap(sum, g.sum_w));
}

// accumulator：覆寫或累加，溢位時 wrap，不飽和
inline int32_t accumulate(bool accum, int32_t old, int32_t p) {
  return static_cast<int32_t>(wrap((accum ? int64_t{old} : 0) + p, 32));
}

// INT8 輸出：算術右移 shift bits，四捨六入五取偶，再飽和到 -128～127
inline int8_t requant(int32_t x, unsigned shift) {
  const int64_t q = x >> shift;
  const bool g = shift >= 1 && ((x >> (shift - 1)) & 1);                 // 剛好一半的 bit
  const bool s = shift >= 2 && (x & ((int32_t{1} << (shift - 1)) - 1));  // 更低的 bits
  const int64_t t = q + (g && (s || (q & 1)));
  return static_cast<int8_t>(std::clamp<int64_t>(t, -128, 127));
}

}  // namespace npu_core
