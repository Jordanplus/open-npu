// Copyright (c) 2026 Arvinsa. Released under the MIT License.
// npu_core 的功能模型：C(M×N) = A(M×K) × B(K×N)，A 與 weight 都是 INT8、都是 INT4，或 A 是 INT8、weight 是 INT4；INT32 累加，輸出 INT8 或 INT32。
// INT4 時一個 byte 放兩個有號元素。scratchpad 與陣列內的 weight 都存原始的 bytes，由每個 MATMUL 自己的 INT4、W4、WHI 欄位決定怎麼解讀。
//
// 模型沒有時脈，也沒有 cycle：依收下的順序，一次做一個指令。每個函式回傳時，能做的都已做完，
// 不必呼叫 sc_start()。時序只以規格書為準。
//
// 最舊的指令沒做完時，後面的指令都不會開始：
//   LOAD  等 s_axis_beat() 給資料
//   STORE 等 m_axis_beat() 收走輸出；不呼叫就等於對方停住
// RTL 可以讓互不相關的指令先做，所以 RTL 的輸出可能比模型早。比對時依序比每一拍，不比時間。
#pragma once

#include <cstdint>
#include <deque>
#include <systemc>
#include <vector>

#include "npu_core_func.h"

struct npu_core_vp : sc_core::sc_module {
  // DIM 不是 4、16、64 時丟出 sc_core::sc_report，訊息含 DIM
  explicit npu_core_vp(
      const sc_core::sc_module_name& name,
      unsigned dim = 16);  // DIM array dimension, one of 4, 16, 64 [4,64]

  // 暫存器回到 reset 值，清空佇列與還沒用掉的輸入。
  // scratchpad、accumulator、weight 在 reset 後的內容是不定，使用者不可以依賴。
  void reset();

  // 一筆 APB 寫入，回傳 pslverr。pstrb 不是 0xF 時不寫入並回傳 true；
  // 位址不存在或沒對齊時不寫入，回傳 false。
  bool apb_write(uint32_t paddr, uint32_t pwdata, uint32_t pstrb = 0xF);

  // 一筆 APB 讀取，回傳 prdata。位址不存在或沒對齊時是 0。讀取的 pslverr 一定是 0。
  uint32_t apb_read(uint32_t paddr) const;

  // 輸入串流傳完一拍：DIM bytes，第 j 欄的 byte 放 tdata[j]。一定收下，先存起來給 LOAD 依序使用。
  void s_axis_beat(const std::vector<uint8_t>& tdata);

  // 輸出串流傳完一拍：有輸出時寫入 tdata（DIM bytes）並回傳 true；沒有時回傳 false，tdata 不變。
  bool m_axis_beat(std::vector<uint8_t>& tdata);

 private:
  void push_command();
  void run();                                     // 做到佇列空了，或最舊的指令要等外部
  void matmul(const npu_core::Command& c);
  void retire();                                  // 最舊的指令完成，釋放一筆

  const npu_core::Geometry geo_;
  std::vector<int8_t> sp_;                        // scratchpad，sp_rows × DIM
  std::vector<int32_t> acc_;                      // accumulator，acc_rows × DIM
  std::vector<int8_t> weight_;                    // 陣列內的 weight，DIM × DIM bytes

  uint32_t cmd_sp_, cmd_acc_, cmd_push_, error_;  // STATUS 由佇列的筆數算出
  bool weight_valid_;                             // reset 之後已收下過 WLOAD = 1 的 MATMUL
  std::deque<npu_core::Command> queue_;           // 由收下到完成都佔一筆，最多 QDEPTH 筆
  uint32_t beats_;                                // 最舊的指令已傳完幾拍
  std::deque<std::vector<uint8_t>> input_;        // 已收下、還沒用掉的輸入
};
