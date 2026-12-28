# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""植入模型的錯誤。每一項：(編號, 說明, 必須 FAIL 的案例, [(檔案, 原文, 改成)...])。案例有兩個以上時用空白隔開，全部都要 FAIL。
原文在檔案裡要剛好出現一次，否則報錯。必須 FAIL 的案例在 DIM = 4、16、64 都要 FAIL。
"""
FUNC, VP = "npu_core_func.h", "npu_core_vp.cpp"
CARRY, SAT, STAT = "(g && (s || (q & 1)))", "clamp<int64_t>(t, -128, 127)", "case STATUS: return QDEPTH - queue_.size();"
MAX, NOW, FULL = "  const uint32_t max_rows[]", "  if (c.op == MATMUL && !c.wload && !weight_valid) return NO_WEIGHT;", "  if (free == 0) return QUEUE_FULL;"
SPADDR = "  if (c.op != STORE && c.sp_addr + c.rows > g.sp_rows) return BAD_ADDR;"
ACCADDR = "  if (c.op != LOAD && c.acc_addr + c.rows > g.acc_rows) return BAD_ADDR;"
ROWS = "c.rows == 0 || c.rows > max_rows[c.op]"
REJECT = "  if (error_ != 0) return;\n  if (c.op == MATMUL)"
LOW, HIGH = "low4(a) * low4(w)", "high4(a) * high4(w)"
ARRAY = "array_sum(c.int4, &sp_["
LATE = "{ static uint32_t seen = %s; const uint32_t was = seen; seen = %s; return was; }"

BUGS = [
    # 運算
    ("half_up", "剛好一半時往正無限大捨入", "rounding", [(FUNC, CARRY, "g")]),
    ("half_away", "剛好一半時遠離 0", "rounding", [(FUNC, CARRY, "(g && (s || q >= 0))")]),
    ("truncate", "直接捨去小數", "rounding", [(FUNC, CARRY, "(g && s && false)")]),
    ("sat_low", "飽和下限寫成 -127", "rounding", [(FUNC, SAT, "clamp<int64_t>(t, -127, 127)")]),
    ("sum_w", "SUM_W 少 1 bit", "hand", [(FUNC, "sum_w(16 +", "sum_w(15 +")]),
    ("acc_sat", "accumulator 改成飽和", "overflow", [(FUNC, "wrap((accum ? int64_t{old} : 0) + p, 32)", "std::clamp<int64_t>((accum ? int64_t{old} : 0) + p, INT32_MIN, INT32_MAX)")]),
    ("w_order", "weight 列的順序相反", "shapes", [(FUNC, "w[k * g.dim + j]", "w[(g.dim - 1 - k) * g.dim + j]")]),
    ("beat_order", "INT32 四拍的順序相反", "shapes", [(VP, "row[beats_ % 4 * d / 4 + i / 4]", "row[(3 - beats_ % 4) * d / 4 + i / 4]")]),
    ("w_swap", "WLOAD = 0 時仍交換兩個 weight 暫存器", "sequence", [(VP, "if (c.wload) std::copy_n(&sp_[c.w_addr * d], d * d, weight_.begin());", "static std::vector<int8_t> other; other.resize(d * d); if (c.wload) std::copy_n(&sp_[c.w_addr * d], d * d, other.begin()); weight_.swap(other);")]),
    ("accum_0", "忽略 ACCUM，都當成覆寫", "sequence", [(FUNC, "(accum ? int64_t{old} : 0)", "(accum ? 0 : 0)")]),
    ("accum_1", "忽略 ACCUM，都當成累加", "sequence", [(FUNC, "(accum ? int64_t{old} : 0)", "(accum ? int64_t{old} : old)")]),
    # INT4
    ("int4_swap_a", "A 的高低 4 bits 對調", "int4_hand int4_sign", [(FUNC, LOW + " + " + HIGH, "high4(a) * low4(w) + low4(a) * high4(w)")]),
    ("int4_swap_w", "weight 的高低 4 bits 對調", "int4_hand int4_sign", [(FUNC, LOW + " + " + HIGH, "low4(a) * high4(w) + high4(a) * low4(w)")]),
    ("int4_unsigned", "A 與 weight 的低 4 bits 都當成 unsigned", "int4_hand int4_sign", [(FUNC, LOW, "(a & 15) * (w & 15)")]),
    ("int4_unsigned_a", "只有 A 的低 4 bits 當成 unsigned", "int4_min int4_sign", [(FUNC, LOW, "(a & 15) * low4(w)")]),
    ("int4_unsigned_w", "只有 weight 的低 4 bits 當成 unsigned", "int4_min int4_sign", [(FUNC, LOW, "low4(a) * (w & 15)")]),
    ("int4_8bit", "INT4 兩個乘積的和只留 8 bits", "int4_min", [(FUNC, LOW + " + " + HIGH, "static_cast<int8_t>(" + LOW + " + " + HIGH + ")")]),
    ("int4_off", "忽略 INT4，一律用 INT8", "int4_min int4_sign int4_mix int4_change", [(FUNC, "c.int4 = (cmd_push >> 5) & 1", "c.int4 = false")]),
    ("int4_wload", "WLOAD = 0 時沿用載入 weight 的那個指令的 INT4", "int4_mix int4_change", [(VP, "  if (c.wload) std::copy_n(", "  static bool int4 = false; if (c.wload) int4 = c.int4;\n  if (c.wload) std::copy_n("), (VP, ARRAY, "array_sum(int4, &sp_[")]),
    ("int4_load", "LOAD 用到 INT4：只寫入低 4 bits", "int4_ignore", [(VP, "static_cast<int8_t>(input_.front().at(j))", "static_cast<int8_t>(input_.front().at(j) & (c.int4 ? 0xF : 0xFF))")]),
    ("int4_store8", "STORE 用到 INT4：INT8 輸出飽和到 -8～7", "int4_ignore", [(VP, "static_cast<uint8_t>(requant(row[i], c.shift))", "static_cast<uint8_t>(c.int4 ? std::clamp<int>(requant(row[i], c.shift), -8, 7) : requant(row[i], c.shift))")]),
    ("int4_store32", "STORE 用到 INT4：INT32 輸出改成 INT8", "int4_ignore", [(VP, "if (c.fmt) {  // INT32", "if (c.fmt && !c.int4) {  // INT32")]),
    ("int4_read", "CMD_PUSH 的 INT4 有作用，但讀回 0", "apb", [(VP, "case CMD_PUSH: return cmd_push_;", "case CMD_PUSH: return cmd_push_ & ~0x20u;")]),
    ("int4_acc_sat", "INT4 累加溢位時飽和，INT8 正確", "int4_overflow", [(VP, "acc = accumulate(c.accum, acc, array_sum(c.int4, &sp_[(c.sp_addr + i) * d], weight_.data(), geo_, j));", "const int32_t p = array_sum(c.int4, &sp_[(c.sp_addr + i) * d], weight_.data(), geo_, j); acc = c.int4 ? static_cast<int32_t>(std::clamp<int64_t>((c.accum ? int64_t{acc} : 0) + p, INT32_MIN, INT32_MAX)) : accumulate(c.accum, acc, p);")]),
    # INT4 = 1 時誤改合法範圍
    ("int4_rows_load", "INT4 = 1 時 LOAD 的 ROWS 上限變成一半", "int4_limits", [(FUNC, ROWS, "c.rows == 0 || c.rows > max_rows[c.op] / (c.op == LOAD && c.int4 ? 2 : 1)")]),
    ("int4_rows_store", "INT4 = 1 時 STORE 的 ROWS 上限變成一半", "int4_limits", [(FUNC, ROWS, "c.rows == 0 || c.rows > max_rows[c.op] / (c.op == STORE && c.int4 ? 2 : 1)")]),
    ("int4_rows_matmul", "INT4 = 1 時 MATMUL 的 ROWS 上限變成兩倍", "int4_limits", [(FUNC, ROWS, "c.rows == 0 || c.rows > max_rows[c.op] * (c.op == MATMUL && c.int4 ? 2 : 1)")]),
    *((f"int4_w_{k}", f"INT4 = 1 時 weight 的範圍用 {n} 列檢查", "int4_limits", [(FUNC, "c.w_addr + g.dim > g.sp_rows", f"c.w_addr + (c.int4 ? {n} : g.dim) > g.sp_rows")]) for k, n in (("half", "g.dim / 2"), ("double", "2 * g.dim"))),
    ("int4_sp_double", "INT4 = 1 時 A 的範圍用 2 倍 ROWS 檢查", "int4_limits", [(FUNC, "c.sp_addr + c.rows > g.sp_rows", "c.sp_addr + c.rows * (c.op == MATMUL && c.int4 ? 2 : 1) > g.sp_rows")]),
    ("int4_no_weight", "INT4 = 1 時不檢查 NO_WEIGHT", "int4_limits", [(FUNC, "!c.wload && !weight_valid", "!c.wload && !c.int4 && !weight_valid")]),
    # 串流
    ("lose_beat", "輸入停住時遺失一拍", "stall", [(VP, "input_.push_back(tdata);", "if (input_.empty()) input_.push_back(tdata);")]),
    ("dup_beat", "輸入停住時重複一拍", "stall", [(VP, "input_.push_back(tdata);", "if (!input_.empty()) input_.push_back(tdata); input_.push_back(tdata);")]),
    ("drop_reject", "LOAD 被拒絕時丟掉已收的資料", "errors", [(VP, "if (error_ != 0) return;\n  if (c.op == MATMUL)", "if (error_ != 0) { input_.clear(); return; }\n  if (c.op == MATMUL)")]),
    # 佇列
    ("free_early", "發出時就釋放佇列", "queue", [(VP, STAT, "case STATUS: return QDEPTH - queue_.size() + !queue_.empty();")]),
    ("q11", "佇列變成 11 筆", "queue", [(FUNC, "QDEPTH = 12;", "QDEPTH = 11;")]),
    ("q13", "佇列變成 13 筆", "queue", [(FUNC, "QDEPTH = 12;", "QDEPTH = 13;")]),
    ("full_11", "FREE 正確，但第 12 個就拒絕", "queue", [(FUNC, FULL, "  if (free <= 1) return QUEUE_FULL;")]),
    ("full_13", "FREE 正確，但第 13 個仍收下", "queue", [(FUNC, FULL, "  if (free == ~0u) return QUEUE_FULL;")]),
    # ERROR
    ("order_op", "BAD_ROWS 先於 BAD_OP", "errors", [(FUNC, "if (c.op == 0) return BAD_OP;", "if (c.op == 0) return c.rows == 0 ? BAD_ROWS : BAD_OP;")]),
    ("order_rows", "BAD_ADDR 先於 BAD_ROWS", "errors", [(FUNC, MAX, SPADDR + "\n" + MAX)]),
    ("order_addr", "NO_WEIGHT 先於 BAD_ADDR", "errors", [(FUNC, SPADDR, NOW + "\n" + SPADDR)]),
    ("order_weight", "QUEUE_FULL 先於 NO_WEIGHT", "errors", [(FUNC, NOW, FULL + "\n" + NOW)]),
    ("after_error", "出錯後仍收指令", "errors", [(VP, "if (error_ != 0) return;  //", "//")]),
    ("late_free", "寫 CMD_PUSH 後 FREE 晚 1 筆傳輸才更新", "queue", [(VP, STAT, "case STATUS: " + LATE % ("QDEPTH", "QDEPTH - queue_.size()"))]),
    ("late_error", "寫 CMD_PUSH 後 ERROR 晚 1 筆傳輸才更新", "errors", [(VP, "case ERROR: return error_;", "case ERROR: " + LATE % ("0", "error_"))]),
    ("late_clear", "清除 ERROR 晚 1 筆傳輸才生效", "errors", [(VP, "if (pstrb != 0xF) return true;", "static uint32_t next = 0; const uint32_t clear = next; next = 0;\n  if (pstrb != 0xF) return true;"), (VP, "case ERROR: error_ &= ~pwdata; break;", "case ERROR: next = pwdata; break;"), (VP, "  return false;\n}\n\nuint32_t npu_core_vp::apb_read", "  error_ &= ~clear;\n  return false;\n}\n\nuint32_t npu_core_vp::apb_read")]),
    # §9.2 的案例，另外植入
    ("addr_wrap", "位址加法繞回 0", "address", [(FUNC, "c.acc_addr + c.rows > g.acc_rows", "((c.acc_addr + c.rows) & 0xFFFF) > g.acc_rows")]),
    ("pstrb", "不看 pstrb", "apb", [(VP, "if (pstrb != 0xF) return true;", "(void)pstrb;")]),
    ("reset_input", "reset 沒有清掉已收的輸入", "resets", [(VP, "  input_.clear();", "")]),
    ("reset_weight", "reset 沒有清掉「已收下過 weight」", "resets", [(VP, "  weight_valid_ = false;\n  queue_.clear();", "  queue_.clear();")]),
    # 欄位或位址的高位沒有檢查：硬體只存或只比較低位時會發生
    ("acc_wrap", "MATMUL 的 ACC_ADDR 加法繞回 0，STORE 正確", "address", [(FUNC, ACCADDR, "  if (c.op == STORE && c.acc_addr + c.rows > g.acc_rows) return BAD_ADDR;\n  if (c.op == MATMUL && ((c.acc_addr + c.rows) & 0xFFFF) > g.acc_rows) return BAD_ADDR;")]),
    ("acc_low", "ACC_ADDR 只看需要的低位", "address", [(FUNC, "c.acc_addr + c.rows > g.acc_rows", "(c.acc_addr & (2 * g.acc_rows - 1)) + c.rows > g.acc_rows")]),
    ("sp_low", "SP_ADDR 只看需要的低位", "address", [(FUNC, "c.sp_addr + c.rows > g.sp_rows", "(c.sp_addr & (2 * g.sp_rows - 1)) + c.rows > g.sp_rows")]),
    ("w_low", "W_ADDR 只看需要的低位", "address", [(FUNC, "c.w_addr + g.dim > g.sp_rows", "(c.w_addr & (2 * g.sp_rows - 1)) + g.dim > g.sp_rows")]),
    ("acc_bit15", "不看 ACC_ADDR 的 bit 15", "address", [(FUNC, "c.acc_addr = cmd_acc & 0xFFFF", "c.acc_addr = cmd_acc & 0x7FFF")]),
    ("sp_bit15", "不看 SP_ADDR 的 bit 15", "address", [(FUNC, "c.sp_addr = cmd_sp & 0xFFFF", "c.sp_addr = cmd_sp & 0x7FFF")]),
    ("w_bit15", "不看 W_ADDR 的 bit 15", "address", [(FUNC, "c.w_addr = cmd_sp >> 16", "c.w_addr = (cmd_sp >> 16) & 0x7FFF")]),
    ("rows_low", "ROWS 只看需要的低位", "errors", [(FUNC, ROWS, "(c.rows & (2 * max_rows[c.op] - 1)) == 0 || (c.rows & (2 * max_rows[c.op] - 1)) > max_rows[c.op]")]),
    *((f"rows_bit{b}", f"不看 ROWS 的 bit {b}", "errors", [(FUNC, ROWS, f"(c.rows & ~{1 << b}u) == 0 || (c.rows & ~{1 << b}u) > max_rows[c.op]")]) for b in (14, 15)),
    *((f"paddr_{k}{b}", f"{name}時不看 paddr 的 bit {b}", "apb", [(VP, f"switch (paddr) {{\n    case CMD_SP: {after}", f"switch (paddr & ~{1 << b}u) {{\n    case CMD_SP: {after}")]) for b in (7, 9, 10) for k, name, after in (("w", "寫入", "cmd_sp_"), ("r", "讀取", "return"))),
    # 被拒絕的指令不可以有任何效果
    ("drop_addr", "LOAD 因 BAD_ADDR 被拒絕時丟掉已收的資料", "errors", [(VP, REJECT, "  if (error_ == BAD_ADDR) input_.clear();\n" + REJECT)]),
    ("drop_full", "指令因 QUEUE_FULL 被拒絕時丟掉已收的資料", "errors", [(VP, REJECT, "  if (error_ == QUEUE_FULL) input_.clear();\n" + REJECT)]),
    ("reject_wload", "被拒絕的 WLOAD = 1 仍換掉 weight", "errors", [(VP, REJECT, "  if (error_ != 0 && c.op == MATMUL && c.wload && c.w_addr + geo_.dim <= geo_.sp_rows) std::copy_n(&sp_[c.w_addr * geo_.dim], geo_.dim * geo_.dim, weight_.begin());\n" + REJECT)]),
    ("order_acc", "NO_WEIGHT 先於 ACC_ADDR 的 BAD_ADDR", "errors", [(FUNC, ACCADDR, NOW + "\n" + ACCADDR)]),
    ("float32", "縮放前先轉成 float32", "rounding", [(FUNC, "const int64_t q = x >> shift;", "x = static_cast<int32_t>(static_cast<float>(x)); const int64_t q = x >> shift;")]),
]

# 和 cycle 有關，沒有時間的模型裡沒有對象可以植入；RTL 階段再做
RTL_ONLY = [
    ("不查相依性（每一格各一次）", "模型一次只做一個指令，結果不受相依性檢查影響"),
    ("MIN_GAP 改成 1；accumulator 晚 1 cycle 寫入", "模型沒有 cycle"),
    ("等待 tready 時 tdata 改變或 tvalid 拉低", "模型沒有等待中的訊號"),
    ("效能：不重疊載入 weight、只多收 1 個、weight 收到才算齊、陣列到 accumulator 太慢、輸出只留 2 筆", "模型沒有 cycle"),
    ("效能：LOAD 優先於讀 A、三種指令不能同時進行", "模型沒有 cycle"),
    ("沒有 LOAD 時，只接收 1 個 beat 就把 s_axis_tready_o 設成 0", "模型的輸入沒有上限，也沒有 ready 訊號"),
    ("m_axis_tready_i 變成 0 時，STORE 立刻停止讀 accumulator", "模型沒有輸出緩衝"),
    ("INT4 沒有跟著 A 逐級傳，陣列內全部的 PE 直接用最新一個 MATMUL 的值", "模型的 MATMUL 不會重疊執行；int4_mix 的向量可以給 RTL 用"),
]
