// 編譯時檢查：C 測試用到的 gemmini_params.h 必須與指定的陣列大小、記憶體容量、DMA 單筆大小與資料型別一致。
// 這些欄位錯了，結果仍可能正確（例如 MAX_BYTES 改成 32），只有 cycle 數會錯，所以不能靠結果比對抓。
// negative test：../check_header.sh
#ifndef __ASSEMBLER__
#include "include/gemmini_params.h"
#ifndef AE_DIM
#error "AE_DIM is not defined; compile with build_test.sh"
#endif
_Static_assert(DIM == AE_DIM, "gemmini_params.h does not match the selected Gemmini config");
_Static_assert(sizeof(elem_t) == 1 && (elem_t)-1 < 0, "elem_t is not int8");
_Static_assert(sizeof(acc_t) == 4 && (acc_t)-1 < 0, "acc_t is not int32");
_Static_assert(BANK_NUM == 4, "BANK_NUM is not 4");
_Static_assert((long)BANK_NUM * BANK_ROWS * DIM * sizeof(elem_t) == 256L * 1024, "scratchpad is not 256 KiB");
_Static_assert((long)ACC_ROWS * DIM * sizeof(acc_t) == 64L * 1024, "accumulator is not 64 KiB");
_Static_assert(MAX_BYTES == 64, "MAX_BYTES is not 64");
_Static_assert(MAX_BLOCK_LEN == 64 / DIM, "MAX_BLOCK_LEN is wrong");
_Static_assert(MAX_BLOCK_LEN_ACC == (DIM > 16 ? 1 : 16 / DIM), "MAX_BLOCK_LEN_ACC is wrong");
#endif
