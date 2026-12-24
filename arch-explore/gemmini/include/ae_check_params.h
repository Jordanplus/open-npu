// 編譯時檢查：C 測試用到的 gemmini_params.h 必須與指定的陣列大小一致。
#ifndef __ASSEMBLER__
#include "include/gemmini_params.h"
#ifndef AE_DIM
#error "AE_DIM is not defined; compile with build_test.sh"
#endif
_Static_assert(DIM == AE_DIM, "gemmini_params.h does not match the selected Gemmini config");
_Static_assert((long)BANK_NUM * BANK_ROWS * DIM * sizeof(elem_t) == 256L * 1024, "scratchpad is not 256 KiB");
_Static_assert((long)ACC_ROWS * DIM * sizeof(acc_t) == 64L * 1024, "accumulator is not 64 KiB");
#endif
