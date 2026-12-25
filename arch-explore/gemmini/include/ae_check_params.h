// 編譯時檢查：C 測試用到的 gemmini_params.h 必須與指定的陣列大小、記憶體容量、DMA 單筆大小與資料型別一致。
// 這些欄位錯了，結果仍可能正確（例如 MAX_BYTES 改成 32），只有 cycle 數會錯，所以不能靠結果比對抓。
// negative test：../check_header.sh
#ifndef __ASSEMBLER__
#include "include/gemmini_params.h"
#define AE_STR_(x) #x
#define AE_STR(x) AE_STR_(x)
// 容量預設是 P3 的；P5a 由 build_test.sh 依 AE_SET 指定
#ifndef AE_SPAD_KIB
#define AE_SPAD_KIB 256
#endif
#ifndef AE_ACC_KIB
#define AE_ACC_KIB 64
#endif
#ifndef AE_DIM
#error "AE_DIM is not defined; compile with build_test.sh"
#endif
_Static_assert(DIM == AE_DIM, "gemmini_params.h does not match the selected Gemmini config");
_Static_assert(sizeof(elem_t) == 1 && (elem_t)-1 < 0, "elem_t is not int8");
_Static_assert(sizeof(acc_t) == 4 && (acc_t)-1 < 0, "acc_t is not int32");
_Static_assert(BANK_NUM == 4, "BANK_NUM is not 4");
_Static_assert((long)BANK_NUM * BANK_ROWS * DIM * sizeof(elem_t) == AE_SPAD_KIB * 1024L, "scratchpad is not " AE_STR(AE_SPAD_KIB) " KiB");
_Static_assert((long)ACC_ROWS * DIM * sizeof(acc_t) == AE_ACC_KIB * 1024L, "accumulator is not " AE_STR(AE_ACC_KIB) " KiB");
_Static_assert(MAX_BYTES == 64, "MAX_BYTES is not 64");
_Static_assert(MAX_BLOCK_LEN == (DIM > 64 ? 1 : 64 / DIM), "MAX_BLOCK_LEN is wrong");
_Static_assert(MAX_BLOCK_LEN_ACC == (DIM > 16 ? 1 : 16 / DIM), "MAX_BLOCK_LEN_ACC is wrong");
#endif
