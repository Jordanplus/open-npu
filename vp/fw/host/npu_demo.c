/*
 * 影像辨識 demo 主機韌體：A53 把 NPU 程式與影像送進 Coral NPU，等中斷，讀回結果。
 *
 * 輸入（由 qbox loader 放進 DDR）：
 *   0x88000000 itcm.bin    0x88200000 dtcm.bin
 *   0x89000000 影像包：u32 張數，之後每張 u32 正確類別 + 3072 bytes 模型輸入
 *
 * ── 每張影像之間要不要重新載入映像檔 ────────────────────────────────────
 * ITCM：只載入一次。連結後 ITCM 只有程式碼與唯讀資料，執行時不會改寫。
 * DTCM：每次執行前重新載入 dtcm.bin。crt（coralnpu_start.S）只清 .bss，不會還原 .data，
 *       所以前一次執行改過的已初始化資料會留到下一次；真實硬體的重置也不清 SRAM。
 *       NPU 程式目前宣稱只覆寫 inference_input 就能重跑，但那是該程式的性質，
 *       主機無法保證之後的版本仍成立；重新載入的代價只是一次約百 KB 的複製。
 *       同時也保證 inference_status 從 -1 開始，不會把上一張的 0 誤認為這一張完成。
 *       以 -DRELOAD_DTCM=0 編譯可以關掉重新載入，用來比較兩者結果
 *       （2026-12-24 以正式後端跑 100 張 CIFAR-10，兩種做法的輸出逐位元相同）。
 */
#include "npu.h"
#include "npu_symbols.h"

#ifndef RELOAD_DTCM
#define RELOAD_DTCM 1
#endif
/* A53 timer 接近主機實際時間，不是模擬時間；要大於後端跑完一次推論所需的主機時間 */
#ifndef NPU_TIMEOUT_MS
#define NPU_TIMEOUT_MS 120000u
#endif

#define DDR_ITCM_BIN  0x88000000UL
#define DDR_DTCM_BIN  0x88200000UL
#define DDR_PACK      0x89000000UL
#define DDR_END       0x90000000UL

#define IMAGE_BYTES   3072u
#define RECORD_BYTES  (4u + IMAGE_BYTES)
#define NUM_CLASSES   10u

_Static_assert(NPU_INFERENCE_INPUT_SIZE == IMAGE_BYTES, "模型輸入大小與影像包不符");
_Static_assert(NPU_INFERENCE_OUTPUT_SIZE == NUM_CLASSES, "模型輸出大小不是 10");
_Static_assert(NPU_INFERENCE_STATUS_SIZE == 1, "inference_status 不是 int8");
_Static_assert(NPU_ITCM_BASE == NPU_ITCM && NPU_DTCM_BASE == NPU_DTCM, "TCM 位址與平台不符");
_Static_assert(NPU_ITCM_IMAGE_SIZE <= 0x100000 && NPU_DTCM_IMAGE_SIZE <= 0x100000, "映像檔超過 1 MB");

static const char *const CLASS_NAME[NUM_CLASSES] = {
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"
};

static u64 image_buf[IMAGE_BYTES / 8];

static bool load_and_verify(const char *name, u32 npu_addr, u64 src, u32 len)
{
    npu_copy_in(npu_addr, (const void *)src, len);
    for (u32 i = 0; i + 4 <= len; i += 4) {
        if (rd32(npu_host_addr(npu_addr + i)) != rd32(src + i)) {
            uart_puts("FAIL: ");
            uart_puts(name);
            uart_puts(" 寫入後讀回不一致，位移 0x");
            uart_put_hex(i, 6);
            uart_puts("\n");
            return false;
        }
    }
    uart_puts("載入 ");
    uart_puts(name);
    uart_puts("：");
    uart_put_dec(len);
    uart_puts(" bytes，讀回比對 PASS\n");
    return true;
}

/* 回傳執行結果字串，"OK" 表示這張影像有有效輸出 */
static const char *run_image(const u8 *pixels, s8 *out, s8 *status)
{
    npu_hold_reset();
    if (RELOAD_DTCM) npu_copy_in(NPU_DTCM, (const void *)DDR_DTCM_BIN, NPU_DTCM_IMAGE_SIZE);
    wr8(npu_host_addr(NPU_INFERENCE_STATUS_ADDR), 0xFF);

    /* 影像包內的影像只有 4-byte 對齊，先搬到 8-byte 對齊的緩衝區 */
    u8 *b = (u8 *)image_buf;
    for (u32 i = 0; i < IMAGE_BYTES; i++) b[i] = pixels[i];
    npu_copy_in(NPU_INFERENCE_INPUT_ADDR, image_buf, IMAGE_BYTES);

    npu_start(NPU_ENTRY);
    bool irq = wait_event_or_timeout(&npu_irq.done, NPU_TIMEOUT_MS);
    if (!irq) {
        npu_hold_reset();
        return "TIMEOUT";
    }
    *status = (s8)rd8(npu_host_addr(NPU_INFERENCE_STATUS_ADDR));
    npu_copy_out(out, NPU_INFERENCE_OUTPUT_ADDR, NUM_CLASSES);
    if (npu_irq.status & NPU_FAULT) return "FAULT";
    if (npu_irq.status != NPU_HALTED) return "BAD_NPU_STATUS";
    if (*status != 0) return "BAD_INFERENCE_STATUS";
    return "OK";
}

int main(void)
{
    platform_init();
    irq_enable_spi(NPU_SPI);

    uart_puts("\n=== Coral NPU 影像辨識 demo（ResNet-8，CIFAR-10，int8）===\n");
#ifdef NPU_SYMBOLS_PLACEHOLDER
    uart_puts("[STUB] npu_symbols.h 是測試用的替代檔，以下結果是假資料，不是 NPU 推論\n");
#endif
    uart_puts(RELOAD_DTCM ? "DTCM：每張影像重新載入\n" : "DTCM：只載入一次（RELOAD_DTCM=0）\n");

    const u32 count = rd32(DDR_PACK);
    if (count == 0 || count > (DDR_END - DDR_PACK - 4) / RECORD_BYTES) {
        uart_puts("FAIL: 影像包張數不合理：");
        uart_put_dec(count);
        uart_puts("\nNPU_DEMO: FAIL\n");
        return 1;
    }
    npu_hold_reset();
    if (!load_and_verify("itcm.bin", NPU_ITCM, DDR_ITCM_BIN, NPU_ITCM_IMAGE_SIZE) ||
        !load_and_verify("dtcm.bin", NPU_DTCM, DDR_DTCM_BIN, NPU_DTCM_IMAGE_SIZE)) {
        uart_puts("NPU_DEMO: FAIL\n");
        return 1;
    }

    /*
     * 每張影像固定輸出一行，欄位順序不變，供 script 解析：
     *   NPU_RESULT img= label= pred= name= score= result= npu_status= inf_status= cycles= raw=
     * raw 為 10 個 int8（十進位，逗號分隔）；score 為最大值，機率 = (score + 128) / 256。
     * 沒有有效輸出時 pred、score 為 -1、raw 為 none。
     */
    u32 correct = 0, failed = 0;
    for (u32 n = 0; n < count; n++) {
        const u64 rec = DDR_PACK + 4 + (u64)n * RECORD_BYTES;
        const u32 label = rd32(rec);
        s8 out[NUM_CLASSES] = { 0 };
        s8 inf_status = -1;
        npu_irq.status = 0;
        npu_irq.cycles = 0;
        const char *result = run_image((const u8 *)(rec + 4), out, &inf_status);
        const bool ok = result[0] == 'O';

        u32 best = 0;
        for (u32 c = 1; c < NUM_CLASSES; c++)
            if (out[c] > out[best]) best = c;       /* 同分取編號小的，與 argmax 慣例相同 */

        uart_puts("NPU_RESULT img=");
        uart_put_dec(n);
        uart_puts(" label=");
        uart_put_dec(label);
        uart_puts(" pred=");
        uart_put_sdec(ok ? (int)best : -1);
        uart_puts(" name=");
        uart_puts(ok ? CLASS_NAME[best] : "none");
        uart_puts(" score=");
        uart_put_sdec(ok ? out[best] : -1);
        uart_puts(" result=");
        uart_puts(result);
        uart_puts(" npu_status=");
        uart_put_dec(npu_irq.status);
        uart_puts(" inf_status=");
        uart_put_sdec(inf_status);
        uart_puts(" cycles=");
        uart_put_dec((u32)npu_irq.cycles);
        uart_puts(" raw=");
        if (ok) {
            for (u32 c = 0; c < NUM_CLASSES; c++) {
                if (c) uart_putc(',');
                uart_put_sdec(out[c]);
            }
        } else {
            uart_puts("none");
        }
        uart_puts("\n");

        if (!ok) {
            failed++;
            uart_puts("FAIL: 第 ");
            uart_put_dec(n);
            uart_puts(" 張沒有有效結果（");
            uart_puts(result);
            uart_puts("） mcause=0x");
            uart_put_hex(npu_irq.mcause, 8);
            uart_puts(" mepc=0x");
            uart_put_hex(npu_irq.mepc, 8);
            uart_puts(" mtval=0x");
            uart_put_hex(npu_irq.mtval, 8);
            uart_puts("\n");
        } else if (best == label) {
            correct++;
        }
    }

    uart_puts("NPU_SUMMARY total=");
    uart_put_dec(count);
    uart_puts(" correct=");
    uart_put_dec(correct);
    uart_puts(" wrong=");
    uart_put_dec(count - correct - failed);
    uart_puts(" failed=");
    uart_put_dec(failed);
    uart_puts(" irqs=");
    uart_put_dec(npu_irq.count);
    uart_puts("\n答對 ");
    uart_put_dec(correct);
    uart_puts(" / ");
    uart_put_dec(count);
    uart_puts(" 張\n");
    /* PASS 只代表每張都正常跑完且中斷次數相符；答對率是模型本身的結果，不列入判定 */
    uart_puts(failed == 0 && npu_irq.count == count ? "NPU_DEMO: PASS\n" : "NPU_DEMO: FAIL\n");
    return 0;
}
