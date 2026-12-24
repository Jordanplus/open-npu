-- open-npu 虛擬平台：Cortex-A53 + Coral NPU
-- 執行檔用 qbox 既有的 hello-qbox-vp，路徑全部由環境變數指定：
--   VP_MODULE_DIR   coral_npu.dylib 所在目錄（在 qbox 之外編譯，用完整路徑載入）
--   VP_NPU_BACKEND  模擬後端 dylib 的完整路徑
--   VP_HOST_ELF     A53 韌體
--   VP_NPU_DIR      itcm.bin 與 dtcm.bin 所在目錄（reg_test 不需要，可不設）
--   VP_IMAGE_PACK   影像包（reg_test 不需要，可不設）
--   VP_NPU_CLK_NS   NPU clock period，預設 10 ns；這是平台的假設值，不是 Coral NPU 的規格
local dir = debug.getinfo(1, "S").source:sub(2):match("(.*/)") or "./"
dofile(dir .. "base.lua")

local function env(name)
    return os.getenv(name) or error("請設定環境變數 " .. name)
end

platform.coral_npu_0 = {
    moduletype      = "coral_npu",
    -- qbox 的 loader 會執行 dlopen(dylib_path .. ".dylib")，給完整路徑就不必放進 qbox 目錄
    dylib_path      = env("VP_MODULE_DIR") .. "/coral_npu",
    backend_path    = env("VP_NPU_BACKEND"),
    clock_period_ns = tonumber(os.getenv("VP_NPU_CLK_NS") or "10") + 0.0,
    -- 視窗開 4 MB，CSR 之後的未定義位址由模組自己回錯誤
    target_socket   = { address = 0x70000000, size = 0x400000, bind = "&router.initiator_socket" },
    irq_out         = { bind = "&gic_0.spi_in_40" },
}

platform.load[1] = { elf_file = env("VP_HOST_ELF") }
local npu_dir = os.getenv("VP_NPU_DIR")
if npu_dir then
    platform.load[2] = { bin_file = npu_dir .. "/itcm.bin", address = 0x88000000 }
    platform.load[3] = { bin_file = npu_dir .. "/dtcm.bin", address = 0x88200000 }
    platform.load[4] = { bin_file = env("VP_IMAGE_PACK"), address = 0x89000000 }
end
