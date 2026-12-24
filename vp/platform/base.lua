-- open-npu 虛擬平台共用部分：Cortex-A53 + GICv3 + PL011 + DDR
--
-- 改寫自 qbox（https://github.com/qualcomm/qbox）的兩個官方檔案：
--   examples/hello-qbox/platform.lua    CPU、DDR、UART、loader
--   platforms/ubuntu/conf_aarch64.lua   GICv3 與 timer 中斷的接法
-- Copyright (c) Qualcomm Innovation Center, Inc. All rights reserved.
-- SPDX-License-Identifier: BSD-3-Clause（全文在同目錄的 LICENSE.qbox）

-- Memory map；NPU 視窗在 platform.lua
local MAP = {
    gicd = { base = 0x08000000, size = 0x00010000 },
    gicr = { base = 0x080A0000, size = 0x00020000 },
    uart = { base = 0x09000000, size = 0x00001000 },
    ddr  = { base = 0x80000000, size = 0x10000000 },   -- A53 從 DDR 起點開始執行
}
local UART_SPI = 1

-- Arm generic timer 的 PPI 對應的 INTID（PPI n = INTID 16 + n）
local TIMER_INTID = { hyp = 16 + 10, virt = 16 + 11, sec = 16 + 13, phys = 16 + 14 }

-- 接在 router 上、可由匯流排存取的區域
local function on_bus(region)
    return { address = region.base, size = region.size, bind = "&router.initiator_socket" }
end

platform = {
    moduletype = "Container",
    quantum_ns = 10000000,

    router = { moduletype = "router", log_level = 0 },
    ram_0  = { moduletype = "gs_memory", target_socket = on_bus(MAP.ddr) },
    load   = { moduletype = "loader", initiator_socket = { bind = "&router.target_socket" } },

    qemu_inst_mgr = { moduletype = "QemuInstanceManager" },
    qemu_inst = {
        moduletype = "QemuInstance",
        args = { "&qemu_inst_mgr", "AARCH64" },
        accel = "tcg",
        sync_policy = "multithread-unconstrained",
    },

    cpu_0 = {
        moduletype = "cpu_arm_cortexA53",
        args = { "&qemu_inst" },
        mem = { bind = "&router.target_socket" },
        rvbar = MAP.ddr.base,
        has_el3 = true,
        has_el2 = true,
        psci_conduit = "hvc",
    },

    gic_0 = {
        moduletype = "arm_gicv3",
        args = { "&qemu_inst" },
        num_cpus = 1,
        num_spi = 64,
        redist_region = { 1 },
        dist_iface = on_bus(MAP.gicd),
        redist_iface_0 = on_bus(MAP.gicr),
    },

    charbackend_stdio_0 = { moduletype = "char_backend_stdio", read_write = true },
    pl011_uart_0 = {
        moduletype = "Pl011",
        dylib_path = "uart-pl011",
        target_socket = on_bus(MAP.uart),
        irq = { bind = "&gic_0.spi_in_" .. UART_SPI },
        backend_socket = { bind = "&charbackend_stdio_0.biflow_socket" },
    },

    -- A53 執行 WFI 而且沒有其他待辦事件時，SystemC kernel 會以為模擬結束而直接返回；
    -- keep_alive 讓 kernel 等待 QEMU 端的 timer 或中斷。
    keep_alive_0 = { moduletype = "keep_alive" },
}

for _, line in ipairs({ "irq", "fiq", "virq", "vfiq" }) do      -- GIC → CPU
    platform.gic_0[line .. "_out_0"] = { bind = "&cpu_0." .. line .. "_in" }
end
for timer, intid in pairs(TIMER_INTID) do                        -- CPU timer → GIC
    platform.cpu_0["irq_timer_" .. timer .. "_out"] = { bind = "&gic_0.ppi_in_cpu_0_" .. intid }
end
