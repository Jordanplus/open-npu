-- open-npu 虛擬平台共用部分：Cortex-A53 + GICv3 + PL011 + DDR
-- 接線取自 arvinsa-virtual-sim/examples/canfd-demo/platform/platform.lua
--
-- 記憶體配置：
--   0x08000000  GICv3 GICD（64 KB）      0x080A0000  GICv3 GICR（128 KB）
--   0x09000000  PL011 UART               0x70000000  Coral NPU 視窗（見 platform.lua）
--   0x80000000  DDR 256 MB，A53 重置入口

platform = {
    moduletype = "Container",
    quantum_ns = 10000000,

    router = { moduletype = "router", log_level = 0 },

    ram_0 = {
        moduletype    = "gs_memory",
        target_socket = { address = 0x80000000, size = 0x10000000, bind = "&router.initiator_socket" },
    },

    qemu_inst_mgr = { moduletype = "QemuInstanceManager" },
    qemu_inst = {
        moduletype  = "QemuInstance",
        args        = { "&qemu_inst_mgr", "AARCH64" },
        accel       = "tcg",
        sync_policy = "multithread-unconstrained",
    },

    gic_0 = {
        moduletype     = "arm_gicv3",
        args           = { "&qemu_inst" },
        dist_iface     = { address = 0x08000000, size = 0x10000, bind = "&router.initiator_socket" },
        redist_iface_0 = { address = 0x080A0000, size = 0x20000, bind = "&router.initiator_socket" },
        num_cpus       = 1,
        redist_region  = { 1 },
        num_spi        = 64,
        irq_out_0      = { bind = "&cpu_0.irq_in" },
        fiq_out_0      = { bind = "&cpu_0.fiq_in" },
        virq_out_0     = { bind = "&cpu_0.virq_in" },
        vfiq_out_0     = { bind = "&cpu_0.vfiq_in" },
    },

    cpu_0 = {
        moduletype   = "cpu_arm_cortexA53",
        args         = { "&qemu_inst" },
        mem          = { bind = "&router.target_socket" },
        rvbar        = 0x80000000,
        has_el3      = true,
        has_el2      = true,
        psci_conduit = "hvc",
        irq_timer_phys_out = { bind = "&gic_0.ppi_in_cpu_0_30" },
        irq_timer_virt_out = { bind = "&gic_0.ppi_in_cpu_0_27" },
        irq_timer_hyp_out  = { bind = "&gic_0.ppi_in_cpu_0_26" },
        irq_timer_sec_out  = { bind = "&gic_0.ppi_in_cpu_0_29" },
    },

    charbackend_stdio_0 = { moduletype = "char_backend_stdio", read_write = true },
    pl011_uart_0 = {
        moduletype     = "Pl011",
        dylib_path     = "uart-pl011",
        target_socket  = { address = 0x09000000, size = 0x1000, bind = "&router.initiator_socket" },
        irq            = { bind = "&gic_0.spi_in_1" },
        backend_socket = { bind = "&charbackend_stdio_0.biflow_socket" },
    },

    -- A53 執行 WFI 而且沒有其他待辦事件時，SystemC kernel 會以為模擬結束而直接返回；
    -- keep_alive 讓 kernel 等待 QEMU 端的 timer 或中斷。
    keep_alive_0 = { moduletype = "keep_alive" },

    load = { moduletype = "loader", initiator_socket = { bind = "&router.target_socket" } },
}
