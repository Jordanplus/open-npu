-- negative test 專用：與 platform.lua 相同，但 NPU 的中斷輸出沒有接到 GIC。
-- 主機韌體等不到中斷，必須回報 TIMEOUT 與 FAIL。
local dir = debug.getinfo(1, "S").source:sub(2):match("(.*/)") or "./"
dofile(dir .. "platform.lua")
platform.coral_npu_0.irq_out = nil
