-- 最小冒煙平台：A53 + GICv3 + PL011 + DDR，沒有 NPU，只用 qbox 原有的模組
local dir = debug.getinfo(1, "S").source:sub(2):match("(.*/)") or "./"
dofile(dir .. "base.lua")
platform.load[1] = { elf_file = os.getenv("VP_HELLO_ELF") or error("請設定 VP_HELLO_ELF") }
