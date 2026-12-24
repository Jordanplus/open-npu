#!/usr/bin/env python3
"""從既有 qbox build 取出編譯與連結參數，輸出成 CMake set() 指令。只讀取檔案。"""
import json
import pathlib
import shlex
import sys

qbox = pathlib.Path(sys.argv[1]).resolve()
build = qbox / "build"

entry = next((e for e in json.loads((build / "compile_commands.json").read_text())
              if e["file"].endswith("systemc-components/router/src/router.cc")), None)
if entry is None:
    sys.exit("compile_commands.json 裡沒有 router.cc")

args = shlex.split(entry["command"])
opts, i = [], 1
while i < len(args):
    a = args[i]
    if a in ("-o", "-c"):
        i += 2
        continue
    if a == "-isystem":
        opts += ["SHELL:-isystem " + args[i + 1]]
        i += 2
        continue
    if a == "-arch":
        opts += ["SHELL:-arch " + args[i + 1]]
        i += 2
        continue
    if a.startswith("-I"):  # 改用 -isystem，順序不變，只是不顯示 qbox header 自己的警告
        opts.append("SHELL:-isystem " + a[2:])
    elif not a.endswith("_EXPORTS"):
        opts.append(a)
    i += 1

# 模組只需要這些；其餘符號在載入時由 hello-qbox-vp 行程內已載入的函式庫提供
libs = [build / "libqbox.dylib"]
for pattern in ("_deps/report-build/libreporting.dylib", "_deps/fmt-build/libfmt.9.dylib",
                "_deps/systemccci-build/configuration/src/libcci-config.1.0.dylib",
                "_deps/systemclanguage-build/src/libsystemc.3.0.dylib"):
    libs.append(build / pattern)
missing = [str(p) for p in libs if not p.exists()]
if missing:
    sys.exit("qbox build 缺少：" + ", ".join(missing))


def cmake_list(items):
    return " ".join("[==[%s]==]" % s for s in items)


print("set(QBOX_CXX [==[%s]==])" % args[0])
print("set(QBOX_CXX_OPTIONS %s)" % cmake_list(opts))
print("set(QBOX_LINK_LIBS %s)" % cmake_list(map(str, libs)))
