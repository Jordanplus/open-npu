# coral_npu 模組與 stub 後端：在 qbox 原始碼樹之外編譯，連結既有的 qbox build（只讀不寫）。
#
#   cmake -G Ninja -S vp/qbox-module -B <build 目錄> -DQBOX_DIR=<qbox 路徑>
#   cmake --build <build 目錄>
#
# 編譯參數不自己猜：從 qbox build 的 compile_commands.json 取出 router 模組實際用的
# compiler、define、include path 與 flags，確保 SystemC 版本與 ABI 相同。
cmake_minimum_required(VERSION 3.20)

set(QBOX_DIR "" CACHE PATH "qbox 原始碼目錄（內含 build/）")
set(CORAL_SIM_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../.work/mpact/include" CACHE PATH
    "正式後端的 header 目錄，用來檢查介面是否與本目錄的副本一致")
if(NOT EXISTS "${QBOX_DIR}/build/compile_commands.json")
    message(FATAL_ERROR "找不到 ${QBOX_DIR}/build/compile_commands.json，請用 -DQBOX_DIR 指定已編譯的 qbox")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/qbox_flags.py ${QBOX_DIR}
    OUTPUT_VARIABLE QBOX_FLAGS_CMAKE RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "無法從 qbox build 取得編譯參數")
endif()
cmake_language(EVAL CODE "${QBOX_FLAGS_CMAKE}")

set(CMAKE_CXX_COMPILER ${QBOX_CXX})
project(coral_npu_vp CXX)

# header 副本與正式後端交付的 header 必須是同一個 class 定義
set(delivered "${CORAL_SIM_INCLUDE_DIR}/coralnpu_simulator.h")
if(EXISTS "${delivered}")
    file(READ "${delivered}" a)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/include/coralnpu_simulator.h" b)
    string(FIND "${b}" "${a}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "後端 header 與 include/coralnpu_simulator.h 不同，ABI 可能不相容：${delivered}")
    endif()
    message(STATUS "後端 header 檢查 PASS：${delivered}")
else()
    message(WARNING "尚未找到正式後端 header（${delivered}），略過介面一致性檢查")
endif()

set(CORAL_NPU_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/coral_npu.cc" CACHE FILEPATH "模組原始檔；regression 植入錯誤時改指向修改過的副本")
add_library(coral_npu SHARED ${CORAL_NPU_SRC})
target_compile_options(coral_npu PRIVATE ${QBOX_CXX_OPTIONS} -Wall -Wextra -Wno-unused-variable)
target_include_directories(coral_npu PRIVATE include)
target_link_libraries(coral_npu PRIVATE ${QBOX_LINK_LIBS})
target_link_options(coral_npu PRIVATE -undefined dynamic_lookup)

# 只供測試模組使用，不是 NPU 模擬器
add_library(coral_stub SHARED stub/stub_backend.cc)
target_compile_options(coral_stub PRIVATE -std=gnu++17 -O2 -Wall -Wextra)
target_include_directories(coral_stub PRIVATE include)

set_target_properties(coral_npu PROPERTIES PREFIX "" SUFFIX ".dylib")
set_target_properties(coral_stub PROPERTIES PREFIX "lib" SUFFIX ".dylib")
