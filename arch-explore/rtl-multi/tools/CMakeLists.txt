# 由 ONNXim 的 CMakeLists.txt 以 OPEN_NPU_TOOLS_DIR 引入（onnxim_rtl.py build 設定）；原本的 bw_test 也要留著
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../onnxim/tools onnxim-tools)
add_executable(mem_replay mem_replay.cc)
target_include_directories(mem_replay PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mem_replay Simulator_lib)
