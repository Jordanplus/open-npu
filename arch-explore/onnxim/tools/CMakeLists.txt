# 由 ONNXim 的 CMakeLists.txt（patches/onnxim-0001-*.patch）以 add_subdirectory 引入
add_executable(bw_test bw_test.cc)
target_include_directories(bw_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(bw_test Simulator_lib)
