# 取代 conan 產生的 conanbuildinfo.cmake，讓 ONNXim 不需要 conan 就能編譯。
# setup.sh 會把它複製到 ONNXim/build/。ONNXim 的 CMakeLists.txt 只用到 conan_basic_setup() 與 CONAN_LIBS。
# OPEN_NPU_DEPS：setup.sh 下載的四個相依套件（版本與 ONNXim 的 conanfile.txt 相同）。
if(NOT OPEN_NPU_DEPS)
  message(FATAL_ERROR "請用 -DOPEN_NPU_DEPS=<相依套件目錄> 指定位置")
endif()

macro(conan_basic_setup)
  include_directories(SYSTEM ${OPEN_NPU_DEPS}/include ${OPEN_NPU_DEPS}/boost_1_79_0)

  # boost 只有 program_options 需要編譯，其他用到的都是 header
  file(GLOB _po_src ${OPEN_NPU_DEPS}/boost_1_79_0/libs/program_options/src/*.cpp)
  list(FILTER _po_src EXCLUDE REGEX "winmain")
  add_library(boost_program_options STATIC ${_po_src})
  target_compile_features(boost_program_options PRIVATE cxx_std_17)
  set(CONAN_LIBS boost_program_options)

  # libc++ 已內含 std::filesystem，沒有獨立的 stdc++fs；給一個空的 target 讓上游的連結指令照常運作
  if(APPLE)
    add_library(stdc++fs INTERFACE)
  endif()
endmacro()
