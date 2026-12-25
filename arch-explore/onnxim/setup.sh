#!/usr/bin/env bash
# 下載固定版本的 ONNXim 與相依套件、套用 patches、用 Apple clang 原生編譯（macOS arm64），再建 Python venv。
# 可重複執行。只寫入 ${WORK}（預設 .work/onnxim）；不用 sudo、brew、conan，也不用 VM。約 2～4 分鐘。
# 前置條件：Xcode CLT、cmake、ninja、uv。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${AE_ONNXIM_WORK:-$(cd "$HERE/../.." && pwd)/.work/onnxim}"
mkdir -p "$WORK"/{deps/dl,deps/include/nlohmann,logs,home}
WORK="$(cd "$WORK" && pwd)"
SRC="$WORK/ONNXim"; DEPS="$WORK/deps"
step() { echo "== $*"; }

step "1/5 ONNXim 與四個 submodule（torch2timeloop 用不到，不下載）"
ONNXIM_SHA=8599bee46b311fb267ac34b0677ad7db3d8a8ccd
[ -d "$SRC/.git" ] || git clone -q https://github.com/PSAL-POSTECH/ONNXim.git "$SRC"
[ "$(git -C "$SRC" rev-parse HEAD)" = "$ONNXIM_SHA" ] || git -C "$SRC" checkout -q "$ONNXIM_SHA"
check() { [ "$(git -C "$SRC/extern/$1" rev-parse HEAD 2>/dev/null)" = "$2" ]; }
subs() {
  check booksim    1d69c9d9db190d130087471b373d12ed4605bf6e &&
  check onnx       f7ee1ac60d06abe8e26c9b6bbe1e3db5286b614b &&
  check protobuf   0dab03ba7bc438d7ba3eac2b2c1eb39ed520f928 &&
  check ramulator2 0d063011281a112da29e67cbd708308dd05e7e64
}
subs || git -C "$SRC" submodule update --init --depth 1 extern/booksim extern/onnx extern/protobuf extern/ramulator2 >"$WORK/logs/submodules.log" 2>&1
subs || { echo "錯誤：submodule commit 不符" >&2; exit 1; }

step "2/5 相依套件（版本照 ONNXim 的 conanfile.txt；spdlog、yaml-cpp、argparse 由 ramulator2 的 CMake 在第 4 步依 git tag 下載）"
get() { # <檔名> <SHA-256> <URL>
  [ -f "$DEPS/dl/$1" ] || curl -fsSL "$3" -o "$DEPS/dl/$1"
  echo "$2  $DEPS/dl/$1" | shasum -a 256 -c - >/dev/null || { echo "錯誤：$1 的 SHA-256 不符" >&2; exit 1; }
}
get boost.tar.gz 273f1be93238a068aba4f9735a4a2b003019af067b9c183ed227780b8f36062c https://archives.boost.io/release/1.79.0/source/boost_1_79_0.tar.gz
get json.hpp 665fa14b8af3837966949e8eb0052d583e2ac105d3438baba9951785512cf921 https://github.com/nlohmann/json/releases/download/v3.11.2/json.hpp
get robin_hood.h 96d1da494c0cafd7f83d4531ab517b0d043f0fe9328a9a89e6c096f1cf8f23cf https://raw.githubusercontent.com/martinus/robin-hood-hashing/3.11.5/src/include/robin_hood.h
[ -d "$DEPS/boost_1_79_0/libs/program_options/src" ] ||
  tar xzf "$DEPS/dl/boost.tar.gz" -C "$DEPS" boost_1_79_0/boost boost_1_79_0/libs/program_options/src
put() { cmp -s "$1" "$2" || cp "$1" "$2"; }   # 內容相同就不動，避免重新編譯
put "$DEPS/dl/json.hpp" "$DEPS/include/nlohmann/json.hpp"; put "$DEPS/dl/robin_hood.h" "$DEPS/include/robin_hood.h"

step "3/5 patches"
# 原始碼只由上游 commit 加上這些 patch 決定。內容和上次套用後不同時（patch 更新過，或實驗中斷沒有還原），還原成上游再依序套用
apply() { # <repo> <名稱> <patch...>
  local repo="$1" stamp="$WORK/patched-$2.sha"; shift 2
  state() { { git -C "$repo" diff --ignore-submodules; cat "$@"; } | shasum -a 256; }
  if [ "$(state "$@")" != "$(cat "$stamp" 2>/dev/null)" ]; then
    git -C "$repo" checkout -q -- .
    for p in "$@"; do git -C "$repo" apply "$p"; done
    state "$@" >"$stamp"
  fi
}
apply "$SRC" ONNXim "$HERE"/patches/onnxim-000[1-9]-*.patch
apply "$SRC/extern/booksim" booksim "$HERE/patches/booksim-0001-clang.patch"
apply "$SRC/extern/ramulator2" ramulator2 "$HERE/patches/ramulator2-0001-clang.patch"

step "4/5 編譯（ONNXim 把 build 目錄寫死為 ONNXim/build）"
mkdir -p "$SRC/build"
put "$HERE/cmake/conanbuildinfo.cmake" "$SRC/build/conanbuildinfo.cmake"
# CMAKE_CXX_FLAGS_RELEASE 不加 -DNDEBUG，保留 ONNXim 的 assert，讓不合理的設定直接停止
# _LIBCPP_ENABLE_...：boost 1.79 用到 C++17 移除的 std::unary_function；FMT_CONSTEVAL=：spdlog 1.11 內附的 fmt 與新版 clang 不合
cmake -S "$SRC" -B "$SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE=-O3 \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_C_COMPILER=/usr/bin/clang \
  -DCMAKE_CXX_FLAGS="-D_LIBCPP_ENABLE_CXX17_REMOVED_UNARY_BINARY_FUNCTION -DFMT_CONSTEVAL= -Wno-register" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -Dprotobuf_BUILD_TESTS=OFF \
  -DOPEN_NPU_DEPS="$DEPS" -DOPEN_NPU_TOOLS_DIR="$HERE/tools" >"$WORK/logs/cmake.log" 2>&1 || { tail -30 "$WORK/logs/cmake.log"; exit 1; }
cmake --build "$SRC/build" -j "${JOBS:-4}" --target Simulator bw_test >"$WORK/logs/build.log" 2>&1 || { grep -m 20 "error:" "$WORK/logs/build.log"; exit 1; }
for p in yaml-cpp=0579ae3d976091d7d664aa9d2527e0d0cff25763 argparse=997da9255618311d1fcb0135ce86022729d1f1cb spdlog=ad0e89cbfb4d0c1ce4d097e134eb7be67baebb36; do
  [ "$(git -C "$SRC/build/ext/${p%%=*}" rev-parse HEAD)" = "${p#*=}" ] || { echo "錯誤：${p%%=*} 的 commit 不符" >&2; exit 1; }
done

step "5/5 Python venv（只用來寫 ONNX 檔）"
if ! "$WORK/venv/bin/python" -c 'import onnx' 2>/dev/null; then
  export UV_CACHE_DIR="$WORK/uv-cache"
  uv venv -q --python 3.13 "$WORK/venv"
  uv pip install -q --python "$WORK/venv/bin/python" --only-binary :all: -r "$HERE/requirements.lock.txt"
fi
echo "完成：$SRC/build/bin/Simulator、bw_test"
