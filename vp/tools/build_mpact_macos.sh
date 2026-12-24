#!/bin/bash
# 在 macOS arm64 上建置 Coral NPU 的 MPACT 後端：libcoral_mpact.dylib
#
# 用法：build_mpact_macos.sh [工作目錄]   （預設 <repo>/.work/mpact）
# 產出：<工作目錄>/lib/libcoral_mpact.dylib、<工作目錄>/include/coralnpu_simulator.h
# 需要：Xcode Command Line Tools、git、curl、網路。Bazel 與 Java 都下載到工作目錄，不安裝到系統。
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
patches="$here/../patches"
work="${1:-$here/../../.work/mpact}"
mkdir -p "$work"/{bin,dl,jre,lib,include/sim/hw_sim,log}
work="$(cd "$work" && pwd)"

# coralnpu 與它在 rules/repo_defs.bzl 指定的 coralnpu-mpact 版本，兩者要一起更新。
CORALNPU_COMMIT=4fbfcb1f989645206d99d3b6af012f85695eeab7
MPACT_COMMIT=c78da7a8511dd2e1578673a548fbe6ab40558e4a
BAZEL_URL=https://github.com/bazelbuild/bazel/releases/download/8.6.0/bazel-8.6.0-darwin-arm64
BAZEL_SHA=948a7186641f601c83344b63b88bc6943025585f2bb7f407e19cface5fe4aa3b
JRE_URL='https://api.adoptium.net/v3/binary/version/jdk-21.0.13.1%2B2/mac/aarch64/jre/hotspot/normal/eclipse'
JRE_SHA=848feb1906c7de79de4f8391636042193fbd46eff86e26299506c4656f62c260

fetch() {  # fetch <網址> <sha256> <檔案>
  if ! echo "$2  $3" | shasum -a 256 -c - >/dev/null 2>&1; then
    curl -fsSL -o "$3" "$1"
    echo "$2  $3" | shasum -a 256 -c - >/dev/null || { echo "SHA-256 不符：$3"; exit 1; }
  fi
}

checkout() {  # checkout <repo> <commit> <目錄>
  if [ ! -d "$3/.git" ]; then
    git init -q "$3"
    git -C "$3" remote add origin "$1"
  fi
  git -C "$3" cat-file -e "$2^{commit}" 2>/dev/null || git -C "$3" fetch -q --depth 1 origin "$2"
  git -C "$3" checkout -q -f "$2"
  git -C "$3" clean -fdq
}

echo "[1/4] 下載 Bazel 8.6.0 與 JRE 21（ANTLR 需要）"
fetch "$BAZEL_URL" "$BAZEL_SHA" "$work/bin/bazel"
chmod +x "$work/bin/bazel"
fetch "$JRE_URL" "$JRE_SHA" "$work/dl/jre.tgz"
[ -x "$work/jre/Contents/Home/bin/java" ] || tar -xzf "$work/dl/jre.tgz" -C "$work/jre" --strip-components=1

echo "[2/4] 取得原始碼並套用 patch"
checkout https://github.com/google-coral/coralnpu.git "$CORALNPU_COMMIT" "$work/coralnpu"
checkout https://github.com/google-coral/coralnpu-mpact.git "$MPACT_COMMIT" "$work/src"
for p in "$work"/coralnpu/third_party/coralnpu_mpact/*.patch; do
  # 0010 的 hunk 標頭有誤，git apply 不接受；它只改 sim/cosim（DPI），本 dylib 用不到。
  case "$p" in */0010-*) echo "  略過 $(basename "$p")（只影響 sim/cosim）"; continue;; esac
  git -C "$work/src" apply "$p"
done
for p in "$patches"/mpact-*.patch; do git -C "$work/src" apply "$p"; done

echo "[3/4] Bazel 建置（6 jobs），log：$work/log/build.log"
path="$work/jre/Contents/Home/bin:/usr/bin:/bin:/usr/sbin:/sbin"
cd "$work/src"
bazel=("$work/bin/bazel" --output_user_root="$work/bazel-root" --max_idle_secs=60)
"${bazel[@]}" build -c opt --jobs=6 --verbose_failures \
  --override_repository=coralnpu_hw="$work/coralnpu" \
  --repository_cache="$work/repo-cache" \
  --action_env=PATH="$path" --host_action_env=PATH="$path" \
  --macos_minimum_os=15.0 --host_macos_minimum_os=15.0 \
  //sim/hw_sim:libcoral_mpact.dylib >"$work/log/build.log" 2>&1 \
  || { tail -40 "$work/log/build.log"; echo "建置失敗"; exit 1; }

echo "[4/4] 安裝並檢查匯出符號"
install -m 755 bazel-bin/sim/hw_sim/libcoral_mpact.dylib "$work/lib/libcoral_mpact.dylib.new"
exported="$(nm -gUj "$work/lib/libcoral_mpact.dylib.new")"
[ "$exported" = "_coralnpu_simulator_mpact_create" ] || { echo "匯出符號不符：$exported"; exit 1; }
# 用 mv 換檔，不影響正在使用舊檔的行程。
mv "$work/lib/libcoral_mpact.dylib.new" "$work/lib/libcoral_mpact.dylib"
cp sim/hw_sim/coralnpu_simulator.h "$work/include/"
cp sim/hw_sim/coralnpu_simulator.h "$work/include/sim/hw_sim/"
echo "完成：$work/lib/libcoral_mpact.dylib（只匯出 ${exported}）"
