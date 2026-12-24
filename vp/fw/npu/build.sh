#!/bin/bash
# 一個指令重建 Coral NPU 端的所有產物：
#   npu_resnet8.elf、itcm.bin、dtcm.bin、npu_symbols.h、影像包與 golden reference。
#
# 用法：
#   ./build.sh                     全部重建 (第一次會下載工具與原始碼，需要數 GB 磁碟空間)
#   ./build.sh --fw-only           只重建 ELF、flat image 與 header
#   CONV_KERNEL=ref ./build.sh --fw-only   換 CONV_2D kernel (見下)
#   OUT=/some/dir ./build.sh ...   改變輸出目錄 (預設 <repo>/.work/npu_fw)
#
# CONV_KERNEL：
#   rvv       本目錄的 conv_rvv.cc，以 RVV 指令實作，結果與 reference kernel 逐位元相同 (預設)
#   coralnpu  google-coral/coralnpu 的 sw/opt/litert-micro/conv.cc；它的 RVV 路徑只支援
#             4x4 filter，ResNet-8 的 3x3 與 1x1 filter 都會退回 reference kernel
#   ref       TFLite Micro 的 reference kernel
#
# 所有下載、工具與產物都放在 <repo>/.work/npu_fw，不會安裝任何東西到系統。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
WORK="$ROOT/.work/npu_fw"
OUT="${OUT:-$WORK}"
CONV_KERNEL="${CONV_KERNEL:-rvv}"
JOBS="${JOBS:-6}"
ARENA_KB="${ARENA_KB:-128}"
STACK_BYTES=32768
FW_ONLY=0
for a in "$@"; do
  case "$a" in
    --fw-only) FW_ONLY=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "不認得的參數：$a" >&2; exit 2 ;;
  esac
done
case "$CONV_KERNEL" in rvv|coralnpu|ref) ;; *) echo "CONV_KERNEL 只能是 rvv、coralnpu 或 ref" >&2; exit 2 ;; esac

CORALNPU_REV=4fbfcb1f989645206d99d3b6af012f85695eeab7
MLTINY_REV=4addd0fa08d216e20637637874e084895f289da4
TFLM_REV=b75c6ff4e2270047f2b48fa01f833c8101c31f43      # 與 coralnpu rules/repo_defs.bzl 相同
GEMMLOWP_REV=fda83bdc38b118cc6b56753bd540caa49e570745  # 同上
RUY_REV=54774a7a2cf85963777289193629d4bd42de4a59       # 同上
FLATBUFFERS_VER=23.5.26                                # 同上
GCC_VER=15.2.0-1
TF_VER=2.22.1

SRC="$WORK/src"; DL="$WORK/dl"; LOG="$WORK/log"
CORALNPU="$SRC/coralnpu"
TFLM="$SRC/tflite-micro-$TFLM_REV"
CROSS="$WORK/toolchain/bin/riscv-none-elf-"
MODEL="$WORK/resnet8_int8.tflite"
mkdir -p "$SRC" "$DL" "$LOG" "$OUT"

# fetch <檔名> <URL> <sha256>：下載並核對 checksum，已存在且正確就略過
fetch() {
  local f="$DL/$1"
  if [ -f "$f" ] && echo "$3  $f" | shasum -a 256 -c --status; then return; fi
  echo "下載 $1"
  curl -fsSL --retry 3 -o "$f.part" "$2"
  echo "$3  $f.part" | shasum -a 256 -c --status || { echo "checksum 不符：$1" >&2; exit 1; }
  mv "$f.part" "$f"
}

echo "== 1. 工具與原始碼"
fetch xpack-gcc.tar.gz "https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/download/v$GCC_VER/xpack-riscv-none-elf-gcc-$GCC_VER-darwin-arm64.tar.gz" \
  6588e8351455fad8aca37551f0e5a5543f3346bfa9a837cf03cbd3bdd4989f8f
fetch tflm.zip "https://github.com/tensorflow/tflite-micro/archive/$TFLM_REV.zip" \
  ac3e675b71c55529a32d19a8cf0912413c1d1b9a551512e2665883a1666fb0ba
fetch flatbuffers.tgz "https://github.com/google/flatbuffers/archive/v$FLATBUFFERS_VER.tar.gz" \
  1cce06b17cddd896b6d73cc047e36a254fb8df4d7ea18a46acf16c4c0cd3f3f3
fetch gemmlowp.zip "https://github.com/google/gemmlowp/archive/$GEMMLOWP_REV.zip" \
  43146e6f56cb5218a8caaab6b5d1601a083f1f31c06ff474a4378a7d35be9cfb
fetch ruy.zip "https://github.com/google/ruy/archive/$RUY_REV.zip" \
  da5ec0cc07472bdb21589b0b51c8f3d7f75d2ed6230b794912adf213838d289a
# 已訓練的 int8 模型 (mlcommons/tiny, Apache-2.0)
fetch pretrainedResnet_quant.tflite "https://raw.githubusercontent.com/mlcommons/tiny/$MLTINY_REV/benchmark/training/image_classification/trained_models/pretrainedResnet_quant.tflite" \
  3c002613d1b2475eb51dd78dfb85a546c8ae658dee71cf6ade43b022fe205415
cp "$DL/pretrainedResnet_quant.tflite" "$MODEL"

[ -x "${CROSS}gcc" ] || { mkdir -p "$WORK/toolchain"; tar xzf "$DL/xpack-gcc.tar.gz" -C "$WORK/toolchain" --strip-components=1; }
[ -d "$TFLM" ] || unzip -q "$DL/tflm.zip" -d "$SRC"
[ -d "$SRC/gemmlowp-$GEMMLOWP_REV" ] || unzip -q "$DL/gemmlowp.zip" -d "$SRC"
[ -d "$SRC/ruy-$RUY_REV" ] || unzip -q "$DL/ruy.zip" -d "$SRC"
[ -d "$SRC/flatbuffers-$FLATBUFFERS_VER" ] || tar xzf "$DL/flatbuffers.tgz" -C "$SRC"
if [ ! -d "$CORALNPU/.git" ]; then
  git init -q "$CORALNPU"
  git -C "$CORALNPU" fetch -q --depth 1 https://github.com/google-coral/coralnpu.git "$CORALNPU_REV"
  git -C "$CORALNPU" checkout -q FETCH_HEAD
fi
[ "$(git -C "$CORALNPU" rev-parse HEAD)" = "$CORALNPU_REV" ] || { echo "coralnpu 版本不是 $CORALNPU_REV" >&2; exit 1; }

echo "== 2. 編譯 (CONV_KERNEL=$CONV_KERNEL)"
OBJ="$OUT/obj-$CONV_KERNEL"
rm -rf "$OBJ"; mkdir -p "$OBJ"
# ISA 與 ABI 同 coralnpu toolchain/cc_toolchain_config.bzl，去掉用不到的 bfloat16 擴充
ARCH="-march=rv32imf_zve32f_zicsr_zifencei_zbb -mabi=ilp32 -mcmodel=medany"
INCLUDES="-I$HERE -I$CORALNPU -I$TFLM -I$SRC/flatbuffers-$FLATBUFFERS_VER/include
  -I$SRC/gemmlowp-$GEMMLOWP_REV -I$SRC/ruy-$RUY_REV"
CXXFLAGS="$ARCH -O3 -ffunction-sections -fdata-sections -fno-exceptions -DNDEBUG
  -DSKIP_HTIF_SYMBOLS -DTF_LITE_STATIC_MEMORY -DTF_LITE_STRIP_ERROR_STRINGS -DFLATBUFFERS_LOCALE_INDEPENDENT=0
  $INCLUDES"
KDEF="-DNPU_ARENA_KB=$ARENA_KB"
OWN="$HERE/npu_resnet8.cc $HERE/model.S"
case "$CONV_KERNEL" in
  rvv)      KDEF="$KDEF -DCONV_KERNEL_RVV";      OWN="$OWN $HERE/conv_rvv.cc" ;;
  coralnpu) KDEF="$KDEF -DCONV_KERNEL_CORALNPU"; OWN="$OWN $CORALNPU/sw/opt/litert-micro/conv.cc" ;;
esac

T="$TFLM/tensorflow"
SRCS="$OWN
$(ls "$CORALNPU"/toolchain/crt/{coralnpu_exceptions.cc,coralnpu_gloss.cc,coralnpu_start.S,crt.S,cxx_guards.cc})
$T/compiler/mlir/lite/schema/schema_utils.cc $T/compiler/mlir/lite/core/api/error_reporter.cc
$(ls "$T"/lite/core/api/{flatbuffer_conversions,tensor_utils}.cc "$T/lite/core/c/common.cc" "$T/lite/kernels/kernel_util.cc")
$(ls "$T"/lite/kernels/internal/{common,portable_tensor_utils,quantization_util,runtime_shape,tensor_ctypes}.cc)
$(ls "$T"/lite/micro/*.cc "$T"/lite/micro/{arena_allocator,memory_planner,tflite_bridge}/*.cc | grep -v -e _test -e /fake_ -e /mock_ -e /recording_ -e hexdump -e test_helper)
$(ls "$T"/lite/micro/kernels/{conv,conv_common,add,add_common,pooling,pooling_common,reshape,reshape_common,fully_connected,fully_connected_common,softmax,softmax_common,kernel_util,micro_tensor_utils}.cc)"

export ROOT CXX="${CROSS}g++" CXXFLAGS KDEF MODEL OBJ
compile_one() {
  # 目的檔名加上相對路徑的 cksum，避免不同目錄的同名檔互相覆蓋；
  # 用相對路徑，連結順序才不會隨 repo 位置改變
  local o="$OBJ/$(basename "$1").$(echo "${1#"$ROOT"/}" | cksum | cut -d' ' -f1).o" std="-std=gnu++17 -fno-rtti"
  case "$1" in *.S) std="" ;; esac
  "$CXX" $CXXFLAGS $KDEF "-DMODEL_PATH=\"$MODEL\"" $std -c "$1" -o "$o"
}
export -f compile_one
echo $SRCS | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c 'compile_one "$1"' _ {}

echo "== 3. 連結"
# linker script 由 coralnpu 的 template 產生：highmem 配置，ITCM/DTCM 各 1 MB
gen_ld() {  # $1=輸出 $2=ITCM 起點 $3=DTCM 起點
  sed -e 's/@@ITCM_LENGTH@@/1024/; s/@@DTCM_LENGTH@@/1024/' \
      -e "s/ORIGIN = 0x00000000/ORIGIN = $2/; s/@@DTCM_ORIGIN@@/$3/" \
      -e "s/@@STACK_SIZE@@/$STACK_BYTES/; s/@@HEAP_LOCATION@@/DTCM/" \
      -e 's/@@HEAP_SIZE_SPEC@@/. = ORIGIN(DTCM) + LENGTH(DTCM) - STACK_SIZE;/; s/@@STACK_START_SPEC@@//' \
      "$CORALNPU/toolchain/coralnpu_tcm.ld.tpl" > "$1"
  ! grep -q '@@' "$1" || { echo "linker template 有未取代的欄位" >&2; exit 1; }
}
link() {  # $1=ELF $2=linker script，其餘為額外目的檔
  local elf="$1" ld="$2"; shift 2
  "$CXX" $ARCH -nostartfiles --specs=nano.specs -Wl,--gc-sections -Wl,--no-warn-rwx-segments \
    -Wl,-T,"$ld" -Wl,-Map,"${elf%.elf}.map" "$@" "$OBJ"/*.o -lm -o "$elf"
}
gen_ld "$OBJ/npu_tcm.ld" 0x00000000 0x00100000
link "$OUT/npu_resnet8.elf" "$OBJ/npu_tcm.ld"

echo "== 4. flat image 與 header"
python3 -I "$HERE/make_images.py" "$OUT/npu_resnet8.elf" "$OUT" "$CONV_KERNEL"

if [ "${QEMU_CHECK_ELF:-0}" = 1 ]; then
  # 只供 qemu_check/run.py 使用：同一批目的檔，改連結到 QEMU virt 的 RAM 位址
  "$CXX" $CXXFLAGS -std=gnu++17 -fno-rtti -c "$HERE/qemu_check/shim.cc" -o "$OBJ/shim.qemu"
  gen_ld "$OBJ/qemu_virt.ld" 0x80000000 0x80100000
  sed -i '' '/DDR(rw)/s/0x80000000/0x90000000/' "$OBJ/qemu_virt.ld"
  link "$OUT/npu_resnet8_qemu.elf" "$OBJ/qemu_virt.ld" "$OBJ/shim.qemu"
fi

if [ "$FW_ONLY" = 0 ]; then
  echo "== 5. 影像包與 golden reference"
  fetch cifar-10-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
    c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd
  if [ ! -x "$WORK/venv/bin/python" ] || ! "$WORK/venv/bin/python" -I -c "import importlib.metadata as m; assert m.version('tensorflow')=='$TF_VER'" 2>/dev/null; then
    # TensorFlow 2.22 沒有 Python 3.14 以上的 wheel
    PY="${PYTHON:-$(command -v python3.13 || command -v python3.12 || command -v python3.11)}"
    "$PY" -m venv "$WORK/venv"
    "$WORK/venv/bin/pip" --disable-pip-version-check --cache-dir "$WORK/pipcache" install -q "tensorflow==$TF_VER"
  fi
  # host 版 TFLite Micro reference kernel (原因見 host_ref.cc)
  HOST_SRCS="$(echo $SRCS | tr ' ' '\n' | grep "^$TFLM/")"
  # shellcheck disable=SC2086
  clang++ -std=c++17 -O2 -w -DNDEBUG -DTF_LITE_STATIC_MEMORY -DTF_LITE_STRIP_ERROR_STRINGS $INCLUDES \
    "$HERE/host_ref.cc" $HOST_SRCS -o "$OUT/host_ref"
  "$WORK/venv/bin/python" -I "$HERE/make_golden.py" --host-ref "$OUT/host_ref" --model "$MODEL" \
    --cifar "$DL/cifar-10-binary.tar.gz" --out "$OUT"
fi
echo "完成，產物在 $OUT"
