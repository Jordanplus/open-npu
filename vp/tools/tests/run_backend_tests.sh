#!/bin/bash
# 後端 regression test：用手寫的 RISC-V 程式檢查 libcoral_mpact.dylib 與 npu_run。
# 用法：run_backend_tests.sh [libcoral_mpact.dylib 的路徑]
# 任何一項不符就回傳非 0。
set -u
here="$(cd "$(dirname "$0")" && pwd)"
work="$(cd "$here/../../.." && pwd)/.work/mpact"
lib="${1:-$work/lib/libcoral_mpact.dylib}"
out="$work/tests"
mkdir -p "$out"

gcc_flags=(-march=rv32imf_zve32x_zvl128b_zicsr -mabi=ilp32 -nostdlib
           -nostartfiles -static -Wl,--no-warn-rwx-segments -T "$here/selftest.ld")

clang++ -std=c++17 -O2 -Wall -Wextra -I "$work/include" "$here/../npu_run.cc" \
  -o "$out/npu_run" || { echo "npu_run 編譯失敗"; exit 1; }
clang++ -std=c++17 -O2 -Wall -Wextra -I "$work/include" "$here/backend_api_test.cc" \
  -o "$out/backend_api_test" || { echo "backend_api_test 編譯失敗"; exit 1; }
riscv64-elf-gcc "${gcc_flags[@]}" "$here/selftest.S" -o "$out/selftest.elf" || exit 1
for c in 1 2 3 4 5 6 7 8; do
  riscv64-elf-gcc "${gcc_flags[@]}" -DCASE=$c "$here/negative.S" -o "$out/neg$c.elf" || exit 1
done

# 預期值由 Python 依照運算定義獨立計算，不取自模擬器輸出。
expect="$(python3 -I - <<'PY'
import struct
i8 = lambda v: ((v + 128) & 0xff) - 128
sat = lambda v: max(-128, min(127, v))
a = [i8(7*i - 128) for i in range(100)]
b = [i8(5*i + 3) for i in range(100)]
out = struct.pack('<I', sum(i*i for i in range(1, 101)))
out += struct.pack('<f', 1.5*2.25 + 0.125)
out += struct.pack('<i', sum(x*y for x, y in zip(a, b)))
out += struct.pack('<I', 16)
# vsadd.vx 100 -> vwadd.vv -> vnclip.wi 右移 1，rnu 捨入
out += bytes((sat((sat(x + 100) + x + 1) >> 1)) & 0xff for x in a[:16])
print(out.hex())
PY
)"

pass=0; fail=0
# check <名稱> <預期 exit code> <輸出必須包含的字串> <npu_run 參數...>
check() {
  local name="$1" want_rc="$2" want_text="$3"; shift 3
  local log="$out/$name.log" rc
  "$out/npu_run" --lib "$lib" --timeout-s 30 "$@" >"$log" 2>&1
  rc=$?
  if [ "$rc" = "$want_rc" ] && grep -qF -- "$want_text" "$log"; then
    echo "PASS  ${name}（exit ${rc}）"; pass=$((pass+1))
  else
    echo "FAIL  ${name}：exit ${rc}，預期 ${want_rc} 並包含「${want_text}」；log：${log}"
    sed 's/^/      /' "$log"; fail=$((fail+1))
  fi
}

check selftest            0 "比對 result：PASS" --check-range --dump result --expect "result=$expect" "$out/selftest.elf"
# 植入錯誤：把 vec_a 的第一個 byte 改掉，checker 必須回報不符。
printf '\x55' > "$out/one_byte.bin"
check checker_detects     5 "比對 result：FAIL" --write "vec_a=$out/one_byte.bin" --expect "result=$expect" "$out/selftest.elf"
check illegal_instruction 2 "結果：FAULT halted=1 fault=1" "$out/neg1.elf"
check ebreak              2 "結果：FAULT halted=1 fault=1" "$out/neg2.elf"
check endless_loop_limit  3 "結果：LIMIT" --max-instr 1000000 "$out/neg3.elf"
check wfi_not_halted      4 "結果：WFI" "$out/neg4.elf"
check out_of_range        6 "記憶體範圍檢查：FAIL，共 2 次" --check-range --expect seen=78563412 "$out/neg5.elf"
check itcm_store          6 "記憶體範圍檢查：FAIL，共 1 次" --check-range --expect seen=78563412 "$out/neg8.elf"

"$out/backend_api_test" "$lib" >"$out/backend_api_test.log" 2>&1
if [ $? = 0 ]; then
  echo "PASS  backend_api_test"; pass=$((pass+1))
else
  echo "FAIL  backend_api_test"; cat "$out/backend_api_test.log"; fail=$((fail+1))
fi

echo "合計：PASS ${pass}，FAIL ${fail}"
[ "$fail" = 0 ]
