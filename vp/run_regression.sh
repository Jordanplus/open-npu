#!/bin/bash
# 整個平台的 regression test（正式 MPACT 後端）。約 1.5 分鐘；--full 另加兩組元件測試，約 1.5～2.5 分鐘。
#
# 用法：run_regression.sh [--full]
#
# 項目：
#   pack                兩個影像包的正確類別與像素與 CIFAR-10 原始檔相同
#   neg_pack            negative test：影像包改一個正確類別、改一個像素，上一項的檢查必須 FAIL
#   reg_test            暫存器、存取錯誤、重置順序、中斷線
#   images_100          100 張影像，每張 10 個輸出 byte 全部與 golden 比對，而且剛好答對 88 張
#   tcm_range           NPU 程式只讀取 ITCM/DTCM、只寫入 DTCM（直接執行，不經過 QEMU）
#   neg_weight          negative test：改壞一個權重 byte，checker 必須 FAIL
#   neg_no_irq          negative test：中斷沒有接到 GIC，韌體必須回報 TIMEOUT 與 FAIL
#   no_irq_control      上一項的對照：同一份韌體與影像、中斷有接，必須 PASS
#   neg_fault           negative test：NPU 程式執行到非法指令，必須回報 FAULT 與 FAIL
#   neg_stub            negative test：換成 STUB 後端，checker 必須 FAIL
#   neg_silent          negative test：韌體沒有任何輸出，必須 FAIL
#   neg_checker         對正常的 log 植入錯誤（改 1 LSB、少一張、空檔、類別名稱、score、正確類別），
#                       checker 必須 FAIL
#   backend, module     （--full）後端單獨測試、TLM 模組以 STUB 後端做的測試與 bug injection
#
# log 與每項的檔案在 .work/logs/regression_<時間>/。
# 結束碼：0 = 每一項都符合預期；1 = 有任何一項不符，或有項目沒有執行到。
set -uo pipefail
vp=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$vp/.." && pwd)
work=$root/.work
cases="pack neg_pack reg_test images_100 tcm_range neg_weight neg_no_irq no_irq_control neg_fault neg_stub neg_silent neg_checker"
case "${1:-}" in
    "") ;;
    --full) cases="$cases backend module" ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "不認得的參數：$1" >&2; exit 2 ;;
esac

"$vp/tools/build_missing.sh" || { echo "REGRESSION: FAIL（編譯失敗）"; exit 1; }
out=$work/logs/regression_$(date +%Y%m%d_%H%M%S)
mkdir -p "$out" || exit 1
npu=$work/npu_fw
backend=$work/mpact/lib/libcoral_mpact.dylib
stub=$work/qbox_side/build/libcoral_stub.dylib
fw=$out/fw
"$vp/fw/host/build.sh" "$fw" "$npu" >"$out/build.log" 2>&1 &&
    "$vp/fw/host/build.sh" "$out/fw_short" "$npu" -DNPU_TIMEOUT_MS=20000 >>"$out/build.log" 2>&1 ||
    { cat "$out/build.log"; echo "REGRESSION: FAIL（主機韌體編譯失敗）"; exit 1; }

result() {  # result <項目> <0=符合預期> <說明>
    local v=FAIL; [ "$2" = 0 ] && v=PASS
    echo "$v $1" >>"$out/results"
    printf '%-4s %-15s %s\n' "$v" "$1" "$3"
}
# 執行模擬；所有 run.sh 的輸出進 <名稱>.console，UART 與模組訊息進 <名稱>.log；結束碼放 RC
sim() {
    local name=$1; shift
    "$vp/platform/run.sh" -l "$out/$name.log" "$@" >"$out/$name.console" 2>&1
    RC=$?
}
# checker；輸出進 <名稱>.check，結束碼放 CRC
check() {
    local name=$1 log=$2 pack=$3 golden=$4; shift 4
    python3 -I "$vp/tools/demo_log.py" check "$log" --pack "$pack" --golden "$golden" --backend "$backend" "$@" \
        >"$out/$name.check" 2>&1
    CRC=$?
}
has() { grep -qaF -- "$2" "$1"; }
reasons() { grep -c '^FAIL 原因' "$1"; }
first_image() { python3 -I - "$npu" "$1" <<'PY'
import pathlib, struct, sys
npu, out = map(pathlib.Path, sys.argv[1:])
(out / "images_1.bin").write_bytes(struct.pack("<I", 1) + (npu / "images_10.bin").read_bytes()[4:4 + 3076])
(out / "golden_1.bin").write_bytes((npu / "golden_tflm_10.bin").read_bytes()[:10])
PY
}
first_image "$out" || exit 1

t_pack() {
    python3 -I "$vp/tools/check_pack.py" --first-of-class "$npu/images_10.bin" --first-100 "$npu/images_100.bin" >"$out/pack.log" 2>&1
    local rc=$?
    [ $rc = 0 ] && has "$out/pack.log" "images_10.bin：10 張" && has "$out/pack.log" "images_100.bin：100 張"
    result pack $? "$(tail -1 "$out/pack.log")，結束碼 $rc$(grep -m1 '^FAIL 原因' "$out/pack.log" | sed 's/^/，/')"
}
t_neg_pack() {
    mkdir -p "$out/neg_pack"
    # 第 20 張的正確類別 7（horse）改成 8；第 3 張的第一個像素改 1
    python3 -I - "$npu" "$out/neg_pack" <<'PY' || { result neg_pack 1 "無法產生測試檔"; return; }
import pathlib, sys
npu, out = map(pathlib.Path, sys.argv[1:])
p = bytearray((npu / "images_100.bin").read_bytes()); at = 4 + 20 * 3076
assert p[at] == 7
p[at] = 8; (out / "label.bin").write_bytes(p)
p = bytearray((npu / "images_10.bin").read_bytes()); p[8 + 3 * 3076] ^= 1
(out / "pixel.bin").write_bytes(p)
PY
    local ok=0
    python3 -I "$vp/tools/check_pack.py" --first-100 "$out/neg_pack/label.bin" >"$out/neg_pack/label.log" 2>&1
    [ $? = 1 ] && [ "$(reasons "$out/neg_pack/label.log")" = 1 ] && has "$out/neg_pack/label.log" "第 20 張的正確類別是 8" || ok=1
    python3 -I "$vp/tools/check_pack.py" --first-of-class "$out/neg_pack/pixel.bin" >"$out/neg_pack/pixel.log" 2>&1
    [ $? = 1 ] && [ "$(reasons "$out/neg_pack/pixel.log")" = 1 ] && has "$out/neg_pack/pixel.log" "第 3 張的像素" || ok=1
    result neg_pack $ok "$(grep -hm1 '^FAIL 原因' "$out/neg_pack/label.log" "$out/neg_pack/pixel.log" | sed 's/^FAIL 原因：//' | paste -sd ';' -)"
}
t_reg_test() {
    sim reg_test -t 60 -b "$backend" "$fw/reg_test.elf"
    local n; n=$(grep -ac '^PASS ' "$out/reg_test.log")
    [ $RC = 0 ] && [ "$n" = 52 ] && has "$out/reg_test.log" "REG_SUMMARY pass=52 fail=0" &&
        has "$out/reg_test.log" "後端：$backend" && ! has "$out/reg_test.log" STUB
    result reg_test $? "檢查 $n 項（應為 52），結束碼 $RC"
}
t_images_100() {
    local t0=$SECONDS
    sim images_100 -t 900 -b "$backend" -n "$npu" -i "$npu/images_100.bin" "$fw/npu_demo.elf"
    local dt=$((SECONDS - t0))
    check images_100 "$out/images_100.log" "$npu/images_100.bin" "$npu/golden_tflm_100.bin" --desktop "$npu/golden_100.bin" --expect-correct 88
    [ $RC = 0 ] && [ $CRC = 0 ]
    result images_100 $? "$(head -1 "$out/images_100.check")；整個模擬 ${dt} 秒"
    grep -E '^(參考資訊|模擬器執行|FAIL)' "$out/images_100.check" | sed 's/^/                     /'
}
t_tcm_range() {
    python3 -I "$vp/fw/npu/check.py" --pack 10 --check-range >"$out/tcm_range.log" 2>&1
    local rc=$?
    [ $rc = 0 ] && has "$out/tcm_range.log" "結果：PASS"
    result tcm_range $? "$(grep 逐 "$out/tcm_range.log" | cut -d'；' -f1)，結束碼 $rc"
}
t_neg_weight() {
    mkdir -p "$out/neg_weight" && cp "$npu/itcm.bin" "$out/neg_weight/"
    # 77652 = 第一層 conv 的 filter 在 tflite 檔內的位移（模型檔以 SHA-256 固定，位移不會變）
    python3 -I - "$npu" "$out/neg_weight/dtcm.bin" <<'PY' >"$out/neg_weight/patch.txt" 2>&1
import pathlib, sys
npu = pathlib.Path(sys.argv[1])
model, d = (npu / "resnet8_int8.tflite").read_bytes(), bytearray((npu / "dtcm.bin").read_bytes())
assert d.count(model) == 1, "dtcm.bin 裡找不到完整的模型"
at = d.index(model) + 77652 + 40
print(f"dtcm.bin 位移 0x{at:x}：0x{d[at]:02x} -> 0x{d[at] ^ 0x80:02x}")
d[at] ^= 0x80
pathlib.Path(sys.argv[2]).write_bytes(d)
PY
    local prc=$?
    sim neg_weight -t 120 -b "$backend" -n "$out/neg_weight" -i "$npu/images_10.bin" "$fw/npu_demo.elf"
    check neg_weight "$out/neg_weight.log" "$npu/images_10.bin" "$npu/golden_tflm_10.bin"
    # 平台本身要正常跑完，而且「輸出不同」必須是其中一個原因，不能只因為別的問題而 FAIL
    [ $prc = 0 ] && [ $RC = 0 ] && [ $CRC = 1 ] && has "$out/neg_weight.check" "正常完成 10/10 張" &&
        has "$out/neg_weight.check" "FAIL 原因：輸出與 golden 不同"
    result neg_weight $? "$(cat "$out/neg_weight/patch.txt")；checker 結束碼 ${CRC}，$(grep -m1 '^FAIL 原因：輸出' "$out/neg_weight.check")"
}
t_neg_no_irq() {
    sim neg_no_irq -t 90 -p "$vp/platform/platform_no_irq.lua" -b "$backend" -n "$npu" -i "$out/images_1.bin" "$out/fw_short/npu_demo.elf"
    # log 必須顯示 NPU 其實有正常停止，才能確定原因是中斷沒有送到
    [ $RC = 1 ] && has "$out/neg_no_irq.log" "停止：status=1" && has "$out/neg_no_irq.log" "result=TIMEOUT" &&
        has "$out/neg_no_irq.log" "irqs=0" && has "$out/neg_no_irq.log" "NPU_DEMO: FAIL"
    result neg_no_irq $? "結束碼 ${RC}，$(grep -a '^NPU_SUMMARY' "$out/neg_no_irq.log")"
}
t_no_irq_control() {
    sim no_irq_control -t 90 -b "$backend" -n "$npu" -i "$out/images_1.bin" "$out/fw_short/npu_demo.elf"
    check no_irq_control "$out/no_irq_control.log" "$out/images_1.bin" "$out/golden_1.bin"
    [ $RC = 0 ] && [ $CRC = 0 ]
    result no_irq_control $? "$(head -1 "$out/no_irq_control.check")"
}
t_neg_fault() {
    mkdir -p "$out/neg_fault" && cp "$npu/dtcm.bin" "$out/neg_fault/"
    local main
    main=$("$npu/toolchain/bin/riscv-none-elf-nm" "$npu/npu_resnet8.elf" | awk '$3 == "main" {print toupper($1)}')
    # 把 main 的第一道指令換成 0x00000000（RISC-V 規定的非法指令）
    python3 -I -c 'import sys; d = bytearray(open(sys.argv[1], "rb").read()); a = int(sys.argv[3], 16); d[a:a+4] = bytes(4); open(sys.argv[2], "wb").write(d)' \
        "$npu/itcm.bin" "$out/neg_fault/itcm.bin" "$main"
    sim neg_fault -t 90 -b "$backend" -n "$out/neg_fault" -i "$out/images_1.bin" "$fw/npu_demo.elf"
    [ -n "$main" ] && [ $RC = 1 ] && has "$out/neg_fault.log" "result=FAULT npu_status=3" &&
        has "$out/neg_fault.log" "mepc=0x$main" && has "$out/neg_fault.log" "NPU_DEMO: FAIL"
    result neg_fault $? "結束碼 ${RC}，$(grep -am1 '^FAIL:' "$out/neg_fault.log")"
}
t_neg_stub() {
    local d=$out/neg_stub
    python3 -I "$vp/qbox-module/stub/gen_stub_images.py" "$d" >"$out/neg_stub.build" 2>&1 &&
        "$vp/fw/host/build.sh" "$d" "$d" >>"$out/neg_stub.build" 2>&1
    # 依 stub 的假規則算出它會輸出的值當作 golden，確保 checker 是因為 STUB 而 FAIL，不是因為數值
    python3 -I - "$d" <<'PY'
import pathlib, struct, sys
d = pathlib.Path(sys.argv[1]); p = (d / "images.bin").read_bytes(); g = b""
for k in range(struct.unpack_from("<I", p)[0]):
    o = bytearray([0x80] * 10); o[p[8 + k * 3076] % 10] = 100; g += o
(d / "golden.bin").write_bytes(g)
PY
    sim neg_stub -t 60 -b "$stub" -n "$d" -i "$d/images.bin" "$d/npu_demo.elf"
    check neg_stub "$out/neg_stub.log" "$d/images.bin" "$d/golden.bin"
    [ $RC = 0 ] && [ $CRC = 1 ] && [ "$(reasons "$out/neg_stub.check")" = 2 ] &&
        has "$out/neg_stub.check" "FAIL 原因：使用 STUB 後端" && has "$out/neg_stub.check" "FAIL 原因：載入的後端不是"
    result neg_stub $? "checker 結束碼 ${CRC}，$(grep -m1 STUB "$out/neg_stub.check")"
}
t_neg_silent() {
    mkdir -p "$out/neg_silent"
    echo 'int main(void) { return 0; }' >"$out/neg_silent/silent.c"
    # 編譯選項沿用 build.sh：借用 hello 的位置放進不印任何東西的程式
    cp -R "$vp/fw/host" "$out/neg_silent/src" && cp "$out/neg_silent/silent.c" "$out/neg_silent/src/hello.c"
    "$out/neg_silent/src/build.sh" "$out/neg_silent" >"$out/neg_silent.build" 2>&1
    sim neg_silent -t 60 -b "$backend" -n "$npu" -i "$out/images_1.bin" "$out/neg_silent/hello.elf"
    check neg_silent "$out/neg_silent.log" "$out/images_1.bin" "$out/golden_1.bin"
    [ $RC = 1 ] && [ $CRC = 1 ] && has "$out/neg_silent.console" "模擬結束：結束碼 0" &&
        has "$out/neg_silent.check" "應有 1 張，收到 0 張"
    result neg_silent $? "run.sh 結束碼 ${RC}，checker 結束碼 $CRC"
}
t_neg_checker() {  # 使用 images_100 的 log，要等它跑完
    python3 -I - "$out" <<'PY' || { result neg_checker 1 "無法從 images_100.log 產生測試檔"; return; }
import pathlib, re, sys
out = pathlib.Path(sys.argv[1]); t = (out / "images_100.log").read_text(errors="replace")
m = re.search(r"(NPU_RESULT img=57 .*raw=(?:-?\d+,){9})(-?\d+)\n", t)
v = int(m[2])
(out / "bad_lsb.log").write_text(t[:m.start(2)] + str(v + (1 if v < 127 else -1)) + t[m.end(2):])
(out / "bad_missing.log").write_text(t[:m.start()] + t[m.end():])
(out / "bad_empty.log").write_text("")
def edit(name, *pairs):
    s = t
    for old, new in pairs:
        assert s.count(old) == 1, f"{name}：原文不是剛好出現一次：{old}"
        s = s.replace(old, new)
    (out / f"bad_{name}.log").write_text(s)
line = m[0]
edit("name", (line, re.sub(r"name=\S+", "name=" + ("cat" if "name=cat" not in line else "dog"), line)))
edit("score", (line, re.sub(r"score=(-?\d+)", lambda x: f"score={int(x[1]) - 1}", line)))
# 影像包的正確類別錯了，韌體印出的正確類別與答對張數也跟著錯：兩邊一致，只有答對張數能發現
edit("label", ("NPU_RESULT img=20 label=7 pred=7 ", "NPU_RESULT img=20 label=8 pred=7 "),
     ("NPU_SUMMARY total=100 correct=88 wrong=12 ", "NPU_SUMMARY total=100 correct=87 wrong=13 "))
PY
    local ok=0 c want pack
    for c in lsb missing empty name score label; do
        pack=$npu/images_100.bin
        case $c in
            lsb) want="輸出與 golden 不同：1/100 張 [57]" ;;
            missing) want="應有 100 張，收到 99 張" ;;
            empty) want="log 是空的" ;;
            name) want="類別名稱與預測類別不符：[57]" ;;
            score) want="score 不是輸出最大值：[57]" ;;
            label) want="答對張數不對：應為 88 張，實際 87 張"; pack=$out/neg_pack/label.bin ;;
        esac
        check "bad_$c" "$out/bad_$c.log" "$pack" "$npu/golden_tflm_100.bin" --expect-correct 88
        [ $CRC = 1 ] && has "$out/bad_$c.check" "$want" || ok=1
        # 後三種只動了一個地方，原因必須剛好一項，才能確定是對應的檢查抓到的
        case $c in name|score|label) [ "$(reasons "$out/bad_$c.check")" = 1 ] || ok=1 ;; esac
    done
    result neg_checker $ok "改 1 LSB、少一張、空檔、類別名稱、score、正確類別，共 6 種"
}
t_backend() {
    "$vp/tools/tests/run_backend_tests.sh" "$backend" >"$out/backend.log" 2>&1
    result backend $? "$(tail -1 "$out/backend.log")"
}
t_module() {
    python3 "$vp/qbox-module/stub/regression.py" --qbox "${QBOX_DIR:-$root/../qbox}" >"$out/module.log" 2>&1
    result module $? "$(tail -1 "$out/module.log")"
}

start=$SECONDS
echo "log 目錄：$out"
t_images_100 &          # 最久的一項單獨跑，其餘依序在旁邊執行
long=$!
for c in $cases; do
    case $c in images_100|neg_checker) ;; *) "t_$c" ;; esac
done
wait $long
t_neg_checker

total=$(echo "$cases" | wc -w | tr -d ' ')
passed=0
for c in $cases; do
    [ "$(grep -c " $c\$" "$out/results")" = 1 ] || echo "FAIL $c 沒有執行，或執行了不只一次"
    grep -qx "PASS $c" "$out/results" && passed=$((passed + 1))
done
echo "共 $((SECONDS - start)) 秒，log 目錄：$out"
if [ "$passed" = "$total" ] && ! grep -q '^FAIL' "$out/results"; then
    echo "REGRESSION: PASS（$passed/${total}）"
else
    echo "REGRESSION: FAIL（$passed/${total}）"
    exit 1
fi
