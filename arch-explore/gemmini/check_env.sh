#!/usr/bin/env bash
# 環境驗收：先檢查標頭檔檢查抓得到錯誤（check_header.sh），再對兩個陣列大小各跑 positive test（必須 PASS）與 negative test（必須 FAIL，且是 checker 判的 FAIL）。
# 用法：check_env.sh        約 5 分鐘
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
d="$AE_GEMMINI_DIR"; logs="$GW/logs/check_env"; mkdir -p "$logs"; rm -f "$logs"/*.log
export TIMEOUT_S=900
"$d/check_header.sh" || { echo "FAIL：標頭檔檢查"; exit 1; }
pids=(); names=()
for dim in 16 32; do
  for t in tiled_matmul_ws_full_C smoke_int8_ws_os neg_tiled_matmul_ws_full_C; do
    src=$t; [ -f "$d/tests/$t.c" ] && src="$d/tests/$t.c"
    elf=$("$d/build_test.sh" $dim "$src") || { echo "FAIL：$t dim$dim 編譯失敗"; exit 1; }
    "$d/run_test.sh" $dim "$elf" "$logs/dim${dim}_$t.log" >/dev/null & pids+=($!); names+=("dim${dim}_$t")
  done
done
bad=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; rc=$?; n=${names[$i]}; log="$logs/$n.log"
  if [[ $n == *_neg_* ]]; then
    # 必須是 checker 印出 Gold 矩陣並以 tohost=1 結束；逾時或當掉不算
    if [ $rc -ne 0 ] && grep -q '^Gold:' "$log" && grep -q 'FAILED.*tohost = 1)' "$log"; then
      echo "PASS  ${n}：checker 有抓到植入的錯誤（rc=${rc}）"
    else echo "FAIL  ${n}：checker 沒有以預期方式判 FAIL（rc=${rc}）"; bad=1; fi
  elif [ $rc -eq 0 ]; then echo "PASS  $n"; else echo "FAIL  ${n}（rc=${rc}）"; bad=1; fi
done
exit $bad
