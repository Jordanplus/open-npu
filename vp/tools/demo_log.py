#!/usr/bin/env python3
"""解析 npu_demo 韌體的輸出。

  demo_log.py show                      從 stdin 讀模擬輸出，即時印成表格（只顯示，不判定）
  demo_log.py check <log> --pack <影像包> --golden <檔> --backend <dylib> [--desktop <檔>] [--expect-correct <張數>]
                                        checker：不符合任何一項就列出原因並以結束碼 1 結束

check 的項目：log 不是空的；沒有使用 STUB 後端，且載入的後端就是 --backend；張數、順序、
正確類別與影像包相同；每張都正常停止（result=OK、STATUS=HALTED、inference_status=0）；
10 個輸出 byte 與 golden 全部相同；預測類別等於輸出最大值的位置，類別名稱與 score 也與它相符；
總結與中斷次數相符；韌體結論是 PASS，且沒有任何 FAIL；有給 --expect-correct 時，答對張數要剛好相同。
正確類別取自影像包，影像包本身是否正確由 check_pack.py 檢查。
"""
import argparse
import pathlib
import re
import struct
import sys

CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
RESULT = re.compile(r"NPU_RESULT img=(\d+) label=(\d+) pred=(-?\d+) name=(\S+) score=(-?\d+) result=(\S+) "
                    r"npu_status=(\d+) inf_status=(-?\d+) cycles=(\d+) raw=(\S+)")
STOP = re.compile(r"\[coral_npu\] .*停止：.* host=([\d.]+)s")
BACKEND = re.compile(r"\[coral_npu\] .*後端：(.+)")
s8 = lambda b: list(struct.unpack(f"{len(b)}b", b))


def show():
    host, stub = "", False
    print(f"{'#':>3}  {'label':<11} {'prediction':<11} {'prob':>6}  {'instructions':>12}  {'host':>7}  結果")
    for line in sys.stdin:
        line = line.rstrip("\n")
        if m := STOP.match(line):
            host = f"{float(m[1]):.2f} s"
        elif m := RESULT.fullmatch(line):
            img, label, pred, name, score, result, _, _, cycles, _ = m.groups()
            truth = CLASSES[int(label)] if int(label) < 10 else "-"
            if result != "OK":
                print(f"{img:>3}  {truth:<11} {'-':<11} {'-':>6}  {int(cycles):>12,}  {host:>7}  沒有有效輸出（{result}）")
            else:
                verdict = "未提供正確類別" if truth == "-" else "答對" if label == pred else "答錯"
                print(f"{img:>3}  {truth:<11} {name:<11} {(int(score) + 128) / 256:>6.1%}  {int(cycles):>12,}  {host:>7}  {verdict}")
        elif "STUB" in line and not stub:
            stub = True
            print("！！！使用 STUB 後端，以下是假資料，不是推論結果 ！！！")
        elif line.startswith(("FAIL", "錯誤", "模擬結束")) or "警告" in line:
            print(line)
        sys.stdout.flush()


def check(a):
    text = a.log.read_bytes().decode("utf-8", "replace")
    lines = text.splitlines()
    pack = a.pack.read_bytes()
    n = struct.unpack_from("<I", pack)[0]
    labels = [struct.unpack_from("<I", pack, 4 + k * 3076)[0] for k in range(n)]
    golden = a.golden.read_bytes()
    if n == 0 or len(pack) != 4 + n * 3076 or len(golden) != n * 10:
        sys.exit("錯誤：影像包或 golden 檔大小不對")

    bad = []
    if not text.strip():
        bad.append("log 是空的，模擬沒有輸出任何內容")
    if "STUB" in text:
        bad.append("使用 STUB 後端，結果是假資料")
    used = [m[1] for l in lines if (m := BACKEND.fullmatch(l))]
    if [pathlib.Path(p).resolve() for p in used] != [a.backend.resolve()]:
        bad.append(f"載入的後端不是 {a.backend}，log 記錄的是 {used or '（沒有紀錄）'}")

    raw_lines = [l for l in lines if "NPU_RESULT" in l]
    rows = [m.groups() for l in raw_lines if (m := RESULT.fullmatch(l))]
    if len(rows) != len(raw_lines):
        bad.append(f"有 {len(raw_lines) - len(rows)} 行 NPU_RESULT 格式不符")
    if [int(r[0]) for r in rows] != list(range(n)):
        bad.append(f"結果張數或順序不對：應有 {n} 張，收到 {len(rows)} 張")
    abnormal, differ, wrong_label, wrong_pred, wrong_name, wrong_score = [], [], [], [], [], []
    correct = same_desktop = 0
    desktop = a.desktop.read_bytes() if a.desktop else None
    for r in rows:
        k, label, pred = int(r[0]), int(r[1]), int(r[2])
        if k >= n:
            continue
        if label != labels[k]:
            wrong_label.append(k)
        if (r[5], r[6], r[7]) != ("OK", "1", "0"):
            abnormal.append(f"{k}:{r[5]}")
            continue
        try:
            out = [int(x) for x in r[9].split(",")]
        except ValueError:
            out = []
        if out != s8(golden[k * 10:k * 10 + 10]):
            differ.append(k)
        if not out or pred != out.index(max(out)):
            wrong_pred.append(k)
        if not 0 <= pred < 10 or r[3] != CLASSES[pred]:
            wrong_name.append(k)
        if not out or int(r[4]) != max(out):
            wrong_score.append(k)
        correct += pred == label
        same_desktop += desktop is not None and out == s8(desktop[k * 10:k * 10 + 10])
    if abnormal:
        bad.append(f"沒有正常完成：{len(abnormal)} 張 {abnormal[:5]}")
    if differ:
        bad.append(f"輸出與 golden 不同：{len(differ)}/{n} 張 {differ[:10]}")
    if wrong_label:
        bad.append(f"正確類別與影像包不同：{wrong_label[:10]}")
    if wrong_pred:
        bad.append(f"預測類別不是輸出最大值的位置：{wrong_pred[:10]}")
    if wrong_name:
        bad.append(f"類別名稱與預測類別不符：{wrong_name[:10]}")
    if wrong_score:
        bad.append(f"score 不是輸出最大值：{wrong_score[:10]}")
    if a.expect_correct is not None and correct != a.expect_correct:
        bad.append(f"答對張數不對：應為 {a.expect_correct} 張，實際 {correct} 張")

    want = f"NPU_SUMMARY total={n} correct={correct} wrong={n - correct} failed=0 irqs={n}"
    got = [l for l in lines if l.startswith("NPU_SUMMARY")]
    if got != [want]:
        bad.append(f"總結不符：應為「{want}」，收到 {got or '（沒有）'}")
    if [l for l in lines if l.startswith("NPU_DEMO:")] != ["NPU_DEMO: PASS"] or any(l.startswith("FAIL") for l in lines):
        bad.append("韌體沒有印出 PASS 結論，或出現 FAIL")

    done = len(rows) - len(abnormal)
    print(f"正常完成 {done}/{n} 張；10 個輸出 byte 與 golden 全部相同 {done - len(differ)}/{n} 張；分類正確 {correct}/{n} 張")
    if desktop is not None:
        print(f"參考資訊：與桌面版 TFLite 逐 byte 相同 {same_desktop}/{n} 張（取整方式不同造成的差異，見 README）")
    host = [float(m[1]) for l in lines if (m := STOP.match(l))]
    if host:
        print(f"模擬器執行每張影像的主機時間：平均 {sum(host) / len(host):.2f} 秒，最長 {max(host):.2f} 秒")
    for b in bad:
        print("FAIL 原因：" + b)
    print("CHECK: " + ("FAIL" if bad else "PASS"))
    return 1 if bad else 0


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
sub.add_parser("show")
c = sub.add_parser("check")
c.add_argument("log", type=pathlib.Path)
for name, need in (("pack", True), ("golden", True), ("backend", True), ("desktop", False)):
    c.add_argument("--" + name, type=pathlib.Path, required=need)
c.add_argument("--expect-correct", type=int)
a = ap.parse_args()
sys.exit(show() if a.cmd == "show" else check(a))
