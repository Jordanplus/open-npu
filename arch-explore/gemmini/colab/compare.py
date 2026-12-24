#!/usr/bin/env python3
"""逐筆比對 macOS 與 Colab（x86_64 Linux）兩邊的 RTL 量測 log。
用法：compare.py <macOS 的 logs 目錄> <Colab 的 logs 目錄>
每一筆「AE rec」都比對 PASS/FAIL、cycle 數與硬體計數器。檔案缺少或紀錄筆數不同都算問題。
結束碼：0 = 全部相同；1 = 有差異或缺漏。
"""
import re, sys
from pathlib import Path

mac, colab = map(Path, sys.argv[1:3])
REC = re.compile(r"^AE rec (\w+) rep=(\d+) (\w+)(?: cycles=(\d+))?")


def recs(p):
    return [l.strip() for l in p.read_text(errors="replace").splitlines() if l.startswith("AE rec ") or l.startswith("AE result")]


names = sorted({p.stem for p in colab.glob("dim*.log")})
bad = missing = total = same = 0
worst = {}
for n in names:
    m = mac / ("neg" if "_inj" in n else "run1") / f"{n}.log"
    x, y = recs(m) if m.exists() else [], recs(colab / f"{n}.log")
    if not x or not y:
        missing += 1
        print(f"缺少 {n}：macOS {len(x)} 筆，Colab {len(y)} 筆")
        continue
    diff = [(p, q) for p, q in zip(x, y) if p != q]
    total += len(y); same += len(y) - len(diff)
    verdicts = [v[3] for v in map(REC.match, y) if v]
    flag = "相同" if not diff and len(x) == len(y) else "不同"
    if flag == "不同":
        bad += 1
        for p, q in diff:
            a, b = REC.match(p), REC.match(q)
            if a and b and a[4] and b[4]:
                d = abs(int(b[4]) - int(a[4])) / max(int(a[4]), 1)
                worst[a[1]] = max(worst.get(a[1], (0, "")), (d, f"{n} rep={a[2]} {a[4]} → {b[4]}"))
            elif not (a and b and a[3] == b[3]):
                print(f"  PASS/FAIL 不同：{n}\n    macOS {p}\n    Colab {q}")
    print(f"{flag} {n}：{len(y)} 筆，{len(diff)} 筆不同，{verdicts.count('FAIL')} 筆 FAIL")
for k, (d, w) in worst.items():
    print(f"  {k} 的 cycle 數最大差異 {d:.2%}（{w}）")
print(f"合計 {len(names)} 個測試：{total} 筆紀錄，{same} 筆完全相同；{bad} 個測試有差異，{missing} 個缺 log")
sys.exit(1 if bad or missing or not names else 0)
