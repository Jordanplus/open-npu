#!/usr/bin/env python3
# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""npu_core 模型的測試入口：建置、產生向量、跑全部、印每一項與合計。
用法：run_tests.py [--quick]
  --quick：只跑 DIM = 4、16，亂數 8 個 seed，不做植入錯誤與覆蓋率；沒跑的印 NOT RUN
結束碼：0 全部 PASS；1 有 FAIL；2 沒有 FAIL，但有 NOT RUN。產物在 .work/npu-core/tests/。
產生向量要用有 numpy 的 Python：依序試環境變數 NPU_PYTHON、目前的 Python、.work/p4d/onnxim/venv。
"""
import json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
import compare_spec, inject

HERE = Path(__file__).resolve().parent; MODEL, ROOT = HERE.parent, HERE.parents[2]; OUT = ROOT / ".work/npu-core/tests"
QUICK = "--quick" in sys.argv[1:]; SEEDS = 8 if QUICK else 32; DIMS = (4, 16) if QUICK else (4, 16, 64)
COVER = ["-fprofile-instr-generate", "-fcoverage-mapping"]
ENV = dict(os.environ, SYSTEMC_DISABLE_COPYRIGHT_MESSAGE="1", PYTHONDONTWRITEBYTECODE="1", LLVM_PROFILE_FILE=os.devnull)
pool = ThreadPoolExecutor(4)                       # 同時最多 4 個編譯或模擬
STOPPED = "程式中止"
RANDOM = {"random": " ", "random_int4": "，INT4 也是亂數，", "random_w4": "，INT4、W4、WHI 也是亂數，"}
total = dict.fromkeys(("PASS", "FAIL", "NOT RUN", "NOT APPLICABLE"), 0)


def report(status, name, why=""):
    if status is True or status is False: status = "PASS" if status else "FAIL"
    total[status] += 1; print(status + (f"（{why}）" if why and status.startswith("NOT") else ""), name, f"— {why}" if why and not status.startswith("NOT") else "", flush=True)


def sh(cmd, env=ENV, timeout=300):
    try: r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace", env=env, timeout=timeout); return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired: return -1, "", f"超過 {timeout} 秒"


def find_python():
    for p in (os.environ.get("NPU_PYTHON"), sys.executable, ROOT / ".work/p4d/onnxim/venv/bin/python"):
        if p and Path(p).exists() and sh([p, "-c", "import numpy"])[0] == 0: return p
    sys.exit("找不到有 numpy 的 Python，請設定 NPU_PYTHON")


def build(out, model=MODEL, flags=(), main=HERE / "player.cpp"): return sh([model / "build.sh", out, main, *flags])


def play(exe, dim, names, env=ENV):
    """回傳 {案例: (ok, 說明)}。程式在某個案例中止時，那個案例算 FAIL，說明以 STOPPED 開頭，再由下一個案例接著跑。"""
    res, left = {}, list(names)
    while left:
        code, out, err = sh([exe, dim, OUT / f"d{dim}", *left], env)
        for x in out.splitlines():
            if m := re.match(r"(ok|bad) (\S+) (\d+) ?(.*)", x): res[m[2]] = (m[1] == "ok", f"比對 {int(m[3]):,} 次" if m[1] == "ok" else m[4]); left.remove(m[2])
        if left: res[left.pop(0)] = (False, f"{STOPPED}，結束碼 {code} {(out + err).strip()[-200:]}")
    return res


def legal_dims(exe):
    """每一個 DIM 實際建立一次模型。回傳可以用的 DIM，與訊息沒有提到 DIM 的非法值。"""
    r = dict(zip(range(131), pool.map(lambda d: sh([exe, d]), range(131))))
    return [d for d, x in r.items() if x[0] == 0], [d for d, x in r.items() if x[0] != 0 and not (x[0] == 2 and "DIM" in x[1])]


def one_bug(args):
    key, name, case, edits = args; d = OUT / "inject" / key; d.mkdir(parents=True)
    for f in ("npu_core_vp.h", "npu_core_vp.cpp", "npu_core_func.h", "build.sh"): shutil.copy(MODEL / f, d)
    for f, old, new in edits:
        text = (d / f).read_text(); n = text.count(old)
        if n != 1: return False, f"{f} 裡要取代的文字出現 {n} 次，應該剛好 1 次"
        (d / f).write_text(text.replace(old, new))
    code, _, err = build(d / "player", d, main=OUT / "player.o")
    if code: return False, "編譯失敗：" + err[-300:]
    bad = {D: [n + ("（程式中止）" if why.startswith(STOPPED) else "") for n, (ok, why) in play(d / "player", D, directed[D]).items() if not ok] for D in DIMS}
    if key == "control": return not any(bad.values()), f"FAIL 的案例：{bad}"
    return all(set(case.split()) <= {x.partition("（")[0] for x in b} for b in bad.values()), f"要 FAIL 的案例 {case}；實際 FAIL：" + "；".join(f"DIM {D} {','.join(b) or '沒有'}" for D, b in bad.items())


def coverage(vectors):
    """模型每一個分支的 true、false 是否都走過。回傳 (分支結果數, 沒走到的清單)。"""
    exe, prof = OUT / "player_cov", OUT / "profile"; prof.mkdir(); code, _, err = build(exe, flags=COVER)
    if code: raise RuntimeError(err[-300:])
    env = lambda tag: dict(ENV, LLVM_PROFILE_FILE=str(prof / f"{tag}.profraw"))
    list(pool.map(lambda D: play(exe, D, vectors[D], env(D)), DIMS)); sh([exe, 15], env("illegal"))
    code, _, err = sh(["xcrun", "llvm-profdata", "merge", "-o", prof / "all.profdata", *sorted(prof.glob("*.profraw"))]); assert code == 0, err
    code, out, err = sh(["xcrun", "llvm-cov", "export", exe, f"-instr-profile={prof / 'all.profdata'}"]); assert code == 0, err
    hits = {}
    for f in json.loads(out)["data"][0]["files"]:
        if Path(f["filename"]).parent != MODEL: continue
        for line, col, line2, col2, yes, no, *_ in f["branches"]:
            old = hits.get((f["filename"], line, col, line2, col2), (0, 0)); hits[f["filename"], line, col, line2, col2] = (old[0] + yes, old[1] + no)
    miss = []
    for (f, line, col, line2, col2), (yes, no) in sorted(hits.items()):
        text = Path(f).read_text().encode().splitlines()[line - 1].decode(); expr = text.encode()[col - 1:col2 - 1 if line == line2 else None].decode(errors="replace")
        miss += [f"{Path(f).name}:{line} `{expr}` 沒有走過 {w}" for w, n in (("true", yes), ("false", no)) if n == 0]
    return 2 * len(hits), miss


# ---------- 開始 ----------
start = time.time(); shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True); python = find_python()
exe = OUT / "player"; code, _, err = build(OUT / "player.o")       # 植入錯誤不改 player.cpp 與它用到的類別，共用這一份，編譯較快
if not code: code, _, more = build(exe, main=OUT / "player.o"); err += more
if code: report(False, "建置模型", err[-500:]); print("合計", total); sys.exit(1)
report(not err, "建置模型，沒有警告", err[-300:])

print("\n== 名稱與參數：規格書對模型 ==")
allowed, silent = legal_dims(exe); report(not silent, "DIM = 0～130 逐一建立模型，不合法的都報錯而且訊息含 DIM", f"可以用的是 {allowed}" + (f"，訊息不對的是 {silent}" if silent else ""))
text = compare_spec.read(); diffs = compare_spec.compare(text, allowed); number = {} if "讀檔" in diffs else compare_spec.count(text)
for kind, diff in diffs.items(): report(not diff, f"比對 {kind}", "；".join(diff) or (f"{number[kind]} 項" if kind in number else ""))
for name, hit, why in compare_spec.selftest(allowed): report(hit, f"比對程式抓得到植入的錯誤 {name}", why)

print("\n== 功能 ==")
jobs = [(D, g) for D in (4, 16, 64) for g in ("directed", "random", "random_int4", "random_w4") + (("gemmini",) if D > 4 else ())]; todo = [j for j in jobs if j[0] in DIMS]
made = dict(zip(todo, pool.map(lambda j: sh([python, "-B", HERE / "cases.py", *j, OUT / f"d{j[0]}", SEEDS]), todo))); vectors = {D: [] for D in DIMS}; directed = {}
for D, g in jobs:
    if (D, g) not in made: report("NOT RUN", f"DIM {D} {g}", "--quick"); continue
    code, out, err = made[D, g]
    if code: report(False, f"DIM {D} {g}：產生向量", err.strip()[-400:]); continue
    info = json.loads(out); names = [c["name"] for c in info["cases"]]; vectors[D] += names; res = play(exe, D, names)
    if g.startswith("random"):
        bad = [f"{n}：{why}" for n, (ok, why) in res.items() if not ok]; report(not bad, f"DIM {D} 亂數指令{RANDOM[g]}{len(names)} 個 seed", "；".join(bad)[:600])
        if info["need"]: report(not info["missing"], f"DIM {D} 亂數指令走到 {g.removeprefix('random_').upper()} 要求的 {info['need']} 種情況", "沒走到：" + "、".join(info["missing"]) if info["missing"] else "")
        continue
    for n, (ok, why) in res.items(): report(ok, f"DIM {D} {n}", why)
    if g == "directed": directed[D] = names; report(not info["missing"], f"DIM {D} 要求的邊界情況都走到", "沒走到：" + "、".join(info["missing"]) if info["missing"] else "")
    for c in info["cases"]:
        if "differ" in c: report(c["differ"] == 0, f"DIM {D} {c['name']}：64-bit 整數計算和 " + ("Gemmini RTL 已比對過的期望值相同" if "int32" in c["name"] else "Gemmini RTL 的 INT8 輸出相同"), f"{c['elements']:,} 個元素，不同 {c['differ']}")
if QUICK: report("NOT RUN", f"亂數第 {SEEDS}～31 個 seed", "--quick")

print("\n== 植入錯誤 ==")
bugs = [("control", "對照組，沒有植入", "", [])] + inject.BUGS
if QUICK or len(directed) < 3: report("NOT RUN", f"植入錯誤 {len(inject.BUGS)} 項與對照組", "--quick" if QUICK else "向量不完整")
else:
    for (key, name, *_), (ok, why) in zip(bugs, pool.map(one_bug, bugs)): report(ok, name if key == "control" else f"抓得到：{name}", why)
for name, why in inject.RTL_ONLY: report("NOT APPLICABLE", f"植入錯誤：{name}", why + "，RTL 階段驗證")

print("\n== 模型的分支覆蓋率 ==")
if QUICK or not all(vectors.values()): report("NOT RUN", "分支覆蓋率", "--quick" if QUICK else "向量不完整")
else:
    try: n, miss = coverage(vectors); report(n > 0 and not miss, "每一個分支的 true、false 都走過", f"{n - len(miss)}/{n}"); [print("  沒走到：", m) for m in miss]
    except (RuntimeError, AssertionError) as e: report(False, "分支覆蓋率", str(e))

print("\n== 只能在 RTL 階段驗證 ==")
for name, why in (("時序要求 tr1～tr7", "模型沒有 cycle"), ("tr8：下一筆 APB 傳輸就看到新值的 cycle 數", "模型沒有 cycle；讀寫的先後已在 queue、errors 案例驗過"), ("相依性：硬體有沒有等", "模型依序執行；案例的運算結果已在 depend 驗過，向量可以給 RTL 用"),
                  ("佇列滿以外的停頓：tready 拉低、bank 衝突、輸出緩衝", "模型沒有 cycle"), ("輸入緩衝最多先收 2 拍、tvalid 與 tdata 的保持", "模型的輸入沒有上限，也沒有 valid／ready 訊號"), ("先接收的 beats：沒有 LOAD 時送 2 個 beats 之後，s_axis_tready_o 變成 0", "模型沒有 ready 訊號；先送資料再送 LOAD 的結果已在 errors 驗過"), ("輸出 stall 時的讀取：輸出緩衝還有空間時，STORE 繼續讀 accumulator", "模型沒有輸出緩衝"),
                  ("INT8、INT4、W4 的 MATMUL 重疊執行時互不影響", "模型一次只做一個指令；運算結果已在 int4_mix、w4_mix 驗過，向量可以給 RTL 用"), ("MATMUL 算到一半時 reset", "模型的 MATMUL 一次做完；只驗了排隊中的 MATMUL"), ("reset 的最短寬度與放開後的等待", "模型沒有 cycle"),
                  ("rst3：rst_n_i deassert 之後的第 5 個上升緣起，s_axis_tready_o 是 1", "模型沒有 cycle"), ("rst_n_i 在一個週期內至少 4 個不同的時間點 deassert", "模型沒有 cycle"), ("Reset 之後的第一筆傳輸：第 5 個上升緣開始 APB 傳輸，並傳送第一個輸入 beat", "模型沒有 cycle")): report("NOT APPLICABLE", name, why)
print(f"\n合計：{total['PASS']} PASS、{total['FAIL']} FAIL、{total['NOT RUN']} NOT RUN、{total['NOT APPLICABLE']} NOT APPLICABLE（不算 PASS），{time.time() - start:.0f} 秒")
sys.exit(1 if total["FAIL"] else 2 if total["NOT RUN"] else 0)
