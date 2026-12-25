#!/usr/bin/env python3
"""把 MatMul 與卷積的量測拆成一個（案例、陣列）一個工作，在本機平行執行；中斷後重跑會略過已完成的。需要 numpy：用 .work/onnxim/venv/bin/python。

用法：run_all.py list    [--dims 16,64] [--stage functional|formal]     列出工作與目前狀態，不執行
      run_all.py run     [--dims ...] [--stage ...] [--jobs 2]          執行還沒完成的工作
      run_all.py collect                                               由現有的 log 產生全部結果 CSV，並依 project-plan.md §3.2 判斷
階段：functional 是卷積的功能測試與 negative test（cycle 數遮掉）；formal 是正式量測，加上 MatMul 的 negative test 與 monitor。
不指定階段時先跑 functional，某種陣列的 functional 有任何一項不符預期，就不跑它的 formal。
每個工作有自己的 ELF 與 log（.work/p5a/logs/、.work/p5a/conv/logs/），路徑和 run_matmul.py、conv_run.py 相同。
「完成」是指 log 由現在這一版程式產生（source_id 相同）而且結果符合預期。formal 開始前會核對兩份預測的 SHA-256。
結束碼 0：run 是全部工作都符合預期；collect 是 §3.2 的條件全部通過。
"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.dont_write_bytecode = True
import conv_run as cv, run_matmul as mm  # noqa: E402
HERE = Path(__file__).resolve().parent
TIMEOUT = 14400                          # 秒，每個工作


def conv_job(name, d, tag, inject, hide):
    log = cv.WORK / "logs" / tag / (f"scale{d}_{name}_host" + (f"_inj{inject}" if inject else "") + ".log")

    def state():
        t = log.read_text(errors="replace") if log.exists() else ""
        if not cv.current(t, name, d, "scale", inject): return "還沒跑"
        v = cv.verdict(t, cv.BY_NAME[name], d, inject)
        return "完成" if v == ("PASS" if inject in cv.OK_INJECT else "caught") else v
    return dict(dim=d, stage="functional" if hide else "formal", log=log, state=state, run=lambda: cv.run(name, d, tag, "scale", inject, "host", hide, TIMEOUT))


def matmul_job(j):
    kind, d, c, inj, tag, mon, hide = j
    log = mm.WORK / f"logs/{tag}/{kind}{d}_{mm.name(c)}{f'_inj{inj}' if inj else ''}{'_mon' if mon else ''}.log"

    def state():
        t = log.read_text(errors="replace") if log.exists() else ""
        if not t.rstrip().endswith(f" src={mm.source_id(kind, d, c, inj)}"): return "還沒跑"
        p = mm.parse(log, d, c, inj)
        good = mm.neg_ok(p, inj)[0] if inj else p["verdict"] == "PASS" and (not mon or mm.memory_idle(p))
        return "完成" if good else f"FAIL: {p['verdict']}"
    return dict(dim=d, stage="formal", log=log, state=state, run=lambda: mm.run(j))


def jobs(dims):
    out = [conv_job(n, d, "functional", i, True) for _, d, _, n, i in cv.functional_points([("scale", d, "host") for d in dims])]
    out += [matmul_job(j) for j in mm.plan(dims)]
    out += [conv_job(c.name, d, t, 0, False) for d in sorted(dims, reverse=True) for c in cv.CASES for t in cv.RUNS]
    assert len({j["log"] for j in out}) == len(out)
    return out


def conv_functional(dims):
    """由現有的 log 更新 conv_functional.csv 中這幾種陣列的列。"""
    read = lambda name, d, tag, rtl, inject, check, hide: cv.WORK / "logs" / tag / (f"{rtl}{d}_{name}_{check}" + (f"_inj{inject}" if inject else "") + ".log")
    return cv.functional(8, [("scale", d, "host") for d in dims], read)


def run(dims, stages, n):
    if "formal" in stages: mm.frozen(); cv.predictions()
    for d in dims:                       # 編譯很吃記憶體，一次一個；已建好的會略過
        cv.build_monitor("scale", d)
        if "formal" in stages: mm.build_monitor("scale", d)
    from conv_data import generate
    for c in cv.CASES + cv.SMALL: generate(c, cv.WORK / "data")       # 先產生，平行執行時才不會同時寫
    for c in mm.CASES: mm.data(c)
    good, stopped = True, set()
    for stage in stages:
        todo = [j for j in jobs(dims) if j["stage"] == stage and j["dim"] not in stopped and j["state"]() != "完成"]
        print(f"{stage}：要跑 {len(todo)} 個", flush=True)

        def one(j):
            t = time.time()
            j["run"](); s = j["state"]()
            print(f"{'PASS' if s == '完成' else 'FAIL'}  {j['log'].parent.name}/{j['log'].stem}：{s}，{time.time() - t:.0f} 秒", flush=True)
            return s == "完成", j["dim"]
        with ThreadPoolExecutor(n) as ex: res = list(ex.map(one, todo))
        stopped |= {d for ok, d in res if not ok}
        good &= not stopped
        if stage == "functional": print("== conv_functional.csv"); good &= conv_functional(dims)
        if stage == "functional" and stopped: print(f"功能測試沒過，不做正式量測的陣列：{sorted(stopped)}", flush=True)
    return good


def collect():
    print("== 卷積功能測試"); a = conv_functional(mm.DIMS)
    print("== MatMul"); b = mm.collect()
    sys.stdout.flush()
    c = subprocess.run([sys.executable, str(HERE / "check_matmul.py")]).returncode == 0
    print("== 卷積"); e = cv.collect()
    print(f"== 總結：{'PASS' if a and b and c and e else 'FAIL'}（卷積功能 {a}、MatMul 量測 {b}、MatMul 條件 {c}、卷積條件 {e}）")
    return a and b and c and e


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["list", "run", "collect"])
    ap.add_argument("--dims", default="16,32,64,128"); ap.add_argument("--stage", choices=["functional", "formal"]); ap.add_argument("--jobs", type=int, default=2)
    o = ap.parse_args(); dims = [int(x) for x in o.dims.split(",")]
    stages = [o.stage] if o.stage else ["functional", "formal"]
    env = subprocess.run(["bash", "-c", f'source "{mm.GEM}/env.sh" && env -0'], capture_output=True, check=True, env={**os.environ, "AE_SET": "scale"}).stdout
    os.environ.update(dict(x.split("=", 1) for x in env.decode().split("\0") if "=" in x))
    if o.mode == "list":
        for j in jobs(dims):
            if j["stage"] in stages: print(f"{j['dim']:4} {j['stage']:10} {j['log'].relative_to(mm.ROOT)}  {j['state']()}")
        sys.exit(0)
    sys.exit(not (run(dims, stages, o.jobs) if o.mode == "run" else collect()))
