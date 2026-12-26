#!/usr/bin/env python3
"""P5b：在 Mac 或 Modal 執行 RTL 模擬，存原始輸出。不判斷結果（由 check.py 做）。檔案格式見 docs/data-structures.md §8.2。

用法（都用 .work/p4d/onnxim/venv/bin/python）：
  run.py list <func|measure>                   印出步驟 1、2 要跑的模擬
  run.py batch <func|measure> [選項]            跑步驟 1、2 的全部模擬；已經有結果、而且 RTL／程式／資料／模擬器都沒換過的略過
  run.py run <設定> <案例> <記憶體> [選項]       跑一個，例如 run quad16_dp B4 m1_l50。沒有 --measure 就是功能測試，輸出不含任何 cycle 數
  run.py gate                                  檢查 64x64 現在可不可以量
選項：--measure、--run N（第幾遍）、--where mac|modal、--runs 目錄（預設 .work/p5b/runs；modal 是 .work/p5b/runs-modal）、-j N（Mac 上同時幾個，最多 4）、--only 正規表示式、--force
      --inject N、--mem-inject N（植入錯誤，給 negative.py 用；要另外指定 --runs）、--trace（另存記憶體請求 .trace，只能和 --measure 一起）

64x64：功能測試只開放 FUNC_64 列的設定，不印執行時間。量測前要預測完整、預測與程式與 RTL 與條件文字的雜湊都相符、已經 commit、而且遠端的 main 看得到那個 commit；4 個 64x64 另外要步驟 4 已通過。
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True
import check as c
import simulate

FUNC_64 = ("one64_dp",)                            # 步驟 2 開放的功能測試；quad64_* 要到步驟 5
MODAL = c.W / "step1/modal/p5b_modal.py"
SAME_TIME = 1_766_707_200                          # 2025-12-26 00:00 UTC，比任何一次執行都早
MAX_CYCLES, TIMEOUT = 3_000_000, 3 * 3600          # 正常約 10 萬 cycles、幾分鐘；這是卡住時的上限


class Refused(Exception): pass


# ---------- 步驟 1、2 要跑的 ----------
def plan(stage):
    """[(設定, 案例, 記憶體, 第幾遍)]。功能測試：dp、sp 的每個案例，兩種記憶體。量測：判斷用的加上找原因用的對照點。"""
    out = []
    if stage == "func":
        for conf in ("quad16_dp", "quad16_sp"):
            for case in ("ACHK", "AICHK", "A4", "AI4", "B1", "B4", "C1", "C4", "D2", "D1", "D0"): out += [(conf, case, m, 1) for m in ("m1_l50", "m2")]
            out += [(conf, t, "m1_l50", 1) for t in c.STEP1_T]
        return out + [("one64_dp", case, m, 1) for case in ("ACHK1", "A1", "B1", "C1", *c.STEP4_T) for m in ("m1_l50", "m2")]      # 步驟 2
    dp, sp = "quad16_dp", "quad16_sp"
    out += [(dp, a, m, 1) for a in ("A1", "A4", "AI1", "AI4") for m in ("m1_l50", "m1_l100", "m2")] + [(dp, a, "m1_l200", 1) for a in ("A1", "AI1")]
    out += [(dp, a, "m2", 1) for a in ("B1", "B4", "C1", "C4", "D2", "D1", "D0")] + [(dp, a, "m1_l50", 1) for a in ("B1", "B4", "C1", "C4")]
    out += [(dp, t, "m1_l50", 1) for t in c.STEP1_T] + [(sp, a, "m2", 1) for a in ("B4", "C4", "D2")]
    return out + [(dp, a, m, 2) for a, m in c.TWICE[dp]]


# ---------- 64x64 的限制 ----------
def gate(config, stage, root=c.ROOT):
    """可以執行就回傳（預測的 commit, frozen.sha256 的雜湊），不可以就停止。"""
    if c.config_of(config)["dim"] != 64: return "-", "-"
    if stage == "func":
        if config not in FUNC_64: raise Refused(f"{config} 的功能測試要到步驟 5 才可以執行")
        return "-", "-"
    if e := c.frozen_errors(root): raise Refused("；".join(e))
    commit, _, e = c.push_state(root)
    if e or (e := c.step4_errors(root) if c.config_of(config)["harts"] == 4 else []): raise Refused("；".join(e))
    return commit, c.sha(Path(root) / c.FROZEN)


# ---------- 執行 ----------
def job_of(config, case, memory, stage, inject=0, mem_inject=0, trace=False):
    base, active = c.split_case(case)
    if trace and stage != "measure": raise Refused("--trace 有 cycle 數，只能和 --measure 一起用")
    return dict(model=memory[:2], latency=c.MEMORIES[memory], yaml=str(c.HBM2_YAML), measure=stage == "measure", active=active, inject=inject, mem_inject=mem_inject,
                trace=trace, dump=not base.startswith("T_"), max_cycles=MAX_CYCLES)


def header(config, case, memory, run, stage, inject, ids, sim, lines, frozen, start):
    m = next((c.KV(l) for l in lines if l.startswith("MEM model=")), {})      # 實際生效的設定，不是要求的
    return (f"P5B-RUN config={config} case={case} memory={memory} run={run} stage={stage} inject={inject} rtl={ids['rtl']} elf={ids['elf']} data={ids['data']} sim={sim} "
            f"mem_model={m.get('model', '-')} mem_latency={m.get('latency', '-')} predictions_commit={frozen[0]} frozen={frozen[1]} start_utc={start}")


def store(prefix, first, r, stage):
    """把一次模擬的結果搬到定位，.log 最後寫。64x64 的功能測試輸出裡如果有不准出現的內容，全部刪掉，不留給任何人看；16x16 留著找原因。"""
    p = Path(prefix); p.parent.mkdir(parents=True, exist_ok=True)
    for x in (".log", *simulate.EXT): Path(f"{p}{x}").unlink(missing_ok=True)
    for x, f in r["files"].items(): shutil.move(f, f"{p}{x}")
    Path(f"{p}.log").write_text("\n".join([first, *r["lines"], f"P5B-END rc={r['rc']}"]) + "\n")
    big = c.config_of(c.split_stem(p.name)[0])["dim"] == 64
    if stage == "func" and (e := c.has_cycles(p)):
        if big:
            for x in simulate.EXT: Path(f"{p}{x}").unlink(missing_ok=True)
            Path(f"{p}.log").write_text(f"{first}\nP5B-END rc=97\n")
        print(f"{p.name}：功能測試的輸出有不准出現的內容{'，已刪除' if big else ''}（{'；'.join(e)}）", flush=True)
    if stage == "func" and big:                       # 檔案時間減開始時間就是執行時間，一律改成同一個值
        for x in (".log", *simulate.EXT): Path(f"{p}{x}").exists() and os.utime(f"{p}{x}", (SAME_TIME, SAME_TIME))


def sim_of(config, where):
    d = c.sim_dir() / f"{config}{'_modal' if where == 'modal' else ''}"
    if not (d / "sim.json").exists(): sys.exit(f"還沒有 {config} 的模擬器（{where}）")
    want = c.json.loads((d / "sim.json").read_text())
    if want["rtl_sha256"] != c.sha(c.W / f"rtl/{config}.sha256"): sys.exit(f"{config} 的模擬器不是用現在的 RTL 編的")
    if "P5B_SIM_DIR" not in os.environ:                # monitor 與記憶體模型改過之後，舊的模擬器不可以再用；兩個平台也才會是同一份
        now = dict(monitor_sha256=c.sha(c.HERE / "dma_monitor.sv"), memory_sha256=(c.W / "memlib/mac/memory.sha256").read_text().strip())
        if bad := [k for k, v in now.items() if want.get(k) != v]: sys.exit(f"{config} 的模擬器（{where}）不是用現在的 {'、'.join(bad)} 編的")
    if where == "mac" and c.sha(d / "sim") != want["sim_sha256"]: sys.exit(f"{config} 的模擬器和 sim.json 不同")
    return d / "sim", want["sim_sha256"]


def finished(prefix, ids, sim):
    f = Path(f"{prefix}.log")
    if not f.exists(): return False
    l = c.read_log(f); h = l["header"]
    return l["rc"] == 0 and all(h.get(k) == ids[k] for k in ("rtl", "elf", "data")) and h.get("sim") == sim


def run_all(todo, stage, o):
    """todo：[(設定, 案例, 記憶體, 第幾遍)]。回傳結束碼不是 0 的個數。"""
    runs = Path(o.runs or (c.W / ("runs-modal" if o.where == "modal" else "runs"))).resolve()
    if (o.inject or o.mem_inject) and runs in (c.RUNS.resolve(), (c.W / "runs-modal").resolve()): raise Refused("植入錯誤的結果不可以放進正式的目錄，請用 --runs 指定別的目錄")
    if bad := [c.stem(*x) for x in todo if c.split_case(x[1])[1] > c.config_of(x[0])["harts"]]: raise Refused(f"{'、'.join(bad)}：要工作的陣列比 SoC 有的多")
    frozen, sims, jobs = {x[0]: gate(x[0], stage) for x in todo}, {x[0]: sim_of(x[0], o.where) for x in todo}, []
    for config, case, memory, run in todo:
        ids, p = c.expected_ids(config, c.split_case(case)[0]), runs / stage / c.stem(config, case, memory, run)
        if not o.force and finished(p, ids, sims[config][1]): print(f"{p.name}：已經有結果，略過"); continue
        jobs.append((config, case, memory, run, ids, p, job_of(config, case, memory, stage, o.inject, o.mem_inject, o.trace)))
    now, bad = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"), []

    def done(j, r, start, sim):
        config, case, memory, run, ids, p, _ = j
        store(p, header(config, case, memory, run, stage, o.inject, ids, sim, r["lines"], frozen[config], start), r, stage)
        if r["rc"]: bad.append(p.name)
        print(f"{p.name}：結束碼 {r['rc']}" + (f"，{r['wall_s']:.0f} 秒" if stage == "measure" or c.config_of(config)["dim"] == 16 else ""), flush=True)

    if o.where == "modal":
        modal_batch(jobs, sims, done, now); return len(bad)

    def one(j):
        config, case = j[0], j[1]
        with tempfile.TemporaryDirectory(dir=runs, prefix=".tmp-") as d:
            start = now(); done(j, simulate.execute(sims[config][0], c.files_of(config, c.split_case(case)[0])["elf"], d, j[6], TIMEOUT), start, sims[config][1])
    runs.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(o.j) as pool: list(pool.map(one, jobs))
    return len(bad)


def modal_batch(jobs, sims, done, now):
    """交給 p5b_modal.py：一個模擬一個容器。那邊只回傳濾過的內容，所以本機也不會看到功能測試的 cycle 數。"""
    if not jobs: return
    with tempfile.TemporaryDirectory(dir=c.W, prefix=".tmp-") as d:
        d, start = Path(d), now()
        c.Path(d / "jobs.json").write_text(c.json.dumps([dict(id=j[5].name, config=j[0], elf=str(c.files_of(j[0], c.split_case(j[1])[0])["elf"]), elf_sha256=j[4]["elf"], sim_sha256=sims[j[0]][1], key=c.json.loads(sims[j[0]][0].with_name("sim.json").read_text())["key"], job=j[6], timeout=TIMEOUT) for j in jobs]))
        r = subprocess.run(["modal", "run", f"{MODAL}::sweep", "--jobs", str(d / "jobs.json"), "--out", str(d / "out")], cwd=MODAL.parent,
                           env={**os.environ, "P5B_SIM_MEM": "4096"} if any(c.config_of(j[0])["dim"] == 64 for j in jobs) else None)
        for j in jobs:
            f = d / "out" / f"{j[5].name}.json"
            if not f.exists(): print(f"{j[5].name}：沒有結果"); done(j, dict(rc=96, lines=[], files={}, wall_s=0), start, sims[j[0]][1]); continue
            v = c.json.loads(f.read_text())
            done(j, dict(v, files={x: d / "out" / f"{j[5].name}{x}" for x in v["files"]}), start, v["sim_sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["list", "batch", "run", "gate"]); ap.add_argument("args", nargs="*")
    ap.add_argument("--measure", action="store_true"); ap.add_argument("--run", type=int, default=1); ap.add_argument("--where", choices=["mac", "modal"], default="mac"); ap.add_argument("--runs")
    ap.add_argument("-j", type=int, default=4, choices=range(1, 5)); ap.add_argument("--only", default=""); ap.add_argument("--force", action="store_true")
    ap.add_argument("--inject", type=int, default=0); ap.add_argument("--mem-inject", type=int, default=0); ap.add_argument("--trace", action="store_true")
    o = ap.parse_args()
    try:
        if o.what == "gate":
            bad = 0
            for conf in ("one64_dp", "quad64_dp"):
                try: print(f"{conf}：可以量，預測的 commit 是 {gate(conf, 'measure')[0]}")
                except Refused as e: bad += 1; print(f"{conf}：拒絕，{e}")
            return bad
        if o.what == "run":
            if len(o.args) != 3 or o.args[0].removesuffix("_q12") not in c.CONFIGS or o.args[2] not in c.MEMORIES: sys.exit(__doc__)
            c.split_case(o.args[1]); return run_all([(*o.args, o.run)], "measure" if o.measure else "func", o)
        if o.args not in (["func"], ["measure"]): sys.exit(__doc__)
        todo = [x for x in plan(o.args[0]) if re.search(o.only, c.stem(*x))]
        if o.what == "list": print("\n".join(c.stem(*x) for x in todo)); print(f"共 {len(todo)} 個"); return 0
        return run_all(todo, o.args[0], o)
    except (Refused, ValueError) as e: sys.exit(f"拒絕：{e}")


if __name__ == "__main__": sys.exit(bool(main()))
