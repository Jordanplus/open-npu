#!/usr/bin/env python3
"""P5b：在 Mac 或 Modal 執行 RTL 模擬，存原始輸出。不判斷結果（由 check.py 做）。檔案格式見 docs/data-structures.md §8.2。

用法（都用 .work/p4d/onnxim/venv/bin/python）：
  run.py list <清單>                            印出清單裡要跑的模擬
  run.py batch <清單> [選項]                     跑整份清單；已經有結果、而且 RTL／程式／資料／模擬器都沒換過的略過
  run.py run <設定> <案例> <記憶體> [選項]       跑一個，例如 run quad16_dp B4 m1_l50。沒有 --measure 就是功能測試，輸出不含任何 cycle 數
  run.py gate                                  列出第三版的 64x64 現在可以做什麼
  run.py gate <設定> <build|func|measure>       只問一件事，可以就回傳 0。build_rtl.sh 與 Modal 的腳本都用這個，條件只寫在這裡
清單（照 project-plan.md §3.6、§3.7、§3.9 的步驟；名稱有 _v3 的是第三版，_v2 的是第二版）：
  func、measure            步驟 1，4 個 16x16 的功能測試與量測
  small_v2                 4 個 16x16、N = 256 的功能測試，案例和 func 的雙 port 相同
  small_v3_func            §3.9 步驟 1：4 個 16x16，候選甲、乙的新位址的功能測試，24 個
  small_v3                 同上的量測：兩種候選的 B1、B4、AIW，加上 AS、AIS，HBM2，8 個。選候選只看 B4，其餘只列出
  step3_v3_func            §3.9 步驟 3：1 個 64x64，只有新的 B 的功能測試，2 個。C、A、T 沿用第二版的功能測試（check.py 會核對 ELF 與模擬器的雜湊）
  step3_v3                 1 個 64x64 的 T、A1、B1、C1，T 的一個重跑一遍，10 個
  step4_v3_func            §3.9 步驟 4：4 個 64x64，新的 B 的功能測試，雙 port 另加只列出的 AS、ASCHK，8 個
  step4_v3                 4 個 64x64 的雙 port 11 個、單 port 3 個，加上只列出的 AS，15 個
  q12_small_func、q12_small  4 個 16x16（N = 128）、Q = 12，只用來確認 patches/tag-queue-entries.patch，隨時可以跑
  step2_v2、step4_v2、step4_v2_more_t、step4_v2_compare、step5_v2_func、step5_v2、q12_v2_func、q12_v2  第二版的，已經結束，只能 list，執行會被拒絕
  step2、step4、step4_more_t、step5_func、step5、q12_func、q12  第一版的，同樣已經結束
選項：--measure、--run N（第幾遍）、--where mac|modal、--runs 目錄（預設 .work/p5b/runs；16x16 在 modal 是 .work/p5b/runs-modal；Q = 12 是 .work/p5b/runs-q12，第三版是 .work/p5b/runs-v3）、-j N（Mac 上同時幾個，最多 4）、--only 正規表示式、--force
      --inject N、--mem-inject N（植入錯誤，給 negative.py 用；要另外指定 --runs）、--trace（另存記憶體請求 .trace，只能和 --measure 一起）

64x64 什麼時候可以做（gate()），前一步沒通過就不做下一步：
  第一、二版    已經結束（§3.7、§3.9），編譯、功能測試、量測一律拒絕，含 Q = 12 與兩種對照
  第三版的編譯  一律拒絕：用第二版在 Modal 編的模擬器
  1 個 64x64    功能測試：候選已經照 §3.9 選好（check.py choice 通過）；預測完整、固定清單 frozen3.sha256 裡每一項（預測、程式、RTL、模擬器、ELF、案例的資料、條件文字、前兩版的預測與清單）的雜湊都相符、已經 commit、
                而且遠端的 main 看得到那個 commit 與清單裡每一個公開的檔案。量測：再加上 14 個功能測試全部 PASS，沒有改位址的案例可以沿用第二版的
  4 個 64x64    功能測試：同上，加上步驟 3（1 個 64x64）已通過，只列出的點也要有結果，而且 C、A、T 的 cycle 數和第二版相同。量測：再加上同一個設定的功能測試（含 attention）全部 PASS、negative.py --quad64 全部符合預期
                設了 P5B_SIM_DIR、P5B_CASES_DIR、P5B_ELF_DIR 時一律拒絕：換掉的檔案不是固定的那一份
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
sys.dont_write_bytecode = True
import check as c
import simulate

MODAL = c.W / "step1/modal/p5b_modal.py"
SAME_TIME = 1_766_707_200                          # 2025-12-26 00:00 UTC，比任何一次執行都早
MAX_CYCLES, TIMEOUT = 3_000_000, 3 * 3600          # 正常約 10 萬 cycles、幾分鐘；這是卡住時的上限


class Refused(Exception): pass


# ---------- 要跑的 ----------
FIRST = ("step2", "step4", "step4_more_t", "step5_func", "step5", "q12_func", "q12")      # 第一版的，已經結束
SECOND = ("step2_v2", "step4_v2", "step4_v2_more_t", "step4_v2_compare", "step5_v2_func", "step5_v2", "q12_v2_func", "q12_v2")      # 第二版的 64x64，已經結束
THIRD = ("small_v3_func", "small_v3", "step3_v3_func", "step3_v3", "step4_v3_func", "step4_v3")
LISTS = ("func", "measure", "small_v2", *THIRD, "q12_small_func", "q12_small", *SECOND, *FIRST)
stage_of = lambda name: "func" if name.endswith("func") or name in ("small_v2", "step2_v2", "step2") else "measure"


def plan(name):
    """[(設定, 案例, 記憶體, 第幾遍)]。func、measure 是步驟 1：dp、sp 的每個案例，兩種記憶體；量測是判斷用的加上找原因用的對照點。"""
    if name not in LISTS: raise ValueError(f"沒有 {name} 這份清單")
    out, dp, sp, big = [], "quad16_dp", "quad16_sp", c.NAMES[3 if "_v3" in name else 2 if "_v2" in name else 1]; one, q12 = big["one"], big["dp"] + "_q12"
    func = lambda conf, cases: [(conf, case, m, 1) for case in cases for m in c.FUNC_MEMORIES]
    func_16 = lambda conf: func(conf, ("ACHK", "AICHK", "A4", "AI4", "B1", "B4", "C1", "C4", "D2", "D1", "D0")) + [(conf, t, "m1_l50", 1) for t in c.STEP1_T]
    work = lambda conf: [(conf, a, "m2", 1) for a in c.WORK_4]
    if name == "func": return func_16(dp) + func_16(sp)
    if name == "small_v2": return func_16("quad16_dp_n256")
    if name == "measure":
        out += [(dp, a, m, 1) for a in ("A1", "A4", "AI1", "AI4") for m in ("m1_l50", "m1_l100", "m2")] + [(dp, a, "m1_l200", 1) for a in ("A1", "AI1")]
        out += [(dp, a, "m2", 1) for a in ("B1", "B4", "C1", "C4", "D2", "D1", "D0")] + [(dp, a, "m1_l50", 1) for a in ("B1", "B4", "C1", "C4")]
        out += [(dp, t, "m1_l50", 1) for t in c.STEP1_T] + [(sp, a, "m2", 1) for a in ("B4", "C4", "D2")]
        return out + [(dp, a, m, 2) for a, m in c.TWICE[dp]]
    points = lambda conf: [(conf, a, m, 1) for a, m in c.POINTS_64[conf]] + [(conf, a, m, 2) for a, m in c.TWICE[conf]]
    if name == "q12_small_func": return func("quad16_dp_q12", c.ALL_4) + [("quad16_dp_q12", t, "m1_l50", 1) for t in c.STEP1_T]      # 案例和 64x64 的相同，另加 T
    if name == "q12_small": return work("quad16_dp_q12")
    if name == "small_v3_func": return [x for ch, cases in c.FUNC_16.items() for x in func(f"quad16_dp_n256_{ch}", cases)]
    if name == "small_v3": return [(f"quad16_dp_n256_{ch}", a, "m2", 1) for ch, cases in c.FUNC_16.items() for a in cases if not a.endswith("CHK")]
    if name == "step3_v3_func": return func(one, ("B1",))
    if name == "step3_v3": return points(one)
    if name == "step4_v3_func": return [x for k in ("dp", "sp") for x in func(big[k], [a for a in c.FUNC_4[big[k]] if c.split_case(a)[0] in c.MOVED])]
    if name == "step4_v3": return points(big["dp"]) + work(big["sp"])
    if name == "step4_v2_compare": return [(conf, a, m, 1) for conf in c.COMPARE for a, m in c.POINTS_64[conf]]
    step = name.replace("_v2", "")                                      # 下面兩版的案例相同，只差設定
    if step == "step2": return func(one, c.FUNC_1)
    if step == "step4": return points(one)
    if step == "step4_more_t": return [(one, t, "m1_l50", 1) for t in c.STEP4_T_MORE]
    if step == "step5_func": return func(big["dp"], c.FUNC_4[big["dp"]]) + func(big["sp"], c.FUNC_4[big["sp"]])
    if step == "step5": return points(big["dp"]) + work(big["sp"])
    if step == "q12_func": return func(q12, c.FUNC_4[q12])
    return work(q12)                                                    # q12


# ---------- 64x64 的限制 ----------
def gate(config, stage, root=c.ROOT):
    """stage：build（編譯模擬器）、func、measure。可以執行就回傳（預測的 commit, 固定清單的雜湊），不可以就停止。"""
    if stage not in ("build", "func", "measure"): raise ValueError(f"沒有 {stage} 這個階段")
    if c.config_of(config)["dim"] != 64: return "-", "-"
    if e := c.other_places(): raise Refused("；".join(e))
    if (v := c.version_of(config)) < c.NOW: raise Refused(f"{config} 是第{'一' if v == 1 else '二'}版的設定，已經結束（project-plan.md {'§3.7、D21' if v == 1 else '§3.9、D22'}），不可以再編譯、執行；第三版的名稱有 _n256_ch")
    if stage == "build": raise Refused(f"{config} 不另外編譯，用 {c.rtl_of(config)} 在 Modal 編的模擬器")
    if e := c.frozen_errors(root) or c.choice_errors(root): raise Refused("；".join(e))
    commit, _, e = c.push_state(root)
    if not e and c.config_of(config)["harts"] > 1: e = c.step3_errors(root)
    if not e and stage == "measure": e = c.func_errors(config) or (c.negative_errors("quad64", root) if c.config_of(config)["harts"] > 1 else [])
    if e: raise Refused("；".join(e))
    return commit, c.sha(Path(root) / c.FROZEN[c.NOW])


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


def monitors(rtl):
    """這份 RTL 的模擬器可以用哪幾份 monitor 編：第一版的不重編，所以是 frozen.sha256 記的那一份（16x16 也可以是現在的）；第二、三版只有現在的。"""
    now, first = c.sha(c.HERE / "dma_monitor.sv"), c.frozen_rows(c.ROOT, 1)[c.RTL_MULTI + "dma_monitor.sv"]
    return (now,) if c.version_of(rtl) > 1 else (first,) if c.config_of(rtl)["dim"] == 64 else (first, now)


def sim_of(config, where):
    config = c.rtl_of(config); d = c.sim_dir() / f"{config}{'_modal' if where == 'modal' else ''}"
    if not (d / "sim.json").exists(): sys.exit(f"還沒有 {config} 的模擬器（{where}）")
    want = c.json.loads((d / "sim.json").read_text())
    if want["rtl_sha256"] != c.sha(c.W / f"rtl/{config}.sha256"): sys.exit(f"{config} 的模擬器不是用現在的 RTL 編的")
    if "P5B_SIM_DIR" not in os.environ:                # monitor 與記憶體模型改過之後，舊的模擬器不可以再用；兩個平台也才會是同一份
        now = dict(monitor_sha256=monitors(config), memory_sha256=((c.W / "memlib/mac/memory.sha256").read_text().strip(),))
        if bad := [k for k, v in now.items() if want.get(k) not in v]: sys.exit(f"{config} 的模擬器（{where}）不是用現在的 {'、'.join(bad)} 編的")
    if where == "mac" and c.sha(d / "sim") != want["sim_sha256"]: sys.exit(f"{config} 的模擬器和 sim.json 不同")
    return d / "sim", want["sim_sha256"]


def finished(prefix, ids, sim):
    f = Path(f"{prefix}.log")
    if not f.exists(): return False
    l = c.read_log(f); h = l["header"]
    return l["rc"] == 0 and all(h.get(k) == ids[k] for k in ("rtl", "elf", "data")) and h.get("sim") == sim


def run_all(todo, stage, o):
    """todo：[(設定, 案例, 記憶體, 第幾遍)]。回傳結束碼不是 0 的個數。"""
    if not todo: raise Refused("沒有符合的模擬")
    homes, small = {c.runs_of(x[0]) for x in todo}, all(c.config_of(x[0])["dim"] == 16 for x in todo)
    if len(homes) > 1: raise Refused("Q = 12、第三版與其他設定的結果要分開放，不可以一起跑")
    home = homes.pop(); runs = Path(o.runs or (c.W / "runs-modal" if o.where == "modal" and small and home == c.RUNS else home)).resolve(); formal = [x.resolve() for x in (c.RUNS, *(c.RUNS.with_name(f"runs-{k}") for k in ("q12", "v3", "modal")))]
    if runs in formal[:3] and runs != home.resolve(): raise Refused(f"{todo[0][0]} 的結果要放在 {home.name}/，不可以放進 {runs.name}/，CSV 會混在一起")
    if (o.inject or o.mem_inject) and runs in formal: raise Refused("植入錯誤的結果不可以放進正式的目錄，請用 --runs 指定別的目錄")
    if bad := [c.stem(*x) for x in todo if c.split_case(x[1])[1] > c.config_of(x[0])["harts"]]: raise Refused(f"{'、'.join(bad)}：要工作的陣列比 SoC 有的多")
    confs = dict.fromkeys(x[0] for x in todo); frozen, sims, jobs = {x: gate(x, stage) for x in confs}, {x: sim_of(x, o.where) for x in confs}, []      # 一個設定只問一次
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
            if o.args and (len(o.args) != 2 or o.args[0] not in (*c.CONFIGS, *c.Q12) or o.args[1] not in ("build", "func", "measure")): sys.exit(__doc__)
            bad, name = 0, dict(build="編譯", func="功能測試", measure="量測")
            for conf, stage in [o.args] if o.args else [(conf, x) for conf in c.NAMES[c.NOW].values() for x in name]:
                try: gate(conf, stage); print(f"{conf} {name[stage]}：可以")
                except Refused as e: bad += 1; print(f"{conf} {name[stage]}：拒絕，{e}")
            return bad
        if o.what == "run":
            if len(o.args) != 3 or o.args[0] not in (*c.CONFIGS, *c.Q12) or o.args[2] not in c.MEMORIES: sys.exit(__doc__)
            c.split_case(o.args[1]); return run_all([(*o.args, o.run)], "measure" if o.measure else "func", o)
        if len(o.args) != 1 or o.args[0] not in LISTS: sys.exit(__doc__)
        todo = [x for x in plan(o.args[0]) if re.search(o.only, c.stem(*x))]
        if o.what == "list": print("\n".join(c.stem(*x) for x in todo)); print(f"共 {len(todo)} 個"); return 0
        return run_all(todo, stage_of(o.args[0]), o)
    except (Refused, ValueError) as e: sys.exit(f"拒絕：{e}")


if __name__ == "__main__": sys.exit(bool(main()))
