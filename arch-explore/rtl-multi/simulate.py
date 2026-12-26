"""執行一次 RTL 模擬，回傳要存檔的內容。Mac（run.py）與 Modal 的容器共用這一份，所以只用標準函式庫。

功能測試時，模擬器印的東西先留在記憶體，濾掉 cycle 數才交出去，不直接寫到磁碟或螢幕；逾時與中途失敗也一樣（project-plan.md §3.6「先預測後量測」）。
"""
import re, subprocess, time
from pathlib import Path

FILE_LIMIT_KIB, LOG_LIMIT = 200_000_000 // 1024, 10_000_000      # 單一輸出檔、log 的上限；超過就停止並判 FAIL
EXT = (".rd", ".wr", ".stall", ".dram", ".trace")


def command(sim, elf, out, job):
    """job：model（m1、m2）、latency、yaml、measure、active、inject、mem_inject、trace、dump（T 沒有輸出區，不存 DRAM 也不寫 monitor 的檔案）、max_cycles。"""
    a = [f"+mem_model={job['model']}", f"+mem_latency={job['latency']}" if job["model"] == "m1" else f"+mem_config={job['yaml']}", f"+p5b_active={job['active']}", f"+p5b_inject={job['inject']}"]
    if job["dump"]: a += [f"+mem_dump={out}.dram", f"+p5b_out={out}"]
    if job["measure"]: a.append("+p5b_measure")
    if job.get("mem_inject"): a.append(f"+mem_inject={job['mem_inject']}")
    if job.get("trace"): a.append(f"+mem_trace={out}.trace")
    return [str(sim), "+permissive", f"+loadmem={elf}", f"+max-cycles={job['max_cycles']}", *a, "+permissive-off", str(elf)]


def keep(lines, measure):
    """存進 .log 的行：程式與記憶體模型的固定格式，以及錯誤訊息。其餘（例如 Verilator 結尾印的模擬時間與執行時間）丟掉，兩次執行才能逐字比。
    功能測試的錯誤訊息裡，數字可能是時間，換成 -。"""
    out = []
    for l in lines:
        if re.search(r"Error|Assertion|FAILED|error:", l): out.append(l if measure else re.sub(r"\d+", "-", l))
        elif l.startswith(("P5B ", "AE ", "MEM ")): out.append(l)
    return out


def execute(sim, elf, work, job, timeout):
    """回傳 dict(rc, lines, files={副檔名: 路徑}, wall_s)。rc = 124 是逾時，125 是 log 太大。"""
    out, t, size, lines = Path(work) / "out", time.time(), 0, []
    cmd = ["bash", "-c", f"ulimit -f {FILE_LIMIT_KIB}; exec \"$@\"", "sim", "timeout", str(timeout), *command(sim, elf, out, job)]
    p = subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for l in p.stdout:
        size += len(l); lines.append(l.rstrip("\n"))
        if size > LOG_LIMIT: p.terminate(); break        # timeout 會把 SIGTERM 轉給模擬器
    rc = p.wait()
    return dict(rc=125 if size > LOG_LIMIT else rc, lines=keep(lines, job["measure"]), files={x: Path(f"{out}{x}") for x in EXT if Path(f"{out}{x}").exists()}, wall_s=round(time.time() - t, 1))
