#!/usr/bin/env python3
"""coral_npu 模組與 A53 主機韌體的 regression test（使用 STUB 後端，不需要正式 NPU 模擬器）。

三組檢查：
  positive test  暫存器測試與 demo 流程必須 PASS，答對張數必須是預先算好的 4/5
  negative test  NPU 程式故意 fault／不停止／資料未還原、影像包損壞時，韌體必須印 FAIL 並計數
  bug injection  在模組原始碼副本植入錯誤，暫存器測試必須在指定的檢查項 FAIL

所有產物寫在 <repo>/.work/qbox_side/regression/。用法：regression.py [--qbox <路徑>]
"""
import argparse
import concurrent.futures as cf
import pathlib
import re
import shutil
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
MOD = HERE.parent
VP = MOD.parent
ROOT = VP.parent
OUT = ROOT / ".work/qbox_side/regression"

ap = argparse.ArgumentParser()
ap.add_argument("--qbox", type=pathlib.Path, default=ROOT.parent / "qbox")
QBOX = ap.parse_args().qbox.resolve()

# 名稱、原文、植入的錯誤、必須 FAIL 的檢查項
BUGS = [
    ("reset_value", "m_reset_control = RST_RESET | RST_CLOCK_GATE;", "m_reset_control = RST_RESET;",
     "reset value RESET_CONTROL=3"),
    ("status_writable", "        return hit;\n", "        return true;\n", "寫 STATUS 產生 external abort"),
    ("ignore_clock_gate", "return (m_reset_control & RST_CLOCK_GATE) != 0;", "return false;",
     "放開重置但 clock 關閉"),
    ("irq_never_raised", "irq_out->write((v & (ST_HALTED | ST_FAULT)) != 0);", "irq_out->write(false);",
     "HALTED 時中斷線 high"),
    ("irq_not_cleared", "if (irq_out.size()) irq_out->write(", "if (irq_out.size() && v) irq_out->write(",
     "拉回重置後中斷線 low"),
    ("fault_lost", "status = ST_HALTED | ST_FAULT; /* RTL", "status = ST_HALTED; /* RTL", "ebreak 後 STATUS=HALTED|FAULT"),
    ("mtval_not_cleared", "s.mcause == MCAUSE_USAGE_FAULT ? 0 : s.mtval;", "s.mcause == MCAUSE_USAGE_FAULT ? s.mtval : s.mtval;",
     "FAULT 時 mtval=0"),
    ("wfi_as_halted", "} else if (s.halted) {", "} else if (true) {", "wfi 不算 HALTED"),
    ("bad_address_ok", "trans.set_response_status(tlm::TLM_ADDRESS_ERROR_RESPONSE);",
     "trans.set_response_status(tlm::TLM_OK_RESPONSE);", "0x201000"),
    ("reset_clears_tcm", "                m_core_csr.fill(0);\n",
     "                m_core_csr.fill(0);\n                std::fill(m_tcm.begin(), m_tcm.end(), 0);\n", "重置不清除 TCM"),
    ("pc_ignored", "job->pc = m_pc_start & ~3u;", "job->pc = 0;", "ebreak 後 STATUS=HALTED|FAULT"),
]


def sh(cmd, log):
    with open(log, "wb") as f:
        rc = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, timeout=600).returncode
    if rc:
        sys.exit(f"FAIL：指令失敗（{rc}），見 {log}\n  " + " ".join(map(str, cmd)))


def build_module(bdir, src=None):
    bdir.mkdir(parents=True, exist_ok=True)
    extra = [f"-DCORAL_NPU_SRC={src}"] if src else []
    sh(["cmake", "-G", "Ninja", "-S", MOD, "-B", bdir, f"-DQBOX_DIR={QBOX}", *extra], bdir / "configure.log")
    sh(["cmake", "--build", bdir, "-j", "3"], bdir / "build.log")


def simulate(name, moddir, elf, npu=None, clk="10"):
    log = OUT / "logs" / f"{name}.log"
    cmd = [VP / "platform/run.sh", "-b", OUT / "build/libcoral_stub.dylib", "-m", moddir, "-t", "30", "-c", clk, "-l", log]
    if npu:
        cmd += ["-n", npu, "-i", npu / "images.bin"]
    rc = subprocess.run([str(c) for c in cmd + [elf]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    return rc, log.read_text(errors="replace").splitlines(), log


def firmware(name, gen_args=(), defines=()):
    d = OUT / "fw" / name
    d.mkdir(parents=True, exist_ok=True)
    sh([sys.executable, HERE / "gen_stub_images.py", d, *gen_args], d / "gen.log")
    sh([VP / "fw/host/build.sh", d, d, *defines], d / "build.log")
    return d


results = []


def report(name, ok, detail):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + "：" + detail, flush=True)


UNIT = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}


def run_times(lines):
    """每次執行從「開始執行」到「停止」經過的模擬時間（秒）"""
    stamps = []
    for l in lines:
        m = re.match(r"\[coral_npu\] t=([\d.e+]+) (\w+) (開始執行|停止)", l)
        if m:
            stamps.append(float(m[1]) * UNIT[m[2]])
    return [b - a for a, b in zip(stamps[::2], stamps[1::2])]


def has(lines, prefix):
    return [l for l in lines if l.startswith(prefix)]


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "logs").mkdir(parents=True)
    mod = OUT / "build"
    build_module(mod)

    good = firmware("good")
    cases = {
        "ebreak": firmware("ebreak", ["--entry", "ebreak"]),
        "loop": firmware("loop", ["--entry", "loop"], ["-DNPU_TIMEOUT_MS=300"]),
        "no_reload": firmware("no_reload", [], ["-DRELOAD_DTCM=0"]),
        "empty_pack": firmware("empty_pack"),
    }
    (cases["empty_pack"] / "images.bin").write_bytes(struct.pack("<I", 0))

    rc, lines, log = simulate("reg_test", mod, good / "reg_test.elf")
    n = len(has(lines, "PASS "))
    report("暫存器測試", rc == 0 and f"REG_SUMMARY pass={n} fail=0" in lines and n > 0, f"{n} 項檢查，log {log}")

    rc, lines, log = simulate("demo", mod, good / "npu_demo.elf", good)
    want = "NPU_SUMMARY total=5 correct=4 wrong=1 failed=0 irqs=5"
    report("demo 流程", rc == 0 and want in lines and any("[STUB 後端]" in l for l in lines), f"{want}，log {log}")

    # stub 固定回報 5,000,000 cycles；模擬時間不得少於 cycles × period，
    # 多出來的是 A53 local time 領先 SystemC 的量，正常遠小於 5 ms
    for clk in ("10", "20"):
        rc, lines, log = simulate(f"timing_{clk}ns", mod, good / "npu_demo.elf", good, clk)
        t, want_t = run_times(lines), 5_000_000 * int(clk) * 1e-9
        ok = rc == 0 and len(t) == 5 and all(want_t - 1e-9 <= x < want_t + 5e-3 for x in t)
        report(f"模擬時間 {clk} ns", ok, "每次 " + "、".join(f"{x * 1e3:.3f}" for x in t) + f" ms，預期 {want_t * 1e3:.0f} ms")

    expect = {"ebreak": ("result=FAULT npu_status=3", 5), "loop": ("result=TIMEOUT", 5),
              "no_reload": ("result=BAD_INFERENCE_STATUS", 4), "empty_pack": (None, 0)}
    for name, d in cases.items():
        rc, lines, log = simulate(name, mod, d / "npu_demo.elf", d)
        text, count = expect[name]
        got = sum(text in l for l in has(lines, "NPU_RESULT")) if text else len(has(lines, "NPU_RESULT"))
        summary = has(lines, "NPU_SUMMARY")
        ok = rc == 1 and got == count and "NPU_DEMO: FAIL" in lines
        ok = ok and (not text or f"failed={count} " in summary[0])
        report(f"negative test {name}", ok, f"結束碼 {rc}，{summary[0] if summary else '影像包張數檢查擋下'}")

    src = (MOD / "src/coral_npu.cc").read_text()

    def inject(bug):
        name, old, new, check = bug
        if src.count(old) != 1:
            return name, False, "原文在 coral_npu.cc 中不是剛好出現一次，需要更新本測試"
        d = OUT / "bugs" / name
        d.mkdir(parents=True)
        (d / "coral_npu.cc").write_text(src.replace(old, new))
        build_module(d / "build", d / "coral_npu.cc")
        rc, lines, log = simulate("bug_" + name, d / "build", good / "reg_test.elf")
        fails = has(lines, "FAIL ")
        hit = any(check in l for l in fails)
        # 1 = 韌體判定 FAIL；124 = 逾時（例如中斷線放不下來，A53 會一直重複進中斷）
        return name, rc in (1, 124) and hit, f"結束碼 {rc}，{len(fails)} 項 FAIL，" + (f"含「{check}」" if hit else f"沒有「{check}」，log {log}")

    with cf.ThreadPoolExecutor(2) as ex:
        for name, ok, detail in ex.map(inject, BUGS):
            report(f"bug injection {name}", ok, detail)

    print(f"REGRESSION: {'PASS' if all(results) else 'FAIL'}（{sum(results)}/{len(results)}）")
    return 0 if all(results) else 1


sys.exit(main())
