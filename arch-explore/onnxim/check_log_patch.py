#!/usr/bin/env python3
"""確認 patches/onnxim-0001 與 0004（加記錄用的 log）不改變計時：用沒有這兩個 patch（其他都有）的原始碼另編一個 Simulator，逐案比較總 cycle 數。

用法：.work/onnxim/venv/bin/python check_log_patch.py；結束碼 0 = 全部相同。先執行過 setup.sh。
另外跑上游自己的 ResNet-18 範例與 128x128、HBM2 設定，確認一般模型也能跑完；以及 Llama 3 8B 的 decode 與 prefill 各一個設定、ResNet-50 的兩種算法。
"""
import sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
import resnet
from llm import *


def finish(simulator, cfg, models, home, log):
    r = subprocess.run([str(simulator), "--config", str(cfg), "--models_list", str(models)], capture_output=True, text=True,
                       cwd=WORK, env={**os.environ, "ONNXIM_HOME": str(home)})
    Path(log).write_text(r.stdout + r.stderr)
    err = log_errors(r.stdout + r.stderr, r.returncode)
    return err or parse(r.stdout)["sim_cycles"]


if __name__ == "__main__":
    NOLOG = build_variant("no_log_patch", ["onnxim-0004-op-log.patch", "onnxim-0001-log-and-tools.patch"], reverse=True, only="src/*")
    assert b"OPENNPU" not in NOLOG.read_bytes() and b"OPENNPU" in (BIN / "Simulator").read_bytes()
    stage(); D = LOGS / "log_patch"; D.mkdir(exist_ok=True)
    jobs = [("resnet18_upstream_ws128", SRC / "configs/systolic_ws_128x128_c4_simple_noc_tpuv4_half_ramulator2.json", SRC / "example/models_list.json", SRC)]
    for dim, case in ((16, (128, 128, 128)), (32, (128, 1024, 64)), (16, (1, 256, 256))):
        m = write_model(*case)
        c, l = D / f"{m}_ws{dim}.config.json", D / f"{m}.models.json"
        c.write_text(json.dumps(make_config(dim))); l.write_text(json.dumps({"models": [{"name": m, "batch_size": 1}]}))
        jobs.append((f"{m}_ws{dim}", c, l, HOME))
    bad = 0
    for name, c, l, h in jobs:
        a, b = (finish(s, c, l, h, D / f"{name}_{t}.log") for s, t in ((NOLOG, "without"), (BIN / "Simulator", "with")))
        ok = a == b and isinstance(a, int); bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: 沒有 patch {a}，有 patch {b}")
    for w, p in (("llama3-8b-decode-b8", pt(128)), (P512, pt(128, spad=1024))):
        a, b = (parse(run_layers(make_config(*p.values()), w, D / f"{w}_{t}.log", simulator=s)[0])["sim_cycles"] for s, t in ((NOLOG, "without"), (None, "with")))
        bad += (diff := a != b or not a)
        print(f"{'FAIL' if diff else 'PASS'} {w} {name_of(p)}: 沒有 patch {a}，有 patch {b}")
    for w in resnet.RESNETS:
        p, m = pt(128), resnet.build_model(w)
        a, b = (parse(resnet.run_model(make_config(*p.values()), m, D / f"{w}_{t}.log", simulator=s)[0])["sim_cycles"] for s, t in ((NOLOG, "without"), (None, "with")))
        bad += (diff := a != b or not a)
        print(f"{'FAIL' if diff else 'PASS'} {w} {name_of(p)}: 沒有 patch {a}，有 patch {b}")
    sys.exit(bool(bad))
