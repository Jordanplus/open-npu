#!/usr/bin/env python3
"""產生 configs/*.json（ONNXim 原生格式）。檔名規則見 docs/data-structures.md §5.2。

用法：gen_configs.py                                   產生校正用的基準設定與 LLM、ResNet-50 掃描用的設定（llm.py 的 POINTS、resnet.py 的 RESNET_POINTS）
      gen_configs.py --dim 128 --stacks 2 --dma 512 --spad 4096 --acc 1024 [--cores 1]   多產生一個
      gen_configs.py --check                           檢查 repo 裡的檔案和腳本產生的是否相同
共同條件：NPU 1 GHz、INT8（precision 1）、HBM2 每個 stack 8 個 128-bit channel、2 Gb/s、256 GB/s。
"""
import argparse, sys
import sys; sys.dont_write_bytecode = True  # noqa: E702
from lib import *
from llm import POINTS
from resnet import RESNET_POINTS

BASE = [dict(dim=d, stacks=s, dma=256 * s, spad=256, acc=64, cores=1) for d in (16, 32) for s in (1, 2, 4)]
BASE += [dict(p, cores=1) for p in {config_name(p["dim"], p["stacks"], p["dma"], p["spad"], p["acc"]): p for _, p in POINTS + RESNET_POINTS}.values()]


def name(a):
    return config_name(a["dim"], a["stacks"], a["dma"], a["spad"], a["acc"], a["cores"])


def text(a):
    return json.dumps(make_config(a["dim"], a["stacks"], a["dma"], a["spad"], a["acc"], a["cores"]), indent=2) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    for k, v in dict(dim=None, stacks=1, dma=256, spad=256, acc=64, cores=1).items():
        ap.add_argument(f"--{k}", type=int, default=v)
    o = vars(ap.parse_args())
    if o.pop("check"):
        bad = [name(a) for a in BASE if not (f := HERE / f"configs/{name(a)}.json").exists() or f.read_text() != text(a)]
        print("PASS" if not bad else f"FAIL：{bad}")
        sys.exit(bool(bad))
    for a in ([o] if o["dim"] else BASE):
        (HERE / f"configs/{name(a)}.json").write_text(text(a))
        print(name(a))
