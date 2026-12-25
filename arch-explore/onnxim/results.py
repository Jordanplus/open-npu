"""results.csv 的欄位與寫檔。欄位說明見 docs/data-structures.md §5.4。只用標準函式庫。

各工作負載的腳本各自更新自己的列：save(rows, 工作負載名稱的開頭)，不會動到別的工作負載。
"""
import csv
from lib import HERE

PATH = HERE / "results.csv"
KEY = ["config", "workload"]
RESULT = ["sim_cycles", "simulated_layers", "model_layers", "output_layer_cycles", "model_cycles", "dram_bytes", "dram_utilization", "array_utilization",
          "tokens_per_s", "read_bytes", "write_bytes", "no_compute_fraction", "vector_only_fraction"]       # checker 不是 PASS 時全部留空
SETUP = ["array_dim", "stacks", "dma_bytes_per_cycle", "spad_kib", "acc_kib", "batch", "new_tokens", "context_tokens", "mac_ops"]
P4A = ["p4a_compute_cycles", "p4a_transfer_bytes", "p4a_lower_cycles", "p4a_upper_cycles", "p4a_limited_by", "position"]
FIELDS = KEY + RESULT + SETUP + P4A + ["checker", "log", "output_layer_log"]


def load(path=PATH):
    return list(csv.DictReader(path.open())) if path.exists() else []


def write(path, rows, fields=None):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields or list(rows[0]), lineterminator="\n", restval="")
        w.writeheader(); w.writerows(rows)


def save(rows, prefix):
    """rows 取代 results.csv 中 workload 以 prefix 開頭的列，其他列不變。"""
    assert all(r["workload"].startswith(prefix) for r in rows) and len({(r["config"], r["workload"]) for r in rows}) == len(rows)
    for r in rows:
        if r["checker"] != "PASS":
            r.update({k: "" for k in RESULT + ["position"]})
    # LLM 在前、ResNet-50 在後，和哪個腳本先跑無關
    write(PATH, sorted([r for r in load() if not r["workload"].startswith(prefix)] + rows, key=lambda r: r["workload"].startswith("resnet50")), FIELDS)
