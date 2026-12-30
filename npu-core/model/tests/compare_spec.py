# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""規格書的表格和模型的 ir.json、ports.json、標頭檔逐項比對；只有一邊有的也算不同。由 run_tests.py 呼叫。
compare()：比對；selftest()：每一類各植入一個錯誤，確認比對抓得到
"""
import json, math, re
from pathlib import Path

NPU = Path(__file__).resolve().parents[2]
FILES = {"spec": "spec/npu_core_spec.md", "ir": "model/ir.json", "ports": "model/ports.json", "func": "model/npu_core_func.h", "vp": "model/npu_core_vp.h"}
DIMS = (4, 16, 64)
num = lambda x: int(str(x).replace(",", ""), 0)


def tables(text):
    """每張表：(所在的標題, 表名那一行, [欄名], [{欄名: 內容}])。"""
    head = caption = ""; lines = text.splitlines(); i = 0
    cells = lambda x: [c.strip().strip("`") for c in x.strip().strip("|").split("|")]
    while i < len(lines):
        x = lines[i]
        if x.startswith("#"): head = x
        elif x.startswith("Table "): caption = x
        elif x.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-:| ]+\|$", lines[i + 1]):
            cols, rows = cells(x), []; i += 2
            while i < len(lines) and lines[i].startswith("|"): rows.append(dict(zip(cols, cells(lines[i])))); i += 1
            yield head, caption, cols, rows; continue
        i += 1


def width(expr, dim):
    if not re.fullmatch(r"[0-9DIM+\-*() ]+", str(expr)): raise ValueError(f"寬度的寫法不支援：{expr}")
    return eval(str(expr), {"DIM": dim})


def put(d, key, value):
    if key in d: raise ValueError(f"重複的名稱：{key}")
    d[key] = value


def from_spec(text):
    """衍生常數另外照規格書自己的公式欄重算，再核對 bank 數 × 每個 bank 的列數 = 總列數。回傳 (各類別的內容, 常數不對的地方)。"""
    bad = []; s = {k: {} for k in ("暫存器", "欄位", "port", "參數", "位址區塊", "常數", "指令")}; formula = {}
    for head, caption, cols, rows in tables(text):
        has = lambda *names: all(n in cols for n in names)
        for r in rows:
            if has("Offset", "Name", "Access", "Reset value"): put(s["暫存器"], r["Name"], (r["Offset"], r["Access"], r["Reset value"]))
            elif has("Bits", "Name", "Access", "Reset value"):
                reg = re.search(r"(\w+) register", head)[1]; off = re.search(r"offset (\w+)", caption)[1]; msb, _, lsb = r["Bits"].strip("[]").partition(":")
                put(s["欄位"], f"{reg}.{r['Name']}", (off, int(msb), int(lsb or msb), r["Access"], r["Reset value"]))
            elif has("Port", "Direction", "Width"): put(s["port"], r["Port"], (r["Direction"], *(width(r["Width"], d) for d in DIMS)))
            elif has("Name", "Default", "Allowed values"): put(s["參數"], r["Name"], (num(r["Default"]), allowed := tuple(sorted(num(x) for x in r["Allowed values"].split(","))), (allowed[0], allowed[-1])))
            elif has("Block", "Base address", "Size (bytes)"): put(s["位址區塊"], r["Block"], (num(r["Base address"]), num(r["Size (bytes)"]), num(r["Data width (bits)"])))
            elif has("Name", "DIM = 4", "DIM = 16", "DIM = 64"): put(s["常數"], r["Name"], tuple(num(r[f"DIM = {d}"]) for d in DIMS)); formula[r["Name"]] = r["公式"]
            elif has("OP", "名稱"): put(s["指令"], r["名稱"], num(r["OP"]))
    for k, v in s.items():
        if not v: raise ValueError(f"規格書裡找不到「{k}」的表")
    bits = s["位址區塊"]["csr"][2]; s["暫存器"] = {n: (*v, bits) for n, v in s["暫存器"].items()}; c = s["常數"]
    for n, f in formula.items():
        if not re.fullmatch(r"(log2|DIM|[\d×+() ])+", f): raise ValueError(f"{n} 的公式寫法不支援：{f}")
        if (want := tuple(eval(f.replace("×", "*"), {"DIM": d, "log2": math.log2}) for d in DIMS)) != c[n]: bad.append(f"{n} 是 {c[n]}，由公式 {f} 算是 {want}")
    for a, b, whole in (("SP_BANKS", "SP_BANK_ROWS", "SP_ROWS"), ("ACC_BANKS", "ACC_BANK_ROWS", "ACC_ROWS")):
        if tuple(x * y for x, y in zip(c[a], c[b])) != c[whole]: bad.append(f"{a} × {b} 不等於 {whole}")
    mask = sum(((2 << hi) - (1 << lo)) for n, (_, hi, lo, access, _) in s["欄位"].items() if n.startswith("CMD_PUSH.") and access == "RW")
    if (said := re.findall(r"可以寫入並讀回的 bits 是 `(0x[0-9A-F]+)`", text)) != [f"0x{mask:08X}"]: bad.append(f"CMD_PUSH 可以讀回的 bits 寫成 {said}，由欄位表算是 0x{mask:08X}")
    return s, bad


def from_model(ir, ports, func, vp, allowed):
    """allowed：實際建立模型時可以用的 DIM。標頭檔的暫存器位址與 ERROR 的 bit 一起核對。"""
    ir, ports = json.loads(ir), json.loads(ports)["ports"]; m = {k: {} for k in ("暫存器", "欄位", "port", "參數", "位址區塊", "常數", "指令")}; bad = []
    for r in ir["registers"]:
        put(m["暫存器"], r["name"], (r["offset"], r["access"], r["resetValue"], r["width"]))
        for f in r["fields"]: put(m["欄位"], f"{r['name']}.{f['name']}", (r["offset"], *f["bitRange"], f["access"], f["resetValue"]))
    for p in ports: put(m["port"], p["name"], (p["direction"], *(width(p["width"], d) for d in DIMS)))
    args = re.findall(r"^\s*unsigned \w+ = (\d+)[,)].*?// ([A-Z]\w*)(?:.*\[(\d+),(\d+)\])?", vp, re.M)       # 註解最後的 [最小,最大] 會變成匯出參數的範圍
    for default, name, lo, hi in args: put(m["參數"], name, (int(default), tuple(allowed), (int(lo), int(hi)) if lo else None))
    m["位址區塊"]["csr"] = (0, num(ir["ip"]["busAttributes"]["decodeRegionBytes"]), ir["ip"]["dataWidth"])
    const = {n: eval(re.sub(r"(?<=\d)u\b", "", v)) for n, v in re.findall(r"^constexpr \w+ (\w+) = ([^;]+);", func, re.M)}
    geo = re.search(r"explicit Geometry\(unsigned d\) : (.*?) \{\}", func)[1]; ctz = lambda d: (d & -d).bit_length() - 1
    size = {n: tuple(eval(e.replace("__builtin_ctz", "ctz"), {"d": d, "ctz": ctz}) for d in DIMS) for n, e in re.findall(r"(\w+)\((.*?)\)(?:, (?=\w+\()|$)", geo)}
    for a, b in (("SP_ROWS", "sp_rows"), ("ACC_ROWS", "acc_rows"), ("SUM_W", "sum_w")): m["常數"][a] = size[b]
    m["常數"]["QDEPTH"] = (const["QDEPTH"],) * 3
    m["指令"] = {n: int(v) for n, v in re.findall(r"(\w+) = (\d+)", re.search(r"enum Op[^{]*\{(.*?)\}", func)[1])}
    for n, (off, *_ ) in m["暫存器"].items():
        if const.get(n) != num(off): bad.append(f"標頭檔的 {n} 是 {const.get(n)}，ir.json 是 {off}")
    for n, (_, msb, lsb, *_ ) in m["欄位"].items():
        reg, f = n.split(".")
        if reg == "ERROR" and const.get(f) != 1 << lsb: bad.append(f"標頭檔的 {f} 是 {const.get(f)}，ir.json 是 bit {lsb}")
    for reg in ("CMD_ACC", "CMD_PUSH"):
        mask = sum((2 << msb) - (1 << lsb) for n, (_, msb, lsb, *_ ) in m["欄位"].items() if n.startswith(reg + "."))
        if const.get(reg + "_MASK") != mask: bad.append(f"標頭檔的 {reg}_MASK 是 {const.get(reg + '_MASK')}，由 ir.json 的欄位算是 {mask}")
    if (names := re.findall(r"struct (\w+) : sc_core::sc_module", vp)) != [ir["ip"]["name"]]: bad.append(f"sc_module 是 {names}，ir.json 是 {ir['ip']['name']}")
    if m["port"].get("paddr_i", (0, 0))[1] != ir["ip"]["addrWidth"]: bad.append("paddr_i 的寬度和 ir.json 的 addrWidth 不同")
    return m, bad


def compare(text, allowed):
    """回傳 {類別: [不同的地方]}。"""
    try: s, wrong = from_spec(text["spec"]); m, bad = from_model(*(text[k] for k in ("ir", "ports", "func", "vp")), allowed)
    except (ValueError, KeyError, TypeError, IndexError) as e: return {"讀檔": [f"{type(e).__name__}: {e}"]}
    out = {}
    for k in s:
        diff = [f"{n}：規格書 {s[k][n]}，模型 {m[k][n]}" for n in s[k] if n in m[k] and s[k][n] != m[k][n]] + [f"{n}：只有模型有" for n in m[k] if n not in s[k]]
        only = [n for n in s[k] if n not in m[k] and not (k == "常數" and n in SPEC_ONLY)]; out[k] = diff + [f"{n}：只有規格書有" for n in only]
    out["規格書的常數和公式"] = wrong; out["標頭檔和 ir.json"] = bad
    return out


SPEC_ONLY = {"ROW_W", "SP_BANKS", "SP_BANK_ROWS", "ACC_BANKS", "ACC_BANK_ROWS", "ACC_W", "MIN_GAP"}      # bank、寬度與間隔不影響結果，模型沒有；只和規格書的公式核對
count = lambda text: {k: len(v) for k, v in from_spec(text["spec"])[0].items()}

cell = lambda name, old: re.compile(rf"(?<=\n)(\|[^|\n]*\| `{name}` \|.*\| ){old}(?= \|\n)")        # 名稱在第 2 欄的那一列的最後一欄；不受說明文字影響
row = lambda name: re.compile(rf"(?<=\n)()\| `{name}` \|.*")                                           # 名稱在第 1 欄的一整列
# (類別, 植入的錯誤, 檔案, 原文, 改成)。原文是 regex 時，第 1 組保留
SELFTEST = [
    ("暫存器", "offset 不同", "spec", "| 0xC | `STATUS`", "| 0x14 | `STATUS`"),
    ("暫存器", "access 不同", "spec", "| `ERROR` | RW1C |", "| `ERROR` | RW |"),
    ("暫存器", "reset 不同", "spec", cell("STATUS", "0xC"), "0x0"),
    ("暫存器", "模型的寬度不同", "ir", re.compile(r'("name": "STATUS",\s+"offset": "0xC",\s+"width": )32'), "16"),
    ("暫存器", "名稱不同", "spec", "| 0x4 | `CMD_ACC`", "| 0x4 | `CMD_ACCUM`"),
    ("暫存器", "只有規格書有", "spec", "| 0x10 | `ERROR`", "| 0x14 | `EXTRA` | RW | x | 0x0 |\n| 0x10 | `ERROR`"),
    ("欄位", "位置不同", "spec", "| 12:8 | `SHIFT`", "| 11:7 | `SHIFT`"),
    ("欄位", "INT4 的位置不同", "spec", "| 5 | `INT4`", "| 13 | `INT4`"),
    ("欄位", "W4 與 WHI 的位置對調", "spec", re.compile(r"()\| 6 (\| `W4`[^\n]*\n\| )7 (?=\| `WHI`)"), "| 7 | `W4` | RW | x | 0x0 |\n| 6 "),
    ("欄位", "模型少了 WHI", "ir", re.compile(r'()\{\s+"name": "WHI",[^{}]*\},\s+'), ""),
    ("欄位", "只有規格書有", "ir", re.compile(r'()\{\s+"name": "INT4",[^{}]*\},\s+'), ""),
    ("欄位", "access 不同", "spec", "| `FREE` | RO |", "| `FREE` | RW |"),
    ("欄位", "reset 不同", "spec", cell("FREE", "0xC"), "0xB"),
    ("欄位", "只有模型有", "spec", "| 3 | `ACCUM`", "| 3 | `ACCUM_X`"),
    ("欄位", "模型的位置不同", "ir", '"name": "NO_WEIGHT",\n          "bitRange": [\n            3,\n            3', '"name": "NO_WEIGHT",\n          "bitRange": [\n            5,\n            5'),
    ("port", "方向不同", "spec", "| `pready_o` | out |", "| `pready_o` | in |"),
    ("port", "寬度不同", "spec", "| `pstrb_i` | in | 4 |", "| `pstrb_i` | in | 3 |"),
    ("port", "寬度只有 DIM = 16 時對", "spec", "| `s_axis_tdata_i` | in | `8*DIM` |", "| `s_axis_tdata_i` | in | 128 |"),
    ("port", "只有模型有", "spec", "| `m_axis_tready_i` | in", "| `m_axis_ready_i` | in"),
    ("參數", "預設值不同", "vp", "unsigned dim = 16)", "unsigned dim = 4)"),
    ("參數", "合法值不同", "spec", "| 16 | 4, 16, 64 |", "| 16 | 4, 16, 32, 64 |"),
    ("參數", "標頭檔註解的範圍不同", "vp", "[4,64]", "[4,128]"),
    ("參數", "標頭檔註解沒有範圍", "vp", " [4,64]", ""),
    ("位址區塊", "大小不同", "spec", "| 0x0 | 4096 |", "| 0x0 | 8192 |"),
    ("常數", "SUM_W 不同", "func", "sum_w(16 +", "sum_w(15 +"),
    ("常數", "佇列筆數不同", "func", "QDEPTH = 12;", "QDEPTH = 13;"),
    ("規格書的常數和公式", "SP_BANK_ROWS 一格不同", "spec", re.compile(r"(\n\| `SP_BANK_ROWS` \|.*\| )512(?= \| 2048 \|\n)"), "256"),
    ("規格書的常數和公式", "SP_BANKS 整列一起改", "spec", row("SP_BANKS"), "| `SP_BANKS` | bank 數 | 8 | 8 | 8 | 8 |"),
    ("規格書的常數和公式", "ROW_W 的公式不同", "spec", row("ROW_W"), "| `ROW_W` | bits | 9 × DIM | 32 | 128 | 512 |"),
    ("規格書的常數和公式", "CMD_PUSH 可以讀回的 bits 不同", "spec", "0xFFFF1FFF", "0xFFFF1F3F"),
    ("指令", "編號不同", "func", "MATMUL = 2, STORE = 3", "MATMUL = 3, STORE = 2"),
    ("標頭檔和 ir.json", "位址不同", "func", "STATUS = 0xC;", "STATUS = 0x14;"),
    ("標頭檔和 ir.json", "ERROR 的 bit 不同", "func", "QUEUE_FULL = 1u << 4", "QUEUE_FULL = 1u << 5"),
    ("標頭檔和 ir.json", "欄位遮罩不同", "func", "0xFFFF1FFF", "0xFFFF1F7F"),
]


def read(): return {k: (NPU / f).read_text() for k, f in FILES.items()}


def selftest(allowed):
    """回傳 [(名稱, 抓到了沒, 說明)]。"""
    text = read(); res = []
    for kind, name, f, old, new in SELFTEST:
        changed, n = re.subn(old if isinstance(old, re.Pattern) else re.escape(old), lambda m: (m[1] if m.re.groups else "") + new, text[f])
        if n != 1: res.append((f"{kind}：{name}", False, f"要取代的文字出現 {n} 次，應該剛好 1 次")); continue
        got = compare({**text, f: changed}, allowed); res.append((f"{kind}：{name}", bool(got.get(kind)), (got.get(kind) or [str({k: v for k, v in got.items() if v})])[0]))
    return res

