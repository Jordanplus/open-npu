#!/usr/bin/env python3
# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""規格書的 Markdown 原稿轉成 PDF，再用 PDF 的文字層核對。中文版 npu_core_spec.md 是依據，英文版 npu_core_spec_en.md 是翻譯。

用法（只需要 Python 標準函式庫、Google Chrome、poppler 的 pdftotext、pdfimages）：
    python3 make_pdf.py              產生兩種語言的 PDF 並核對
    python3 make_pdf.py --check      不寫檔：重新產生一次，和現有的 PDF 逐 byte 比，再核對文字
    python3 make_pdf.py --lang en    只做一種語言（zh 或 en），可以和 --check 一起用
每次都會另外執行 check_lang.py，核對兩份原稿的內容相同。
原稿或 figures/ 的圖有改動時要重新產生。

同一台機器、同一版 Chrome 重跑，PDF 逐 byte 相同：Chrome 只有 CreationDate 與 ModDate 每次不同，
這裡改成固定值。換 Chrome 版本或字型時，Producer、字型子集與排版的 bytes 會不同，文字要相同。
"""
import argparse, html, os, re, shutil, subprocess, sys, tempfile, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
NOTICE = "Copyright (c) 2026 Arvinsa. Released under the MIT License."          # 每一頁的頁尾；原稿最後一段也有
LOGO = '<picture><source media="(prefers-color-scheme: dark)" srcset="../brand/arvinsa-logo-reverse.png"><img src="../brand/arvinsa-logo.png" alt="Arvinsa" width="210"></picture>'          # 原稿第一行，GitHub 依深色、淺色模式換圖。PDF 只用淺底的那一張
REQ = re.compile(r"\*\*[a-z]+\d+[a-z]?\*\* ")          # 單獨成段的要求，例如 **tr1**
# 中文字型要符合兩點，否則文字層會錯（check() 會抓到）：是 TrueType（CFF 會變成 Type 3，少掉空白）；
# 「一、用、入」等字沒有和康熙部首（U+2F00 起）共用字形。PingFang、Heiti、思源黑體都不符合。
FONT = "Arial, 'LiHei Pro', 'Arial Unicode MS', sans-serif"
CSS = """
@font-face { font-family: BoldTC; src: local("FZLTZHB--B51-0"); }          /* Lantinghei TC Demibold；LiHei Pro 沒有粗體 */
@page { size: A4; margin: 16mm 16mm 17mm; @bottom-left { content: "NOTICE"; font: 8pt Arial; color: #444; } @bottom-right { content: counter(page); font: 9pt Arial; } }
.logo { width: 42mm; display: block; margin: 0 0 9mm; }
body { font: 9.5pt/1.48 FONT; margin: 0;
       font-variant-ligatures: none; word-break: keep-all; overflow-wrap: break-word; }
h1 { font-size: 20pt; margin: 0 0 8mm; } h2 { font-size: 15pt; break-before: page; margin: 0 0 4mm; }
h3 { font-size: 11.5pt; margin: 5mm 0 1.5mm; } h1, h2, h3, .cap, p:has(+ .cap) { break-after: avoid; }
p, ul, ol { margin: 1.5mm 0; } ul, ol { padding-left: 6mm; } p, li { break-inside: avoid; } h1, h2, h3, b, th, .cap { font-weight: 700; font-family: BOLD; }
.cap { margin-top: 3mm; } .req { border-left: 2pt solid #346; padding-left: 3mm; margin: 3mm 0 1.5mm; }
table { border-collapse: collapse; break-inside: avoid; margin: 1mm 0 3mm; width: 100%; }
td, th { border: .5pt solid #777; padding: .8mm 1.6mm; text-align: left; vertical-align: top; } th { background: #e8edf2; }
td:first-child, th, code { white-space: nowrap; } .page { break-before: page; }
code { font-family: Menlo, monospace; font-size: 8.4pt; } a { color: inherit; text-decoration: none; }
img { width: 100%; max-height: 215mm; object-fit: contain; } .eq { white-space: nowrap; }
""".replace("NOTICE", NOTICE).replace("FONT", FONT).replace("BOLD", "Arial, BoldTC, " + FONT)


# 英文版只多這幾條：表格的內距略小，讓第 12、16 章最後一段不會單獨佔一頁；接在表格後面的換頁（17.4 節前）不換頁，因為英文版不換頁也不會只剩一行；
# 英文的句子長，第一欄超過 30 個字的格子要能換行；20 列以上的表格（Table A-2）內距與字再小一點，才放得進一頁
CSS_EN = "td, th { padding: .6mm 1.6mm; } table + .page { break-before: auto; } td.wrap { white-space: normal !important; } table:has(tr:nth-child(20)) td { padding: .3mm 1.6mm; font-size: 9pt; }\n"
LANG = {"zh": ("npu_core_spec", "zh-Hant", "目錄", CSS), "en": ("npu_core_spec_en", "en", "Contents", CSS + CSS_EN)}          # 檔名、HTML 的語言、目錄的標題、CSS


def inline(s, lang="zh"):
    out = []
    for i, part in enumerate(re.split(r"`([^`]*)`", s)):
        part = html.escape(part, quote=False)
        if not i % 2: part = re.sub(r"\b\w+\[[^\]\s]+\]\[[^\]\s]+\]", r'<span class="eq">\g<0></span>', part)          # 「B[2k+1][j]」不在中間換行
        if lang == "en" and not i % 2:          # 「WLOAD = 1」「DIM = 16: 32」這類式子也是
            part = re.sub(r"\(?\b\w+ = −?\w+\b(?:: \d+\b)?\)?", r'<span class="eq">\g<0></span>', part)
        out.append("<code>" + part.replace("/", "/<wbr>") + "</code>" if i % 2 else re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", part))
    return "".join(out)


def parse(text):
    """只支援原稿用到的語法。回傳 [(種類, 內容)]：h、p、ul、ol、table、img、page（換頁）。遇到其他語法就停止。"""
    blocks = []
    for raw in re.split(r"\n\s*\n", text.strip()):
        lines = raw.split("\n")
        if m := re.fullmatch(r"(#{1,3}) (.+)", raw): blocks.append(("h", (len(m[1]), m[2])))
        elif m := re.fullmatch(r"!\[(.+)\]\((.+)\)", raw): blocks.append(("img", (m[1], m[2])))
        elif raw == LOGO and not blocks: continue          # 不是內容，to_html() 自己放
        elif raw == "<!-- page -->": blocks.append(("page", ""))
        elif raw.startswith("|"):
            rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
            if len({len(r) for r in rows}) != 1 or set("".join(rows[1])) != {"-"}: sys.exit(f"表格欄數不一致：{lines[0]}")
            blocks.append(("table", [rows[0]] + rows[2:]))
        elif all(l.startswith("- ") for l in lines): blocks.append(("ul", [l[2:] for l in lines]))
        elif all(re.match(r"\d+\. ", l) for l in lines): blocks.append(("ol", [l.split(". ", 1)[1] for l in lines]))
        elif re.match(r"#|>|```|\s|- ", raw) or any(not l.endswith("\\") for l in lines[:-1]): sys.exit(f"不支援的語法：{raw[:60]}")
        else: blocks.append(("p", [l.rstrip("\\") for l in lines]))
    return blocks


def to_html(blocks, lang):
    _, code, contents, css = LANG[lang]
    toc = "".join(f'<li><a href="#s{i}">{inline(b[1], lang)}</a></li>' for i, (k, b) in enumerate(blocks) if k == "h" and b[0] == 2)
    out, first = [], True
    for i, (kind, b) in enumerate(blocks):
        if kind == "h":
            if b[0] == 2 and first: out.append(f'<p class="cap">{contents}</p><ul style="list-style:none;padding-left:0">{toc}</ul>'); first = False
            out.append(f'<h{b[0]} id="s{i}">{inline(b[1], lang)}</h{b[0]}>')
        elif kind == "p":
            cls = "cap" if re.match(r"Table [\dA-Z]+-\d+\. ", b[0]) else "req" if REQ.match(b[0]) else ""
            out.append(f'<p class="{cls}">' + "<br>".join(inline(x, lang) for x in b) + "</p>")
        elif kind == "page": out.append('<div class="page"></div>')
        elif kind == "img": out.append(f'<p class="cap">{inline(b[0], lang)}</p><img src="{Path(b[1]).name}">')
        elif kind == "table":
            wrap = lambda t, i, c: ' class="wrap"' if lang == "en" and t == "td" and i == 0 and len(c) > 30 else ""
            row = lambda r, t: "<tr>" + "".join(f"<{t}{wrap(t, i, c)}>{inline(c, lang)}</{t}>" for i, c in enumerate(r)) + "</tr>"
            out.append("<table>" + row(b[0], "th") + "".join(row(r, "td") for r in b[1:]) + "</table>")
        else: out.append(f"<{kind}>" + "".join(f"<li>{inline(x, lang)}</li>" for x in b) + f"</{kind}>")
    title = next(b[1] for k, b in blocks if k == "h")
    return f'<!DOCTYPE html><html lang="{code}"><meta charset="utf-8"><title>{title}</title><style>{css}</style><body><img class="logo" src="arvinsa-logo.png">' + "\n".join(out)


def build(blocks, lang):
    """回傳 PDF 的 bytes。機器很忙時 Chrome 可能寫完檔案才以非 0 結束，所以看檔案有沒有產生，內容由 check() 核對。"""
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d, "spec.html"), Path(d, "spec.pdf")
        src.write_text(to_html(blocks, lang), "utf-8"); shutil.copy(HERE.parent / "brand/arvinsa-logo.png", d)
        for name in [b[1] for k, b in blocks if k == "img"]:       # 圖的字型換成和內文相同；全形的 ～ 在這個字型和別的符號共用字形
            Path(d, Path(name).name).write_text(re.sub(r'font-family="[^"]*"', f'font-family="{FONT}"', (HERE / name).read_text("utf-8")).replace("～", "~"), "utf-8")
        run = subprocess.run([CHROME, "--headless", "--disable-gpu", f"--user-data-dir={d}/profile", "--no-first-run", "--no-pdf-header-footer",
                        "--generate-pdf-document-outline", f"--print-to-pdf={out}", src.as_uri()], capture_output=True, timeout=120)
        if not out.exists(): sys.exit(f"Chrome 沒有產生 PDF，結束碼 {run.returncode}：{run.stderr.decode()[-500:]}")
        data, n = re.subn(rb"/(CreationDate|ModDate) \(D:\d{14}", rb"/\1 (D:20000101000000", out.read_bytes())
    if n != 2: sys.exit(f"PDF 的日期欄位應該有 2 個，找到 {n} 個")
    # 表頭的內部編號（nodeXXXXXXXX）是 Chrome 給的，同一份輸入有時會差 1；依大小重新由 1 編號，長度與先後都不變
    order = {v: b"node%08d" % i for i, v in enumerate(sorted(set(re.findall(rb"(?<=\()node\d{8}(?=\))", data))), 1)}
    return re.sub(rb"(?<=\()node\d{8}(?=\))", lambda m: order[m[0]], data)


def check(blocks, fresh, lang, pdf):
    """每一塊原稿的文字去掉空白之後，都要連續出現在 PDF 的文字層；表格要完整落在同一頁。"""
    res = []
    say = lambda ok, name, why="": (res.append(ok), print("PASS" if ok else "FAIL", name, why))
    squash = lambda s: re.sub(r"\s+", "", s)
    plain = lambda s: squash(re.sub(r"\*\*(.+?)\*\*|`([^`]*)`", lambda m: m[1] or m[2] or "", re.sub(r"`([^`]*)`", r"\1", s)))
    say(fresh == pdf.read_bytes(), "現有的 PDF 和重新產生的逐 byte 相同")
    pages = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", pdf, "-"], check=True, capture_output=True).stdout.decode().split("\f")[:-1]
    bad = [i for i, p in enumerate(pages, 1) if p.split("\n")[0].strip() != f"{i} {NOTICE}"]
    say(not bad, f"每一頁的頁尾都有 copyright 與正確的頁碼，共 {len(pages)} 頁", bad or "")
    text = [p.partition("\n")[2] for p in pages]; body = [squash(p) for p in text]; full = "".join(body)      # raw 順序的第一行是頁尾
    tables = [b for k, b in blocks if k == "table"]
    bad = [b[0] for b in tables if sum("".join(plain(c) for r in b for c in r) in p for p in body) != 1]
    say(not bad, f"{len(tables)} 張表都完整、文字相同、沒有跨頁", bad or "")
    texts = [x for k, b in blocks if k not in ("table", "page") for x in ([b[1]] if k == "h" else [b[0]] if k == "img" else ["".join(b)] if k == "p" else b)]
    bad = [x[:40] for x in texts if plain(x) not in full]
    say(not bad, f"{len(texts)} 段標題、內文、列表都在文字層", bad or "")
    line = lambda s: re.sub(r"\s+", " ", s.replace("**", "").replace("`", "")).strip()
    reqs = [line(" ".join(b)) for k, b in blocks if k == "p" and REQ.match(b[0])]
    bad = [x[:40] for x in reqs if not any(x in line(p) for p in text)]
    say(reqs and not bad, f"{len(reqs)} 條有編號的時間要求，連空白都相同，而且在同一頁", bad or "")
    raw = pdf.read_bytes(); used = set()          # 字型對照表（ToUnicode）裡的字；pdftotext 會用另外的標記蓋過，有些讀 PDF 的程式不會
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", raw, re.S):
        try: c = zlib.decompress(m[1])
        except zlib.error: continue
        for lo, hi, dst in re.findall(rb"^<(\w+)> (?:<(\w+)> )?<(\w{4})>$", c.split(b"endcodespacerange")[-1], re.M): used |= {chr(int(dst, 16) + i) for i in range(int(hi or lo, 16) - int(lo, 16) + 1)}
    bad = used - set(to_html(blocks, lang) + "".join((HERE / b[1]).read_text("utf-8") for k, b in blocks if k == "img") + "•~\0")
    say(used and not bad, f"字型對照表的 {len(used)} 個字都是原稿用到的字", sorted(bad) or "")
    src = pdf.with_suffix(".md").read_text("utf-8").rstrip()
    imgs = [len(re.findall(r"^ +\d+ +\d+ +image ", subprocess.run(["pdfimages", "-list", "-f", str(p), "-l", str(p), pdf], check=True, capture_output=True, text=True).stdout, re.M)) for p in (1, 2)]
    say(src.split("\n")[0] == LOGO and src.split("\n\n")[-1].startswith(NOTICE) and imgs == [1, 0], "logo 在原稿第一行與 PDF 第一頁，copyright 在原稿最後一段", "" if imgs == [1, 0] else f"第 1、2 頁的點陣圖數 {imgs}")
    heads = sum(k == "h" for k, _ in blocks)
    count = len(re.findall(rb"/Title", raw)) - 1
    say(count == heads, f"書籤 {count} 個，標題 {heads} 個")
    say(not re.search(rb"/Users/|/home/|file:", raw), "PDF 沒有本機路徑")
    return all(res), len(res), res.count(False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--lang", choices=LANG); args = ap.parse_args()
    sys.dont_write_bytecode = True; import check_lang
    ok, n, bad = True, 0, 0
    for lang in [args.lang] if args.lang else LANG:
        name = LANG[lang][0]; pdf = HERE / f"{name}.pdf"; blocks = parse((HERE / f"{name}.md").read_text("utf-8")); fresh = build(blocks, lang)
        if not args.check: pdf.write_bytes(fresh)
        if not shutil.which("pdftotext"): print("NOT RUN（找不到 pdftotext）\n合計：核對沒有執行"); return 1
        print(f"== {name}.pdf"); one, k, f = check(blocks, fresh, lang, pdf); ok &= one; n += k; bad += f
    print("== 兩份原稿"); one, k, f = check_lang.check(); ok &= one; n += k; bad += f
    print(f"合計 {n} 項，FAIL {bad} 項")
    return 0 if ok else 1


if __name__ == "__main__": sys.exit(main())
