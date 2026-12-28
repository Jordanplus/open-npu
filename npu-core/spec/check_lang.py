#!/usr/bin/env python3
"""比對 npu_core_spec.md（中文，依據）與 npu_core_spec_en.md（英文翻譯）的內容是否相同。只用 Python 標準函式庫，不改任何檔案。

用法：
    python3 check_lang.py             逐節比對
    python3 check_lang.py --selftest  另外在英文版植入錯誤，確認每一個都抓得到

比對的單位是「一個標題、內文的一行、列表的一項、表格的一格、一張圖的標題」，兩份依位置一一對應。每一單位比：
- 記號的順序：code span、數字、hex、識別字（全大寫、含數字或底線、單一字母等）、運算符號、章節與表圖的引用。
  所以英文的語序要配合中文，讓記號的先後相同。中英對照的標題例外：英文部分要逐字相同，中文部分只比有沒有出現。
- 公式：含運算符號的片段連空白都要相同。
- 數量：數字不可以改寫成文字。中文的「兩、三、四」要對到 two／both、three、four；「一」只在 ONE 列出的數量用法才比。
- 要求用語：「必須」對 shall，「不可以」對 shall not，「建議」對 should 或 recommend，「說明：」對 NOTE，次數要相同。
- 用詞：TERMS 的中文詞出現時，英文對應的詞也要出現；中文裡的英文單字也要出現在英文版。
- 次數：COUNTS 的否定、or、before、after、high、low、greater、less、need，每一單位出現的次數要和中文相同。所以改成相反的詞、拿掉或多加一個 not、多一句 need 的要求，都抓得到。
這個檢查不能代替人看翻譯：TERMS 與 COUNTS 沒有列的詞，意思翻錯時抓不到；誰等誰這類主詞與受詞對調，也只抓得到有列的句子。

英文版的寫法限制：不用冠詞 A 開頭（會和矩陣 A 混淆），不用 must；圖檔是中文版的檔名加 _en，沒有中文的圖兩版共用。
"""
import re, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_pdf

ZH, EN = HERE / "npu_core_spec.md", HERE / "npu_core_spec_en.md"
PREAMBLE = "This version is a translation. If the two versions differ, the Chinese version `npu_core_spec.md` takes precedence."
CJK = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\U00020000-\U0003ffff]|[‘’“”…～]")

# 公式與 code span 裡的中文，兩版固定的寫法
FORMULA = [("(k = 0 到 DIM−1)", "(k = 0 to DIM−1)"), ("? 原值 :", "? old value :"), ("完成(i)", "done(i)"), ("釋放(i−1)", "release(i−1)"),
           ("max(它的 ROWS", "max(its ROWS"), ("≤ 拍數 + 12", "≤ number of beats + 12"), ("間隔的總和 +", "sum of the intervals +"),
           ("+ 最後一個的 ROWS)", "+ ROWS of the last)"), ("[起始列, 起始列 + 列數 − 1]", "[start row, start row + number of rows − 1]")]

REF = r"(?:Table|Figure) [\dA-Z]+-\d+"
TOKEN = re.compile(rf"""(?P<code>`[^`]*`)|(?P<ref>{REF}|<<[^>]*>>)|(?P<hex>0x[0-9A-Fa-f]+)|(?P<word>[A-Za-z_][A-Za-z0-9_]*)|(?P<num>\d+(?:\.\d+)?)|(?P<op>>>>|[=≤≥<>+−×÷→²Σ±/%*])""")
STRICT = re.compile(r"[A-Z0-9_]+|[b-z]|\w*[0-9_]\w*|[A-Za-z][a-z]*[A-Z]\w*|nxt|Gemmini")
NUMBER = {"兩": 2, "三": 3, "四": 4, "two": 2, "both": 2, "three": 3, "four": 4}
IDIOM = re.compile(r"二補數|四捨六入五取偶|四分之一|two's complement|one quarter")          # 不是數量，或另外由 TERMS 比
ONE = re.compile(r"(?:最多|只有|只能|只做|只處理|剛好|一次|少|多|每個 cycle|傳|減|讀|寫)[^，。；、：|]{0,8}?一[個列筆拍件次塊讀寫]")


def norm_zh(s):
    for a, b in FORMULA: s = s.replace(a, b)
    s = s.replace("運算單元", "MATMUL 單元")          # 同一個單元，中文有兩種寫法；英文一律寫 MATMUL unit
    s = re.sub(r"第 (\d+) 章", r"<<ch \1>>", s); s = re.sub(r"(?:第 )?(\d+(?:\.\d+)?) 節", r"<<sec \1>>", s)
    return s.replace("附錄 A", "<<app A>>")


def norm_en(s):
    s = re.sub(r"Chapter (\d+)", r"<<ch \1>>", s); s = re.sub(r"Section (\d+(?:\.\d+)?)", r"<<sec \1>>", s)
    s = re.sub(r"\bPEs\b", "PE", s.replace("Appendix A", "<<app A>>"))
    return re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", s)


def tokens(s):
    out, loose = [], set()
    for m in TOKEN.finditer(re.sub(r"\bNOTE\b|(?<=two)'s\b", "", s)):
        kind, v = m.lastgroup, m[0]
        if kind != "word" or STRICT.fullmatch(v): out.append(v)
        elif len(v) > 1: loose.add(v.lower())
    return out, loose


def runs(s):
    """中文字與全形標點之間、含運算符號的片段。"""
    parts = (p.strip(" ,;:.") for p in re.split(r"[^\x20-\x7e−×÷≤≥→²Σ]+|\*\*|<<|>>(?!>)", s.replace("`", "")))
    return [re.sub(r"\s+", " ", p) for p in parts if re.search(r"[=≤≥+−×÷→²Σ]", p)]


# 中文詞 = 英文對應的寫法。中文出現時，英文至少要出現一次。比過的字會拿掉，所以較長的詞放前面；右邊是 - 的只拿掉，不比
TERMS = [(re.compile(z), None if e == "-" else re.compile(e, re.I)) for z, e in (l.split(" = ") for l in """
就等那個指令完成 = waits for that command to complete
四捨六入五取偶 = round-half-even
四分之一 = quarter
二補數 = two's complement
正無限大 = positive infinity
負無限大 = negative infinity
負次方 = negative power
次方 = power
矩陣乘法 = matrix multiplication
乘加|乘一加 = multiply-add
乘法器 = multiplier
時脈 = clock
狀態機 = state machine
同步器 = synchronizer
非同步 = asynchronous
設計選擇 = design choice
時序上限 = timing limit
上限|下限 = limit
上升緣 = rising edge
沒有對齊 = unaligned
對齊 = align
佇列 = queue
緩衝 = buffer
暫存器 = regist
記憶體 = memor
送指令三件事 = command submission
送出指令|送指令 = submi
送入 = submi|fed
指令 = command
位址 = address
軟體 = software
硬體 = hardware
電路 = logic|circuit
外部 = extern|outside
輸入 = input
輸出 = output
參數 = parameter
欄位 = field
資料 = data|input
陣列 = array
矩陣 = matri
部分和 = partial sum
元素 = element
飽和 = saturat
捨入 = round
捨去 = truncat
移位|右移 = shift
縮放 = scal|requantiz
倍率 = scale factor
溢位|超出 INT32 = overflow
覆寫後累加 = overwrite then accumulate
累加後覆寫 = accumulate then overwrite
累加 = accumul
覆寫 = overwr
拒絕 = reject
接收 = receiv
收下 = accept
釋放|放開 = releas
發出|發到|發不出 = issu
完成|做完|做不完 = complet|done
相依 = depend
重疊 = overlap
相鄰 = adjacent
優先 = priorit|precede
交換 = swap
取消 = cancel
清除|清空 = clear|empt
遺失 = lost|los
重複 = duplicat
最舊 = oldest
較舊 = older
較新 = newer
最晚 = latest|no later
較晚 = later
最早 = earliest|as early
最短 = minimum
最大 = maximum
最小 = minimum|smallest
至少 = at least
最多 = at most
間隔 = interval
連續 = consecutive|in succession
起點 = starting point
起始|列起 = start
開始 = start|begin
前提 = precondition
假設 = assum
停頓|停住 = stall
等於 = equal
等比例 = proportional
等待|等 = wait|need|depend|in time
奇數 = odd
偶數|偶 = even
正數 = positive
負數 = negative
有號 = signed
時序 = timing
延遲 = delay|latenc
讀回 = read-back|read back
讀 = read
寫入|寫到|寫進|寫暫 = writ
輪詢 = poll
亂數|隨機 = random
比對 = compar|match
驗證 = verif
植入 = inject
量測 = measure
公式 = formula
合法 = legal
錯誤|出錯 = error|wrong|bug
第一|最先 = first|1st
最後 = last
下一 = next
前一 = previous
無關 = independent|unrelated
不相同|不同 = differ
完全相同|相同 = same|match|identical|whether or not|share
同時 = simultaneous|at the same time|same cycle|at any time|both|two hold
每 = each|every|per|all|once|any
不變 = unchanged|does not change
不定 = undefined
必須走到的|必須的 = required
由左往右 = left to right
由上往下 = top to bottom
往下 = downward
有效 = valid|active
重做 = repeat
修正 = correct
繼續 = continu|keep|still|to completion
留一倍 = double
執行到一半 = in the middle
一半 = half(?!-even)
載入 = load
沿用 = reus
傳完|傳一次 = transfer
縮短 = shorten
有空位 = room|free
拍 = beat
欄 = column
下列 = -
沒有列出 = not listed
列 = row
""".strip().split("\n"))]

# 每一單位內，中文與英文出現的次數要相同。四欄：中文不算的寫法、中文要算的、英文不算的、英文要算的
COUNTS = {k: [re.compile(p or "$^", re.I) for p in v] for k, v in {
    "否定": (r"不論|不同|不相同|不定|不滿|無限大|無關|(?<=等)不到|\*\*不可以\*\*", r"不|沒|無|未|忽略|^否$", r"\*\*shall not\*\*|not ignored|no later",
             r"\b(?:not|no|none|cannot|never|without|neither|un(?:changed|issued|completed|released|aligned|able|supported)|non[a-z-]+|illegal|ignored?|regardless)\b"),
    "or": ("", r"或|[個筆]以上|不論(?=.*有沒有)|沒有 `tkeep`、|只能是 4、16、|LOAD 與 LOAD、|APB 送得慢、", r"(?-i:\bOR\b)", r"\bor\b"),          # 後四個是中文用頓號、英文用 or 的地方
    "before": ("", r"之前|開始前|發出前|先[做把]|完才[開送收換]|才拉高|才會", "", r"\bbefore\b|until the beat"),
    "after": (r"最後|前後|先後|後覆寫|後累加|之後兩邊|之後用|，緊接著送", r"後|送完才讀|每送一個指令就|再下一", r"no later|later of|becomes later|immediately afterwards",
              r"\b(?:after\w*|since|later|subsequent|queued behind|once(?= `))\b"),
    "high": ("", r"(?<=讀 A )優先，其次|高電位|高位", "", r"\b(?:high|higher|highest|upper)\b"),
    "low": ("", r"低電位|至少拉低|低位|更低|最低的 byte|飽和下限", r"lower-numbered", r"\blow(?:er|est)?\b"),
    "greater": ("", r"大於|超過|更大|多於", "", r"\b(?:greater|exceeds?|larger|more than)\b"),
    "less": ("", r"小於|不滿|少 1 bit 時", "", r"\b(?:less|fewer|smaller)\b"),
    "need": (r"要求|需要[的它]|[還也都]?要等(?=的|哪|那|別|。)|要[看計量寫丟保正]|訊息要|不用|至少要", r"要|不必", r"wait is needed", r"\b(?:needs?|needed|has to|have to)\b"),
}.items()}
CONDITION = re.compile(r"((?:WLOAD|ACCUM) = [01]|需要等這個 STORE) 的 MATMUL")          # 英文是 MATMUL with WLOAD = 1、MATMUL that has to wait for this STORE，先後不同
CAPTION = re.compile(rf"{REF}\. ")


@lru_cache(None)
def features(raw, chinese):
    s = norm_zh(raw) if chinese else norm_en(raw)
    toks, loose = tokens(CONDITION.sub(r"MATMUL \1", s)); f = dict(tokens=toks, loose=loose, runs=runs(s), bold=s.count("**"), ids=re.findall(r"^\*\*([a-z]+\d+[a-z]?)\*\* ", raw))
    count = lambda pattern: len(re.findall(pattern, s, re.I)); has = lambda pattern: bool(re.search(pattern, s, re.I))
    f["text"] = re.sub(r"\s+", " ", re.sub(r"[*`]", "", s))
    f["counts"] = {k: len(v[1 if chinese else 3].findall(v[0 if chinese else 2].sub("／", s))) for k, v in COUNTS.items()}
    if chinese:
        left = s; f["terms"] = []
        for z, e in TERMS:
            left, n = z.subn("／", left)
            if n and e: f["terms"].append(e)
        f["shall not"] = count("不可以"); f["shall"] = count("必須(?!走到的|的)") + count("每次至少拉低")          # rst1 沒有寫「必須」，但那一段說它是要求
        f["advice"] = has("建議"); f["note"] = count(r"說明(?=：|\*\*)")
        f["words"] = Counter(re.findall("[兩三四]", IDIOM.sub("", s)))
        f["one"] = bool(ONE.search(re.sub("[同每下前後另第任何]一", "", s))); f["may one"] = has("一|單"); f["may both"] = has("都|同時")
    else:
        f["shall not"] = count(r"\bshall not\b"); f["shall"] = count(r"\bshall\b") - f["shall not"]
        f["advice"] = has(r"\bshould\b|recommend"); f["note"] = count(r"\bNOTE\b")
        f["words"] = Counter(w.lower() for w in re.findall(r"\b(?:two|both|three|four)\b", IDIOM.sub("", s), re.I)); f["one"] = has(r"\b(?:one|once|single)\b"); f["must"] = has(r"\bmust\b")
    return f


@lru_cache(None)
def compare_unit(zh, en):
    """比一個單位，回傳 [(檢查項, 說明)]。"""
    a, b = features(zh, True), features(en, False); out = []
    say = lambda bad, item, why: out.append((item, why)) if bad else None
    first = re.search(r"[^\x00-\x7f]", zh)
    titled = first and re.match(rf"(?:{REF}\. |[\d.]+ |Appendix A )[A-Za-z]", zh) and not CONDITION.search(zh)          # 中英對照的標題：中文部分是同一件事的另一種寫法，不比用詞
    if titled:
        head = zh[:first.start()].rstrip(); say(not re.sub("[,:]", "", en).startswith(re.sub("[,:]", "", head)), "記號", f"標題的英文應該是「{head}」")
        x, y = set(a["tokens"]), set(b["tokens"]) | set(tokens(en)[0]); say(x != y and x != set(tokens(en)[0]), "記號", f"標題的記號不同：{sorted(x ^ y)}")
    else:
        x, y = a["tokens"], b["tokens"]; more, less = Counter(y) - Counter(x), Counter(x) - Counter(y)
        say(x != y, "記號", f"英文少了 {list(less)}，多了 {list(more)}" if more or less else "內容相同但先後不同")
    say(len(a["tokens"]) < 1 and not re.search("[A-Za-z]", en) and re.search(r"[\u4e00-\u9fff]", zh), "用詞", "英文是空的")
    lost = [r for r, n in Counter(a["runs"]).items() if b["text"].count(r) < n]; say(lost, "公式", f"找不到 {lost}")
    for k in ("shall", "shall not", "note"): say(a[k] != b[k], "用語", f"{k} 應該有 {a[k]} 個，英文有 {b[k]} 個")
    say(a["advice"] != b["advice"], "用語", "「建議」和 should／recommend 沒有對應"); say(b["must"], "用語", "英文不用 must")
    say(a["ids"] != b["ids"], "編號", f"{a['ids']} 和 {b['ids']}"); say(a["bold"] != b["bold"], "結構", "粗體的數目不同")
    for k, n in a["counts"].items(): say(n != b["counts"][k], "次數", f"{k}：中文 {n} 次，英文 {b['counts'][k]} 次")
    if titled: return out
    n, w = a["words"], b["words"]
    say(n["三"] != w["three"] or n["四"] != w["four"] or not w["two"] <= n["兩"] <= w["two"] + w["both"] or w["two"] + w["both"] > n["兩"] and not a["may both"], "數量", f"{dict(n)} 和 {dict(w)}")
    say(a["one"] and not re.search(r"\b(?:one|once|single|only|each|every|per)\b", en, re.I) or b["one"] and not a["may one"], "數量", "「一」和 one／single／once 沒有對應")
    lost = [t.pattern for t in a["terms"] if not t.search(en)] + [w for w in a["loose"] if not re.search(r"\b" + re.escape(w.rstrip("s")), en, re.I)]
    say(lost, "用詞", f"找不到 {lost}")
    return out


def units(kind, b):
    """[(位置, 文字)]"""
    if kind == "table": return [(f"第 {i} 列第 {j + 1} 欄" if i else f"表頭第 {j + 1} 欄", c) for i, r in enumerate(b) for j, c in enumerate(r)]
    return {"h": lambda: [("標題", b[1])], "img": lambda: [("圖的標題", b[0])], "page": list}.get(kind, lambda: [(f"第 {i} 項", x) for i, x in enumerate(b, 1)])()


def sections(blocks):
    """[(章節編號, 這一節的 blocks)]；第一節是文件標題。"""
    out = []
    for b in blocks:
        if b[0] == "h": m = re.match(r"([\d.]+|Appendix \w) ", b[1][1]); out.append((m[1] if m else "（文件標題）", []))
        out[-1][1].append(b)
    return out


ITEMS = {"結構": "章節、段落、列表、換頁、表格的列數與欄數都相同", "記號": "code span、數字、hex、識別字、運算符號、引用的內容與先後都相同", "公式": "公式連空白都相同", "編號": "有編號的要求都相同",
         "數量": "用文字寫的數量都相同", "用語": "shall、shall not、should、NOTE 和中文的用語對應", "用詞": "對照表的用詞都有對應", "次數": "否定、or、before、after、high、low、greater、less、need 的次數都和中文相同",
         "引用": "圖檔存在，引用的章、節、表、圖都在文件內", "中文": "英文版與它的圖沒有中文字和全形標點"}
SVG = {p.name: p.read_text("utf-8") for p in (HERE / "figures").glob("*.svg")}


@lru_cache(None)
def raw_block(raw):
    """一塊原稿：(parse() 的結果, 有中文的行, 表號與圖號, 用到的引用)。快取是為了讓 --selftest 重複比對時快一點。"""
    blocks = make_pdf.parse(raw); texts = [v for k, b in blocks for _, v in units(k, b)]
    nums = re.findall(r"^(\d+)\. ", raw, re.M)          # parse() 不留清單的編號，所以在這裡比
    bad = [("記號", raw[:40], f"清單的編號是 {nums}")] if nums != [str(i) for i in range(1, len(nums) + 1)] else []
    bad += [("中文", raw[:40], l.strip()[:60]) for l in raw.split("\n") if CJK.search(l)]
    refs = [(t[:40], r) for t in texts if "project-plan.md" not in t for r in re.findall(rf"{REF}|<<[^>]*>>", norm_en(t))]          # project-plan.md 的節號是別份文件的
    return blocks, bad, [m[0][:-2] for t in texts if (m := CAPTION.match(t))], refs


def compare(zh, en):
    """zh 是 parse() 的結果，en 是英文原稿的文字。回傳 [(檢查項, 位置, 說明)]。"""
    try: parts = [raw_block(raw) for raw in re.split(r"\n\s*\n", en.strip())]
    except (SystemExit, IndexError) as e: return [("結構", "整份文件", f"讀不懂：{e}")]
    blocks = [b for p in parts for b in p[0]]; bad = [x for p in parts for x in p[1]]
    if blocks[1:2] != [("p", [PREAMBLE])]: return bad + [("結構", "開頭", "少了說明中文版是依據的那一段")]
    a, b = sections(zh), sections(blocks[:1] + blocks[2:]); x, y = [n for n, _ in a], [n for n, _ in b]
    if x != y: bad.append(("結構", "章節", f"英文少了 {[n for n in x if n not in y]}，多了 {[n for n in y if n not in x]}" if set(x) != set(y) else "章節的先後或數目不同"))
    b = dict(b)
    for name, zb in a:
        if name not in b: continue
        eb = b[name]; shape = lambda bs: [(k, b[0] if k == "h" else (len(b), len(b[0])) if k == "table" else 0 if k in ("img", "page") else len(b)) for k, b in bs]
        if shape(zb) != shape(eb):
            i = next((i for i, (p, q) in enumerate(zip(shape(zb), shape(eb))) if p != q), min(len(zb), len(eb)))
            bad.append(("結構", f"{name} 第 {i + 1} 塊", f"中文 {(shape(zb) + ['沒有'])[i:i + 1]}，英文 {(shape(eb) + ['沒有'])[i:i + 1]}")); continue
        for i, ((kind, p), (_, q)) in enumerate(zip(zb, eb), 1):
            for (where, u), (_, v) in zip(units(kind, p), units(kind, q)): bad += [(item, f"{name} 第 {i} 塊 {where}", why) for item, why in compare_unit(u, v)]
            if kind == "img":
                want = p[1] if not CJK.search(SVG.get(Path(p[1]).name, "")) else p[1].replace(".svg", "_en.svg"); svg = SVG.get(Path(q[1]).name)
                if q[1] != want or svg is None: bad.append(("引用", f"{name} 第 {i} 塊", f"圖檔應該是 {want}，現在是 {q[1]}" + ("" if svg else "（檔案不存在）")))
                elif CJK.search(svg): bad.append(("中文", q[1], "圖內有中文字或全形標點"))
    caps = [c for p in parts for c in p[2]]; have = set(caps) | {f"<<ch {n}>>" for n in y if "." not in n} | {f"<<sec {n}>>" for n in y} | {"<<app A>>"}
    if len(caps) != len(set(caps)): bad.append(("引用", "表號與圖號", "有重複"))
    bad += [("引用", where, f"文件內沒有 {r}") for p in parts for where, r in p[3] if r not in have]
    return bad


def selftest(zh, en):
    """每一類錯誤都逐一植入每個可以植入的位置，一次一個。回傳 [(類別, 抓到幾個, 共幾個, 沒抓到的例子)]。"""
    lines = en.split("\n"); body = [i for i, l in enumerate(lines) if i > 2 and l and not re.match(r"\|-|<!--", l)]
    row = [i for i in body if lines[i].startswith("|") and not lines[i + 1].startswith("|-")]; item = [i for i in body if re.match(r"- |\d+\. ", lines[i])]
    put = lambda i, l: "\n".join(lines[:i] + ([] if l is None else [l]) + lines[i + 1:])
    swap = lambda i: "\n".join(lines[:i] + [lines[i + 1], lines[i]] + lines[i + 2:])
    def sub(pattern, new, where=body):          # 每個符合的地方各換一次；圖檔路徑不算
        for i in where:
            for m in re.finditer(pattern, lines[i].split("](figures/")[0]):
                if (s := new(m)) != m[0]: yield lines[i], put(i, lines[i][:m.start()] + s + lines[i][m.end():])
    def section():
        heads = [i for i in body if lines[i].startswith("#")] + [len(lines)]
        for i, j in zip(heads[1:], heads[2:]): yield lines[i], "\n".join(lines[:i] + lines[j:])
    def exchange():          # 同一行相鄰的兩個數字對調
        for i in body:
            nums = list(re.finditer(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.]*\w)", lines[i].split("](figures/")[0]))
            for p, q in zip(nums, nums[1:]):
                if p[0] != q[0]: yield lines[i], put(i, lines[i][:p.start()] + q[0] + lines[i][p.end():q.start()] + p[0] + lines[i][q.end():])
    def opposite(pairs):          # 換成相反的詞，兩個方向都換
        d = {**pairs, **{b: a for a, b in pairs.items()}}
        return sub(rf"\b(?:{'|'.join(d)}|{'|'.join(w.capitalize() for w in d)})\b", lambda m: d[m[0].lower()].capitalize() if m[0][0].isupper() else d[m[0]])
    def extra(i):          # 多一句要求：表格放在最後一格，其他放在行尾
        l = lines[i]; return l[:-2] + "; software needs to wait first |" if l.startswith("|") else re.sub(r"\\?$", lambda m: " Software needs to wait first." + m[0], l, count=1)
    req = [i for i in body if re.match(r"(?:- )?\*\*[a-z]+\d+[a-z]?\*\* ", lines[i])]
    cases = [
        ("改數字", sub(r"(?<![\w.])\d+(?=(?:st|nd|rd|th)?\b)", lambda m: str(int(m[0]) + 1))),
        ("改 hex", sub(r"0x[0-9A-F]+", lambda m: hex(int(m[0], 16) + 1).upper().replace("X", "x"))),
        ("同一行的兩個數字對調", exchange()),
        ("少一列", ((lines[i], put(i, None)) for i in row)),
        ("交換相鄰兩列", ((lines[i], swap(i)) for i in row if i + 1 in row and lines[i] != lines[i + 1])),
        ("表格少一格", ((lines[i], put(i, "|" + lines[i].split("|", 2)[2])) for i in row)),
        ("少一項列表", ((lines[i], put(i, None)) for i in item)),
        ("交換相鄰兩項列表", ((lines[i], swap(i)) for i in item if i + 1 in item)),
        ("漏一條有編號的要求", ((lines[i], put(i, None)) for i in req)),
        ("改要求的編號", sub(r"(?<=\*\*)[a-z]+\d+[a-z]?(?=\*\* )", lambda m: m[0] + "x", req)),
        ("改訊號、暫存器、欄位、參數或狀態的名稱", sub(r"(?<=`)[A-Za-z]\w*(?=`)", lambda m: m[0][:-1] + ("X" if m[0][-1] != "X" else "Y"))),
        ("改內文的識別字", sub(r"(?<![`\w])(?!NOTE)[A-Z][A-Z0-9_]+\b(?!`)", lambda m: m[0][:-1] + ("X" if m[0][-1] != "X" else "Y"))),
        ("漏一句話（標題除外）", ((lines[i], put(i, lines[i][:m.start()] + lines[i][m.end():])) for i in body for m in re.finditer(r"(?<=[.;:] )[^.;:|]+(?:[.;]|(?= \||$))", lines[i]) if len(m[0]) > 12 and not re.match(r"#|Table |!", lines[i]))),
        ("改表號、圖號或節號", sub(r"(?<=Table )[\dA-Z]+-\d+|(?<=Figure )\d+-\d+|(?<=Section )[\d.]*\d|(?<=Chapter )\d+", lambda m: m[0] + "9")),
        ("改運算符號", sub(r"[≤≥=+−×÷]", lambda m: {"≤": "≥", "≥": "≤", "=": "≤", "+": "−", "−": "+", "×": "÷", "÷": "×"}[m[0]])),
        ("shall not 改成 shall", sub(r"\bshall not\b", lambda m: "shall")),
        ("shall 改成 should", sub(r"\bshall\b(?! not)", lambda m: "should")),
        ("and 與 or 互換", opposite({"and": "or"})),
        ("before 與 after 互換", opposite({"before": "after"})),
        ("high 與 low 互換", opposite({"high": "low", "higher": "lower", "highest": "lowest"})),
        ("greater 與 less 互換", opposite({"greater": "less", "larger": "smaller", "more than": "fewer than"})),
        ("拿掉否定", sub(r"\bcannot\b|\b(?:not|never|without) |\b[Nn]o (?!later)", lambda m: "can" if m[0] == "cannot" else "")),
        ("多加否定", sub(r"\b(?:is|are|can|does|has|have)\b(?! not)", lambda m: m[0] + " not")),
        ("多一句 need 的要求", ((lines[i], put(i, extra(i))) for i in body if lines[i][0] not in "#!")),
        ("漏一節", section()),
        ("殘留中文", ((l, put(i, l + "的")) for i in body for l in [lines[i]] if not l.startswith("!"))),
        ("殘留全形標點", ((l, put(i, l.replace(",", "，", 1))) for i in body for l in [lines[i]] if "," in l)),
        ("圖檔用錯", ((lines[i], put(i, lines[i].replace(".svg", "x.svg"))) for i in body if lines[i].startswith("!"))),
        ("刪掉開頭的說明", [(PREAMBLE, en.replace(PREAMBLE + "\n\n", ""))]),
    ]
    out = []
    for name, muts in cases:
        n, miss = 0, []
        for old, text in muts: n += 1; miss += [] if compare(zh, text) else [old]
        out.append((name, n - len(miss), n, miss))
    return out


def check(inject=False):
    """印出每個檢查項，回傳 (是否全部 PASS, 項數, FAIL 的項數)。make_pdf.py 也會呼叫。"""
    zh, en = make_pdf.parse(ZH.read_text("utf-8")), EN.read_text("utf-8"); res = []
    say = lambda ok, name, why="": (res.append(ok), print("PASS" if ok else "FAIL", name, why))
    bad = compare(zh, en)
    for item, name in ITEMS.items():
        mine = [f"\n    {where}：{why}" for i, where, why in bad if i == item]; say(not mine, name, "".join(mine[:20]) + (f"\n    另外還有 {len(mine) - 20} 個" if len(mine) > 20 else ""))
    if inject and bad: print("NOT RUN 植入錯誤（上面有 FAIL，沒有對照組）")
    elif inject:
        for name, hit, n, miss in selftest(zh, en): say(n > 0 and hit == n, f"植入錯誤，{name}：抓到 {hit}/{n}", "".join(f"\n    沒抓到：{l[:110]}" for l in miss[:10]))
    return all(res), len(res), res.count(False)


def main():
    ok, n, bad = check("--selftest" in sys.argv)
    print(f"合計 {n} 項，FAIL {bad} 項")
    return 0 if ok else 1


if __name__ == "__main__": sys.exit(main())
