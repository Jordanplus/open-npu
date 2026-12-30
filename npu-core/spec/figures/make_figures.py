#!/usr/bin/env python3
# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""產生規格書的 7 張圖，每張有中文版與英文版（檔名結尾是 _en）。fig2、fig4、fig5 由這支程式直接畫；fig1、fig3、fig6、fig7 由同目錄的 JSON 畫。

  python3 make_figures.py                    只重畫 fig2、fig4、fig5
  GRAPH_ENGINE=<繪圖程式> GRAPH_PYTHON=<裝有 graphviz 套件的 python> python3 make_figures.py <暫存目錄>
                                             7 張都重畫

兩種語言用同一份座標與連線，只換文字：手畫的圖寫成 L(中文, 英文)；JSON 的圖，英文標籤在 labels_en.json。
繪圖程式是另外的 graphviz 前端，不在這個 repo。它讀 JSON 的 nodes、links、rows；_args 是要加的選項。
尺寸：寬 170 mm。手畫的圖 640 單位寬，1 單位 = 0.753 pt，最小字 11 單位 = 8.3 pt。
"""
import json, os, pathlib, re, subprocess, sys
from html import escape

HERE = pathlib.Path(__file__).resolve().parent
EN = False            # 目前畫的是不是英文版
FONT_EN = "Arial,Helvetica,sans-serif"
FONT = "Arial,Heiti TC,Noto Sans CJK TC,Microsoft JhengHei,sans-serif"   # 和 make_pdf.py 一樣，用 TrueType 的中文字型
INK, GRAY, DATA = "#2C3E50", "#444444", "#1F618D"
CTRL, MEM, ALU, EXT, BUF = ("#2980B9", "#DEEBF7"), ("#7D6608", "#FEF9E7"), ("#D35400", "#FFF4E6"), ("#2C3E50", "#F2F4F4"), ("#27AE60", "#E2F0D9")
WHITE = ("#7F8C8D", "#FFFFFF")


def L(zh, en):
    return en if EN else zh


def write(name, t):
    """寫出 SVG。英文版不可以有中文、全形標點。"""
    if EN and (bad := re.findall(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]", t)):
        sys.exit(f"{name} 的英文版還有中文：{''.join(bad)}")
    (HERE / f"{name}{L('', '_en')}.svg").write_text(t, encoding="utf-8")


class Svg:
    def __init__(self, h):
        self.h, self.b = h, []

    def add(self, s):
        self.b.append(s)

    def text(self, x, y, s, size=12, anchor="middle", color="#111111", bold=False):
        w = ' font-weight="600"' if bold else ""
        self.add(f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}" fill="{color}"{w}>{escape(s)}</text>')

    def box(self, x, y, w, h, c, lines=(), size=12, rx=6, dash="", sw=1.4):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" fill="{c[1]}" stroke="{c[0]}" stroke-width="{sw}"{d}/>')
        y0 = y + h / 2 - (len(lines) - 1) * size * 0.68 + size * 0.36
        for i, s in enumerate(lines):
            self.text(x + w / 2, y0 + i * size * 1.36, s, size)

    def line(self, pts, color=DATA, sw=2, dash="", arrow=True):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#a{color[1:]})"' if arrow else ""
        self.add(f'<polyline points="{" ".join(f"{x:g},{y:g}" for x, y in pts)}" fill="none" stroke="{color}" stroke-width="{sw}"{d}{m}/>')

    def dim(self, x0, x1, y, s, up=True, color=INK, size=11.5):
        """尺寸線：兩端箭頭加說明文字。"""
        self.add(f'<path d="M{x0:g},{y - 5:g}V{y + 5:g}M{x1:g},{y - 5:g}V{y + 5:g}M{x0:g},{y:g}H{x1:g}M{x0 + 6:g},{y - 3:g}L{x0:g},{y:g}L{x0 + 6:g},{y + 3:g}M{x1 - 6:g},{y - 3:g}L{x1:g},{y:g}L{x1 - 6:g},{y + 3:g}" fill="none" stroke="{color}" stroke-width="1.2"/>')
        if s:
            self.text((x0 + x1) / 2, y - 6 if up else y + 15, s, size, color=color)

    def save(self, name, title):
        body = "\n".join(self.b)
        marks = "".join(f'<marker id="a{c[1:]}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0.8L8,4L0,7.2z" fill="{c}"/></marker>' for c in sorted(set(re.findall(r"url\(#a(\w+)\)", body))) for c in ["#" + c])
        write(name, f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="170mm" height="{self.h * 170 / 640:.1f}mm" viewBox="0 0 640 {self.h}" font-family="{L(FONT, FONT_EN)}">
<title>{escape(title)}</title>
<defs>{marks}<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#FFFFFF"/><path d="M0,0V6" stroke="#7F8C8D" stroke-width="2"/></pattern></defs>
<rect width="640" height="{self.h}" fill="#FFFFFF"/>
{body}
</svg>
''')


WEI, PROD = "#7D6608", "7 2 2 2"   # weight 用點線，A 用粗實線，部分和用長虛線，乘積用一長一短的虛線


def fig2():
    s = Svg(L(470, 512))
    s.text(185, 20, L("DIM × DIM 陣列（只畫第 0、1、DIM−1 列與欄）", "DIM × DIM array (rows and columns 0, 1, DIM−1 shown)"), 13, bold=True)
    xs, ys, P = [150, 218, 312], [96, 164, 258], 44
    for x, j in zip(xs, ["0", "1", "DIM−1"]):
        s.text(x + P / 2, 46, L(f"欄 {j}", f"PE column {j}"), 11)
        s.line([(x + 12, 54), (x + 12, 96)], WEI, 1.8, "2 3")
        for a, b in ((140, 164), (208, 222), (244, 258)):
            s.line([(x + 12, a), (x + 12, b)], WEI, 1.8, "2 3")
            s.line([(x + 32, a), (x + 32, b)], ALU[0], 1.8, "8 3")
        s.text(x + P / 2, 237, "⋮", 14)
    s.text(154, 68, L("weight", "Weight"), 11.5, "end", WEI)
    for i, (y, k) in enumerate(zip(ys, ["0", "1", "DIM−1"])):
        c = y + P / 2
        s.text(8, c - 18, L(f"A 的第 {k} 欄", f"A column {k}"), 11, "start")
        if True:
            s.text(146, c + 24, L(f"PE 列 {k}", f"PE row {k}"), 11, "end")
        s.box(40, c - 11, 78, 22, WHITE, [L(f"延遲 {k}", f"Delay {k}")], 11, 3)
        s.line([(8, c), (40, c)])
        s.line([(118, c), (150, c)])
        s.line([(194, c), (218, c)])
        s.line([(262, c), (274, c)], arrow=False)
        s.text(287, c + 4, "⋯", 14)
        s.line([(299, c), (312, c)])
        for x in xs:
            s.box(x, y, P, P, ALU, ["PE"], 12)
    for x, k in zip(xs, ["DIM−1", "DIM−2", "0"]):
        s.line([(x + 32, 302), (x + 32, 326)], ALU[0], 1.8, "8 3")
        s.box(x - 6, 326, 64, L(22, 34), WHITE, L([f"延遲 {k}"], ["Delay", k]), 11, 3)
        s.line([(x + 32, L(348, 360)), (x + 32, L(372, 382))], ALU[0], 1.8, "8 3")
    s.text(8, 341, L("output deskew", "Output deskew"), 11.5, "start", bold=True)
    s.text(8, 78, L("input skew", "Input skew"), 11.5, "start", bold=True)
    s.text(L(252, 200), L(388, 398), L("一列 DIM 個部分和同時輸出，寬 DIM*SUM_W", "One row of DIM partial sums exits together, width DIM*SUM_W"), 11.5)
    # 單一 PE
    s.box(392, 34, 240, 330, WHITE, rx=8, dash="5 3")
    s.text(512, 20, L("單一 PE 內部", "Inside one PE"), 13, bold=True)
    y0, h0 = L(72, 84), L(52, 40)                 # 中文版的暫存器方塊有三行
    s.box(420, y0, 80, h0, MEM, L(["active 暫存器", "計算用的", "weight"], ["Active weight", "register"]), 11, 4)
    s.box(524, y0, 80, h0, MEM, L(["shadow 暫存器", "接收下一個", "weight tile"], ["Shadow weight", "register"]), 11, 4)
    s.line([(564, 22), (564, y0)], WEI, 1.8, "2 3")
    s.text(558, 56, L("上方的 weight，8 bits", "Weight from above, 8 bits"), 11, "end", WEI)
    s.line([(512, 104), (500, 104)], GRAY, 1.3)
    s.line([(512, 104), (524, 104)], GRAY, 1.3)
    s.line([(378, 146), (512, 146), (512, 104)], GRAY, 1.3, "4 3", arrow=False)
    s.text(398, 141, L("swap", "Swap"), 11, "start", GRAY)
    s.line([(541, 124), (541, 384)], WEI, 1.8, "2 3")
    s.text(546, 382, L("往下", "Down"), 11, "start", WEI)
    s.line([(460, 124), (460, 178)], WEI, 1.8, "2 3")
    s.box(440, 178, 86, 50, ALU, L(["乘法", "1 個乘積，或", "2 個 INT4 相加"], ["Multiply:", "1 product, or", "sum of 2 INT4"]), 11, 4)
    s.line([(378, 196), (440, 196)])
    s.text(398, 172, "A", 11, "start", DATA)
    s.text(398, 187, "8 bits", 11, "start", DATA)
    s.line([(378, 214), (440, 214)], GRAY, 1.3, "4 3")
    s.text(394, 228, L("模式", "Mode"), 11, "start", GRAY)
    s.line([(424, 196), (424, 341), (556, 341)])
    s.box(556, 329, 50, 24, EXT, [L("暫存器", "Register")], 11, 4)
    s.line([(606, 341), (638, 341)])
    s.text(614, 322, L("往右", "Right"), 11, "middle", DATA)
    s.line([(483, 228), (483, 250)], ALU[0], 1.8, PROD)
    s.text(476, 242, "16 bits", 11, "end", ALU[0])
    s.box(440, 250, 86, 24, ALU, [L("加法", "Add")], 11.5, 4)
    s.line([(618, 22), (618, 262), (526, 262)], ALU[0], 1.8, "8 3")
    s.text(611, 176, L("上方的", "Partial sum"), 11, "end", ALU[0])
    s.text(611, 190, L("部分和", "from above"), 11, "end", ALU[0])
    s.line([(483, 274), (483, 292)], ALU[0], 1.8, "8 3")
    s.box(440, 292, 86, L(24, 34), EXT, L(["部分和暫存器"], ["Partial sum", "register"]), 11, 4)
    s.line([(483, L(316, 326)), (483, 384)], ALU[0], 1.8, "8 3")
    s.text(476, 382, L("往下，SUM_W", "Down, SUM_W"), 11, "end", ALU[0])
    # 圖例
    x5, y5 = L([12, 128, 274, 354, 512], [12, 232, 452, 12, 232]), L([412] * 5, [424, 424, 424, 444, 444])
    for x, y, c, w, dash, zh, en in zip(x5, y5, (DATA, ALU[0], ALU[0], WEI, GRAY), (2, 1.8, 1.8, 1.8, 1.3), ("", "8 3", PROD, "2 3", "4 3"),
                                        ("A，由左往右", "部分和，由上往下", "乘積", "weight，由上往下", "控制訊號"),
                                        ("A, left to right", "Partial sum, top to bottom", "Product", "Weight, top to bottom", "Control signal")):
        s.line([(x, y), (x + 34, y)], c, w, dash)
        s.text(x + 39, y + 4, L(zh, en), 11.5, "start")
    for i, line in enumerate(L(("SUM_W = 16 + log2(DIM)：DIM = 16 是 20 bits，DIM = 64 是 22 bits。延遲的單位是 cycle，乘法器的 pipeline 沒有畫。",
                                "weight swap 的訊號跟著資料逐級往右、往下傳，模式（INT4、W4、WHI）跟著 A 往右傳。圖上只畫傳進來的線。"),
                               ("SUM_W = 16 + log2(DIM): 20 bits for DIM = 16, 22 bits for DIM = 64. Delays are in cycles.",
                                "The multiplier pipeline is not shown. The weight swap signal moves with the data, stage by stage, to the right",
                                "and downward; the mode (INT4, W4, WHI) moves with A to the right. Only the incoming lines are shown."))):
        s.text(12, L(440, 470) + i * L(18, 17), line, 11.5, "start")
    s.save("fig2_pe_array", L("PE 陣列與單一 PE", "PE array and one PE"))


def fig4():
    D = r = 16
    X0, K = 214, 5.05
    X = lambda c: X0 + c * K                      # 第 c 個 cycle 的中心
    s = Svg(L(432, 466))
    one, two = ("#1F618D", "#D6E4F0"), ("#D35400", "#FDEBD9")
    s.text(8, 16, L("cycle 編號（第 1 個 MATMUL 開始 = 0）", "Cycle number (start of MATMUL 1 = 0)"), 11, "start")
    for c in (-16, 0, 16, 32, 46, 60, 76):
        s.line([(X(c), 40), (X(c), 76 if c < 0 else 262)], "#B8C0C6", 0.8, "2 3", arrow=False)
        s.text(X(c), 34, str(c).replace("-", "−"), 11)

    m1, m2 = L("第 1 個", "MATMUL 1"), L("第 2 個", "MATMUL 2")
    sep = L("：", ": ")

    def bar(y, a, n, c, t, fill=None, dash=""):
        s.box(X(a - 0.5), y, n * K, 24, (c[0], fill or c[1]), [], 11, 2, dash)
        if fill and "url" in fill:                # 斜線底上的字加白底
            s.box(X(a - 0.5 + n / 2) - L(25, 31), y + 4, L(50, 62), 16, ("none", "#FFFFFF"), [], 11, 2)
        s.text(X(a - 0.5 + n / 2), y + 16, t, 11)
    for t, y in ((L("讀 weight", "Read weights"), 48), (L("讀 A", "Read A"), 80), (L("PE 陣列（概略）", "PE array (approximate)"), 112),
                 (L("寫 accumulator", "Write accumulator"), 174), (L("done 的可能範圍", "Done (possible range)"), L(206, 214))):
        s.text(8, y + 16, t, 11.5, "start")
    s.text(L(100, 8), L(190, 204), L("依 tr3 的上限繪製", "(drawn at the tr3 upper limit)"), 11, "start", GRAY)
    bar(48, -16, D, one, m1); bar(48, 0, D, two, m2)
    bar(80, 0, r, one, m1); bar(80, 16, r, two, m2)
    low, lim = 2 * D - 2 + r, 2 * D - 2 + r + 14  # 走過陣列的下限；tr3 的上限
    bar(112, 1, low, one, f"{m1}{sep}2 × DIM − 2 + ROWS = 46"); bar(138, 17, low, two, f"{m2}{sep}46")
    bar(174, lim - r + 1, r, one, m1, "url(#hatch)"); bar(174, lim + 1, r, two, m2, "url(#hatch)")
    for y, a, c, t in ((206, low, one, m1 + L("：46～60", ": 46 to 60")), (232, low + 16, two, m2 + L("：62～76", ": 62 to 76"))):
        s.box(X(a), y, 14 * K, 24, (c[0], "#FFFFFF"), [], 11, 2, "5 3")
        s.box(X(a) - L(88, 112), y + 3, L(84, 108), 18, ("none", "#FFFFFF"))
        s.text(X(a) - 6, y + 16, t, 11, "end")
    s.dim(X(0), X(16), 278, "")
    s.text(X(16) + 8, 282, L("tr2a：兩個 MATMUL 的 start 相隔 ≤ 16 cycles", "tr2a: start to start ≤ 16 cycles"), 11.5, "start")
    s.dim(X(0), X(lim), 300, L("tr3：由開始到完成，上限 2 × DIM − 2 + ROWS + 14 = 60", "tr3: start to done ≤ 2 × DIM − 2 + ROWS + 14 = 60"), False)
    for i, t in enumerate(L(("DIM = 16，兩個 MATMUL 都是 ROWS = 16、WLOAD = 1，彼此沒有相依。第 1 個的 A 與第 2 個的 weight 不同 bank（k = 0）。",
                           "第 2 個滿足 back-to-back 條件時（最早 issue 時間 E ≤ −6，見 14.1 節），間隔 16 是上限也是下限。",
                           "E 更晚時，上限是 E + DIM + 6 = E + 22。",
                           "下限的原因：下一個 weight tile 最早和第 1 個同時開始讀，每個 cycle 讀一列，要 16 cycles。",
                           "60 只是上限。資料走過陣列至少要 46 cycles，實際完成落在虛線框的範圍內，由 RTL 的 pipeline 級數決定。"),
                          ("DIM = 16. Both MATMUL commands have ROWS = 16 and WLOAD = 1, with no dependency between them.",
                           "A of MATMUL 1 and the weights of MATMUL 2 are in different banks (k = 0).",
                           "If MATMUL 2 meets the back-to-back condition (E ≤ −6, Section 14.1), 16 is both the upper and lower limit",
                           "of the interval. For a later E, the upper limit is E + DIM + 6 = E + 22.",
                           "Reason for the lower limit: reading of the next weight tile starts no earlier than the start of MATMUL 1,",
                           "at one row per cycle, which takes 16 cycles.",
                           "60 is only an upper limit. Data needs at least 46 cycles to pass through the array. The actual completion falls",
                           "within the dashed box and depends on the number of pipeline stages in the RTL."))):
        s.text(8, 344 + (i * 18 if not EN else i * 14 + i // 2 * 3), t, 11, "start")
    assert (low, lim) == (46, 60)
    s.save("fig4_matmul_timing", L("兩個連續 MATMUL 的重疊（DIM = 16）", "Overlap of two consecutive MATMUL commands (DIM = 16)"))


def fig5():
    s, dy = Svg(L(470, 508)), L(0, 34)              # dy：英文說明多一行，(b) 往下移
    s.text(8, 20, L("(a) 傳兩個 beats，beat 0 等 1 個 cycle", "(a) Two beats; beat 0 waits for 1 cycle"), 13, "start", bold=True)
    X0, T = 130, 82
    e = lambda n: X0 + n * T                      # 第 n 個上升緣
    for y, t in ((62, "clk_i"), (100, "tvalid"), (138, "tready"), (176, "tdata")):
        s.text(8, y, t, 12, "start")
    for n in range(6):
        hit = n in (3, 4)
        s.line([(e(n), 42), (e(n), 186)], INK if hit else "#B8C0C6", 1.4 if hit else 0.8, "" if hit else "2 3", arrow=False)
        s.text(e(n), 36, str(n), 11)
    d = f"M{X0 - 30},66" + "".join(f"H{e(n)}V48H{e(n) + T / 2}V66" for n in range(6)) + f"H{e(5) + T / 2 + 10}"
    s.add(f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="1.5"/>')
    end, q = e(5) + T / 2 + 10, 8                 # q：上升緣之後訊號才改變

    def wave(y, seq):                             # seq：[(改變的時間, 值)]
        p, v = f"M{X0 - 30},{y if not seq[0][1] else y - 18}", None
        for x, v in seq:
            p += f"H{x}V{y - 18 if v else y}"
        s.add(f'<path d="{p}H{end}" fill="none" stroke="{INK}" stroke-width="1.8"/>')
    wave(104, [(X0 - 30, 0), (e(1) + q, 1), (e(4) + q, 0)])
    wave(142, [(X0 - 30, 0), (e(2) + q, 1), (e(5) + q, 0)])
    for a, b, t, c in ((e(1) + q, e(3) + q, L("beat 0（等待時不變）", "Beat 0 (held stable)"), "#D6E4F0"), (e(3) + q, e(4) + q, L("beat 1", "Beat 1"), "#FDEBD9")):
        s.add(f'<path d="M{a},171L{a + 5},162H{b - 5}L{b},171L{b - 5},180H{a + 5}z" fill="{c}" stroke="{INK}" stroke-width="1.4"/>')
        s.text((a + b) / 2 + (0 if b - a < 100 else -22), 175, t, 11)
    for a, b in ((X0 - 30, e(1) + q), (e(4) + q, end)):
        s.line([(a, 171), (b, 171)], INK, 1.4, arrow=False)
    s.text(e(2), 202, L("tready = 0，等待", "tready = 0: wait"), 11.5)
    for n, k in ((3, 0), (4, 1)):
        for i, t in enumerate(L((f"傳 beat {k}",), (f"Beat {k}", "transferred"))):
            s.text(e(n), 202 + i * 14, t, 11.5, bold=True)
    for i, t in enumerate(L(("tvalid 與 tready 同時是 1 的上升緣才傳一個 beat。tvalid 拉高後，到傳完之前不可以拉低，tdata 不可以改變。",),
                            ("A beat is transferred only on a rising edge where tvalid and tready are both 1. Once asserted, tvalid shall",
                             "stay asserted and tdata shall not change until the beat has been transferred."))):
        s.text(8, L(224, 240) + i * 16, t, 11.5, "start")
    s.text(8, 258 + dy, L("(b) INT32 輸出：一列分成 4 個 beats（圖中是 DIM = 16；欄號小的在低位）", "(b) INT32 output: one row in 4 beats (DIM = 16 shown; lower-numbered columns in lower bits)"), 13, "start", bold=True)
    x0, w = 96, 104
    for i in range(4):
        s.text(x0 + i * w + w / 2, 282 + dy, f"tdata[{127 - 32 * i}:{96 - 32 * i}]", 11.5)
    s.text(576, 282 + dy, L("DIM = 64 時", "DIM = 64"), 11.5)
    for b in range(4):
        y = 292 + dy + b * 30
        s.text(8, y + 19, L(f"beat {b}", f"Beat {b}"), 12, "start")
        for i in range(4):
            s.box(x0 + i * w, y, w, 26, (INK, "#F2F4F4" if b % 2 else "#FFFFFF"), [L("欄", "Column") + f" {4 * b + 3 - i}"], 12, 0)
        s.text(576, y + 18, L(f"欄 {16 * b}～{16 * b + 15}", f"Columns {16 * b} to {16 * b + 15}"), 12)
    s.line([(66, 296 + dy), (66, 406 + dy)], INK, 1.4)
    for i, t in enumerate(L(("beat b 放第 b × DIM/4 欄到第 (b+1) × DIM/4 − 1 欄。每個 INT32 是 little-endian：最低的 byte 在最低的 8 bits。",
                             "每個 beat 寬 8*DIM：DIM = 16 是 128 bits（4 個 INT32），DIM = 64 是 512 bits（16 個 INT32）。"),
                            ("Beat b carries columns b × DIM/4 to (b+1) × DIM/4 − 1.",
                             "Each INT32 is little-endian: the lowest byte is in the lowest 8 bits.",
                             "Each beat is 8*DIM bits wide: 128 bits (4 INT32) for DIM = 16, 512 bits (16 INT32) for DIM = 64."))):
        s.text(8, 432 + dy + i * L(22, 17), t, 11.5, "start")
    s.save("fig5_stream_timing", L("串流的 valid/ready handshake 與 INT32 的 beat 順序", "Stream valid/ready handshake and INT32 beat order"))


def graph(name, title, work):
    """由 JSON 畫圖，再去掉外部 DTD 與多餘白邊、固定寬度 170 mm。"""
    src = HERE / f"{name}.json"
    d = json.loads(src.read_text(encoding="utf-8"))
    args = d["_args"]
    if EN:                                        # 方塊與連線照中文的 JSON，只換標籤；每個標籤都要有英文
        new = json.loads((HERE / "labels_en.json").read_text(encoding="utf-8"))[name]
        items = {n["id"]: n for n in d["nodes"]} | {f"{k['source']}>{k['target']}": k for k in d["links"] if "label" in k}
        if items.keys() != new["labels"].keys():
            sys.exit(f"{name} 的標籤和 labels_en.json 不一致：{sorted(items.keys() ^ new['labels'].keys())}")
        for k, v in items.items():
            v["label"] = new["labels"][k]
        title = new["title"]
        src = work / f"{name}_en.json"
        src.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    subprocess.run([os.environ.get("GRAPH_PYTHON", sys.executable), os.environ["GRAPH_ENGINE"], str(src), "-o", str(work), "-n", name,
                    "--no-polish", "--no-concentrate", "--edge-label-wrap", "0", "--fontname", L(FONT, FONT_EN), *args],
                   check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    t = (work / f"{name}.svg").read_text(encoding="utf-8")
    t = re.sub(r"<!DOCTYPE.*?>\s*|<!--.*?-->\s*", "", t, flags=re.S).replace(' xmlns:xlink="http://www.w3.org/1999/xlink"', "")
    t = t.replace(f"<title>{name}</title>", f"<title>{escape(title)}</title>")
    w, h = map(float, re.search(r'viewBox="0\.00 0\.00 ([\d.]+) ([\d.]+)"', t).groups())
    cut = 28
    w, h = w - 2 * cut, h - 2 * cut
    side = max(0, h * 170 / 165 - w) / 2          # 太高的圖左右補白，讓高度不超過 165 mm
    w += 2 * side
    t = re.sub(r'<svg width="[^"]*" height="[^"]*"\s*viewBox="[^"]*"', f'<svg width="170mm" height="{h * 170 / w:.1f}mm" viewBox="{cut - side:g} {cut} {w:g} {h:g}"', t, count=1)
    write(name, t)


if __name__ == "__main__":
    for EN in (False, True):
        fig2(); fig4(); fig5()
        if len(sys.argv) > 1:
            out = pathlib.Path(sys.argv[1]).resolve()
            for n, t in (("fig1_top_block", "頂層方塊圖"), ("fig3_exec_fsm", "MATMUL 控制狀態機"), ("fig6_requant", "INT32 轉 INT8 的 requantization"), ("fig7_queue", "指令佇列")):
                graph(n, t, out)
