# Copyright (c) 2026 Arvinsa. Released under the MIT License.
"""元件總覽圖：只列單元與包含關係，不畫連線。執行後寫出同目錄的 fig_components.svg；重跑內容相同。"""
from pathlib import Path

out = []
SRAM = "#CFE3F5"


def box(x, y, w, h, text="", fill="#FFFFFF", size=14, top=False, small=""):
    """top：標題放在方塊上緣，裡面再放別的方塊；否則置中。small：第二行小字，方塊太窄時再縮小。"""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="#333333"/>')
    lines = text.split("\n") if text else []
    rows = [(l, size) for l in lines] + ([(small, 12 if len(small) < 40 or w > 300 else 10.5)] if small else [])
    ty = y + 20 if top else y + h / 2 - (len(rows) - 1) * 8.5 + 5
    for i, (l, s) in enumerate(rows):
        out.append(f'<text x="{x + w / 2:g}" y="{ty + i * 17:g}" font-size="{s}" text-anchor="middle">{l}</text>')


W, H = 680, 690
box(10, 10, 660, 620, fill="#F0F0F0")
out.append('<text x="22" y="31" font-size="14">NPU core (npu_core_top)</text>')

# 控制
box(25, 45, 205, 120, "APB interface and registers", top=True)
box(40, 78, 175, 32, "Registers")
box(40, 119, 175, 32, "Command check")
box(240, 45, 265, 120, "Command queue", top=True, small="12 entries")
box(252, 98, 75, 53, "Dependency\ncheck", size=12)
box(335, 98, 75, 53, "In-order\nissue", size=12)
box(418, 98, 75, 53, "In-order\nrelease", size=12)
box(515, 45, 140, 120, "Reset\nsynchronizer")

box(25, 175, 205, 73, "LOAD control")
box(25, 258, 205, 83, "MATMUL control", top=True)
box(60, 290, 135, 38, "FSM")
box(25, 351, 205, 73, "STORE control")

# 運算
box(240, 175, 415, 249, "Matrix execution", top=True)
box(253, 205, 80, 206, "Input\nskew")
box(562, 205, 80, 206, "Output\ndeskew")
box(343, 205, 209, 206, "PE array", top=True, small="DIM × DIM, weight-stationary (4 × 4 shown)")
for r in range(4):
    for c in range(4):
        box(359 + c * 46, 254 + r * 37, 39, 30, "PE", size=12)

# 記憶體
box(25, 434, 365, 92, "Scratchpad memory system", top=True, small="INT8 or INT4, one read or one write per bank per cycle")
for i in range(4): box(39 + i * 86, 483, 79, 32, f"Bank {i}", fill=SRAM)
box(400, 434, 255, 92, "Accumulator memory system", top=True, small="INT32, one read and one write per bank per cycle")
box(412, 483, 107, 32, "Read-modify-write", size=12)
for i in range(2): box(526 + i * 61, 483, 56, 32, f"Bank {i}", fill=SRAM)

# 資料進出
box(25, 536, 160, 80, "Input stream\nbuffer")
box(195, 536, 290, 80, "Requantization", top=True)
for i, t in enumerate(("Shift", "Round", "Saturate")): box(208 + i * 90, 568, 84, 34, t)
box(495, 536, 160, 80, "Output stream\nbuffer")

box(25, 645, 34, 24, fill=SRAM)
out.append('<text x="69" y="662" font-size="13">SRAM</text>')

svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, \'PingFang TC\', sans-serif" fill="#111111">\n' + "\n".join(out) + "\n</svg>\n"
Path(__file__).with_suffix(".svg").write_text(svg, encoding="utf-8")
