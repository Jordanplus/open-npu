"""P5a 卷積量測的案例、容量檢查與單層的推估公式。只用標準函式庫。

直接執行：python3 conv_cases.py    列出每個案例在四種陣列上的容量與啟動時間佔比，任何一項不符就結束碼 1

案例怎麼選（看到任何 RTL 結果之前寫定）：
  - 影像裁小時保留真實的寬度，只裁列數。Gemmini 的一個運算指令算一列輸出中的最多 dim 個像素，寬度改了，指令的長度就和真實的層不同。
  - activation 與 weight 不可共用 scratchpad bank（和 P3 的 T1 相同），結果要一次放得進 accumulator，四種陣列都要成立。
  - 啟動時間（r + 2D + 25，P3 的公式）不超過推估值的 7%。gemmini_estimate() 是整層的估算，沒有算啟動時間；案例太小時比的會是啟動時間，不是公式。
    所以 conv1 的輸出 channel 由 64 加到 192、layer1 的 1x1（寬 56）沒有放進來：在 128x128 上，容量允許的最大案例仍然太短。
"""
from dataclasses import dataclass

DIMS = (16, 32, 64, 128)
SPAD_KIB, ACC_KIB, BANKS = 1024, 512, 4        # P5a 的 RTL（AE_SET=scale），P3 是 256、64
up = lambda a, b: -(-a // b)


@dataclass(frozen=True)
class Case:
    name: str
    C: int             # 輸入 channel
    M: int             # 輸出 channel
    k: int             # kernel 邊長
    s: int             # stride
    p: int             # padding（四邊相同）
    Hr: int            # 輸入列數（不含 padding）
    Hc: int            # 輸入寬度（不含 padding）
    layer: str = ""    # 對應的 ResNet-50 層，以及裁了什麼

    @property
    def R(self): return (self.Hr + 2 * self.p - self.k) // self.s + 1       # 輸出列數
    @property
    def W(self): return (self.Hc + 2 * self.p - self.k) // self.s + 1       # 輸出寬度
    @property
    def ds(self): return int(self.s == 2 and self.k == 1 and self.p == 0 and self.Hr % 2 == 0 and self.Hc % 2 == 0)     # 同 gemmini.h 的 downsample：只載入用得到的像素
    @property
    def macs(self): return self.R * self.W * self.k ** 2 * self.C * self.M

    def pixels(self, dim):
        """kernel 同一列有幾個像素一起填進陣列，同 gemmini.h 的 max_pixels_per_row。"""
        return 1 if self.ds or self.C > dim else min(self.k, dim // self.C)

    def rows(self, dim):
        """(A、B、accumulator) 佔的列數。A 的邊長照 LoopConv.scala 的 derived_params，包含 padding。"""
        side = lambda o: o * self.s + self.k - 1 >> self.ds
        return up(self.C, dim) * side(self.R) * side(self.W), up(self.M, dim) * self.k ** 2 * self.C, up(self.M, dim) * self.R * self.W

    def problems(self, dim, spad_kib=SPAD_KIB, acc_kib=ACC_KIB):
        """放不下或會搶同一個 bank 的原因；空清單表示可以。A 由 0 往上放，B 由最高位址往下放（a_spad_id = 1、b_spad_id = 2）。"""
        a, b, c = self.rows(dim)
        total, e = spad_kib * 1024 // dim, []
        bank = total // BANKS
        if a > total // 2 and self.pixels(dim) > 1: e.append("A 超過 scratchpad 的一半，pixel repeater 不支援")
        if a + b > total: e.append("scratchpad 放不下")
        elif (a - 1) // bank >= (total - b) // bank: e.append("A 和 B 共用 bank")
        if c > acc_kib * 1024 // (4 * dim): e.append("accumulator 放不下")
        return e


CASES = [
    Case("r50_conv1", 3, 192, 7, 2, 3, 8, 224, "conv1，224x224 裁成 8 列；輸出 channel 64 加到 192"),
    Case("r50_l1_3x3", 64, 64, 3, 1, 1, 18, 56, "layer1 的 3x3，56 列裁成 18 列"),
    Case("r50_l2_3x3s2", 128, 128, 3, 2, 1, 36, 56, "layer2 第一個 3x3（stride 2），56 列裁成 36 列"),
    Case("r50_l2_3x3", 128, 128, 3, 1, 1, 18, 28, "layer2 的 3x3，28 列裁成 18 列"),
    Case("r50_l3_3x3s2", 256, 256, 3, 2, 1, 28, 28, "layer3 第一個 3x3（stride 2），完整的一層"),
    Case("r50_l4_3x3", 512, 128, 3, 1, 1, 7, 7, "layer4 的 3x3，影像完整；輸出 channel 512 裁成 128"),
    Case("r50_l3_1x1", 1024, 256, 1, 1, 0, 14, 14, "layer3 縮小 channel 的 1x1，完整的一層"),
    Case("r50_l4_1x1", 2048, 384, 1, 1, 0, 7, 7, "layer4 縮小 channel 的 1x1，影像完整；輸出 channel 512 裁成 384"),
    Case("r50_l3_down", 512, 1024, 1, 2, 0, 8, 28, "layer3 的 downsample（1x1 stride 2），28 列裁成 8 列"),
    Case("syn_5x5", 32, 64, 5, 1, 2, 16, 56, "不在 ResNet-50：輸入 channel 等於 32；kernel 寬度不是一次可填像素數的倍數"),
    Case("syn_7x7", 16, 64, 7, 1, 3, 18, 56, "不在 ResNet-50：輸入 channel 等於 16"),
]
# 功能測試：小到 P3 的 16x16、32x32（256／64 KiB）也放得下。尺寸刻意不是陣列邊長的倍數
SMALL = [
    Case("fn_7x7s2", 3, 20, 7, 2, 3, 12, 40),
    Case("fn_3x3", 16, 32, 3, 1, 1, 9, 13),
    Case("fn_3x3s2", 40, 24, 3, 2, 1, 10, 34),
    Case("fn_1x1", 70, 50, 1, 1, 0, 8, 11),
    Case("fn_1x1s2", 32, 48, 1, 2, 0, 12, 18),
    Case("fn_5x5", 8, 16, 5, 1, 2, 7, 18),
    Case("fn_tiny", 5, 7, 3, 1, 1, 5, 3),           # 一列只有 3 個像素，低於 RTL 每個指令最少 4 cycles 的下限
]
BY_NAME = {c.name: c for c in CASES + SMALL}


def commands(dim, W, R):
    """同一塊 weight 要算的運算指令，每個指令幾個像素。"""
    return [min(dim, W - i) for i in range(0, W, dim)] * R


def layer_estimate(dim, R, W, k, C, M):
    """onnxim/resnet.py 的 gemmini_estimate() 改成單層，輸出列數 R 與寬度 W 可以不同。逐層相加後和原函式相同，由 conv_predict.py 每次執行時驗證。"""
    c = commands(dim, W, R)
    return up(M, dim) * k * up(k, min(k, max(1, dim // C))) * up(C, dim) * (sum(max(x, 4) for x in c[:-1]) + max(c[-1], dim))


def startup(dim, W):
    """P3 的 T1 公式中，B x D 以外的部分：最後一個指令的像素數 + 2D + 25。"""
    return (W - 1) % dim + 1 + 2 * dim + 25


def tag_limited(case, dim, in_flight=5):
    """推測，不是通過條件：陣列內同時進行的運算指令有上限時的 cycles。
    依據：MeshWithDelays.scala 的 tagqlen = max_simultaneous_matmuls + 1 = 6，和陣列大小無關。開始算第 i 個指令時要放入第 i+1 個的 tag，
    所以第 i-5 個必須已經算完；一個指令從第一列進陣列到最後一列出來約 2D + 像素數。指令短、陣列大時，陣列會空著等。"""
    c = commands(dim, case.W, case.R)
    blocks = up(case.M, dim) * case.k * up(case.k, case.pixels(dim)) * up(case.C, dim)
    t, done = dim, []                       # 先載入第一塊 weight
    for b in range(blocks):
        for i, x in enumerate(c):
            if len(done) >= in_flight: t = max(t, done[-in_flight])
            done.append(t + x + 2 * dim)
            t += dim if i == len(c) - 1 else max(x, 4)
        done = done[-in_flight:]
    return done[-1] + 25                    # 25：同 P3 公式的常數


if __name__ == "__main__":
    bad = 0
    print("案例              輸出      陣列  A/B/acc 列數            推估 cycles  啟動佔比  問題")
    for x in CASES:
        for d in DIMS:
            e, est = x.problems(d), layer_estimate(d, x.R, x.W, x.k, x.C, x.M)
            share = startup(d, x.W) / est
            if share > 0.07: e.append("啟動時間佔比太高")
            bad += bool(e)
            print(f"{x.name:14} {x.R:4}x{x.W:<4} {d:6}  {'/'.join(map(str, x.rows(d))):22} {est:10} {share:9.1%}  {'；'.join(e) or '-'}")
    for x in SMALL:
        for d, s, a in ((16, 256, 64), (32, 256, 64), *((d, SPAD_KIB, ACC_KIB) for d in DIMS)):
            if e := x.problems(d, s, a): bad += 1; print(x.name, d, s, a, e)
    print("PASS" if not bad else f"FAIL：{bad} 項")
    raise SystemExit(bool(bad))
