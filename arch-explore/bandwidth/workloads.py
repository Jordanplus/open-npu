"""工作負載：把模型拆成矩陣乘法 C(MxN) = A(MxK) x B(KxN)，B 是 weight 或 KV cache。INT8，每個元素 1 byte。

每個工作負載是一串 op（dict）：
  name    op 名稱
  kind    matmul（一般層）、attn（一個 KV head 的 score 與 context 兩個矩陣乘法，一起決定切塊）、embed（只讀表，不做乘法）
  M,K,N   矩陣形狀；attn 時 M = 4 個 query head 的 token 數、K = 每個 head 的維度、N = context 長度
  count   同一個 op 內，互相獨立的矩陣乘法（attn 時為 KV head）有幾組
  repeat  整個模型重複幾次（LLM 是 32 層）
  weight  B 是模型參數時的 bytes（ResNet 與 LLM 的全連接）；B 是 KV cache 時為 0
  a, c    輸入與輸出 activation 的名稱；c 為 None 表示一定寫回記憶體（KV cache、logits）
  c_bytes 輸出的 bytes
  extra   除了 A、B 以外還要讀的 activation（殘差相加、gate 相乘）
  live    這個 op 執行期間必須保留的所有 activation
size[名稱] 是整個 activation 的 bytes。
"""

LLAMA = dict(hidden=4096, inter=14336, layers=32, heads=32, kv_heads=8, vocab=128256)
PROMPT = 2048        # prefill 的 prompt 長度（tokens）
CONTEXT = 2048       # decode 開始前，KV cache 裡已有的 tokens


def llama(batch, new_tokens, context, all_logits=False):
    """batch 個序列，每個序列一次算 new_tokens 個 token，之前已有 context 個 token 在 KV cache。

    prefill：new_tokens = prompt 長度、context = 0。decode 一步：new_tokens = 1。
    KV cache 一律放在主記憶體。輸出層：預設每個序列只算最後一個 token；all_logits=True 時每個 token 都算。
    attention 算完整的矩陣，沒有利用 causal mask 省掉上三角。
    """
    c = LLAMA; h, f, L = c['hidden'], c['inter'], c['layers']
    hd = h // c['heads']; kv = c['kv_heads'] * hd; share = c['heads'] // c['kv_heads']
    T = batch * new_tokens; S = context + new_tokens
    size = dict(x=T * h, q=T * h, z=T * h, x2=T * h, g=T * f, u=T * f)
    fc = lambda name, n_in, n_out, a, out, live, extra=(): dict(
        name=name, kind='matmul', M=T, K=n_in, N=n_out, count=1, repeat=L, weight=n_in * n_out,
        a=a, c=out, c_bytes=T * n_out, extra=extra, live=live)
    ops = [
        dict(name='embedding', kind='embed', M=T, K=0, N=h, count=1, repeat=1, weight=0, a=None, c='x', c_bytes=T * h, extra=(), live=('x',)),
        fc('q_proj', h, h, 'x', 'q', ('x', 'q')),
        fc('k_proj', h, kv, 'x', None, ('x', 'q')),
        fc('v_proj', h, kv, 'x', None, ('x', 'q')),
        dict(name='attention', kind='attn', M=share * new_tokens, K=hd, N=S, count=batch * c['kv_heads'], repeat=L, weight=0,
             a='q', c='z', c_bytes=T * h, extra=(), live=('x', 'q', 'z')),
        fc('o_proj', h, h, 'z', 'x2', ('x', 'z', 'x2'), ('x',)),
        fc('gate_proj', h, f, 'x2', 'g', ('x2', 'g')),
        fc('up_proj', h, f, 'x2', 'u', ('x2', 'g', 'u'), ('g',)),
        fc('down_proj', f, h, 'u', 'x', ('x2', 'u', 'x'), ('x2',)),
    ]
    m = T if all_logits else batch
    ops.append(dict(name='lm_head', kind='matmul', M=m, K=h, N=c['vocab'], count=1, repeat=1, weight=h * c['vocab'],
                    a='x', a_bytes=m * h, c=None, c_bytes=m * c['vocab'], extra=(), live=('x',)))
    return ops, size


def resnet50():
    """224x224x3，batch 1，stride 放在 3x3（torchvision 的 v1.5）。卷積展開成 M = 輸出高x寬、K = kernel^2 x 輸入通道、N = 輸出通道。"""
    ops, size = [], {'in': 224 * 224 * 3}

    def conv(name, a, out, k, cin, cout, hw, live, extra=(), out_hw=None):
        size[out] = (out_hw or hw) ** 2 * cout
        ops.append(dict(name=name, kind='matmul', M=hw * hw, K=k * k * cin, N=cout, count=1, repeat=1, weight=k * k * cin * cout,
                        a=a, c=out, c_bytes=size[out], extra=extra, live=live))

    conv('conv1', 'in', 'x0', 7, 3, 64, 112, ('in', 'x0'), out_hw=56)      # max pooling 在寫出時完成
    x, cin, hw, i = 'x0', 64, 56, 0
    for stage, (w, n, stride) in enumerate(((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)), 1):
        for b in range(n):
            i += 1; s = stride if b == 0 else 1; out = hw // s; p = f'layer{stage}.{b}.'
            a_, b_, o_ = f'a{i}', f'b{i}', f'x{i}'; short = x
            if b == 0:
                short = f's{i}'
                conv(p + 'downsample', x, short, 1, cin, 4 * w, out, (x, short))
            conv(p + 'conv1', x, a_, 1, cin, w, hw, tuple({x: 0, short: 0, a_: 0}))
            conv(p + 'conv2', a_, b_, 3, w, w, out, (short, a_, b_))
            conv(p + 'conv3', b_, o_, 1, w, 4 * w, out, (short, b_, o_), (short,))
            x, cin, hw = o_, 4 * w, out
    ops.append(dict(name='fc', kind='matmul', M=1, K=2048, N=1000, count=1, repeat=1, weight=2048000,
                    a=x, c=None, c_bytes=1000, extra=(), live=(x,)))       # average pooling 在讀入時完成
    return ops, size


def macs(op):
    if op['kind'] == 'embed': return 0
    return op['M'] * op['K'] * op['N'] * op['count'] * op['repeat'] * (2 if op['kind'] == 'attn' else 1)


WORKLOADS = {
    'llama3-8b-prefill-b1': dict(batch=1, make=lambda: llama(1, PROMPT, 0)),
    'llama3-8b-decode-b1': dict(batch=1, make=lambda: llama(1, 1, CONTEXT)),
    'llama3-8b-decode-b8': dict(batch=8, make=lambda: llama(8, 1, CONTEXT)),
    'llama3-8b-decode-b32': dict(batch=32, make=lambda: llama(32, 1, CONTEXT)),
    'resnet50': dict(batch=1, make=resnet50),
}
