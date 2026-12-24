import json,sys,re,html
from collections import Counter
# 用法：python3 docs/survey/build_report.py <本目錄> <輸出 HTML>
S,OUT=sys.argv[1:3]
e=json.load(open(S+'/entries.json')); A={x['repo'].lower():x for x in json.load(open(S+'/checked_repos.json'))}
F,B=e['F'],e['B']
def fix(k,pairs):
    s=json.dumps(F[k],ensure_ascii=False)
    for a,b in pairs:
        assert a in s,(k,a); s=s.replace(a,b)
    F[k]=json.loads(s)
fix('tongchen126/litenpu',[('激勵值','activation')])
fix('pulp-platform/magia',[('隨機激勵','隨機 stimulus')])
fix('bsc-loca/sauria',[('產生激勵','產生 stimulus')])
fix('tiny-tpu-v2/tiny-tpu',[('單一刺激','單一 stimulus'),('隨機刺激','隨機 stimulus')])
h=lambda s:html.escape(str(s),quote=True)
def url(r): return r if r.startswith('http') else 'https://github.com/'+r
# repo: (授權chip,色),(實體chip,色),(開源工具,色),最適合
P,G,Y,R,N='寬鬆','g','y','r','n'
M={
'google-coral/coralnpu':((P,G),('晶片（僅廠商聲明）',Y),('可以',G),'低功耗 SoC 的起點；參考 UVM 環境'),
'nvdla/hw':(('NVIDIA 自訂條款',Y),('晶片量測（廠商自述）',G),('只能重播 trace',Y),'CNN 推論 IP；學完整 UVM 環境'),
'ucb-bar/gemmini':((P,G),('晶片（較早版本）',G),('可以',G),'RISC-V SoC 層級的加速器研究'),
'kuleuven-micas/snax_cluster':((P,G),('晶片（間接證據）',Y),('可以',G),'把自製加速器掛進現成運算叢集'),
'ucb-bar/atlas-npu':((P,G),('未證實',N),('main 分支需 VCS',R),'FP8／BF16 NPU 與靜態排程研究'),
'pulp-platform/magia':((P,G),('只有模擬',N),('可以',G),'多 tile 網格與晶片內通訊研究'),
'kuleuven-micas/tinyvers':((P,G),('晶片量測（RTL 已改過）',G),('需商用工具',R),'閱讀極低功耗 SoC 的架構'),
'apache/tvm-vta':((P,G),('FPGA（無量測報告）',Y),('可以，但要舊版 TVM',Y),'學習加速器與 compiler 的對接'),
'jwkim04/tesseract-npu':((P,G),('FPGA 實測（自報）',Y),('可以',G),'在 Alveo U200 上跑 LLM'),
'fesens/opentpu':((P,G),('FPGA 實測（自報）',Y),('可以',G),'LLM 推論全流程；含開源 ASIC 佈局'),
'openasic-org/opennpu':((P,G),('FPGA 實測（自報）',Y),('可以',G),'ZCU102 上跑 PyTorch／ONNX 模型'),
'tongchen126/litenpu':((P,G),('FPGA 實測（自報）',Y),('軟體層可以，RTL 測試少',Y),'LiteX 小型 FPGA 的 ONNX 部署'),
'kastnerrg/cgra4ml':((P,G),('FPGA 實測（自報）',Y),('可以',G),'量化 CNN 一路產生 RTL 與韌體'),
'tensil-ai/tensil':((P,G),('FPGA 實測（自報）',Y),('可以',G),'參考 ONNX 到 FPGA 的完整工具鏈'),
'ztachip/ztachip':((P,G),('FPGA 實測（自報）',Y),('可以',G),'低價 Arty A7 上的影像與 AI 展示'),
'intel/fpga-npu':(('寬鬆，部分檔案限 Intel FPGA',Y),('FPGA 實測',Y),('需 VCS',R),'閱讀 RNN 類 overlay 架構'),
'pulp-platform/redmule':((P,G),('晶片（較早版本）',G),('可以',G),'cluster 內的 FP16 矩陣引擎'),
'pulp-platform/neureka':((P,G),('晶片量測',G),('需 QuestaSim',R),'低位元量化卷積引擎'),
'pulp-platform/ita':((P,G),('佈局後模擬',N),('需 Questa',R),'INT8 attention 加速區塊'),
'bsc-loca/sauria':((P,G),('只有模擬',N),('可以（舊版 Verilator）',Y),'規模小、好讀的卷積陣列'),
'opencute/cute':((P,G),('只有合成',N),('可以',G),'CPU 矩陣擴充單元研究'),
'vortexgpgpu/vortex':(('寬鬆，夾帶 ARM 機密檔',Y),('FPGA 實測（自報）',Y),('可以',G),'開源 GPGPU 與 tensor core 研究'),
'pulp-platform/ara':((P,G),('晶片量測（較早版本）',G),('可以',G),'標準 RVV 1.0 向量協同處理器'),
'ucb-bar/saturn-vectors':((P,G),('晶片量測',G),('可以（經 Chipyard）',G),'Chipyard SoC 的向量單元'),
'pulp-platform/snitch_cluster':((P,G),('晶片量測',G),('可以',G),'可程式化的浮點運算叢集'),
'sld-columbia/esp':(('混合，含 GPL',Y),('晶片量測（SoC）',G),('需 Questa／Xcelium',R),'整合多個加速器的 SoC 平台'),
'yutongchenvictor/npu-e2e':(('AGPL-3.0',R),('FPGA（無法重現）',Y),('可以（Icarus）',G),'入門：從 RTL 看到 compiler'),
'tiny-tpu-v2/tiny-tpu':(('沒有授權',R),('FPGA 展示',Y),('可以，但 checker 被註解',R),'入門：systolic array 與反向傳播'),
}
GR=[('g-npu','完整 NPU 與可整合進 SoC 的設計','google-coral/coralnpu nvdla/hw ucb-bar/gemmini kuleuven-micas/snax_cluster ucb-bar/atlas-npu pulp-platform/magia kuleuven-micas/tinyvers apache/tvm-vta'),
('g-fpga','在 FPGA 上跑模型的 NPU','jwkim04/tesseract-npu fesens/opentpu openasic-org/opennpu tongchen126/litenpu kastnerrg/cgra4ml tensil-ai/tensil ztachip/ztachip intel/fpga-npu'),
('g-block','單一加速器區塊','pulp-platform/redmule pulp-platform/neureka pulp-platform/ita bsc-loca/sauria opencute/cute'),
('g-vec','向量處理器、GPGPU 與 SoC 平台','vortexgpgpu/vortex pulp-platform/ara ucb-bar/saturn-vectors pulp-platform/snitch_cluster sld-columbia/esp'),
('g-edu','入門與教學','yutongchenvictor/npu-e2e tiny-tpu-v2/tiny-tpu')]
GR=[(a,b,c.split()) for a,b,c in GR]
assert sorted(x for g in GR for x in g[2])==sorted(F)==sorted(M)
chip=lambda t,c:f'<span class="chip {c}">{h(t)}</span>'
slug=lambda k:'p-'+re.sub(r'[^a-z0-9]+','-',k)
def src(s):
    us=re.findall(r'https?://[^\s；;，（）]+',s); o=''.join(f' <a class="s" href="{h(u)}">來源{i+1 if len(us)>1 else ""}</a>' for i,u in enumerate(us))
    if '推測' in s: o+=' <span class="s guess">推測</span>'
    return o or f' <span class="s">{h(s)}</span>'
def meta(k):
    g=A[k].get('gh'); 
    if not g: return f'主分支 {h(A[k]["last_default_branch_commit"][:10])}'
    return f'★ {g["stars"]:,} · 主分支 {g["last"]}'+(' · <b>已封存</b>' if g['archived'] else '')
def card(k):
    x=F[k]; l,s,t,best=M[k]; r=A[k]['gh']['repo_now']
    li=lambda L:''.join(f'<li>{h(p["text"])}{src(p["source"])}</li>' for p in L)
    lu=lambda L:''.join(f'<li>{h(p)}</li>' for p in L)
    spec=''.join(f'<tr><th>{a}</th><td>{h(x[b])}</td></tr>' for a,b in (('架構','architecture'),('授權','license_plain'),('實體證據','silicon'),('驗證方式','verification'),('需要的工具','tools_needed'),('文件','docs'),('軟體流程','software'),('尚未確認','unconfirmed')))
    return f'''<article class="card" id="{slug(k)}"><h4>{h(x['name'])} <a class="repo" href="{h(url(r))}">{h(r)}</a></h4>
<p class="chips">{chip('授權：'+l[0],l[1])}{chip(s[0],s[1])}{chip('開源工具跑測試：'+t[0],t[1])}<span class="meta">{meta(k)}</span></p>
<p class="pos">{h(x['position'])}</p>
<div class="two"><div><h5 class="pro">優點</h5><ul>{li(x['pros'])}</ul></div><div><h5 class="con">缺點</h5><ul>{li(x['cons'])}</ul></div></div>
<div class="two"><div><h5>適合</h5><ul>{lu(x['use_when'])}</ul></div><div><h5>不適合</h5><ul>{lu(x['avoid_when'])}</ul></div></div>
<details><summary>規格細節：架構、授權條款、實體證據、驗證方式、工具、文件、軟體</summary><table class="spec">{spec}</table></details></article>'''
def lic(s):
    if re.search(r'沒有授權|沒有 LICENSE|無授權|無 LICENSE|未找到|找不到授權|未授予|沒有頂層|^repo 沒有',s): return ('無授權檔或不明',R)
    if re.search(r'非商|NC|禁止商|不是開源|專有|自訂|source-avail|加密',s): return ('有限制',R)
    if re.search(r'GPL|CERN-OHL-S',s): return ('含 copyleft',Y)
    return ('寬鬆',G)
OV={'riscv-stc/riscv-matrix-project':('寬鬆，部分子專案不明',Y),'tenstorrent/tt-metal':('寬鬆，driver 為 GPL',Y),'hailo-ai/hailort':('寬鬆，部分 GPL／LGPL',Y),'https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-vela':('寬鬆，Linux driver 另計',Y),'symbioticeda/marlann':('寬鬆（無頂層檔）',G),'amd/xdna-driver':('含 copyleft（無頂層檔）',Y),'rocm/fastflowlm':('待確認',Y),
'efinix-inc/tinyml':('加速器專有',R),'opendayan/dayan':('核心無授權',R),'xilinx/vitis-ai':('寬鬆，部分受限',Y),
'embedeep/free-tpu-v3plus-for-fpga':('IP 加密',R),'https://gitcode.com/cann/npu-simulator':('寬鬆，引擎另計',Y),'https://gitcode.com/cann/driver':('非開源授權',R),
'jofrfu/tinytpu':('限非商用',R),'arm-software/ethos-n-driver-stack':('混合',Y),'intel/linux-npu-driver':('寬鬆，firmware 另計',Y)}
HS={'full':'完整','partial':'部分','generated_or_hls':'HLS／產生器','none':'無','unknown':'未確認'}
CT=[('b-npu','其他 NPU（RTL）','npu_rtl'),('b-block','其他加速器區塊（RTL 或 HLS）','accelerator_block_rtl'),('b-vec','其他向量處理器、GPGPU 與 many-core','vector_or_gpgpu_rtl'),('b-edu','其他教學與個人專案','teaching_or_hobby_rtl'),('b-tool','FPGA 加速器產生工具','fpga_toolflow'),('b-com','晶片未開源、軟體開源的商用 NPU','commercial_npu_software'),('b-sim','模擬器與效能模型','simulator_or_model')]
LOG=[]
def btable(cat):
    ks=sorted((k for k in B if A[k]['category']==cat),key=lambda k:-(A[k].get('gh',{}).get('stars') or A[k].get('stars') or 0))
    rows=''
    for k in ks:
        x=B[k]; r=A[k].get('gh',{}).get('repo_now',A[k]['repo']); c=OV.get(k) or lic(x['license_short']); LOG.append((k,c[0],x['license_short'][:70]))
        hw='' if cat in('commercial_npu_software','simulator_or_model','fpga_toolflow') else f'<br>硬體原始碼：{HS.get(A[k]["hardware_source"],"未確認")}'
        rows+=f'''<tr><td class="nm"><a href="{h(url(r))}"><b>{h(x['name'])}</b></a><div class="meta">{h(re.sub('^https://','',r))}<br>{meta(k)}{hw}</div>{chip(c[0],c[1])}</td>
<td>{h(x['position'])}<div class="meta">授權：{h(x['license_short'])}<br>實體證據：{h(x['silicon_short'])}</div></td><td>{h(x['pros'])}</td><td>{h(x['cons'])}</td><td>{h(x['use_when'])}</td></tr>'''
    return len(ks),f'<div class="scroll"><table class="brief"><thead><tr><th>專案</th><th>定位、授權、實體證據</th><th>優點</th><th>缺點</th><th>適用場景</th></tr></thead><tbody>{rows}</tbody></table></div>'
def guide(w,f,b): return f'<div class="guide"><div><b>為什麼看這段：</b>{w}</div><div><b>關注什麼：</b>{f}</div><div><b>結論：</b>{b}</div></div>'
L=lambda k,t=None:f'<a href="#{slug(k)}">{h(t or F[k]["name"].split(" (")[0].split("（")[0])}</a>'
ov=''
for gid,gt,ks in GR:
    ov+=f'<tr class="grp"><td colspan="6">{gt}</td></tr>'
    for k in ks:
        l,s,t,best=M[k]; g=A[k]['gh']
        ov+=f'<tr><td>{L(k)}<div class="meta">{h(g["repo_now"])}</div></td><td>{chip(*l)}</td><td>{chip(*s)}</td><td>{chip(*t)}</td><td class="num">{g["last"]}{"<br>已封存" if g["archived"] else ""}</td><td>{h(best)}</td></tr>'
bt={c:btable(c) for _,_,c in CT}
BG={
'npu_rtl':('這些專案有 NPU 的 RTL 或產生器，但完整度、授權或佐證比重點專案弱一些。','授權標籤；「硬體原始碼」是完整還是部分；FPGA 數字多為作者自報。','可以當參考或備案，採用前要自己先跑一次模擬。'),
'accelerator_block_rtl':('只做某一類運算的硬體，通常要自己補控制、DMA 與軟體。','運算類型是否對得上需求；是手寫 RTL 還是 HLS；有沒有晶片佐證。','部分 PULP 引擎與 Chameleon 有晶片佐證，LLM on FPGA 類多為作者自報。'),
'vector_or_gpgpu_rtl':('它們不是 NPU，但常用來跑 NPU 不擅長的運算，或直接執行 AI kernel。','指令集是否標準；整合平台；有沒有晶片佐證。','想要軟體彈性時值得看，單純追求推論能效則不是首選。'),
'teaching_or_hobby_rtl':('規模小，適合讀懂資料流或練習寫 testbench。','授權；測試是否真的比對結果。','拿來學習很好，不建議直接當產品 IP。'),
'fpga_toolflow':('這類工具依模型產生硬體，不是一顆固定的 NPU。','輸入格式；輸出是 HLS 還是 RTL；換模型要不要重新合成。','模型固定、追求低延遲時適合；常換模型時，可程式化 NPU 較合適。'),
'commercial_npu_software':('晶片或 IP 本身拿不到原始碼，能看到的是 driver、compiler 或 runtime。','「缺點」欄寫明哪些部分沒有開源，特別是 firmware。','適合學軟體堆疊或在現成硬體上開發，不能拿來改硬體。'),
'simulator_or_model':('寫 RTL 之前，先用模型比較陣列大小、記憶體與資料流。','模擬的是哪些部分、忽略哪些；是分析式估算還是逐 cycle 模擬。','適合早期架構探索，數字不能當成 RTL 或晶片結果。')}
bs='';sec=6
for i,(cid,ct,c) in enumerate(CT):
    n,t=bt[c]; bs+=f'<section id="{cid}"><h2>§{sec+i}. {ct}（{n} 個）</h2>{guide(*BG[c])}{t}</section>'
print(*('%s | %s | %s'%x for x in LOG),sep='\n')
cards=''.join(f'<h3 id="{gid}">{gt}</h3>'+''.join(card(k) for k in ks) for gid,gt,ks in GR)
pick=[('做成自己的 SoC IP，長期維護',L('google-coral/coralnpu'),'Apache-2.0、更新活躍、可用開源工具跑 UVM。矩陣單元仍是實驗性，SR200 晶片也只有廠商聲明。'),
('CNN 推論，要有量產先例',L('nvdla/hw'),'有 UVM 環境與 Linux driver。已多年沒更新，授權含賠償條款，跑不了 Transformer。'),
('RISC-V SoC 架構研究',L('ucb-bar/gemmini')+'、'+L('kuleuven-micas/snax_cluster'),'Gemmini 文件完整、有較早版本的晶片紀錄，但綁定 Chipyard；SNAX 適合掛自己的加速器。'),
('只需要一個矩陣或卷積引擎',L('pulp-platform/redmule')+'、'+L('pulp-platform/neureka'),'都是 SystemVerilog，同源設計有晶片佐證。RedMulE 可用 Verilator；NEureka 需要 QuestaSim。'),
('Transformer 加速區塊',L('pulp-platform/ita'),'attention、softmax、GELU 都在硬體內。能效數字是佈局後模擬，不是晶片量測。'),
('在 FPGA 上跑 LLM',L('jwkim04/tesseract-npu')+'、'+L('fesens/opentpu'),'從模型到板子的流程完整，RTL 逐 bit 比對。兩者都是 2026 年下半年的新專案，數字都是自報。'),
('在 FPGA 上跑量化 CNN',L('kastnerrg/cgra4ml')+'、<a href="#b-tool">hls4ml、FINN</a>','cgra4ml 各層共用一個陣列；hls4ml 與 FINN 依模型產生專用電路。'),
('要能寫一般程式的運算核心',L('vortexgpgpu/vortex')+'、'+L('ucb-bar/saturn-vectors'),'Vortex 是 GPGPU，支援 OpenCL；Saturn 是標準 RVV 向量單元。'),
('第一次學 NPU',L('yutongchenvictor/npu-e2e')+'、'+L('bsc-loca/sauria'),'NPU-E2E 最小但為 AGPL；SAURIA 授權寬鬆，但有未修的功能錯誤回報。'),
('還沒寫 RTL，先探索架構','<a href="#b-sim">SCALE-Sim、Timeloop、ZigZag</a>','先估陣列大小與記憶體頻寬，再決定要改哪一個設計。')]
pk=''.join(f'<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td></tr>' for a,b,c in pick)
cc=Counter({ct:bt[c][0] for _,ct,c in CT}); mx=max(cc.values()); bars=f'<div class="bar"><span>重點專案（詳寫）</span><i style="width:{28/mx*55:.0f}%"></i><b>28</b></div>'+''.join(f'<div class="bar"><span>{t}</span><i class="o" style="width:{n/mx*55:.0f}%"></i><b>{n}</b></div>' for t,n in cc.items())
assert 28+sum(cc.values())==157
CSS=''':root{--bg:#fff;--fg:#1d2530;--mut:#5c6875;--line:#d9dfe6;--soft:#f4f6f9;--acc:#1f5fa8;--g:#e3f4e8;--gt:#1c6b34;--y:#fff1d2;--yt:#7a5200;--r:#fde5e3;--rt:#a3271c;--n:#e9edf1;--nt:#465361}
@media(prefers-color-scheme:dark){:root{--bg:#14181d;--fg:#e4e9ee;--mut:#9ba8b5;--line:#323b45;--soft:#1d232a;--acc:#7fb4ee;--g:#173822;--gt:#8fdba7;--y:#3d3012;--yt:#f0cb7a;--r:#43201d;--rt:#f5a79f;--n:#2a323b;--nt:#bac5d0}}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{font:16px/1.7 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif;background:var(--bg);color:var(--fg);max-width:1200px;margin:0 auto;padding:0 24px 80px;overflow-wrap:anywhere}
a{color:var(--acc)}h1{font-size:30px;line-height:1.35;margin:36px 0 6px}h2{font-size:23px;margin:52px 0 12px;padding-top:12px;border-top:1px solid var(--line)}h3{font-size:19px;margin:36px 0 10px}h4{font-size:18px;margin:0 0 6px}h5{font-size:15px;margin:10px 0 4px}h5.pro{color:var(--gt)}h5.con{color:var(--rt)}
.meta{color:var(--mut);font-size:13.5px;line-height:1.55}.verdict{background:var(--g);color:var(--gt);border-radius:10px;padding:16px 20px;font-size:19px;font-weight:600;line-height:1.6}
.guide{background:var(--soft);border-radius:8px;padding:12px 16px;margin:12px 0 18px}.toc{background:var(--soft);border-radius:10px;padding:12px 20px;margin:20px 0}.toc ol{list-style:none;padding:0;margin:6px 0;columns:2;column-gap:32px}.toc li{break-inside:avoid;padding:2px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14.5px;line-height:1.6}th,td{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left;vertical-align:top}thead th{background:var(--soft)}tr.grp td{font-weight:700;background:var(--soft)}.num{white-space:nowrap;font-variant-numeric:tabular-nums}.ov{min-width:940px}.brief{min-width:1040px;table-layout:fixed}.brief th:nth-child(1){width:19%}.brief th:nth-child(2){width:25%}.brief th:nth-child(5){width:17%}
.chip{display:inline-block;border-radius:11px;padding:1px 9px;font-size:13px;line-height:1.6;margin:2px 6px 2px 0}.g{background:var(--g);color:var(--gt)}.y{background:var(--y);color:var(--yt)}.r{background:var(--r);color:var(--rt)}.n{background:var(--n);color:var(--nt)}
.card{border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin:14px 0;scroll-margin-top:12px}.card .repo{font-size:14px;font-weight:400;margin-left:6px}.chips{margin:4px 0}.pos{margin:8px 0}.two{display:grid;grid-template-columns:1fr 1fr;gap:4px 28px}.card ul{margin:0;padding-left:20px;font-size:15px}.card li{margin:4px 0}.s{font-size:12.5px;white-space:nowrap}.guess{color:var(--yt)}details{margin-top:12px}summary{cursor:pointer;color:var(--acc)}.spec th{width:110px;white-space:nowrap}
.bar{display:flex;align-items:center;gap:10px;margin:5px 0;font-size:14.5px}.bar span{flex:0 0 300px}.bar i{height:16px;background:var(--acc);border-radius:3px}.bar i.o{opacity:.5}
.top{position:fixed;bottom:18px;right:18px;background:var(--fg);color:var(--bg);border-radius:18px;padding:6px 14px;text-decoration:none;font-size:14px}
@media(max-width:760px){.two{grid-template-columns:1fr}.toc ol{columns:1}.bar span{flex-basis:150px}body{padding:0 14px 80px}}@media print{.top{display:none}body{max-width:none}.card{break-inside:avoid-page}}'''
toc=[('exec','§1. 結論'),('howto','§2. 怎麼讀這份報告'),('pick','§3. 依用途挑選'),('overview','§4. 28 個重點專案總覽'),('cards','§5. 重點專案逐一說明')]+[(c,f'§{6+i}. {t}（{bt[k][0]}）') for i,(c,t,k) in enumerate(CT)]+[('appendix','§13. 附錄：查證方法與限制')]
gaps=['沒有編譯、模擬或合成任何一份 RTL。優缺點來自 repo 內容、文件、CI 紀錄與論文，不是實測。','效能與功耗數字都是作者或廠商自報，不同專案的製程、精度與量測條件不同，不要直接互比。','28 個重點專案由一個 agent 打開 repo 撰寫，再由另一個 agent 反向查證，共修正 61 處。其餘專案只做過一輪基本查證，沒有再核對優缺點文字。','「沒找到」不等於不存在，尤其是 tape-out 紀錄，通常只搜尋過一兩次。','Gitee、Codeberg、OpenCores 的搜尋多半失敗或沒有可用結果，只放在那些平台的專案可能有遺漏。','授權說明是閱讀條文後的整理，不是法律意見。商用前請法務確認，並逐一檢查 submodule。']
unv='mfkiwl/Open-HiPU200、pulp-platform/sne、sifferman/ternip、tensoracc/blaze-npu、certainly-param/garuda-accelerator、adamgallas/FireFly、taoyilee/clacc、Buck008/Transformer-Accelerator-Based-on-FPGA、KULeuven-MICAS/MX-Like-for-LLM-Inference、pulp-platform/AraXL、jbush001/NyuziProcessor、ucb-bar/hwacha、Samsung/ONE、Eclipse Aidge、ChFrenkel/ODIN'
doc=f'''<!DOCTYPE html><html lang="zh-Hant-TW"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>開源 NPU 專案盤點：優缺點與適用場景</title><style>{CSS}</style></head><body>
<header><h1>開源 NPU 專案盤點：優缺點與適用場景</h1><div class="meta">2026-12-24 產出 · 共 157 個專案 · 資料來源：GitHub API、各專案 repo 與文件、相關論文，連結附在各條目</div></header>
<nav class="toc" id="toc"><b>目錄</b><ol>{''.join(f'<li><a href="#{a}">{b}</a></li>' for a,b in toc)}</ol></nav>
<section id="exec"><h2>§1. 結論</h2><p class="verdict">想挑一個開源 NPU 當起點，建議先看 Google 的 Coral NPU：授權寬鬆、持續更新，而且用開源工具就能跑 UVM 驗證環境。</p>
<p>它最大的保留是矩陣單元仍屬實驗性，而且採用它的晶片目前只有廠商聲明，沒有公開量測報告。如果只跑 CNN 並需要量產先例，看 NVDLA；如果做 RISC-V SoC 研究，看 Gemmini。這項建議是依查證結果做的判斷，沒有實際跑過 RTL。</p>
<p><b>挑選時最容易踩到的三件事：</b></p><ul><li><b>星數高不代表能用。</b>tiny-tpu 有 {A['tiny-tpu-v2/tiny-tpu']['gh']['stars']:,} 顆星，但沒有授權，cocotb 測試的 checker 也被註解掉。</li><li><b>「有晶片」常常是指較早的版本。</b>Gemmini、RedMulE、Ara 都有晶片紀錄，但目前的 RTL 已經改了很多。</li><li><b>2026 年的新專案進展很快，但佐證很少。</b>OpenNPU、LiteNPU、openTPU、tesseract-npu 都不到四個月，數字全是作者自報。</li></ul>
<h3>收錄數量</h3>{bars}</section>
<section id="howto"><h2>§2. 怎麼讀這份報告</h2><table><thead><tr><th>你的問題</th><th>看哪一章</th></tr></thead><tbody>
<tr><td>我的用途該選哪一個？</td><td><a href="#pick">§3 依用途挑選</a></td></tr><tr><td>授權、晶片佐證、測試工具怎麼比？</td><td><a href="#overview">§4 總覽</a></td></tr><tr><td>某個專案的優缺點與依據？</td><td><a href="#cards">§5 逐一說明</a></td></tr><tr><td>還有哪些選擇？</td><td><a href="#b-npu">§6</a> 到 <a href="#b-tool">§10</a></td></tr><tr><td>AMD、Intel、Arm 等商用 NPU 開放了什麼？</td><td><a href="#b-com">§11</a></td></tr><tr><td>有哪些架構模擬器？</td><td><a href="#b-sim">§12</a></td></tr><tr><td>這些資料可信到什麼程度？</td><td><a href="#appendix">§13 附錄</a></td></tr></tbody></table>
<h3>標籤的意思</h3><table><tbody><tr><td>{chip('晶片量測',G)}</td><td>有製造出來的晶片與公開數據。註明「較早版本」時，目前的 RTL 與那顆晶片不同。</td></tr><tr><td>{chip('FPGA 實測',Y)}</td><td>在 FPGA 板上跑過，沒有 ASIC 晶片。「自報」表示只有作者的數字。</td></tr><tr><td>{chip('佈局／合成／模擬',N)}</td><td>數字來自工具估算，沒有實體。</td></tr><tr><td>{chip('寬鬆',G)}</td><td>可商用、可修改、不必公開自己的設計，但要保留聲明。</td></tr><tr><td>{chip('copyleft',Y)}</td><td>散布衍生設計時，須以相同授權公開原始碼，例如 GPL、CERN-OHL-S。</td></tr><tr><td>{chip('沒有授權',R)}</td><td>只能閱讀，不能當成可重用。要用必須先取得作者同意。</td></tr></tbody></table></section>
<section id="pick"><h2>§3. 依用途挑選</h2>{guide('先由用途縮小範圍，不必讀完 157 個專案。','第三欄寫的是選它的理由，以及要先接受的限制。','多數情況看一到兩個候選就夠。')}<table><thead><tr><th>用途</th><th>先看</th><th>理由與限制</th></tr></thead><tbody>{pk}</tbody></table></section>
<section id="overview"><h2>§4. 28 個重點專案總覽</h2>{guide('把選型時最常影響決定的條件放在同一張表。','授權是否寬鬆；晶片佐證是不是目前這版；沒有商用模擬器時能不能跑測試。','沒有商用 EDA 授權的話，第四欄標紅的先排除。')}<div class="scroll"><table class="ov"><thead><tr><th>專案</th><th>授權</th><th>實體證據</th><th>只用開源工具跑測試</th><th>主分支最後更新</th><th>最適合</th></tr></thead><tbody>{ov}</tbody></table></div></section>
<section id="cards"><h2>§5. 重點專案逐一說明</h2>{guide('每個專案的優缺點都附來源，可以自己點回去確認。','缺點裡的未修錯誤與測試缺口；標「推測」的是推論，不是文件寫的。','規格細節預設收合，決定要深入時再展開。')}{cards}</section>
{bs}
<section id="appendix"><h2>§13. 附錄：查證方法與限制</h2>{guide('說明資料怎麼來、哪些地方可能不準。','沒有實際跑過 RTL；非重點專案只查證一輪。','採用前，請先在自己的環境跑一次該專案的 regression test。')}<ul>{''.join(f'<li>{g}</li>' for g in gaps)}</ul>
<details><summary>沒有列入比較的專案</summary><p>x-heep/x-heep：RISC-V 微控制器平台，不是 NPU。</p><p>搜尋時看到但沒有查證：{h(unv)}。</p></details></section>
<a class="top" href="#toc">↑ 目錄</a></body></html>'''
open(OUT,'w').write(doc); print(len(doc))
