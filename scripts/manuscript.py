"""Rebuild the Chinese manuscript and its supplementary tables from public CSVs."""
from pathlib import Path
from statistics import mean, median

from analyze import read
from core import DOMAINS, config, folders, read_json

NAMES={"robust":"最坏域分配","mean":"平均域分配","mixquant-adapt":"MixQuant 适配",
       "target-size":"原生目标大小","Q4_K_M":"Q4_K_M 预设","uniform-Q3_K":"统一 Q3_K",
       "uniform-Q4_K":"统一 Q4_K","uniform-Q6_K":"统一 Q6_K"}
BASELINES=["mean","Q4_K_M","uniform-Q4_K","mixquant-adapt","target-size","uniform-Q3_K","uniform-Q6_K"]
DOMAIN={"wiki":"英文维基","zh":"中文文档","code":"Python 代码","books":"英文书籍"}


def num(x,n=4):
    return f"{float(x):.{n}f}"


def by(x,k,v):
    return next(row for row in x if row[k]==v)


def between(row):
    return f"[{num(row['ci_low'])}, {num(row['ci_high'])}]"


def fetch(profile):
    res,_,_=folders(config(profile))
    return {key:read(res/(name+".csv")) for key,name in
            {"curve":"quality-curve","diff":"contrasts","domain":"quality-by-domain","add":"additivity",
             "cost":"costs","bench":"bench","pair":"pair-interactions","plans":"plans","models":"models",
             "sizes":"tensor-layouts","dev":"dev-docs"}.items()}


def primary(z):
    return {r["method"]:r for r in z["curve"] if r["budget"]=="primary"}


def conclusion(row):
    a,b=float(row["ci_low"]),float(row["ci_high"])
    if b < -.02: return "达到预注册的有意义改善标准"
    if a > .02: return "达到预注册的有意义退化标准"
    if a >= -.02 and b <= .02: return "落在预注册持平范围内"
    return "区间跨越判定边界，有意义改善的证据不足"


def comparison(z,k="primary"):
    return {r["method"]:r for r in z["diff"] if r["budget"]==k}


def make_tables(z):
    p=primary(z); dif=comparison(z); robust=p["robust"]
    lines=["| 主预算对手 | 对手最差域 ΔNLL | 本法最差域 ΔNLL | 本法减对手 | 相对差 | 配对 95% 区间 | 对手实际字节 | 对手加载峰值 MiB | 对手预填充 ms / 解码 ms·token⁻¹ |",
           "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for name in BASELINES:
        a,d=p[name],dif[name]
        label=NAMES[name]+("（超预算）" if int(a["over_bytes"]) else "")
        lines.append(f"| {label} | {num(a['worst'])} | {num(robust['worst'])} | {num(d['difference'])} | {num(d['relative_percent'],1)}% | {between(d)} | {int(a['file_bytes']):,} | {num(float(a['load_peak_bytes'])/2**20,1)} | {num(a['prefill_ms'],2)} / {num(a['decode_ms_per_token'],2)} |")
    lines+=["",f"本法文件 {int(robust['file_bytes']):,} 字节，加载峰值 {num(float(robust['load_peak_bytes'])/2**20,1)} MiB，64-token 预填充 {num(robust['prefill_ms'],2)} ms，解码 {num(robust['decode_ms_per_token'],2)} ms/token。相对差的分母是对手相对 F16 的最差域增量。","",
            "| 方法 | 六块计划或原生策略 | 维基 ΔNLL | 中文 ΔNLL | 代码 ΔNLL | 三域平均 | 书籍 ΔNLL |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for name in ["robust"]+BASELINES:
        a=p[name]
        lines.append("| "+" | ".join([NAMES[name],a["model"]]+[num(a[v]) for v in ("wiki","zh","code","average","books")])+" |")
    return "\n".join(lines)


def supplement(profile,z):
    p=primary(z); spec=config(profile); dest=Path("paper")/("results-"+profile+".md")
    base=[r for r in z["domain"] if r["model"]=="f16"]
    lines=[f"# {'先导' if profile=='pilot' else '正式'}实验明细","",make_tables(z),"",
           "## 参照损失","","| 测试域 | 文档数 | 计分 token | F16 NLL |","|---|---:|---:|---:|"]
    for r in base:
        lines.append(f"| {DOMAIN[r['domain']]} | {r['documents']} | {r['tokens']} | {num(r['f16_nll'])} |")
    lines+=["","## 预算曲线","",
        "| 预算字节 | 最坏域 / 平均域计划 | 两者实际字节 | 两者最差增量 | 差及 95% 区间 |","|---:|---|---|---|---|"]
    for k in ["low","uniform4","primary","high"]:
        rr={r["method"]:r for r in z["curve"] if r["budget"]==k};a,b=rr["robust"],rr["mean"];d=comparison(z,k)["mean"]
        lines.append(f"| {int(a['cap']):,} | {a['model']} / {b['model']} | {int(a['file_bytes']):,} / {int(b['file_bytes']):,} | {num(a['worst'])} / {num(b['worst'])} | {num(d['difference'])} {between(d)} |")
    lines+=["",f"![质量曲线与预算偏差](../results/{profile}/size-quality.png)","",
           "左图是块级计划和预设，中图为原生自动分配，两图分别使用适合各自数据的纵轴。虚线是主上限，空心菱形表示在主上限下超预算，竖线给出文档抽样的 95% 区间。右图为实际字节减各自上限。逐方法的超出字节见 quality-curve.csv。","",
           "## 校准域数、等字节与交互消融","",
           "| 选择条件 | 计入各域的校准文档 | 计划 | 最差域 ΔNLL | 三域平均 | 实际字节 |",
           "|---|---|---|---:|---:|---:|"]
    for kind in ["fixed-per-domain","fixed-total"]:
        for n in [1,2,3]:
            nn=spec["cal_per_domain"] if kind=="fixed-per-domain" else 3*spec["cal_per_domain"]//n
            a=p[f"{kind}-{n}"]; lab="单域用量固定" if kind=="fixed-per-domain" else "总用量固定"
            lines.append(f"| {lab}，{n} 域 | {' / '.join(str(nn) for _ in range(n))} | {a['model']} | {num(a['worst'])} | {num(a['average'])} | {int(a['file_bytes']):,} |")
    for kind,label in [("pair-corrected","相邻块对修正"),("robust-exact","等字节最坏域"),("mean-exact","等字节平均域")]:
        a=p[kind];lines.append(f"| {label} | 三域各 {spec['cal_per_domain']} | {a['model']} | {num(a['worst'])} | {num(a['average'])} | {int(a['file_bytes']):,} |")
    lines+=["","域按维基、中文、代码的次序纳入。每个校准文档提供 48 个计分位置。交互修正只作用于预定相邻对均选 Q3_K 的计划。","",
           "## 在相同留出文档上检验可加性","",
           "| 域 | 校准单块和 | 测试单块和 | 测试块外 KL | 测试联合 KL | 联合减单块和及块外 | 残差 95% 区间 |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for i in [i for i in z["add"] if i["model"]==p["robust"]["model"]]:
        lines.append("| "+" | ".join([DOMAIN[i["domain"]]]+[num(i[k]) for k in
          ["cal_sum","heldout_isolated_sum","heldout_fixed_only","heldout_joint","interaction_residual"]]+
          [f"[{num(i['residual_ci_low'])}, {num(i['residual_ci_high'])}]"])+" |")
    lines+=["","以上单位为 nat/token。原始相邻对、其他整模计划和逐文档测试值分别见 pair-interactions.csv、additivity.csv、test-isolation.csv 与 test-docs.csv。","",
           "## 成本的采样条件",""]
    util=[float(r["system_cpu_pct_window"]) for r in z["bench"] if r.get("system_cpu_pct_window")]
    if util:
        lines.append(f"计时进程观测的系统 CPU 利用率中位数 {median(util):.1f}%，范围 {min(util):.1f}%–{max(util):.1f}%，包含该基准自身。")
    lines.append(f"每个文件有 {spec['bench_rounds']} 个新进程读数，每轮随机交错顺序，预热一次。原始记录给出加载前工作集与历史峰值、模型加上下文加载峰值、加载完成时工作集、加载时间和两种推理耗时。")
    dest.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")


def generate():
    pilot=fetch("pilot"); z=fetch("confirmatory")
    supplement("pilot",pilot);supplement("confirmatory",z)
    pp=primary(pilot); p=primary(z); dif=comparison(z); a=p["robust"]; b=p["mean"]
    d=dif["mean"]
    fcost=by(z["cost"],"model","f16")
    ref=by(z["models"],"model","f16")
    relsize=100*(1-int(a["file_bytes"])/int(ref["file_bytes"]))
    def pct(x,y): return 100*(float(x)/float(y)-1)
    fchange=[pct(a[k],fcost[k]) for k in ("load_peak_bytes","prefill_ms","decode_ms_per_token")]
    prefix="正式样本两个目标选中相同文件，逐文档配对差恒为零。" if a["model"]==b["model"] else "正式样本两个目标给出了不同的可部署计划。"
    interpretation="此时区间的零宽来自完全相同的预测。校准文档、模型或预算改变后的差异仍需单独测量。" if a["model"]==b["model"] else "该区间刻画固定计划后的文档变异。"
    core=f"正式试验最坏域分配和平均域分配的最大 ΔNLL 分别为 {num(a['worst'])} 和 {num(b['worst'])} nat/token，差 {num(d['difference'])}，95% 区间 {between(d)}，{conclusion(d)}。"
    deploy=(f"相对 F16，最坏域计划的文件缩小 {relsize:.1f}%，加载峰值变化 {fchange[0]:+.1f}%，"
            f"预填充耗时变化 {fchange[1]:+.1f}%，解码耗时变化 {fchange[2]:+.1f}%。")
    preset=p["Q4_K_M"]
    preset_cost=[pct(a[k],preset[k]) for k in ("load_peak_bytes","prefill_ms","decode_ms_per_token")]
    deploy+=f" 与 Q4_K_M 预设相比，本法的加载峰值、预填充耗时和解码耗时分别变化 {preset_cost[0]:+.1f}%、{preset_cost[1]:+.1f}%、{preset_cost[2]:+.1f}%（运行中位数）。"
    pd=dif["Q4_K_M"]
    if all(float(pd[k+"_ci_low"])<=0<=float(pd[k+"_ci_high"]) for k in ("prefill_ms","decode_ms_per_token")):
        deploy+="在这台共享 CPU 上，相对预设的两项耗时差区间都跨过零。"
    gates=[float(d["average_difference"])<=.01, float(a["prefill_ms"])<=1.1*float(b["prefill_ms"]),
           float(a["decode_ms_per_token"])<=1.1*float(b["decode_ms_per_token"]),int(a["over_bytes"])==0]
    gl="、".join(k+" "+("通过" if v else "未通过") for k,v in zip(["平均质量","预填充","解码","文件上限"],gates))
    low=comparison(z,"low")["mean"]
    resid=[i for i in z["add"] if i["model"]==a["model"]]
    resid_text="，".join(DOMAIN[i["domain"]]+" "+num(i["interaction_residual"]) for i in resid)
    head=read(Path("results/pilot/head-diagnostic-dev.csv"))
    hm={k:mean(float(r["delta_nll"]) for r in head if r["model"]==k) for k in {r["model"]for r in head}}
    exact=dif["mean-exact"]
    fullq=read_json("results/confirmatory/global-uniform-summary.json")
    gap=next(i for i in read("results/confirmatory/proxy-frontier.csv") if i["method"]=="robust" and i["budget"]=="primary")
    budget4=comparison(z,"uniform4")["mean"]
    accounting=by(read("results/confirmatory/byte-breakdown.csv"),"model",a["model"])
    effort=read("results/confirmatory/calibration-effort.csv")
    doc=f"""# 同一 GGUF 文件预算能否保护量化后退化最大的领域？

论文初稿 · 文献入口核对日 2026-12-02

**摘要**　在 Pythia-70M-deduped 的六个残差块上，我们为英文维基、Python 中文文档和 CPython 源码分别测量隔离量化的输出 KL，再在同一个 {int(a['cap']):,} 字节上限内选择位宽。主对照只改变校准目标，两种方法共享候选、样本、求解器与推理内核。{core} {prefix}{deploy} 结论限于这套模型、文本窗口与 CPU 负载。

## 1　问题

部署上限约束的是整个模型文件。平均损失较低的位宽分配，仍可能显著损害一个领域。我们检验将三个域的平均校准损失改为最大校准损失后，最差测试域的真实 token 对数损失增量能否下降至少 0.02 nat。F16 参照与每个量化文件使用同一个分词器和同一批真实后续 token。

## 2　最近工作

MixQuant v2 指出上游位宽会改变局部敏感度，使用随机上下文、计划感知的 AWQ/GPTQ 参数和尾部正则。EvoPress 与 CoopQ 分别用整模候选和显式层间交互处理逐层误差不能相加的情形。DRQ 说明即便重建损失下降，任务质量也可能下降。QDA 把输出分布 KL 用于快速比较量化配方，MixLLM 则将混合输出通道与专用内核联合设计。本研究的问题收窄到原生 K-quant 的块级选择、三个预先指定文本域及真实文件约束。检索范围、共同点、作者结论、作者实现和新增变量见[一手资料对照表](related-work.md)。

## 3　方法

**从格式到成本。** 每个块含四个二维矩阵，QKV 合并为一个矩阵。候选为 Q3_K、Q4_K、Q6_K。块内偏置和归一化参数保持原数据类型，部署时输入嵌入固定为 Q4_K，输出头为 Q6_K。原生量化器导出三种块统一方案与标准 Q4_K_M。GGUF 目录给出 header、元数据、张量类型和对齐位置。量化记录内的 scale 等开销随真实负载进入成本。固定部分共 37,552,864 字节，其中含对齐的头部为 1,773,792 字节。每块三种格式分别占 1,351,680、1,769,472、2,580,480 字节。单块探针直接复用原生张量字节。一个含全部三种格式的混合文件与独立 CLI 导出 SHA-256 完全相同。所有最终候选均导出并重新打开核对张量与文件长度。[字节模型](../results/confirmatory/byte-model.json) · [原生一致性检查](../results/confirmatory/checks.json)

所选正式主文件中，量化值的编码占 {int(accounting['quant_codes']):,} 字节，scale 与最小值占 {int(accounting['quant_scales_and_mins']):,} 字节，一维浮点张量占 {int(accounting['float_vectors']):,} 字节。各项与文件头相加等于实际文件长度。[逐文件成本分解](../results/confirmatory/byte-breakdown.csv)

**从校准到计划。** 对于每个块、格式和域，在其余权重维持参照时计算全词表 KL(F16 ∥ 单块模型)。每个位置先对完整词表归一化。把每个域的平均 KL 乘以 10⁹ 舍入为整数。给定一个计划，按域分别累加 6 个表项，最坏域法最小化三个和的最大值，平均域法最小化三个和的总和。穷举 729 个计划，按物理字节过滤，并列取字典序靠前的宽度向量。额外比较在最大可达等字节切片上重复两种求解。Lean 用内核计算两个实测表的选择，通用定理给出整数代理上的可行性和最优性。[形式化说明](../formal/README.md)

**对照。** MixQuant 适配给当前块及其 F16 对照相同的上游随机位宽，在块输出测归一化平方误差。正式校准每种候选取 10 次上游抽样，贪心升级使用论文的 γ=10 折扣和实际增量字节。预计算好的 K-quant 载荷没有 AWQ/GPTQ 的可拟合参数，粒度也从线性模块改为残差块。原生目标大小工具另用同批输入计算 imatrix，可调整嵌入和输出头并自由选择张量格式，实际格式见[张量清单](../results/confirmatory/tensor-layouts.csv)。算法均未依据测试结果调参。

正式主对照的两种目标共享 {effort[0]['document_forwards']} 次文档前向（含参照）。上下文法有 {effort[1]['document_forwards']} 次文档块输出测量，可在目标块后结束。两者都访问相同的 72 篇文档，每种方法没有测试调参轮次。[校准计算量](../results/confirmatory/calibration-effort.csv) · [各上游抽样的计划](../results/confirmatory/mix-single-draw-plans.csv)

## 4　实验

先导每域 6 篇校准、32 篇测试。正式每域 24 篇校准、96 篇测试，两批测试文档互不重复。校准每域分别有 288 和 1,152 个计分位置。正式主指标基于三个域各 4,608 个测试位置。每篇独立重置上下文，从 65-token 窗口取末 48 个真实目标。维基按文章、中文按页面、代码按顶层模块或包分组。第四域只用于测试，先导 16 本、正式 2 本英文书籍。对每个文档配对所有模型，在每个域内有放回重采样，正式 20,000 次，每次分别重新求两个模型的最大值后作差。各域窗口等长，域内文档均值等于每 token 均值。推理成本统一为 Windows CPU、4 线程、上下文容量 128、单序列、batch 与 ubatch 均为 64。预填充 64 token，解码逐次处理固定的 16 个后续 token。[实验约定](../PREREGISTRATION.md) · [划分审计](../data/split-audit.json)

### 4.1　主预算与部署成本

{make_tables(z)}

{interpretation} 主上限容纳 {gap['feasible']} 个块计划，其中 {gap['pareto_efficient']} 个在三域校准损失上不受其他可行计划支配。该计划的最大校准代理出现在{DOMAIN[gap['worst_calibration_domain']]}，真实 NLL 增量最大的是{DOMAIN[a['worst_domain']]}。对平均域基线的四项部署门槛为{gl}。相同文件复用同一模型评测和计时记录。相对 F16 的系统变化为加载峰值 {fchange[0]:+.1f}%、预填充 {fchange[1]:+.1f}%、解码 {fchange[2]:+.1f}%。工作集包含原生加载进程与推理上下文，OS 文件缓存和其他进程也会影响测量。

### 4.2　更换预算、域数与相互作用

同预算下，本法相对标准预设的最差域差为 {num(pd['difference'])}，区间 {between(pd)}。预填充耗时差为 {num(pd['prefill_ms_difference'],2)} ms（95% 区间 [{num(pd['prefill_ms_ci_low'],2)}, {num(pd['prefill_ms_ci_high'],2)}]），解码差为 {num(pd['decode_ms_per_token_difference'],2)} ms/token（[{num(pd['decode_ms_per_token_ci_low'],2)}, {num(pd['decode_ms_per_token_ci_high'],2)}]）。对 MixQuant 适配的最差域差为 {num(dif['mixquant-adapt']['difference'])}，区间 {between(dif['mixquant-adapt'])}，平均域法在主上限产生相同文件，因而也得到这项差值。

先导主上限的两个计划为 {pp['robust']['model']} 与 {pp['mean']['model']}。正式主上限的两个计划为 {a['model']} 与 {b['model']}。在严格等字节切片 {int(exact['cap']):,} 字节上，两种目标的最差域差为 {num(exact['difference'])}，95% 区间 {between(exact)}。正式紧预算的两个计划为 {low['robust']} 与 {low['baseline']}，差为 {num(low['difference'])}，区间 {between(low)}。以块内统一 Q4 的实际文件为上限时，差为 {num(budget4['difference'])}，区间 {between(budget4)}。预算曲线的其他点及超预算标记见附表。

固定总量与固定每域用量的 1/2/3 域分配在正式主预算分别得到 {', '.join(p['fixed-total-'+str(i)]['model'] for i in (1,2,3))} 和 {', '.join(p['fixed-per-domain-'+str(i)]['model'] for i in (1,2,3))}。预注册的相邻块对修正选出 {p['pair-corrected']['model']}。对主计划，在相同正式测试文档上用整模 KL 减去六个隔离 KL 和块外单独 KL，三域平均残差依次为{resid_text} nat/token。该残差同时包含块间相互作用，以及块外张量与各块共同量化的作用。与校准到测试的分布漂移可通过附表中的两列单块和区分。[正式域指标、曲线与残差区间](results-confirmatory.md) · [先导结果](results-pilot.md)

### 4.3　自动分配的输出头诊断

先导原生目标工具在主上限将输出头选为 Q2_K，预设选 Q6_K。看到先导异常后，仅在开发集上做了双向替换。保留自动方案其他张量、换用预设输出头，三域平均增量从 {hm['auto']:.3f} 到 {hm['auto-with-preset-head']:.3f}。保留预设其余张量、换用自动输出头则从 {hm['preset']:.3f} 到 {hm['preset-with-auto-head']:.3f}。这定位了该模型该次自动分配的一个主要误差来源。交换后的文件大小随之改变，未参加预算内排名。[开发集诊断原始数据](../results/pilot/head-diagnostic-dev.csv)

另设全部 26 个二维矩阵统一为 Q4_K 的探索性对照，文件 {fullq['bytes']:,} 字节，正式三域最大增量 {fullq['worst']:.4f}。本法减去该对照为 {fullq['difference']:.4f}（{fullq['relative_percent']:.1f}%，95% 区间 [{fullq['ci'][0]:.4f}, {fullq['ci'][1]:.4f}]）。全矩阵 Q4 的加载峰值为 {fullq['load_peak_bytes']/2**20:.1f} MiB，预填充 {fullq['prefill_ms']:.2f} ms，解码 {fullq['decode_ms_per_token']:.2f} ms/token。两者都在主预算内，但实际文件相差 {int(a['file_bytes'])-fullq['bytes']:,} 字节。这项对照展示块外位宽的部署影响。[冻结约定](../configs/global-controls.md) · [实测结果](../results/confirmatory/global-uniform-summary.json)

## 5　局限

六块小模型与其他尺寸、架构或分词器的敏感度排序可能不同。Pythia 的训练语料以英语为主。字节级分词使 48 个中文 token 与 48 个英文 token 覆盖的文本量不同。域内随机窗口只能检验短上下文 NLL，代码域没有执行测试。维基来自 WikiText 的训练分片，这里的独立性指校准与测试文档互斥，不能排除模型预训练时见过材料。项目分组也不能排除跨域同主题。正式两本书只能作个案观察。测试文档 bootstrap 没有重抽校准集。当两个目标选同一文件时，不能据此断言增加域数在其他校准样本上无影响。层对修正仅覆盖三种指定的配对事件。系统测量为单台机器单一工作负载，其运行间抖动见逐轮日志。

下一项最能区分解释的实验，是在已观察到两种目标给出不同计划的紧预算上，预先固定字节切片，更换独立校准文档并重复求解，再以同一批新测试文档比较两者。这样可以分开“可行集合使目标选同一文件”和“计划不同但校准 KL 没有预测真实 NLL”的解释。

## 6　复现方法

Windows x64 环境与一条命令见 [README](../README.md)。论文各表以逐文档 NLL/KL、逐张量字节、逐次独立进程计时以及划分清单为输入。先导和正式各有一份测试开启前的 SHA-256 承诺，代码、数据及权重许可见[许可清单](../THIRD_PARTY.md)。"""
    Path("paper/manuscript.md").write_text(doc+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    generate()
