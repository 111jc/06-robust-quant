# 同一模型文件预算下保护量化受损最大的领域

在 Pythia-70M-deduped 上，比较按最坏域或平均域校准 KL 分配六个块的 Q3_K/Q4_K/Q6_K。每个最终方案都是真实 GGUF。主指标为英文维基、Python 中文文档、CPython 源码三个留出域中最大的每 token NLL 增量。独立英文书籍不参与分配。

[论文初稿](paper/manuscript.md) · [一手资料对照](paper/related-work.md) · [预注册](PREREGISTRATION.md) · [运行记录](RUN_NOTES.md) · [数据与权重许可](THIRD_PARTY.md)

**本机正式结果。** 在 49,115,872 字节上限下，平均域和最坏域目标都选出 4/4/4/4/4/6，实际文件为 48,980,704 字节。每域 96 篇独立文档上，最大 NLL 增量均为 0.4408 nat/token，差及配对 95% 区间为 0 [0, 0]。校准代理最大的域是代码，最终 NLL 增量最大的域是英文维基。在两个产生不同计划的较紧上限下，均未取得区间支持的额外改善。[逐预算对照](results/confirmatory/contrasts.csv)

## 一条命令复现实验

在 Windows x64 的 PowerShell 中，从本目录运行。需要可用的 `uv`、Python 3.13.13（uv 可获取）、MinGW-w64 `g++`、系统 `curl.exe`，首次运行需要网络和可用磁盘。该命令下载并校验固定版本输入，编译推理桥，重做先导的真实导出、校准、冻结、独立测试、计时、制表和 Lean 检查。

```powershell
./reproduce.ps1 -Mode run -Profile pilot
```

正式规模将最后一个参数改为 `confirmatory`。机器、负载或运行库变化都会影响速度。复跑已有仓库时宜用独立克隆，这样可以直接与随仓库交付的原始记录比较。正式配置含每域 96 篇留出文档、24 篇校准文档和十次上游位宽采样。CPU 完整复跑包含数千次推理。

## 快速核验已有证据

```powershell
./reproduce.ps1 -Mode verify -Profile pilot
./reproduce.ps1 -Mode verify -Profile confirmatory
```

这两条命令从已交付的表检查冻结哈希、729 个计划的成本与目标、所有受控主计划、文档与实际加载/计时记录的行数，并由逐文档损失重算主指标。在已有 Python 环境可直接运行 `python scripts/workflow.py verify pilot`。通过 `-Mode tables` 重新生成区间、对照表和图。随后 `python scripts/manuscript.py` 从两套最终表重建论文。证明复现使用 `./reproduce.ps1 -Mode proof`。

## 从结论追到单个数字

在已装好依赖的环境中运行 `python scripts/evidence.py verify`，可按根目录 SHA256SUMS 检查公开证据包。交付的系统数据用 `python scripts/bench.py --config both` 采集，同一输入、同一哈希的文件在两个阶段共享物理计时。论文正文和附表由 `scripts/manuscript.py` 生成。

| 所需证据 | 入口 |
|---|---|
| 论文主比较、各域绝对增量、等字节与预算曲线、重采样区间 | [正式附表](paper/results-confirmatory.md) · [先导附表](paper/results-pilot.md) |
| 逐文档真值 NLL、F16 NLL、联合 KL | [正式测试原始值](results/confirmatory/test-docs.csv) · [先导测试原始值](results/pilot/test-docs.csv) |
| 平均与最大目标是否只差聚合方式 | [54 个正式灵敏度表项](results/confirmatory/sensitivity.csv) · [729 个候选](results/confirmatory/enumeration.csv) · [选择记录](results/confirmatory/plans.csv) |
| 大小、张量布局、文件身份与预算余量 | [导出清单](results/confirmatory/models.csv) · [逐张量目录](results/confirmatory/tensor-layouts.csv) · [实际质量与预算曲线](results/confirmatory/quality-curve.csv) |
| 隔离误差、块外误差、联合量化及残差 | [正式可加性](results/confirmatory/additivity.csv) · [独立单块及双块测量](results/confirmatory/test-isolation.csv) |
| 混合精度强基线的校准 | [逐文档、逐上游抽样 NMSE](results/confirmatory/mean-field-docs.csv) · [脚本](scripts/calibrate.py) |
| 均值、最坏域、原生目标与预设之间的差值、区间、成本 | [正式对照](results/confirmatory/contrasts.csv) · [逐轮成本](results/confirmatory/bench.csv) |
| 样本身份、源修订、文档与 token 哈希 | [先导清单](data/pilot/manifest.csv) · [正式清单](data/confirmatory/manifest.csv) · [内容锁定](configs/sources.json) |
| 逐元素权重核验及 Lean 公理 | [权重审计](results/weight-provenance.json) · [证明与边界](formal/README.md) · [公理输出](logs/axioms.log) |

每个域的文档在训练权重固定的条件下重采样。校准代理单位为 KL nat/token，测试 NLL 为真实后续 token 的自然对数损失，文件大小以字节计，加载峰值是 Windows 进程工作集。相同文件的多个决策标签共享测量。两套阶段有各自的 freeze.json。原始文本、模型文件和工具保留在本地 cache 中，可由获取脚本重建。
