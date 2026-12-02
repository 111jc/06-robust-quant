# 形式化范围

Lean 4.11.0，Std 即可复现。库中枚举每个块的三种宽度。plans_complete 证明这些列表恰好是指定长度的所有计划。best_spec 证明返回项来自被扫描的列表，且其自然数得分不高于其中任何项。robust_proxy_optimal 把此性质用于按整数预算过滤后的三域最大损失。先决条件是 solve 返回该计划、字节和得分是给定的自然数函数。

Python 的对应代码是 scripts/allocate.py 中的 enumerate_best 和 scripts/export.py 中的 Banks.size。Python 以字典序遍历并仅在严格变优时替换当前最优项，Lean 从右向左扫描并在相等时保留左项。两个顺序具有相同的确定性优先级。scripts/certificate.py 从灵敏度与计费表生成测量实例，内核直接计算已选计划，并将通用定理应用于它。每个舍入后的表项以十亿分之一 nat 表示。证书的输入是这些整数及成本函数。

边界覆盖空可行域、恰好填满预算、不可达的等字节切片、并列最优、平均/最坏目标给出不同最优项，另与原生 CLI 比对混合文件的 SHA-256。入口为 tests/checks.py。物理字节、真实 NLL、内存和延迟分别由原生导出、逐文档推理及系统基准验证。相邻块修正可能为负，不在自然数目标证书内。

Windows 从项目根运行 `./reproduce.ps1 -Mode proof`。lake build 与各核心定理的公理报告位于 logs。脚本为含中文的目录临时映射一个空闲盘符，读写仍在项目目录内。
