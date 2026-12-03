# 数据、权重与许可

原创实验代码、Lean 源码及实验记录采用 MIT。双语终审稿、论文 TeX 正文和原创图表采用 CC BY 4.0，保留此前授予的 MIT 权利。公开研究数据包含文档标识、哈希与测量。原始语料、可逆 token 序列、模型和外部二进制由获取脚本重建并保存在本地缓存。[许可范围及正文](LICENSES/README.md)

| 材料 | 来源、许可及再获取方式 |
|---|---|
| Pythia-70M-deduped | EleutherAI 模型卡标为 Apache-2.0。研究从固定 mradermacher F16 GGUF 开始。脚本另用官方 safetensors 逐元素核对所存张量。传播衍生权重时应保留源许可和适用声明。 [发布者](https://huggingface.co/EleutherAI/pythia-70m-deduped) · [GGUF 转换](https://huggingface.co/mradermacher/pythia-70m-deduped-GGUF/tree/de94e2866e79534ca28e66593069e941988ac217) |
| 英文维基 | Salesforce WikiText-2-raw-v1。固定版本数据卡的元数据列 CC BY-SA 3.0 与 GFDL，正文许可段写 CC BY-SA 4.0。为保留这个来源差异，本仓库提供原始下载路径、文章标题与哈希，没有把正文换许可证发布。 [固定版本数据卡](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) |
| Python 中文库文档 | python-docs-zh-cn 3.13 分支快照。Python 文档采用 PSF License v2，文档示例代码另有 0BSD 选项，翻译项目见 PEP 545 的贡献与许可安排。选取有汉字且已翻译的 PO 条目，仅发布页面标识与校验和。 [翻译项目](https://github.com/python/python-docs-zh-cn) · [PEP 545](https://peps.python.org/pep-0545/) · [文档许可](https://docs.python.org/zh-cn/3.13/license.html) |
| CPython 代码 | v3.13.1 的 Lib 目录，适用 PSF License v2 及历史和逐文件的第三方条款。脚本按提交下载原始归档，发布清单保留文件路径。 [源码与许可](https://github.com/python/cpython/blob/v3.13.1/LICENSE) |
| 未校准英文书籍 | NLTK data 打包的 Project Gutenberg 选集，其 README 保留来源说明。公版状态有地域差异，Gutenberg 名称与电子书分发另有条款。脚本从固定打包版本获取。 [归档](https://github.com/nltk/nltk_data/blob/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip) · [Gutenberg 条款](https://www.gutenberg.org/policy/permission.html) |
| llama.cpp / Lean | llama.cpp 为 MIT。Lean 4 发布版为 Apache-2.0，附带依赖保留各自许可。获取脚本核对原始发布包哈希。Python 第三方包按各项目许可证安装。 [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/LICENSE) · [Lean 4](https://github.com/leanprover/lean4/blob/v4.11.0/LICENSE) |
| TeX 版式与字体 | 使用发行版的 IEEEtran、TeX Gyre Termes、Latin Modern 和 Fandol。PDF 中带嵌入字形，字体源文件由相应 TeX 发行版按各自许可提供。 [IEEEtran](https://ctan.org/pkg/ieeetran) · [TeX Gyre](https://ctan.org/pkg/tex-gyre) · [Latin Modern](https://ctan.org/pkg/lm) · [Fandol](https://ctan.org/pkg/fandol) |
