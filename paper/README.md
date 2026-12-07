# 论文（中文版，NeurIPS 2024 官方模板 + 课程封面）

`main.pdf` 是最终提交件：**第 1 页为课程封面（原样拼页，未重排）**，第 2 页起为
中文正文。正文使用 NeurIPS 2024 官方样式文件 `neurips_2024.sty`（未改动样式本身），
原因是指导书明确要求「撰写项目报告（**NeurIPS/ICLR 格式**）」；语言按课程要求用中文，
西文与数学仍走模板的 Times 字体，CJK 由 ctex 负责。

## 依据

| 要求 | 出处 | 本仓库落实 |
| --- | --- | --- |
| 报告按 NeurIPS/ICLR 格式撰写 | 指导书第 1 页周计划表（第 11–15 周） | `neurips_2024.sty` + `[preprint]` 选项 |
| 章节结构：摘要 / 1 引言 / 2 相关工作 / 3 方法 / 4 实验设置 / 5 结果与分析 / 6 局限与伦理 / 7 结论 / 附录 | 指导书 §9.4「课程论文结构」（第 17 页） | `main.tex` 逐节对应，见下表 |
| 图表按学术论文格式绘制，区分论文原设置与课程缩减设置 | 指导书 §1.1 | §4.3 与原始设置的偏离、§6 局限与伦理 |
| 封面用指定模板 | 课程附件 1 | `cover.pdf` 原样拼为第 1 页 |

### 章节对应

| 指导书 §9.4 | `main.tex` |
| --- | --- |
| 摘要 | `abstract`（问题、方法、数据、结果、结论各一句起头） |
| 1 引言 | `\section{引言}`（含 H1–H3 三个可检验假设） |
| 2 相关工作 | `\section{相关工作}`（2.1 基于一致性的 SSL、2.2 标注子集的选择） |
| 3 方法 | `\section{方法}`（符号、式 (1)–(3)、算法 1） |
| 4 实验设置 | `\section{实验设置}`（4.1 数据/特征/学生、4.2 预算与种子、4.3 偏离） |
| 5 结果与分析 | `\section{结果与分析}`（主表、选择质量、α 消融、开销、误差、讨论） |
| 6 局限与伦理 | `\section{局限与伦理}`（算力、统计功效、外推、数据与伦理、生成式 AI 声明） |
| 7 结论 | `\section{结论}`（逐条回答 H1–H3，不引入新结果） |
| 附录 | 附录 A 完整配方、B 复现命令、C 额外负结果、D 分工与数据可得性 |

## 中文排版的三处改动（只动版式，不动样式文件）

1. **`ctex`（scheme=plain）**：只接管 CJK 字体与断行，章节标题格式仍由 NeurIPS 模板决定；
   不写 `fontset`，让 ctex 自动适配——Windows 用宋体/黑体/楷体，Overleaf（Linux）自动用
   Fandol，两边都能编。
2. **题注本地化**：`\figurename` / `\tablename` 改为「图 / 表」，并重定义 `\@makecaption`
   输出「表 1　标题」（编号后一个 `\quad`，不用英文冒号）；摘要标题硬编码为 `Abstract`，
   故整段重定义为「摘　要」。
3. **断行策略**：`\hyphenpenalty` / `\exhyphenpenalty` 设为 10000，避免 `CIFAR-10` 被断成
   `CIFAR-/10`；`\emergencystretch=2em` 与 `\raggedbottom` 消除长文件名造成的行内大空隙
   与页底硬拉伸。

## 封面：不得改动

`paper/cover.pdf` 与课程附件《论文封面.pdf》**逐字节相同**，构建时由 `build.sh`
用 PyMuPDF 把它的第 1 页插入为输出第 1 页，不做缩放、重排或替换文字。校验值：

```text
sha256 73de5e9684f043633456cd4aa48a6fb343734cd380841799eb32b7a2aa45af7c  cover.pdf
```

该哈希同时写入 `main.pdf` 的元数据 `keywords=cover-sha256:...`，可随时核对。
换封面时只替换 `paper/cover.pdf` 并重跑 `build.sh`，正文不受影响。

## 编译

```bash
cd paper
bash build.sh          # 产物：main.pdf（封面 + 正文）；中间件 main_body.pdf
```

**必须用 XeLaTeX**（`build.sh` 已固定），`ctex` 在 pdfLaTeX 下不能处理中文字体。
`build.sh` 编译两次（交叉引用），检查日志无 `!`、无 overfull、无 undefined reference、
无 `Missing character`（缺字会静默留空，中文版必须为零）后合并封面；任一项不通过即报错退出。
本机 TeX Live 2026 全绿（0 warning、0 overfull、0 缺字）。

若用 Overleaf：上传 `main.tex`、`neurips_2024.sty`、`cover.pdf`，编译器选 **XeLaTeX**；
Overleaf 不跑 `build.sh`，需要手动把 `cover.pdf` 作为第 1 页合并（或本地编译后提交 PDF）。

## 版式检查表

**页面与版式**
- [x] `\documentclass[10pt,a4paper]{article}` + `\usepackage[preprint]{neurips_2024}`
- [x] 单栏，版心 5.5 in × 9 in（模板值）；纸张改为 A4 以便与中文封面同尺寸
- [x] 标题加粗居中，作者块居中；摘要标题「摘　要」居中、正文两端对齐
- [x] 章节用阿拉伯数字（1 / 1.1），与 NeurIPS 模板一致；参考文献标题「参考文献」
- [x] 页脚 "Preprint. Under review." 已清空（课程报告非投稿件），其余样式未动

**表**
- [x] 表题在表**上方**，「表 1　标题」起头；三线表（booktabs），无竖线
- [x] 表中重复量纲写在表头；`$n$` 与种子数在题注说明
- [x] 表宽不超过版心

**图**
- [ ] 图题在图**下方**，「图 1　标题」起头；矢量 PDF 优先，位图 ≥300 dpi
- [ ] 图内不画标题，轴名与单位齐全，误差条或种子数写清
- [ ] 引用写作「图 1」「表 1」

**文字与引用**
- [x] 首次出现的缩写给全称（半监督学习 SSL、RDSS、TV、NN）
- [x] 数字与单位间留空（`121\,s`）；百分号紧贴数字（`85.98\%`）
- [x] `natbib` 数字模式，正文 `[1]`；参考文献 8 条，均为可核查的正式发表版本
- [x] 不用「可以看出」「显然」；方法现在时、实验过去时
- [x] 结论不超出证据：m=1000 只写方向与「待复现的假设」，不写显著更差

## 表/图与仓库产物的对应

| 论文位置 | 数据来源（已入库） | 生成脚本 |
| --- | --- | --- |
| 表 1 主结果 | `results/summary.csv` | `scripts/summarize.py` |
| 表 2 选择质量 | `results/selection_analysis_m{250,1000}.json` | `scripts/analyze_selection.py` |
| 表 3 α 消融 | `results/runs_ablate/*/metrics.json` | `scripts/collect_supplementary_runs.sh` 校验 |
| 表 4 效率 | `results/t3_efficiency.csv` | `scripts/efficiency_table.py` |
| 表 5 配方追溯 | `results/t6_recipe.csv` | `scripts/recipe_table.py` |
| 图 1 训练曲线 | `results/figures/data/f1_history.csv` | `scripts/export_figure_data.py` |
| 图 2 每类计数 | `results/figures/data/f4_class_counts.csv` | 同上 |
| 图 3 混淆矩阵 | `results/figures/data/f5_confusion.csv` | 同上 |
| 图 4 特征投影（可选） | `results/figures/data/f3_pca_*.csv` | `scripts/project_features.py` |

## 待补

1. 图：目前只有 `figure` 注释模板，图由丙按上表数据绘制后放入 `paper/figures/`。
2. 表 3 的 $m=1000$ 四行：α=0 / α=1 的训练种子复现（trn1、trn2）仍在跑，
   跑完后把「初步数值」改为三种子均值，并同步 `docs/report_plan.md` §7-A。
3. 最终 PDF 按指导书 §9.5 命名：`区颖欣202425330217-黄逸云202425330210-邓晓慧202425330207.pdf`
   （提交前从 `paper/main.pdf` 复制改名，不要改文件内容）。

> 版本记录：IEEEtran 双栏版（`398c75b`，与指导书不符）→ NeurIPS 英文版（`c739f43`）
> → 中文版（本次）。三版的数据、表值与结论完全一致，只换语言与版式；英文版可用
> `git show c739f43:paper/main.tex` 取回。
