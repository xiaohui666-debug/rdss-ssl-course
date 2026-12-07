# 论文（NeurIPS 2024 官方模板 + 课程封面）

`main.pdf` 是最终提交件：**第 1 页为课程封面（原样拼页，未重排）**，第 2 页起为
正文。正文使用 NeurIPS 2024 官方样式文件 `neurips_2024.sty`（未改动样式本身），
原因是指导书明确要求「撰写项目报告（**NeurIPS/ICLR 格式**）」。

## 依据

| 要求 | 出处 | 本仓库落实 |
| --- | --- | --- |
| 报告按 NeurIPS/ICLR 格式撰写 | 指导书第 1 页周计划表（第 11–15 周） | `neurips_2024.sty` + `[preprint]` 选项 |
| 章节结构：摘要 / 1 引言 / 2 相关工作 / 3 方法 / 4 实验设置 / 5 结果与分析 / 6 局限与伦理 / 7 结论 / 附录 | 指导书 §9.4「课程论文结构」（第 17 页） | `main.tex` 逐节对应，见下表 |
| 图表按学术论文格式绘制，区分论文原设置与课程缩减设置 | 指导书 §1.1 | §4.3 Deviations、§6 Limitations |
| 封面用指定模板 | 课程附件 1 | `cover.pdf` 原样拼为第 1 页 |

### 章节对应

| 指导书 §9.4 | `main.tex` |
| --- | --- |
| 摘要 | `abstract`（问题、方法、数据、结果、结论各一句起头） |
| 1 引言 | `\section{Introduction}`（含 H1–H3 三个可检验假设） |
| 2 相关工作 | `\section{Related Work}`（2.1 一致性 SSL、2.2 子集选择） |
| 3 方法 | `\section{Method}`（符号、式 (1)–(3)、Algorithm 1） |
| 4 实验设置 | `\section{Experimental Setup}`（4.1 数据/特征/学生、4.2 预算与种子、4.3 偏离） |
| 5 结果与分析 | `\section{Results and Analysis}`（主表、选择质量、α 消融、效率、误差、讨论） |
| 6 局限与伦理 | `\section{Limitations and Ethics}`（算力、统计功效、外推、数据与伦理、生成式 AI 声明） |
| 7 结论 | `\section{Conclusion}`（逐条回答 H1–H3，不引入新结果） |
| 附录 | A 完整配方、B 复现命令、C 额外负结果、D 分工与数据可得性 |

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

`build.sh` 会编译两次（交叉引用），检查日志中无 `!`、无 overfull、无 undefined
reference 后合并封面；有任何一项不通过就直接报错退出。本机 TeX Live 2026 全绿
（0 warning、0 overfull）。

若用 Overleaf：上传 `main.tex`、`neurips_2024.sty`、`cover.pdf`，编译器选 pdfLaTeX；
Overleaf 不跑 `build.sh`，需要手动把 `cover.pdf` 作为第 1 页合并。

## NeurIPS 版式检查表

**页面与版式**
- [x] `\documentclass[10pt,a4paper]{article}` + `\usepackage[preprint]{neurips_2024}`
- [x] 单栏，版心 5.5 in × 9 in（模板值）；纸张改为 A4 以便与中文封面同尺寸
- [x] 标题 17 pt 加粗居中，作者块居中；摘要标题居中、正文两端对齐
- [x] 章节用阿拉伯数字（1 / 1.1），与 NeurIPS 模板一致
- [x] 页脚 "Preprint. Under review." 已清空（课程报告非投稿件），其余样式未动

**表**
- [x] 表题在表**上方**，`Table 1:` 起头；三线表（booktabs），无竖线
- [x] 表中重复量纲写在表头；`$n$` 与种子数在题注说明
- [x] 表宽不超过版心

**图**
- [ ] 图题在图**下方**，`Figure 1:` 起头；矢量 PDF 优先，位图 ≥300 dpi
- [ ] 图内不画标题，轴名与单位齐全，误差条或种子数写清
- [ ] 引用写作 `Figure 1`、`Table 1`（NeurIPS 用阿拉伯数字，不用罗马数字）

**文字与引用**
- [x] 首次出现的缩写给全称（SSL、RDSS、TV、NN）
- [x] 数字与单位间空格（`121\,s`）；百分号紧贴数字（`85.98\%`）
- [x] `natbib` 数字模式，正文 `[1]`、`[1]–[3]`；参考文献 8 条，均为可核查的正式发表版本
- [x] 不使用「we can see」「obviously」；方法现在时、实验过去时
- [x] 结论不超出证据：m=1000 只写方向与「待复现的假设」，不写显著更差

## 表/图与仓库产物的对应

| 论文位置 | 数据来源（已入库） | 生成脚本 |
| --- | --- | --- |
| Table 1 主结果 | `results/summary.csv` | `scripts/summarize.py` |
| Table 2 选择质量 | `results/selection_analysis_m{250,1000}.json` | `scripts/analyze_selection.py` |
| Table 3 α 消融 | `results/runs_ablate/*/metrics.json` | `scripts/collect_supplementary_runs.sh` 校验 |
| Table 4 效率 | `results/t3_efficiency.csv` | `scripts/efficiency_table.py` |
| Table 5 配方追溯 | `results/t6_recipe.csv` | `scripts/recipe_table.py` |
| Figure 1 训练曲线 | `results/figures/data/f1_history.csv` | `scripts/export_figure_data.py` |
| Figure 2 每类计数 | `results/figures/data/f4_class_counts.csv` | 同上 |
| Figure 3 混淆矩阵 | `results/figures/data/f5_confusion.csv` | 同上 |
| Figure 4 特征投影（可选） | `results/figures/data/f3_pca_*.csv` | `scripts/project_features.py` |

## 待补

1. 图：目前只有 `figure` 注释模板，图由丙按上表数据绘制后放入 `paper/figures/`。
2. Table 3 的 $m=1000$ 四行：α=0 / α=1 的训练种子复现（trn1、trn2）仍在跑，
   跑完后把「preliminary」改为三种子均值，并同步 `docs/report_plan.md` §7-A。
3. 附录 D 的 `member A/B/C` 需替换为三位成员的真实分工（封面已有姓名与学号，
   论文作者块已填；分工归属需组内确认后改两处括号）。
4. 最终 PDF 按指导书 §9.5 命名：`区颖欣202425330217-黄逸云202425330210-邓晓慧202425330207.pdf`
   （提交前从 `paper/main.pdf` 复制改名，不要改文件内容）。

> 上一版曾用 IEEEtran 双栏（提交 `398c75b`），与指导书「NeurIPS/ICLR 格式」不符，
> 已整体替换；IEEE 版的表格内容与数值全部沿用，只改了版式与章节编号。
