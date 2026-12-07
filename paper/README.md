# 论文（IEEE 会议格式）

`main.tex` 是 IEEEtran 会议模板的骨架，包含全部章节、四张表（TABLE I–IV）、
三处公式与 IEEE 参考文献格式。**正文数值全部来自本仓库 `results/` 下已入库的
产物**，不是手写估计值。

## 与指导书的一处冲突（需要确认）

指导书第 26 行写的是「撰写项目报告（**NeurIPS/ICLR 格式**）」，而本项目要求
「符合 **IEEE** 论文规范」。两者版式不同（IEEE 为双栏 10 pt、约 6 页；NeurIPS
为单栏 9 页）。当前按 IEEE 执行；若要改成 NeurIPS/ICLR，只需替换 documentclass
与字号设置，正文结构可复用，但要重排图表位置。

## 编译

```bash
cd paper
latexmk -pdf main.tex        # 或 pdflatex 两次
```

本机 TeX Live 2026 已装 `IEEEtran.cls` / `IEEEtran.bst`，编译无警告（0 overfull）。
若在 Overleaf：新建项目 → 上传 `main.tex` → 模板选 IEEEtran，无需额外配置。

## IEEE 规范检查表（写作时逐项过）

**版式**
- [x] `\documentclass[conference]{IEEEtran}`，双栏，10 pt Times，A4
- [x] 标题 24 pt 居中；作者块用 `\IEEEauthorblockN/A`，单位与邮箱按模板
- [x] 摘要为单段、约 150–250 词；`Index Terms` 紧随摘要，字母序、逗号分隔
- [x] 章节用罗马数字（I. INTRODUCTION），小节用 A. B. C.
- [x] 公式右对齐编号 (1)(2)(3)，正文用 `\eqref{}` 引用
- [x] 段落首行不缩进除首段外？——IEEE 首段用 `\IEEEPARstart`，其后段落正常缩进

**表**
- [x] 表题在**表上方**，编号 `TABLE I`(小型大写)，题注句末不加句号
- [x] 三线表（`booktabs` 的 toprule/midrule/bottomrule），无竖线
- [x] 表中重复的量纲写在表头，不写在每个单元格
- [x] 表宽不超过栏宽（本模板对 TABLE IV 用了 `\footnotesize` + `\tabcolsep=4pt`）

**图**
- [ ] 图题在**图下方**，以 `Fig. 1.` 起头（注意是 `Fig.` 不是 `Figure`）
- [ ] 位图 ≥300 dpi，矢量优先（PDF/EPS）；图中字号不小于 8 pt
- [ ] 图内不画标题，图例放图内或图题中说明
- [ ] 引用写作 `Fig. 1`、`Table I`（正文中 Table 用罗马数字、Fig 用阿拉伯数字）

**文字与引用**
- [x] 首次出现的缩写给全称（SSL、RDSS、TV）
- [x] 数字与单位间空格（`2\,GB`、`121\,s`）；百分号紧贴数字（`85.98\%`）
- [x] 引用用方括号顺序编码 `[1]`、`[1]–[3]`；参考文献 IEEE 风格（作者缩写 + 题名 + 会议/期刊 + 年 + 页）
- [x] 不用「we can see」「obviously」这类口语；时态：方法用现在时、实验用过去时
- [ ] 作者姓名、学号、单位：替换模板占位符（最终 PDF 命名「姓名-学号-姓名-学号」）

## 表/图与仓库产物的对应

| 论文位置 | 数据来源（已入库） | 生成脚本 |
| --- | --- | --- |
| TABLE I 主结果 | `results/summary.csv` | `scripts/summarize.py` |
| TABLE II 选择质量 | `results/selection_analysis_m{250,1000}.json` | `scripts/analyze_selection.py` |
| TABLE III α 消融 | `results/runs_ablate/*/metrics.json` | — （`scripts/collect_supplementary_runs.sh` 校验） |
| TABLE IV 效率 | `results/t3_efficiency.csv` | `scripts/efficiency_table.py` |
| 配方追溯（附录） | `results/t6_recipe.csv` | `scripts/recipe_table.py` |
| Fig. 1 训练曲线 | `results/figures/data/f1_history.csv` | `scripts/export_figure_data.py` |
| Fig. 2 每类计数 | `results/figures/data/f4_class_counts.csv` | 同上 |
| Fig. 3 混淆矩阵 | `results/figures/data/f5_confusion.csv` | 同上 |
| Fig. 4 特征投影（可选） | `results/figures/data/f3_pca_*.csv` | `scripts/project_features.py` |

## 待补

1. 作者块：姓名、学号、单位（模板中为 `Member A/B/C` 占位）。
2. 图：目前只有模板注释块，图由丙按上表数据绘制后放入 `paper/figures/`。
3. TABLE III 的 $m=1000$ 四行：α=0 / α=1 的训练种子复现（trn1、trn2）仍在跑，
   跑完后把「preliminary」改为三种子均值，并同步 `docs/report_plan.md` §7-A。
4. 若指导书要求附录：把 `results/t6_recipe.md` 的完整表与复现命令移入附录。
