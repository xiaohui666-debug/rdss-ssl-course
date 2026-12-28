# RDSS + FixMatch 课程复现（CIFAR-10）

在固定标签预算下，比较随机抽样、k-center 与 RDSS 选样对 FixMatch 半监督图像分类的影响，回答“选样质量是否比随机更重要”。

## 问题与方法

- 研究问题：同一标签预算、同一 FixMatch 配方下，RDSS 是否优于随机选择？
- H1：RDSS 的平均准确率高于随机选择。
- H2：只追求代表性会选到重复样本，加入多样性项后类别与特征覆盖更好。
- H3：选样收益依赖特征质量，所有方法必须共用同一个冻结特征抽取器。

流程分两阶段：先从未标注池中选择 `m` 个样本并“揭示”标签，再用完全相同的 FixMatch 配置训练。选样函数只接收特征，拿不到标签，这一点由 `tests/test_no_leak.py` 保证。

## 项目结构

```text
.
├── .github/
│   ├── workflows/ci.yml
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── ISSUE_TEMPLATE/task.md
├── configs/
│   ├── fixmatch_base.yaml        # 唯一的基础超参来源
│   ├── random_m250.yaml
│   ├── kcenter_m250.yaml
│   ├── rdss_m250.yaml
│   ├── random_m1000.yaml
│   ├── kcenter_m1000.yaml
│   ├── rdss_m1000.yaml
│   ├── ablate_alpha0_m250.yaml   # α 消融
│   ├── ablate_alpha1_m250.yaml
│   ├── oracle_m250.yaml          # 拓展：每类均匀的标签知情对照
│   ├── random_lt_m250.yaml       # 拓展：长尾池（ρ=100）
│   ├── kcenter_lt_m250.yaml
│   └── rdss_lt_m250.yaml
├── data/README.md                # 数据卡，原始数据不入库
├── assets/cover.pdf              # 课程封面（论文排版用，逐字节原样，见 assets/README.md）
├── requirements-lock.txt         # 训练环境的 pip freeze 快照（67 个包，见 docs/env.md）
├── docs/experiments.md           # 实验记录
├── docs/env.md                   # 容器环境与依赖版本
├── docs/course_deviations.md     # 与官方/指导书的偏离记录
├── results/
│   ├── runs/                     # 主矩阵 32 组正式运行的 metrics.json（含 history；另含 2 组探路/探针）
│   ├── runs_ablate/              # α 消融运行（13 组）
│   ├── runs_err/                 # 误差分析运行（逐类召回与混淆矩阵）
│   ├── indices/                  # 选样索引（含 selection_seconds）
│   ├── summary.{csv,md}          # 主表（scripts/summarize.py 生成）
│   ├── t3_efficiency.{csv,md}    # 效率表（scripts/efficiency_table.py 生成）
│   ├── t6_recipe.{csv,md}        # 配方追溯表（scripts/recipe_table.py 生成）
│   └── selection_analysis_m*.{md,json}  # 选择端诊断（scripts/analyze_selection.py 生成）
├── results_exp/                  # 拓展实验：oracle 与长尾池
├── scripts/
│   ├── run_matrix.py             # 批量选样与训练
│   ├── summarize.py              # 主表与差值表
│   ├── summarize_ext.py          # 拓展实验汇总
│   ├── analyze_selection.py      # 选择端诊断
│   ├── efficiency_table.py       # 效率表
│   ├── recipe_table.py           # 配方追溯表
│   ├── export_figure_data.py     # 导出 F1/F4/F5 绘图原料
│   ├── make_longtail_pool.py     # 生成长尾候选池
│   └── plot_*.py                 # 绘图脚本：pipeline/f1–f7，f3_projection 一次产 f3/f8/f9
├── paper/
│   ├── main.tex、ref.bib、sections/   # 论文源码
│   ├── figures/                  # 10 张图（f0–f9，由 scripts/plot_*.py 生成）
│   └── build.py                  # xelatex 编译正文并拼接封面，产物写入 paper/dist/
├── src/rdss/
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── diagnostics.py
│   ├── features.py
│   ├── fixmatch.py
│   ├── metrics.py
│   ├── oracle.py                 # 标签知情对照选择器
│   ├── pool.py                   # 长尾池构造
│   ├── selectors.py
│   └── utils.py
├── docs/architecture.md          # 模块边界、数据流与防泄漏约束
├── tests/                        # 单元测试与冒烟测试
├── third_party/README.md         # 官方 RDSS 代码的引入方式
├── CONTRIBUTING.md               # 分支、提交、PR 与测试流程
├── LICENSE
├── README.md
└── pyproject.toml
```

模块职责与数据流见 [docs/architecture.md](docs/architecture.md)，协作流程见
[CONTRIBUTING.md](CONTRIBUTING.md)。

## 环境要求

- Python 3.10 及以上（课程建议 3.10/3.11；本仓库在 3.10.22 上验证过）
- PyTorch 2.x，有 GPU 时使用 CUDA 11.8/12.x
- 其余依赖由 `pyproject.toml` 声明

## 安装

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install -e ".[train]"
```

`train` 是可选依赖：不跑训练时不必安装 PyTorch，CI 也只用 `dev`。

## 数据准备

```powershell
python -m rdss.cli download-data --config configs/fixmatch_base.yaml
```

数据下载到 `data/raw/`，已被 `.gitignore` 排除。数据集信息记录在 `data/README.md`。

### 特征模型（CLIP ViT-B/32）

特征抽取与官方 RDSS 仓库的 `get_cifar_feature.py` 一致：`CLIPVisionModel` 的 `pooler_output`，输入 `Resize((224, 224))` + `ToTensor()`。默认保存未归一化特征；需要分工表要求的 L2 版本时加 `--l2`，会额外写出 `cifar10_clip_vit_b32_l2.npy`（文件名追加 `_l2`）。先把权重下载到仓库根目录：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
huggingface-cli download openai/clip-vit-base-patch32 --local-dir clip-vit-base-patch32
```

`clip-vit-base-patch32/` 与 `data/features/` 都不入库。

## 快速开始

```powershell
# 1. 导出 CLIP 冻结特征（只需做一次，输出 (50000, 768)）
python -m rdss.cli extract-features --config configs/random_m250.yaml --device cuda --clip-model clip-vit-base-patch32

# 1b. 需要 L2 归一化版本时追加 --l2，额外生成 data/features/cifar10_clip_vit_b32_l2.npy
python -m rdss.cli extract-features --config configs/random_m250.yaml --device cuda --clip-model clip-vit-base-patch32 --l2

# 2. 选择 m=250 个样本，索引写入 results/indices/
python -m rdss.cli select --config configs/random_m250.yaml --seed 0

# 3. 用同一份 FixMatch 配置训练并评估
python -m rdss.cli train --config configs/random_m250.yaml --seed 0
```

预期输出：`select` 打印索引条数并记录选样耗时；`train` 打印测试准确率与 Macro-F1，并写出 `results/runs/<实验名>_sel<选择种子>_trn<训练种子>/metrics.json`。选择种子由 `--seed` 控制，训练种子由 `--train-seed` 控制，二者互相独立。

## 选样方法

| 方法 | 实现位置 | 说明 |
| --- | --- | --- |
| 随机 | `select_random` | baseline |
| k-center | `select_kcenter` | 最远点贪心，只关注覆盖度 |
| RDSS | `select_rdss` | GKHR 分块实现，对齐官方 `khsample`（gamma=0.5，alpha=1-1/√m） |

RDSS 由本仓库分块实现：官方原版需构造 50000×50000 核矩阵（约 20GB），
此处按 `block_size=2048` 分块累加。与官方脚本的差异是输入先做 L2 归一化，
避免 `exp(-0.5·d²)` 下溢导致选样退化。官方仓库（Apache-2.0）仅用于对拍，
说明见 `third_party/README.md`。

## 批量实验

```powershell
python scripts/run_matrix.py `
  --configs configs/random_m250.yaml configs/kcenter_m250.yaml configs/rdss_m250.yaml `
  --seeds 0 1 2 --device cuda
```

## 汇总主表

```powershell
python scripts/summarize.py
```

生成 `results/summary.csv` 和 `results/summary.md`。主表只能由脚本从原始 `metrics.json` 生成。

## 全流程复现（主表 → 图表 → 论文）

依赖分两层：训练环境见 `requirements-lock.txt`；绘图与论文构建另需 `matplotlib`、`pandas`、`pymupdf`
（`pip install matplotlib pandas pymupdf`）、TeX Live（`latexmk` + `xelatex`）以及系统字体 Times New Roman 与 SimSun。

仓库已入库全部原始 `metrics.json`、选样索引与绘图原料，**无需 GPU** 即可重建所有汇总表、10 张图和论文：

```powershell
# 1. 汇总表
python scripts/summarize.py
python scripts/efficiency_table.py
python scripts/recipe_table.py
python scripts/summarize_ext.py

# 2. 绘图（图 0–图 9 共 10 个 PDF，输出到 paper/figures/）
python scripts/export_figure_data.py
python scripts/plot_pipeline.py
python scripts/plot_f1.py
python scripts/plot_f2.py
python scripts/plot_f3_projection.py
python scripts/plot_f4.py
python scripts/plot_f5.py
python scripts/plot_f6.py
python scripts/plot_f7_alpha_delta.py

# 3. 论文：xelatex 编译正文 + 第 1 页拼接课程封面
$env:PAPER_OUT_NAME = "区颖欣202425330217-黄逸云202425330210-邓晓慧202425330207.pdf"
python paper/build.py
```

选择端诊断（`results/selection_analysis_m{250,1000}.{md,json}`）另需本地特征文件，重跑方式见 `scripts/analyze_selection.py` 文件头：

```powershell
$env:PYTHONPATH = "src"
python scripts/analyze_selection.py --budget 250 --out results/selection_analysis_m250.md
python scripts/analyze_selection.py --budget 1000 --out results/selection_analysis_m1000.md
```

预期产出：

- `results/summary.csv`、`results/summary.md`：6 行（2 预算 × 3 方法），数值与下方「主要结果」表逐项一致；
- `results/t3_efficiency.{csv,md}`、`results/t6_recipe.{csv,md}`、`results_exp/summary_ext.{csv,md}`；
- `paper/figures/` 下 10 个 PDF：`f0_pipeline` … `f9_duplicate_outlier`；
- `paper/dist/区颖欣202425330217-黄逸云202425330210-邓晓慧202425330207.pdf`：终端打印
  `正文页数：25`、`成品页数：26`（1 页封面 + 25 页正文），共 35 条书签。

从零重练（需 GPU）按「快速开始」抽一组或「批量实验」跑主矩阵（单组约 90 分钟，RTX 3090），再做上面的汇总与绘图。
`results/figures/data/f3_pca_*.{csv,json}` 为投影图原料，由 `scripts/project_features.py` 用特征文件生成，已随仓库提交。

## 测试与代码检查

```powershell
ruff format .
ruff check .
pytest -q
ruff format --check .
```

CI 在每次 push 到 `main` 和每个 PR 上执行 `ruff check`、`ruff format --check` 与 `pytest`，不运行训练。

## 主要结果

下表为最终测试准确率与 Macro-F1（均值 ± 标准差，%），取自 `results/summary.md`（由 `scripts/summarize.py` 从 32 份 `metrics.json` 生成，不手工抄写）。训练种子数：Random 6、k-center 6、RDSS 3（m=250）/ 5（m=1000）。

| 预算 | 方法 | 种子数 | 测试准确率 | Macro-F1 | 选样耗时（s） |
| --- | --- | --- | --- | --- | --- |
| m=250 | 随机 | 6 | 85.07 ± 0.43 | 84.97 ± 0.51 | 0.013 |
| m=250 | k-center | 6 | 84.22 ± 0.85 | 84.11 ± 0.79 | 13.25 |
| m=250 | RDSS | 3 | 85.98 ± 0.27 | 85.90 ± 0.29 | 120.72 |
| m=1000 | 随机 | 6 | 89.09 ± 0.32 | 89.01 ± 0.32 | 0.015 |
| m=1000 | k-center | 6 | 88.51 ± 0.30 | 88.40 ± 0.30 | 52.93 |
| m=1000 | RDSS | 5 | 88.60 ± 0.28 | 88.50 ± 0.32 | 276.17 |

选样耗时取索引口径：三个选择种子各执行一次 `select` 的均值，与 `results/t3_efficiency.csv` 和论文 §5.4 的效率表一致。`results/summary.md` 中 RDSS 的耗时（132.22 / 272.67 s）是 run 口径（三组训练都复用 seed 0 的索引），度量的是训练时加载索引的环节，两套数字不要混用。

`m=1000` 是自设扩展预算（论文 CIFAR-10 只有 40/250/4000）；绝对精度与论文不可比，只对照 RDSS 相对 Random 的方向。

拓展实验（每类均匀的标签知情对照、失衡比 100 的长尾池）的结果见 `results_exp/summary_ext.md`，口径与表格见论文 §5.6。

## 复现记录

每次训练都会写出 `results/runs/<实验名>_sel<选择种子>_trn<训练种子>/metrics.json`，包含：实验名、选择种子与训练种子、git commit、完整命令、选样配置、训练超参、测试准确率、Macro-F1、选样耗时与训练耗时。选样索引保存在 `results/indices/`（含选样耗时），可直接审查是否更换过未标注池。在主矩阵的 32 组历史运行中，`metrics.json` 没有显存峰值字段、也没有逐样本预测文件；训练器此后已支持自动记录 `peak_memory_mb`（GPU 运行必有）与 `--save-preds`（把测试集逐样本预测写成 `predictions.npy`），只是这 32 组早于该改动，没有回填。误差分析的逐样本结果以混淆矩阵与逐类召回形式存放在 `results/runs_err/`，最佳权重未单独留存（不做模型选择，固定取最后一步），详见论文 §4.7。

## 团队分工与个人贡献

| 成员 | 角色 | 主要负责与可核查的贡献 |
| --- | --- | --- |
| 邓晓慧（xiaohui666-debug） | 项目协调 / 数据与评测 | Issue 看板与周报、环境与数据、特征抽取、选样执行、指标与测试；论文审阅（见 Issue/PR 记录与 `docs/env.md`、`src/rdss/features.py` 的提交） |
| 区颖欣（echo93723） | 模型与训练 | 选样器与 FixMatch 训练器实现、配置与 CLI、主矩阵与 α 消融训练、代码审查（见 `src/rdss/`、`configs/` 与 `tests/` 的提交） |
| 黄逸云（pIoneer0104） | 汇总脚本、图表与写作 | 汇总与诊断脚本、全部图表与绘图规范、拓展实验分析、论文撰写与排版、答辩材料（见 `scripts/`、`paper/`、`docs/` 与 `results_exp/` 的提交） |

所有成员都参与了方法、代码与结论的核对，均能解释数据划分、核心方法、关键代码和主要结论；具体提交可在 `git log` 与 Issue/PR 记录中逐条核查。

## 已知限制

- 特征抽取与官方一致：CLIP ViT-B/32 `pooler_output`，`Resize(224)` + `ToTensor()`；
  唯一偏离是选样前统一做 L2 归一化（见 `docs/course_deviations.md` D-02），
  避免高斯核下溢，并让三种方法处于同一几何。
- 主干为课程规模的小型 CNN（1.15M 参数，无残差），训练步数取 `train.steps=262144`（即 $2^{18}$，
  见 `configs/fixmatch_base.yaml`），不宣称复现论文的绝对数值。
- 每个有标注 batch 只配一个无标注 batch（论文为 `mu=7`）。
- 仅评估 CIFAR-10 与两种标签预算，结论不外推到其他数据集。
- 选样方法的随机性与训练随机性分别记录，但外层种子数受算力限制。

## 数据与第三方代码来源

- CIFAR-10：<https://www.cs.toronto.edu/~kriz/cifar.html>
- RDSS 官方代码：<https://github.com/YanhuiAILab/RDSS>，引入方式与许可证见 `third_party/README.md`
- FixMatch：Sohn et al., *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*, NeurIPS 2020

## 生成式 AI 使用说明

本项目在开发过程中使用了 AI 编码助手（Claude / Trae）辅助完成：

- 环节：环境与依赖排查、模块实现草案、单元测试与文档撰写、代码审查意见整理、语言润色。
- 核验方式：所有 AI 产出均经人工逐条核对，并通过 CI（`ruff check`、`ruff format --check`、`pytest`）
  与容器内实际运行验证；实验产物（特征、索引、指标）由真实脚本生成，人工确认后提交。
- 未使用 AI 生成或修改实验数据，也未用 AI 代替对实验结论的判断。
- 论文写作：正文措辞由全组逐段修订定稿，实验设计、结果解读与局限判断由组员完成；AI 只用于
  格式排查与语言润色，文中数字均从 `results/` 的原始文件核对后写入。

## 许可证

MIT，见 `LICENSE`。`third_party/` 下的代码遵循其原始许可证。
