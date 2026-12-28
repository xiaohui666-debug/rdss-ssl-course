# 实验记录

每个实验一行，必须能从配置、日志、索引与 commit 追溯。新增实验时复制下面的模板。

## 记录模板

| 字段 | 内容 |
| --- | --- |
| 实验编号 | 例：`random_m250_seed0` |
| 研究问题 | 例：同一预算下随机选择能否被 k-center 超过？ |
| 唯一改动 | 例：仅替换选择方法，FixMatch 配置不变 |
| 环境与命令 | GPU、CUDA、git commit、配置路径、完整命令 |
| 结果 | 测试准确率、选样耗时、训练时长 |
| 判断 | 支持 / 不支持假设；异常与失败说明 |

## 已记录实验

### 选样阶段（m=250，3 个选择种子）

- 环境：容器 RTX 3090 / 4 核 CPU，torch 2.14.1+cu130，详见 `docs/env.md`
- 特征：`data/features/cifar10_clip_vit_b32_l2.npy`（L2 归一化特征，行范数 1.0）；
  `selection.l2: true` 时 `_select` 把配置里的 `..._b32.npy` 替换为同目录的
  `..._b32_l2.npy` 并直接使用，不再做二次归一化。
- 命令：`python -m rdss.cli select --config configs/<method>_m250.yaml --seed <0|1|2>`
- 索引：`results/indices/<method>_m250_seed<0|1|2>.json`，每个 250 条且无重复

| 方法 | seed 0 | seed 1 | seed 2 | 均值（秒） | 说明 |
| --- | --- | --- | --- | --- | --- |
| 随机 | 0.0045 | 0.0200 | 0.0151 | 0.0132 | 无计算开销 |
| k-center | 13.4967 | 13.1472 | 13.1045 | 13.2495 | 最远点贪心 |
| RDSS | 132.2240 | 115.0741 | 114.8753 | 120.7245 | 分块 GKHR，`block_size=2048` |

选样耗时由索引文件中的 `selection_seconds` 记录，可直接复核。对应 FixMatch 训练结果见 `results/summary.md`（由 `scripts/summarize.py` 从 `results/runs/*/metrics.json` 汇总）。

### 选样诊断

对真实索引运行 `diagnose_selection`（类分布、重复特征、最近邻距离、池覆盖度）：

```python
import json

import numpy as np

from rdss.config import load_config
from rdss.data import load_cifar10
from rdss.diagnostics import diagnose_selection

config = load_config("configs/random_m250.yaml")
features = np.load(config.selection.features)
_, labels, _, _ = load_cifar10(config.data_root)
for method in ("random", "kcenter", "rdss"):
    for seed in (0, 1, 2):
        path = config.indices_dir / f"{method}_m250_seed{seed}.json"
        selected = np.asarray(json.loads(path.read_text())["indices"], dtype=np.int64)
        unselected = np.setdiff1d(np.arange(labels.size), selected)
        report = diagnose_selection(features, labels, selected, unselected)
        print(
            method, seed, report["class_counts"], report["selected_nn_distance"]["mean"]
        )
```

| 方法 | 每类样本数范围 | 平均最近邻距离 | 说明 |
| --- | --- | --- | --- |
| 随机 | 17–36 | 13.15 | 类别分布最不均衡 |
| k-center | 13–38 | 19.33 | 覆盖度最好，但类别最偏（支持 H2） |
| RDSS | 20–31 | 14.41 | 类别最均衡，兼顾多样性 |

补充说明：

- 三个 RDSS 索引的选中序列相同：GKHR 是确定性贪心，不使用随机数，`seed`
  只影响文件命名，不参与计算；RDSS 的方差应全部来自训练种子。三次运行的
  `selection_seconds` 分别为 132.2240 / 115.0741 / 114.8753。
- 三种方法统一消费同一份 L2 归一化特征（`selection.l2: true` → 读 `*_l2.npy`），
  因此选样几何一致；k-center 在 L2 空间中的欧氏距离与余弦距离单调对应。
- k-center 与 random 的索引随种子变化，保留 3 个种子用于选样方差分析。
- 最近邻距离单位为原始 768 维特征空间中的欧氏距离。

### 选样阶段（m=1000，3 个选择种子）

命令：`python -m rdss.cli select --config configs/<method>_m1000.yaml --seed <0|1|2>`

| 方法 | seed 0 | seed 1 | seed 2 | 均值（秒） |
| --- | --- | --- | --- | --- |
| 随机 | 0.0101 | 0.0179 | 0.0178 | 0.0153 |
| k-center | 52.8904 | 52.3267 | 53.5738 | 52.9303 |
| RDSS | 272.6724 | 277.1644 | 278.6714 | 276.1694 |

RDSS 的三个索引选中序列相同（确定性算法，`seed` 只影响文件名）；预算从 250 增到
1000 后，RDSS 耗时约 2.5 倍，k-center 约 4 倍。

### 选样诊断（m=1000）

| 方法 | 每类样本数范围 | 平均最近邻距离 |
| --- | --- | --- |
| 随机 | 76–127 | 12.00 |
| k-center | 47–151 | 16.99 |
| RDSS | 92–117 | 12.73 |

结论与 m=250 一致：预算增大后 RDSS 的类别均衡优势更明显（每类 92–117，
随机 76–127，k-center 47–151），k-center 仍以更大的最近邻距离换取类别偏斜，
支持 H2。

> 口径说明：上表“每类样本数范围”是**三个选择种子的并集范围**；
> 下文脚本输出的是**单种子 min/max** 与跨种子失衡比均值，两者不可直接对齐。

## 选择端失败分析（脚本化）

```bash
PYTHONPATH=src python scripts/analyze_selection.py --budget 250 \
    --out results/selection_analysis_m250.md
```

产物 `results/selection_analysis_m{250,1000}.{md,json}`，代码锚点 `1bbe065`。
特征为 L2 归一化版（`cifar10_clip_vit_b32_l2.npy`），因此 NN 与池覆盖的单位是
L2 空间欧氏距离，**不可**与上文“平均最近邻距离 12.00/16.99”（原始特征空间）混用。

跨种子聚合（mean ± std，n=3；α 档 n=1）：

| 预算 | 组 | 类分布 TV | 失衡比 | 选中集 NN 中位 | 池覆盖中位 |
| --- | --- | --- | --- | --- | --- |
| 250 | random | 0.067 ± 0.028 | 1.71 ± 0.35 | 0.469 ± 0.010 | 0.4615 ± 0.0011 |
| 250 | kcenter | 0.103 ± 0.024 | 2.43 ± 0.43 | 0.693 ± 0.002 | 0.5727 ± 0.0016 |
| 250 | rdss 默认 α | 0.048 ± 0.000 | 1.55 ± 0.00 | 0.509 ± 0.000 | 0.4689 ± 0.0000 |
| 250 | rdss α=0 | 0.168 | 3.31 | 0.470 | 0.5814 |
| 250 | rdss α=1 | 0.040 | 1.48 | 0.478 | 0.4588 |
| 1000 | random | 0.033 ± 0.008 | 1.38 ± 0.20 | 0.426 ± 0.003 | 0.4267 ± 0.0006 |
| 1000 | kcenter | 0.111 ± 0.001 | 2.95 ± 0.18 | 0.606 ± 0.001 | 0.5118 ± 0.0004 |
| 1000 | rdss 默认 α | 0.026 ± 0.000 | 1.27 ± 0.00 | 0.448 ± 0.000 | 0.4318 ± 0.0000 |

三条可判读的结论：

1. **k-center 是双输**：两个预算下都是类分布 TV 最高、失衡最重、选中集 NN 最大，
   同时**池覆盖也最差**（0.573 / 0.512）。“选得散”没有换来更好的覆盖，因为
   最远点优先被离群点吸走。这为它低于 random 提供了选择端解释，且跨两个预算成立。
2. **RDSS 的覆盖代价很小**：类分布 TV 比 random 低约 28%（m250）与 22%（m1000），
   代价是池覆盖中位高 0.007 / 0.005（约 1.6% 与 1.2%）。回答报告里的问题
   “RDSS 是否只是类别更均衡、代价是覆盖下降”——是略有代价，但量级远小于收益。
3. **选择端指标不能单独预测精度**：α=1（去掉多样性项）的选择端各项最好
   （TV 0.040、失衡 1.48、池覆盖 0.4588），但论文 Table 4 里它比默认 α 低 0.49 点。
   所以报告里不能写“指标更好 ⇒ 精度更高”，只能写“指标解释了失败模式”。

## 二维玩具检查（指导书第 3 步）

`python scripts/toy_check.py`，产物 `results/figures/toy_selection.{png,json}`。

数据为 3 个稠密团（各 180 点，同半径）+ 8 个孤立点（散落在团间空档），
预算 30，指标在 L2 归一化后的几何里计算（与生产流程一致）：

| 方法 | 代表性↓（到最近团心距离中位数） | 多样性↑（内部最近邻均值） | 孤立点占比 |
| --- | --- | --- | --- |
| 随机 | **0.046** | 0.021 | 0% |
| k-center | 0.159 | **0.113** | 23.3% |
| RDSS | 0.124 | 0.089 | 13.3% |

孤立点在池中占 1.5%。三项指标上 RDSS 都严格落在随机与 k-center 之间，
与 H1/H2 的预期一致：随机最贴近典型样本但铺不开；k-center 铺得最开，
代价是把 8 个孤立点里的 7 个优先吸走（占选中集的 23%，是池中占比的 15 倍）；
RDSS 用代表性项压住了这种离群偏好，孤立点占比回落到 13%。

注意这只是**二维替代实验**，用于验证“代表性/多样性”直觉与实现正确性，
不能替代真实 CLIP 特征上的诊断（见上两节）。脚本同时打印“归一化前后选中
集合重合度”，用于判断 L2 归一化对该玩具的具体影响。

## 索引可追溯性（`git_commit = 88e12f0`）

`results/indices/` 下 18 个索引文件的 `git_commit` 字段均为 `88e12f0`。该提交产生于
容器工作区，**从未推送，也不在容器仓库的历史中**（其父提交 `cd5ce88` 同样未进入
容器），因此在 GitHub 上无法解析。核查结论如下。

- `88e12f0` 的树为 `3ea1f313db602bb15ff3195c9bdbdee631fd8f6f`，与矩阵训练实际使用的
  `b0f4417` 在**选样相关模块上逐字节一致**：

  ```bash
  git diff --stat b0f4417 88e12f0 -- \
      src/rdss/selectors.py src/rdss/features.py src/rdss/data.py
  # 输出为空；src/ 下只有 cli.py / config.py / fixmatch.py 不同，均属训练与配置层
  ```

- 该核验需要在持有 `88e12f0` 对象的工作副本里执行（容器仓库，或本地 bundle
  `.local/tmp/i88.bundle`）；在 GitHub 的全新 clone 中无法执行，这一点如实记录。
- 选样本身是确定性的：`select_rdss` 不接受随机种子；随机与 k-center 的种子写在索引
  的 `seed` 与 `seed_used` 字段。索引另记录 `features_sha256` 与 `l2_normalized`。
  因此索引可由「特征文件 + 方法 + 预算 + 种子」完整复现，与 `git_commit` 能否解析无关。

## 交接记录

- 时间：2026-12-02
- 仓库 HEAD：`405badf`（PR #17 合并后）
- 已完成：环境与依赖（`docs/env.md`）、CIFAR-10 校验（`data/README.md`）、
  CLIP 特征两套（`data/features/cifar10_clip_vit_b32{,_l2}.npy`）、
  18 个选样索引（`results/indices/`，m=250 与 m=1000 × 3 方法 × 3 选择种子）。
- GPU 状态：交接前执行 `nvidia-smi` 确认无残留进程、显存已释放。
- 后续由乙接手训练，命令示例：
  `python -m rdss.cli train --config configs/random_m250.yaml --seed 0 --train-seed 0 --device cuda`
- 训练产物写入 `results/runs/`，主表由 `python scripts/summarize.py` 生成。

## 拓展 A：标签知情对照（仅分析用）

- 研究问题：类别均衡能做到的准确率上界在哪，RDSS 的 `85.98` 离它多远？
- 唯一改动：选择阶段改为「每类均匀随机」（`oracle_uniform`，**读标签**），预算 `m=250`，训练配方不变
- 命令：`python -m rdss.cli select --config configs/oracle_m250.yaml --seed <0|1|2>`，再 `train`
- 纪律：选择时读取真实标签，**仅分析用**，不进主表；产物单独放 `results_exp/oracle/`
- 结果（锚点 `f327d3c`；3 选择种子 × 1 训练种子，每类恰好 25 张）：准确率 `85.76 ± 0.47`、
  Macro-F1 `85.66 ± 0.46`。低于主矩阵 RDSS 的 `85.98 ± 0.27`（差 −0.22，在 n=3 噪声内），
  说明它不是严格意义上的上界：m=250 上「类别恰好均衡」的标签知情参照并没有超过 RDSS，
  只能作为类别均衡的参照点，论文里不写「上界」。

## 拓展 B：类别不平衡（长尾池）

- 研究问题：训练池类别不平衡时，三种选择方法的排序与类别均衡性是否还成立？
- 构造：`python scripts/make_longtail_pool.py` 生成 `results_exp/longtail/pool.json`，10 个类按指数衰减保留（首类 5000、末类 50，失衡比 100，总计约 1.24 万张）；测试集仍是原本平衡的 CIFAR-10 测试集
- 唯一改动：选样只在 pool 内进行、FixMatch 的无标注池换成同一个 pool，预算 `m=250`，其余配方不变
- 命令：`python scripts/run_matrix.py --configs configs/random_lt_m250.yaml configs/kcenter_lt_m250.yaml configs/rdss_lt_m250.yaml --seeds 0 1 2`
- 结果（锚点 `f327d3c`；3 选择种子 × 1 训练种子）：
  - 准确率：Random `42.81 ± 2.19`、k-center `47.99 ± 4.98`、RDSS `46.39`
  - Macro-F1：Random `30.25 ± 3.29`、k-center `39.45 ± 7.05`、RDSS `35.96`
  - RDSS 选样是确定性的（`seed_used=false`），三个选择种子选出同一集合，故 RDSS 实为 n=1；
    `scripts/summarize_ext.py` 已按「选中集合 + 训练种子」去重计独立运行数
  - 排序由均衡池的「RDSS > Random > k-center」变为「k-center > RDSS > Random」；
    k-center 波动很大（42.6–52.4），n=3，不写「显著」
  - 选样端类分布相对 pool 分布的 TV：random 0.036–0.051、k-center 0.087–0.113、RDSS 0.035
  - 汇总：`results_exp/summary_ext.{csv,md}`

## 约定

- 选择种子与训练种子分开记录：`seed_select` 决定“选哪些样本”，`seed_train` 决定“怎么训练”。
- 负结果同样要记录，不允许只保留最好的一次运行。
- 每个主结果至少 3 个种子，报告均值与标准差。
- 测试集不参与任何调参、阈值确定或早停。
