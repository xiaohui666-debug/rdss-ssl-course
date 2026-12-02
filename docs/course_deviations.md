# 与官方实现的偏离记录

本文件记录本仓库与指导书、官方 RDSS 仓库（YanhuiAILab/RDSS，Apache-2.0）
之间所有有意为之的差异。每条都写明原因与验证方式，避免答辩时“为什么这样写”
无从追溯。

## D-01 CLIP 特征维度是 768，不是 512

- 官方做法：`get_cifar_feature.py` 取 `CLIPVisionModel(...).pooler_output`。
- 本仓库做法：同样取 `pooler_output`，实测 `(50000, 768)`。
- 说明：512 是 CLIP 的 `projection_dim`，需要再经过 `visual_projection`
  （即 `CLIPModel.get_image_features`）才会得到；本项目与官方脚本都没有走这一步。
  早期文档误写为 512，已在 PR #13 修正。
- 验证：`docs/env.md` 记录了容器实跑的 `(50000, 768)`；索引生成基于该特征。

## D-02 选样前对特征做 L2 归一化（三种方法统一）

- 官方做法：直接对原始特征计算高斯核 `exp(-0.5 * ||a - b||^2)`。
- 本仓库做法：`select` 阶段统一把特征按行做 L2 归一化后再交给三个选择器；
  `select_rdss` 内部复用同一个 `rdss.features.l2_normalize` 实现。
  配置 `selection.l2: true` 时直接消费 `*_l2.npy`，不再重复归一化。
- 原因：指导书第 360 行要求“导出所有样本特征并标准化”，但 z-score 不改变
  768 维向量的范数（仍约 √768 ≈ 27.7），样本间欧氏距离平方可达数千，
  `exp(-0.5 * d²)` 在 float32 下会 100% 下溢为 0，核矩阵退化成单位阵。
  同时 CLIP 各维量纲一致，z-score 会削弱方向信息；L2 空间下 k-center 的
  欧氏距离与余弦距离单调对应，三种方法共用同一几何，比较才是受控实验。
- 影响：特征归一化是本项目相对官方的**额外偏离**（官方未归一化）。
- 验证：`tests/test_selectors.py::test_rdss_matches_official_khsample_logic`
  在小规模上与官方逻辑逐位一致；但该测试的参考实现同样先做了 L2 归一化，
  因此它证明的是**迭代公式一致**，不证明 L2 归一化是官方行为。

## D-03 核矩阵按块计算，不构造完整 N×N 矩阵

- 官方做法：一次性构造 `(50000, 50000)` 浮点核矩阵。
- 本仓库做法：`block_size=2048` 分块累加 `mu`，每轮只计算被选样本的一行核值。
- 原因：完整矩阵约 20GB，容器内存 24GB，直接构造会 OOM。
- 影响：数值结果不变（同一公式、同一 dtype 策略），峰值内存约 0.8GB。
- 验证：`docs/env.md` 记录容器实跑 m=250 耗时约 126 秒、9 个索引全部生成。

## D-04 代码结构：单文件 `selectors.py` 与 CLI 集成

- 指导书结构：`src/rdss/selection/`（按方法拆分）、`scripts/extract_features.py`、
  `scripts/select_samples.py`、`tests/unit/`。
- 本仓库做法：`selectors.py` 单文件包含 `select_random`、`select_kcenter`、
  `select_rdss`；特征抽取与选样通过 `python -m rdss.cli` 子命令调用；测试平铺在
  `tests/`。
- 原因：课程规模下方法只有三个、共享 `standardize` 等逻辑，拆目录收益低；
  CLI 统一入口便于在容器中复现，也避免脚本重复解析配置。
- 影响：仅结构差异，功能与产物命名不受影响。

## D-05 使用预训练 CLIP 权重

- 官方做法：`CLIPVisionModel(config)` 随机初始化后前向，仅用于复现特征分布。
- 本仓库做法：`CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")`。
- 原因：预训练权重更贴近真实任务，选样比较更有意义；输入尺寸、变换、特征层与
  输出形状与官方完全一致。
- 影响：特征数值不同，但三种选样方法共用同一份特征，方法间比较仍然成立。
- 验证：`tests/test_smoke.py::test_clip_transform_matches_official_input_shape`。

## D-06 CIFAR-10 使用镜像下载

- 官方做法：直连 `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`。
- 本仓库做法：容器内不可直连该域名，改用
  `https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz`。
- 影响：文件与官方完全一致，`data/README.md` 记录了大小与 MD5
  （`c58f30108f718f92721af3b95e74349a`，170498071 字节）。

## D-07 运行环境：torch 2.14.1+cu130

- 约定环境：CUDA 12.x。
- 实际环境：容器驱动 580.105.08，`torch 2.14.1+cu130`。
- 说明：已实测卷积前向/反向、to(224) 预处理与 20GB 显存分配均正常，未出现
  CUDA 不兼容；不再降级，避免重复安装约 2GB 依赖。
- 验证：`docs/env.md` 的“环境核验”一节。
