# 架构说明

本文说明代码模块边界、数据流和不可破坏的约束。README 只保留入口，细节放这里。

## 1. 两阶段流程

```text
CIFAR-10 训练池 (50000, 32, 32, 3)
        │
        │ features.py：CLIP ViT-B/32 冻结特征，pooler_output → (50000, 768)
        ▼
data/features/cifar10_clip_vit_b32.npy  (+ .json 元数据：模型、预处理、形状)
        │
        │ selectors.py：只接收特征，不接收标签
        │   random / k-center；RDSS 由官方仓库生成索引后导入
        ▼
results/indices/<method>_m<budget>_seed<seed>.json  (count + indices + 选样耗时)
        │
        │ 此时才“揭示”标签；其余样本进入未标注池
        ▼
fixmatch.py：同一份 FixMatch 配置训练 SmallCNN
        ▼
results/runs/<实验名>_sel<s>_trn<s>/metrics.json  (commit、命令、配置、指标)
        │
        ├── scripts/summarize.py → results/summary.csv / summary.md
        └── diagnostics.py → 类分布 / 最近邻距离 / 覆盖度（事后诊断）
```

## 2. 模块职责

| 模块 | 职责 | 不做什么 |
| --- | --- | --- |
| `data.py` | CIFAR-10 下载、读取、分层索引、索引文件读写与校验 | 不做特征、不做训练 |
| `features.py` | 冻结 CLIP 特征抽取与元数据 sidecar | 不做样本选择 |
| `selectors.py` | 随机、k-center 选样；接收 `(features, budget, seed)` | 不接收标签、不读数据文件 |
| `diagnostics.py` | 事后诊断：类分布、重复特征、最近邻距离、覆盖度 | 不参与选择决策 |
| `metrics.py` | 准确率、Macro-F1 | 不依赖具体模型 |
| `config.py` | YAML 继承、字段白名单、强类型配置 | 不执行实验 |
| `fixmatch.py` | FixMatch 训练循环与测试集评估 | 不决定跑哪些实验 |
| `cli.py` | 子命令入口：download-data / extract-features / select / train | 不直接实现算法 |
| `utils.py` | 统一日志配置 | 不放业务逻辑 |

## 3. 不可破坏的约束（防泄漏与公平性）

1. **选样阶段不读标签**：`select_random` / `select_kcenter` 的签名里没有标签参数，
   由 [test_no_leak.py](../tests/test_no_leak.py) 保证。
2. **所有方法共用同一套特征**：特征文件只有一份，路径由配置的
   `selection.features` 指定；换特征必须同时重跑全部方法。
3. **索引不可复用后偷换池**：索引按 `<method>_m<budget>_seed<seed>.json` 落盘，
   `load_indices` 校验数量、非空与唯一性。
4. **两种随机性分开**：`seed_select` 决定“选哪些样本”，`seed_train` 决定
   “怎么训练”，分别记录在 `metrics.json`。
5. **测试集只用于最终评估**：不参与选样、不参与调参、不参与早停。

## 4. 产物与可追溯性

- 每次训练写出 `results/runs/<实验名>_sel<s>_trn<s>/metrics.json`，包含
  git commit、完整命令、选样配置、训练超参与指标。
- 主表只能由 `scripts/summarize.py` 从原始 `metrics.json` 生成，禁止手抄均值。
- 特征元数据 `.json` 记录 `model_id`、`model_dir`、预处理、池化方式、形状与 dtype。

## 5. 与官方实现/课程设置的差异

- 特征抽取器为 `openai/clip-vit-base-patch32` 的 `pooler_output`（768 维），
  预处理为 `Resize((224, 224))` + `ToTensor()`，与官方脚本一致；官方脚本
  随机初始化权重的问题由 `from_pretrained` 修正。
- 本仓库不复制官方 GKHR/RDSS 实现，只通过 `third_party/` 子模块引用并导入索引，
  避免出现第二个“事实来源”。
- 主干为课程规模的 `SmallCNN`，每个有标注 batch 对应一个无标注 batch（论文为
  `mu=7`），训练步数按算力缩减。上述差异需同步记录到 `docs/course_deviations.md`。
