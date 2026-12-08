# 图表原料

本目录的 csv 由脚本生成，**不要手改**：
`scripts/export_figure_data.py`（F1/F4/F5）、`scripts/project_features.py`（F3）。
本 README 与列说明由人工维护。

| 文件 | 对应图 | 列 |
| --- | --- | --- |
| `f1_history.csv` | F1 训练曲线 | `experiment, method, budget, seed_select, seed_train, step, test_accuracy, macro_f1, train_loss, mask_ratio, mean_confidence, lr` |
| `f4_class_counts.csv` | F4 每类被选样本数 | `budget, method, seed, alpha（空=默认 α）, class_index, count, source` |
| `f5_confusion.csv` | F5 混淆矩阵 | `experiment, seed_select, seed_train, true_class, pred_class, count`（长表，10×10/组） |
| `f3_pca_coords.csv` | F3 特征空间投影 | `index, pc1, pc2, label`（50000 行；index 即 CIFAR-10 训练集顺序） |
| `f3_pca_selected.csv` | F3 选中标记 | `method, budget, seed, index`（默认 α 的 18 个索引，与 coords 用 index 关联） |
| `f3_pca_meta.json` | F3 元信息 | 解释方差比例（PC1 12.9% / PC2 6.9%）、样本数、特征文件名 |

## 约定

- **统计单元**：F1 每个 run 一条曲线（RDSS 有 3–5 个训练种子，可画均值带或分面）；
  F4 每个「方法 × 预算 × 选择种子」一个 10 维计数向量；F5 只有 m250 / sel0 / trn0 三组，
  是误差分析的产物（与主矩阵同名组精度逐位相同，已由 `scripts/collect_supplementary_runs.sh` 校验）。
- **配色/聚合由作图方决定**，本目录只提供数值，不含任何平滑或插值。
- **F2** 直接用 `results/summary.csv`（T1：方法 × 预算，mean±sd，n）。
- **F6** 直接用 `results/t3_efficiency.csv`（T3：选样耗时 / 训练耗时 / 单步）。
- **F3**（可选，特征空间投影）已由 `python scripts/project_features.py` 生成二维坐标：
  特征 147 MB（50000×768 float32，L2 归一化）**不入库**，只入库 50 万字节级的坐标与选中标记。
  PC1 12.9% / PC2 6.9%。若改用 UMAP，按同一输入重算并保留新脚本即可；
  注意本机需另装 `umap-learn`，PCA 版仅依赖 numpy。

## 重新生成

```bash
python scripts/summarize.py            # T1 -> results/summary.{csv,md}
python scripts/efficiency_table.py     # T3 -> results/t3_efficiency.{csv,md}
python scripts/export_figure_data.py   # F1/F4/F5 -> results/figures/data/*.csv
python scripts/project_features.py     # F3 -> results/figures/data/f3_pca_*（需 .local/data 特征）
```
