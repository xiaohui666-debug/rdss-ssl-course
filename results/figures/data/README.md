# 图表原料（由 `python scripts/export_figure_data.py` 生成）

| 文件 | 对应图 | 列 |
| --- | --- | --- |
| `f1_history.csv` | F1 训练曲线 | `experiment, method, budget, seed_select, seed_train, step, test_accuracy, macro_f1, train_loss, mask_ratio, mean_confidence, lr` |
| `f4_class_counts.csv` | F4 每类被选样本数 | `budget, method, seed, alpha（空=默认 α）, class_index, count, source` |
| `f5_confusion.csv` | F5 混淆矩阵 | `experiment, seed_select, seed_train, true_class, pred_class, count`（长表，10×10/组） |

## 约定

- **统计单元**：F1 每个 run 一条曲线（RDSS 有 3–5 个训练种子，可画均值带或分面）；
  F4 每个「方法 × 预算 × 选择种子」一个 10 维计数向量；F5 只有 m250 / sel0 / trn0 三组，
  是误差分析的产物（与主矩阵同名组精度逐位相同，已由 `scripts/collect_supplementary_runs.sh` 校验）。
- **配色/聚合由作图方决定**，本目录只提供数值，不含任何平滑或插值。
- **F2** 直接用 `results/summary.csv`（T1：方法 × 预算，mean±sd，n）。
- **F6** 直接用 `results/t3_efficiency.csv`（T3：选样耗时 / 训练耗时 / 单步）。
- **F3**（可选，特征空间投影）仓库内**没有**特征文件：容器上
  `/data/rdss-ssl-course/data/features/cifar10_clip_vit_b32_l2.npy`（147 MB，
  50000×768 float32，已 L2 归一化）+ `results/indices/*.json`。
  建议在容器上算 PCA/UMAP 到 2 维后只入库坐标 CSV（几千行），不要把 147 MB 特征提交进仓库；
  投影脚本同样需要入库（规范 §5.4）。

## 重新生成

```bash
python scripts/summarize.py            # T1 -> results/summary.{csv,md}
python scripts/efficiency_table.py     # T3 -> results/t3_efficiency.{csv,md}
python scripts/export_figure_data.py   # F1/F4/F5 -> results/figures/data/*.csv
```
