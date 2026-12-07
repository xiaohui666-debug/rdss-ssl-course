"""导出图表原料（F1 / F4 / F5），供丙直接画图，避免各自重新解析 metrics。

产出（均在 ``results/figures/data/`` 下，脚本入库、勿手改）
------------------------------------------------------------
- ``f1_history.csv``    训练曲线：每 run 256 个记录点（step / acc / f1 / loss /
  mask 比例 / 平均置信度 / lr），列为 run 标识 + 7 个指标
- ``f4_class_counts.csv`` 每类被选样本数：预算 × 方法 × 选择种子 × α × 类别
- ``f5_confusion.csv``  混淆矩阵：误差分析 3 组（m250 / sel0 / trn0）的
  10×10 计数，长表（true, pred, count）
- ``README.md``         列说明与生成方式

不在本脚本内：F2（直接用 ``results/summary.csv``）、F6（用
``results/t3_efficiency.csv``）、F3（PCA/UMAP 需特征文件，见 README 说明）。

用法
----
    python scripts/export_figure_data.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
RUNS_ERR = ROOT / "results" / "runs_err"
OUT = ROOT / "results" / "figures" / "data"

F1_FIELDS = [
    "experiment", "method", "budget", "seed_select", "seed_train",
    "step", "test_accuracy", "macro_f1", "train_loss", "mask_ratio",
    "mean_confidence", "lr",
]


def official_runs():
    """正式组：跳过 pilot_/ref_ 前缀与目录名不符的探针组。"""
    for path in sorted(RUNS.glob("*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        exp = d.get("experiment", "")
        if exp.startswith(("pilot_", "ref_")):
            continue
        sel, trn = d["seed_select"], d["seed_train"]
        if path.parent.name != f"{exp}_sel{sel}_trn{trn}":
            continue
        yield path, d


def export_f1():
    rows = []
    for _, d in official_runs():
        hist = d["metrics"].get("history") or []
        for point in hist:
            rows.append(dict(
                experiment=d["experiment"],
                method=d["selection"]["method"],
                budget=d["selection"]["budget"],
                seed_select=d["seed_select"],
                seed_train=d["seed_train"],
                **{k: point.get(k) for k in F1_FIELDS[5:]},
            ))
    with (OUT / "f1_history.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=F1_FIELDS)
        w.writeheader()
        w.writerows(rows)
    # experiment 名不含种子（如 kcenter_m1000 对应 6 个 run），必须按三元组计数
    run_keys = {(r["experiment"], r["seed_select"], r["seed_train"]): 0 for r in rows}
    for r in rows:
        run_keys[(r["experiment"], r["seed_select"], r["seed_train"])] += 1
    bad = {k: v for k, v in run_keys.items() if v != 256}
    print(f"[f1] {len(rows)} 行 / {len(run_keys)} 个 run"
          + (f"；点数异常：{bad}" if bad else "（每个 run 256 点）"))
    return rows


def export_f4():
    rows = []
    for budget in (250, 1000):
        path = ROOT / "results" / f"selection_analysis_m{budget}.json"
        if not path.exists():
            print(f"[f4] 缺 {path.name}，跳过")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        for r in d["rows"]:
            if r.get("alpha") is not None:
                continue  # F4 只画默认 α；α 消融用 T4 表
            for cls, cnt in enumerate(r["class_counts"]):
                rows.append(dict(
                    budget=r["budget"], method=r["method"], seed=r["seed"],
                    alpha="" if r.get("alpha") is None else r["alpha"],
                    class_index=cls, count=cnt, source=r.get("source", ""),
                ))
    with (OUT / "f4_class_counts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["budget", "method", "seed", "alpha",
                                           "class_index", "count", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"[f4] {len(rows)} 行 / {len(rows)//10} 个选择集（每集 10 类）")
    return rows


def export_f5():
    rows = []
    for path in sorted(RUNS_ERR.glob("*/metrics.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        cm = (d["metrics"].get("final_eval") or {}).get("confusion_matrix")
        if not cm:
            print(f"[f5] {path.parent.name} 缺 confusion_matrix，跳过")
            continue
        for i, line in enumerate(cm):
            for j, cnt in enumerate(line):
                rows.append(dict(
                    experiment=d["experiment"], seed_select=d["seed_select"],
                    seed_train=d["seed_train"], true_class=i, pred_class=j, count=cnt,
                ))
    with (OUT / "f5_confusion.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["experiment", "seed_select", "seed_train",
                                           "true_class", "pred_class", "count"])
        w.writeheader()
        w.writerows(rows)
    print(f"[f5] {len(rows)} 行 / {len(rows)//100} 组（每组 10×10）")
    return rows


README = """# 图表原料（由 `python scripts/export_figure_data.py` 生成）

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
"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    export_f1()
    export_f4()
    export_f5()
    (OUT / "README.md").write_text(README, encoding="utf-8")
    print(f"[written] {OUT.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
