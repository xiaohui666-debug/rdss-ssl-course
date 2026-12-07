"""F3 原料：把选样特征投到二维（PCA），供丙画特征空间散点图。

为什么不在仓库里放特征
----------------------
``cifar10_clip_vit_b32_l2.npy`` 是 50000×768 float32（147 MB），入库会让 clone 变重。
本脚本读容器侧特征、只写出二维坐标（50000×2）与选中标记，坐标文件约 1 MB。

输入
----
- 特征：默认环境变量 ``RDSS_FEATURES``，否则 ``.local/data/cifar10_clip_vit_b32_l2.npy``
- 标签：同目录 ``cifar10_train_labels.npy``（uint8，CIFAR-10 训练集顺序，00000–49999）
    python -c 'import pickle,numpy as np;...' 见 docs/report_plan.md §4
- 索引：``results/indices/{random,kcenter,rdss}_m{250,1000}_seed{0,1,2}.json``（默认 α）

产出（``results/figures/data/``）
- ``f3_pca_coords.csv``  index, pc1, pc2, label
- ``f3_pca_selected.csv`` method, budget, seed, index
- ``f3_pca_meta.json``   解释方差比例、样本数、特征文件校验信息

用法
----
    python scripts/project_features.py
    python scripts/project_features.py --features /path/to.npy --labels /path/to.npy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "data"
INDICES = ROOT / "results" / "indices"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--features",
        default=os.environ.get(
            "RDSS_FEATURES",
            str(ROOT.parent / ".local" / "data" / "cifar10_clip_vit_b32_l2.npy"),
        ),
    )
    ap.add_argument(
        "--labels",
        default=os.environ.get(
            "RDSS_LABELS",
            str(ROOT.parent / ".local" / "data" / "cifar10_train_labels.npy"),
        ),
    )
    args = ap.parse_args()

    feats = Path(args.features)
    if not feats.exists():
        print(
            f"[error] 找不到特征文件：{feats}\n"
            "        可在容器执行并下载：\n"
            "        scp rdss:/data/rdss-ssl-course/data/features/"
            "cifar10_clip_vit_b32_l2.npy .local/data/"
        )
        return 2
    x = np.load(feats)
    labels = np.load(Path(args.labels)) if Path(args.labels).exists() else None
    print(
        f"[load] features {x.shape} {x.dtype}；labels "
        f"{'缺失' if labels is None else labels.shape}"
    )

    # 完整谱，用于解释方差比例
    x64 = x.astype(np.float64, copy=False)
    mean = x64.mean(axis=0)
    xc = x64 - mean
    cov = (xc.T @ xc) / (len(xc) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    for k in range(vecs.shape[1]):
        if vecs[np.argmax(np.abs(vecs[:, k])), k] < 0:
            vecs[:, k] *= -1
    coords = xc @ vecs[:, :2]
    ratio = vals[:2] / vals.sum()
    print(f"[pca] 解释方差 PC1={ratio[0] * 100:.1f}%  PC2={ratio[1] * 100:.1f}%")

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "f3_pca_coords.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "pc1", "pc2", "label"])
        for i, (a, b) in enumerate(coords):
            w.writerow(
                [i, f"{a:.5f}", f"{b:.5f}", "" if labels is None else int(labels[i])]
            )

    rows = 0
    with (OUT / "f3_pca_selected.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "budget", "seed", "index"])
        for method in ("random", "kcenter", "rdss"):
            for budget in (250, 1000):
                for seed in (0, 1, 2):
                    p = INDICES / f"{method}_m{budget}_seed{seed}.json"
                    if not p.exists():
                        continue
                    idx = json.loads(p.read_text(encoding="utf-8"))["indices"]
                    for i in idx:
                        w.writerow([method, budget, seed, int(i)])
                        rows += 1
    print(f"[selected] {rows} 行")

    (OUT / "f3_pca_meta.json").write_text(
        json.dumps(
            {
                "features": feats.name,
                "n_samples": int(x.shape[0]),
                "dim": int(x.shape[1]),
                "explained_variance_ratio": [round(float(v), 6) for v in ratio],
                "method": (
                    "PCA via covariance eigendecomposition (numpy only), sign fixed"
                ),
                "labels": None if labels is None else Path(args.labels).name,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[written] {OUT.relative_to(ROOT)}/f3_pca_{{coords,selected,meta}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
