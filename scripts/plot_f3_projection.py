"""F3：被选样本在特征空间中的分布，复刻原论文 Fig. 3 的面板式可视化。

原论文的形式：2×3 的无坐标轴面板，底图为按类别着色的全池散点，
被选样本以“白心黑边”的小点叠加；子图标签写在面板正下方，预算写在行首。

被选点刻意不用红色：本图的三个面板分别是 Random / k-center / RDSS，
若都用红色，就会与其余图中“红色 = RDSS”的约定打架，因此沿用原论文的黑点。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import METHOD_LABELS, apply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]
BG_SAMPLE = 15000
SEED = 0


def main():
    apply()
    meta = json.loads((DATA / "f3_pca_meta.json").read_text("utf-8"))
    var1, var2 = (100.0 * v for v in meta["explained_variance_ratio"])
    coords = pd.read_csv(DATA / "f3_pca_coords.csv")
    selected = pd.read_csv(DATA / "f3_pca_selected.csv")

    # 底图固定抽样，保证同一脚本每次得到同一张图
    rng = np.random.default_rng(SEED)
    take = rng.choice(len(coords), size=min(BG_SAMPLE, len(coords)), replace=False)
    background = coords.iloc[take]
    class_cmap = plt.get_cmap("tab10")
    by_index = coords.set_index("index")

    fig, axes = plt.subplots(2, 3, figsize=(5.5, 4.5))
    for row, budget in enumerate(BUDGETS):
        for col, method in enumerate(METHODS):
            ax = axes[row][col]
            for label in range(10):
                part = background[background["label"] == label]
                rgb = class_cmap(label)[:3]
                # 不用 alpha：带透明通道的位图压缩率差，改为向白色混合出浅色，体积小得多
                light = tuple(0.55 * c + 0.45 for c in rgb)
                ax.scatter(
                    part["pc1"],
                    part["pc2"],
                    s=1.2,
                    color=light,
                    linewidths=0,
                    # 底图九万个点若全部走矢量，PDF 会涨到 2 MB 以上；此处栅格化，
                    # 选中的样本点仍保持矢量，文字与线条不受影响
                    rasterized=True,
                )
            mask = (
                (selected["method"] == method)
                & (selected["budget"] == budget)
                & (selected["seed"] == 0)
            )
            chosen = by_index.loc[selected.loc[mask, "index"].to_numpy()]
            ax.scatter(
                chosen["pc1"],
                chosen["pc2"],
                s=3.5,
                facecolor="black",
                edgecolor="white",
                linewidths=0.3,
                zorder=3,
                rasterized=True,
            )
            # 六个面板用方形框；坐标范围取 1–99 分位，避免极少数离群点把点云压成一条窄带
            ax.set_xlim(*np.percentile(coords["pc1"], [1, 99]))
            ax.set_ylim(*np.percentile(coords["pc2"], [1, 99]))
            ax.set_box_aspect(1)
            ax.set_axis_off()
            ax.text(
                0.5,
                -0.04,
                f"({'abcdef'[row * 3 + col]}) {METHOD_LABELS[method]}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )
        axes[row][0].text(
            -0.06,
            0.5,
            f"m={budget}",
            transform=axes[row][0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8,
        )

    fig.text(
        0.5,
        0.005,
        f"PCA of CLIP features: PC1 {var1:.1f}% / PC2 {var2:.1f}%; "
        f"background = {BG_SAMPLE} pool samples by class "
        f"(axes scaled independently), black = selected",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    fig.tight_layout(pad=0.3, rect=(0, 0.04, 1, 1))

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f3_projection.{ext}", dpi=200, bbox_inches="tight")
    print(f"saved {OUT / 'f3_projection.pdf'}")


if __name__ == "__main__":
    main()
