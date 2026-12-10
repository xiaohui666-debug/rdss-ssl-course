from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import apply, panel_title

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data" / "f5_confusion.csv"
OUT = ROOT / "paper" / "figures"

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
ORDER = [
    ("random_m250", "Random"),
    ("kcenter_m250", "k-center"),
    ("rdss_m250", "RDSS"),
]


def main():
    apply()
    df = pd.read_csv(DATA)
    # 宽度固定为版心宽度，插入时不缩放，图内 8 pt 即页面上的 8 pt
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 3.0), constrained_layout=True)

    im = None
    for index, (ax, (experiment, label)) in enumerate(zip(axes, ORDER)):
        sub = df[df["experiment"] == experiment]
        matrix = (
            sub.pivot(index="true_class", columns="pred_class", values="count")
            .reindex(index=range(10), columns=range(10))
            .fillna(0)
            .to_numpy()
        )
        normalized = matrix / matrix.sum(axis=1, keepdims=True)

        # 与原论文一致：只用红、灰两族颜色，红色表示“本文方法/被选中”的语义
        im = ax.imshow(normalized, cmap="Reds", vmin=0, vmax=1)
        ax.set_title(panel_title(index, label))
        ax.set_xticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=90, ha="center", fontsize=8)
        ax.set_yticks(range(10))
        if ax is axes[0]:
            ax.set_yticklabels(CLASSES, fontsize=8)
            ax.set_ylabel("True class")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Predicted class")

        for i in range(10):
            value = normalized[i, i]
            ax.text(
                i,
                i,
                f"{value * 100:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.55 else "black",
            )

    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, label="Row-normalized")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f5_confusion.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f5_confusion.pdf'}")


if __name__ == "__main__":
    main()
