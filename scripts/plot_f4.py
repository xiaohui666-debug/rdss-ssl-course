from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import METHOD_COLORS, METHOD_LABELS, apply, panel_title

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data" / "f4_class_counts.csv"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]


def main():
    apply()
    df = pd.read_csv(DATA)
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.4))

    for index, (ax, budget) in enumerate(zip(axes, BUDGETS, strict=False)):
        data, labels, colors = [], [], []
        for key in METHODS:
            sub = df[(df["budget"] == budget) & (df["method"] == key)]
            data.append(sub["count"].values)
            labels.append(METHOD_LABELS[key])
            colors.append(METHOD_COLORS[key])

        boxes = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.55,
            medianprops={"color": "black", "lw": 1},
        )
        for patch, color in zip(boxes["boxes"], colors, strict=False):
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
            patch.set_edgecolor(color)

        ax.axhline(budget / 10, color="black", ls="--", lw=0.8, alpha=0.8)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        ax.set_title(panel_title(index, f"m={budget}"))

    axes[0].set_ylabel("每类样本数")
    fig.tight_layout(pad=0.4)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f4_class_counts.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f4_class_counts.pdf'}")


if __name__ == "__main__":
    main()
