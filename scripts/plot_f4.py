from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data" / "f4_class_counts.csv"
OUT = ROOT / "paper" / "figures"

METHODS = [
    ("random", "Random", "#7F7F7F"),
    ("kcenter", "k-center", "#4C72B0"),
    ("rdss", "RDSS", "#DD8452"),
]
BUDGETS = [250, 1000]


def main():
    df = pd.read_csv(DATA)
    # 宽度固定为版心 5.5 in，插入时不缩放，图内 8 pt 即页面上的 8 pt
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.4))

    for ax, budget in zip(axes, BUDGETS):
        data, labels, colors = [], [], []
        for key, label, color in METHODS:
            sub = df[(df["budget"] == budget) & (df["method"] == key)]
            data.append(sub["count"].values)
            labels.append(label)
            colors.append(color)

        boxes = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.55,
            medianprops={"color": "black", "lw": 1},
        )
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
            patch.set_edgecolor(color)

        ax.axhline(budget / 10, color="black", ls="--", lw=0.8, alpha=0.6)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        ax.set_title(f"m={budget}")
        ax.grid(True, axis="y", alpha=0.25, lw=0.5)

    axes[0].set_ylabel("Samples per class")
    fig.tight_layout(pad=0.4)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f4_class_counts.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f4_class_counts.pdf'}")


if __name__ == "__main__":
    main()
