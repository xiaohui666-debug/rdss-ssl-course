from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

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
    df = pd.read_csv(DATA)
    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), constrained_layout=True)

    im = None
    for ax, (experiment, label) in zip(axes, ORDER):
        sub = df[df["experiment"] == experiment]
        matrix = (
            sub.pivot(index="true_class", columns="pred_class", values="count")
            .reindex(index=range(10), columns=range(10))
            .fillna(0)
            .to_numpy()
        )
        normalized = matrix / matrix.sum(axis=1, keepdims=True)

        im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(label)
        ax.set_xticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(10))
        if ax is axes[0]:
            ax.set_yticklabels(CLASSES, fontsize=7)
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
                color="white" if value > 0.6 else "black",
            )

    fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02, label="Row-normalized")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f5_confusion.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f5_confusion.pdf'}")


if __name__ == "__main__":
    main()
