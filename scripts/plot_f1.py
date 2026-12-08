from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data" / "f1_history.csv"
OUT = ROOT / "paper" / "figures"

METHODS = [("random", "Random"), ("kcenter", "k-center"), ("rdss", "RDSS")]
BUDGETS = [250, 1000]
COLORS = {250: "#9ECAE1", 1000: "#2171B5"}


def main():
    df = pd.read_csv(DATA)
    df["acc"] = df["test_accuracy"] * 100

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 8})
    # 宽度固定为版心 5.5 in，插入时不缩放，图内 8 pt 即页面上的 8 pt
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 2.2), sharex=True, sharey=True)

    for ax, (key, label) in zip(axes, METHODS):
        for budget in BUDGETS:
            sub = df[(df["method"] == key) & (df["budget"] == budget)]
            if sub.empty:
                continue
            grouped = sub.groupby("step")["acc"]
            mean = grouped.mean()
            sd = grouped.std().fillna(0)
            ax.plot(
                mean.index,
                mean.values,
                color=COLORS[budget],
                lw=1.2,
                label=f"m={budget}",
            )
            ax.fill_between(
                mean.index,
                mean - sd,
                mean + sd,
                color=COLORS[budget],
                alpha=0.18,
                linewidth=0,
            )
        ax.set_title(label)
        ax.set_xlabel("Step")
        ax.set_xlim(0, 262144)
        ax.xaxis.set_major_locator(MultipleLocator(100000))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: "0" if x == 0 else f"{int(x / 1000)}k")
        )
        ax.grid(True, alpha=0.25, lw=0.5)

    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.4)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f1_training_curves.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f1_training_curves.pdf'}")


if __name__ == "__main__":
    main()
