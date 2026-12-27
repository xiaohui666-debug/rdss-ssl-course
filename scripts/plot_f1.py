from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

from plot_style import (
    BUDGET_STYLES,
    GREY_DARK,
    METHOD_COLORS,
    METHOD_LABELS,
    apply,
    panel_title,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data" / "f1_history.csv"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]


def main():
    apply()
    df = pd.read_csv(DATA)
    df["acc"] = df["test_accuracy"] * 100

    # 颜色编码方法、线型编码预算：一个面板一种方法，避免颜色同时表达两件事
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 2.2), sharex=True, sharey=True)

    for index, (ax, key) in enumerate(zip(axes, METHODS, strict=False)):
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
                color=METHOD_COLORS[key],
                linestyle=BUDGET_STYLES[budget],
                label=f"m={budget}",
            )
            ax.fill_between(
                mean.index,
                mean - sd,
                mean + sd,
                color=METHOD_COLORS[key],
                alpha=0.15,
                linewidth=0,
            )
        ax.set_title(panel_title(index, METHOD_LABELS[key]))
        ax.set_xlabel("训练步数")
        ax.set_xlim(0, 262144)
        ax.xaxis.set_major_locator(MultipleLocator(100000))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: "0" if x == 0 else f"{int(x / 1000)}k")
        )

    handles = [
        Line2D([], [], color=GREY_DARK, linestyle=BUDGET_STYLES[b], label=f"m={b}")
        for b in BUDGETS
    ]
    axes[0].set_ylabel("准确率 (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(handles=handles, loc="lower right")
    fig.tight_layout(pad=0.4)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f1_training_curves.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f1_training_curves.pdf'}")


if __name__ == "__main__":
    main()
