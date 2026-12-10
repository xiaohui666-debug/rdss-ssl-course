from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import METHOD_COLORS, METHOD_LABELS, apply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "summary.csv"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]
OFFSETS = {"random": -0.18, "kcenter": 0.0, "rdss": 0.18}


def main():
    apply()
    df = pd.read_csv(DATA)
    df[["method", "budget"]] = df["experiment"].str.rsplit("_m", n=1, expand=True)
    df["budget"] = df["budget"].astype(int)
    df["acc"] = df["mean_accuracy"] * 100
    df["sd"] = df["std_accuracy"] * 100

    fig, ax = plt.subplots(figsize=(3.4, 2.6))

    for key in METHODS:
        sub = df[df["method"] == key].set_index("budget").loc[BUDGETS]
        x = [i + OFFSETS[key] for i in range(len(BUDGETS))]
        ax.errorbar(
            x,
            sub["acc"],
            yerr=sub["sd"],
            fmt="o",
            color=METHOD_COLORS[key],
            ms=4.0,
            capsize=2.5,
            lw=1,
            label=METHOD_LABELS[key],
        )
        for xi, acc, sd, n in zip(x, sub["acc"], sub["sd"], sub["seeds"]):
            ax.annotate(
                f"n={n}",
                (xi, acc + sd),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
            )

    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"m={b}" for b in BUDGETS])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(83, 90.5)
    # 图例放到坐标区上方：放在右下会与 m=1000 的数据点混在一起，容易被误读成数据
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(pad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f2_budget_accuracy.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f2_budget_accuracy.pdf'}")


if __name__ == "__main__":
    main()
