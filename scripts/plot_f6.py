from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import METHOD_COLORS, METHOD_LABELS, apply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "t3_efficiency.csv"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]
OFFSETS = {"random": -0.18, "kcenter": 0.0, "rdss": 0.18}


def fmt(value):
    if value < 0.1:
        return f"{value:.3f}"
    if value < 10:
        return f"{value:.2f}"
    if value < 100:
        return f"{value:.1f}"
    return f"{value:.0f}"


def main():
    apply()
    df = pd.read_csv(DATA)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))

    for key in METHODS:
        sub = df[df["method"] == key].set_index("budget").loc[BUDGETS]
        x = [i + OFFSETS[key] for i in range(len(BUDGETS))]
        ax.errorbar(
            x,
            sub["select_seconds_mean"],
            yerr=sub["select_seconds_sd"],
            fmt="o",
            color=METHOD_COLORS[key],
            ms=4.0,
            capsize=2.5,
            lw=1,
            label=METHOD_LABELS[key],
        )
        for xi, value in zip(x, sub["select_seconds_mean"], strict=False):
            ax.annotate(
                fmt(value),
                (xi, value),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_yscale("log")
    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"m={b}" for b in BUDGETS])
    ax.set_ylabel("选样耗时 (s)")
    ax.set_ylim(0.004, 1200)
    # 图例放到坐标区上方，避免压住 m=250 一侧的三组点
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.tight_layout(pad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f6_selection_time.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f6_selection_time.pdf'}")


if __name__ == "__main__":
    main()
