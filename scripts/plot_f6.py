from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "t3_efficiency.csv"
OUT = ROOT / "paper" / "figures"

METHODS = [
    ("random", "Random", "#7F7F7F", "o"),
    ("kcenter", "k-center", "#4C72B0", "s"),
    ("rdss", "RDSS", "#DD8452", "^"),
]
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
    df = pd.read_csv(DATA)
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))

    for key, label, color, marker in METHODS:
        sub = df[df["method"] == key].set_index("budget").loc[BUDGETS]
        x = [i + OFFSETS[key] for i in range(len(BUDGETS))]
        ax.errorbar(
            x,
            sub["select_seconds_mean"],
            yerr=sub["select_seconds_sd"],
            fmt=marker,
            color=color,
            ms=4.5,
            capsize=2.5,
            lw=1,
            label=label,
        )
        for xi, value in zip(x, sub["select_seconds_mean"]):
            below = value < 0.1
            ax.annotate(
                fmt(value),
                (xi, value),
                textcoords="offset points",
                xytext=(0, -12 if below else 6),
                ha="center",
                va="top" if below else "bottom",
                fontsize=7,
            )

    ax.set_yscale("log")
    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"m={b}" for b in BUDGETS])
    ax.set_ylabel("Selection time (s)")
    ax.set_ylim(0.003, 800)
    ax.grid(True, axis="y", alpha=0.25, lw=0.5, which="both")
    ax.legend(
        frameon=False,
        fontsize=7,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
    )
    fig.tight_layout(pad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f6_selection_time.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f6_selection_time.pdf'}")


if __name__ == "__main__":
    main()
