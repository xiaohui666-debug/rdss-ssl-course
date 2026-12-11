"""F2：预算—性能对照，复刻原论文 Fig. 4 的形式。

原论文的形式：横轴为标注预算、纵轴为准确率，各方法以折线相连，
本文方法用红色加粗突出，其余方法走灰阶，图例放在坐标区右侧、浅网格辅助读数。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import METHOD_COLORS, METHOD_LABELS, apply

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "summary.csv"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]


def main():
    apply()
    df = pd.read_csv(DATA)
    df[["method", "budget"]] = df["experiment"].str.rsplit("_m", n=1, expand=True)
    df["budget"] = df["budget"].astype(int)
    df["acc"] = df["mean_accuracy"] * 100
    df["sd"] = df["std_accuracy"] * 100

    fig, ax = plt.subplots(figsize=(4.9, 2.6))

    for key in METHODS:
        sub = df[df["method"] == key].set_index("budget").loc[BUDGETS]
        x = list(range(len(BUDGETS)))
        ax.errorbar(
            x,
            sub["acc"],
            yerr=sub["sd"],
            fmt="o-",
            color=METHOD_COLORS[key],
            ms=4.0,
            lw=1.7 if key == "rdss" else 1.0,
            capsize=2.5,
            label=METHOD_LABELS[key],
            zorder=3 if key == "rdss" else 2,
        )
        # 训练种子数写进图注：m=1000 处 k-center 与 RDSS 的点几乎重合，图上标 n 必然打架

    ax.set_xticks(range(len(BUDGETS)))
    ax.set_xticklabels([f"m={b}" for b in BUDGETS])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(83, 90.5)
    # 原论文 Fig. 4 带浅网格，且图例置于坐标区右侧，不压数据点
    ax.grid(True, axis="y", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout(pad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f2_budget_accuracy.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f2_budget_accuracy.pdf'}")


if __name__ == "__main__":
    main()
