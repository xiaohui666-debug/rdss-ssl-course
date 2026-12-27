"""F7：alpha 端点相对默认 alpha 的配对精度差（柱状图）。

配对方式与正文表 8 一致：同一训练种子（0--2）下，
``ablate_alpha{0,1}_m{250,1000}`` 的测试准确率减去主矩阵同种子默认组。
误差棒为一个标准差（ddof=1，n=3）。

数据：
- ``results/runs_ablate/ablate_alpha{0,1}_m{250,1000}_sel0_trn{0,1,2}/metrics.json``
- ``results/runs/rdss_m{250,1000}_sel0_trn{0,1,2}/metrics.json``

用法：
    python scripts/plot_f7_alpha_delta.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from plot_style import RED, apply

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
ABLATE = ROOT / "results" / "runs_ablate"
OUT = ROOT / "paper" / "figures"

BUDGETS = [250, 1000]
ALPHAS = ["0", "1"]


def test_acc(run_dir: Path) -> float:
    payload = json.loads((run_dir / "metrics.json").read_text("utf-8"))
    return payload["metrics"]["test_accuracy"] * 100.0


def main() -> None:
    apply()
    # Times 无中文字形：纵轴标签含中文，按字形回退到宋体（西文与数字仍用 Times）
    mpl.rcParams["font.family"] = ["Times New Roman", "SimSun"]

    deltas = np.zeros((len(BUDGETS), len(ALPHAS), 3))
    for bi, budget in enumerate(BUDGETS):
        for ai, alpha in enumerate(ALPHAS):
            for seed in range(3):
                base = test_acc(RUNS / f"rdss_m{budget}_sel0_trn{seed}")
                ablate = test_acc(
                    ABLATE / f"ablate_alpha{alpha}_m{budget}_sel0_trn{seed}"
                )
                deltas[bi, ai, seed] = ablate - base

    mean = deltas.mean(axis=2)
    sd = deltas.std(axis=2, ddof=1)
    for bi, budget in enumerate(BUDGETS):
        for ai, alpha in enumerate(ALPHAS):
            print(
                f"m={budget} alpha={alpha}: "
                f"mean={mean[bi, ai]:+.2f} sd={sd[bi, ai]:.2f} "
                f"deltas={np.round(deltas[bi, ai], 2)}"
            )

    fig, ax = plt.subplots(figsize=(4.9, 2.6))
    x = np.arange(len(BUDGETS))
    width = 0.32
    # 与全文配色一致：红色专指 RDSS。两个端点都是 RDSS，用同族深浅红区分
    light_red = tuple(0.45 * c + 0.55 for c in to_rgb(RED))
    colors = [light_red, RED]
    labels = [r"$\alpha=0$", r"$\alpha=1$"]
    for ai in range(len(ALPHAS)):
        xs = x + (ai - 0.5) * width
        ax.bar(
            xs,
            mean[:, ai],
            width=width * 0.92,
            color=colors[ai],
            label=labels[ai],
            zorder=2,
        )
        ax.errorbar(
            xs,
            mean[:, ai],
            yerr=sd[:, ai],
            fmt="none",
            ecolor="#333333",
            elinewidth=0.8,
            capsize=2.5,
            capthick=0.8,
            zorder=3,
        )
        for xi, mi, si in zip(xs, mean[:, ai], sd[:, ai], strict=False):
            if mi >= 0:
                y = mi + si + 0.25
                va = "bottom"
            else:
                y = mi - si - 0.25
                va = "top"
            label = f"{mi:+.2f}".replace("-", "\u2212")
            ax.text(xi, y, label, ha="center", va=va, fontsize=8)

    ax.axhline(0, color="black", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"m={b}" for b in BUDGETS])
    ax.set_xlim(-0.55, len(BUDGETS) - 0.45)
    ax.set_ylim(-8.8, 3.2)
    ax.set_yticks(range(-8, 3, 2))
    ax.set_ylabel("相对默认的准确率差（百分点）")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(pad=0.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f7_alpha_delta.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f7_alpha_delta.pdf'}")


if __name__ == "__main__":
    main()
