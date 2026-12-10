from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plot_style import RED, apply

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"

BOX_WIDTH = 17
BOX_HEIGHT = 11
BOX_BOTTOM = 9
CENTERS = [9, 29.5, 50, 70.5, 91]
NEUTRAL = {"face": "#F7F7F7", "edge": "#8C8C8C"}
ACCENT = {"face": "#F6DDD8", "edge": RED}

STAGES = [
    ("Pool", ["CIFAR-10", "50k images"], False),
    ("CLIP", ["ViT-B/32", "768-d, L2"], False),
    ("Select", ["s = c − αμ", "m=250/1k"], True),
    ("FixMatch", ["SmallCNN", "2^18 steps"], False),
    ("Evaluate", ["CIFAR-10", "test set"], False),
]


def add_box(ax, center, title, lines, accent):
    colors = ACCENT if accent else NEUTRAL
    box = FancyBboxPatch(
        (center - BOX_WIDTH / 2, BOX_BOTTOM),
        BOX_WIDTH,
        BOX_HEIGHT,
        boxstyle="round,pad=0,rounding_size=0.8",
        linewidth=0.9,
        edgecolor=colors["edge"],
        facecolor=colors["face"],
    )
    ax.add_patch(box)
    ax.text(
        center,
        BOX_BOTTOM + 8.2,
        title,
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
    )
    for index, line in enumerate(lines):
        ax.text(
            center,
            BOX_BOTTOM + 4.8 - index * 2.6,
            line,
            ha="center",
            va="center",
            fontsize=8,
        )


def main():
    apply()
    # 宽度固定为版心宽度，插入时不缩放，图内 8 pt 即页面上的 8 pt
    fig, ax = plt.subplots(figsize=(5.5, 2.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    for center, (title, lines, accent) in zip(CENTERS, STAGES):
        add_box(ax, center, title, lines, accent)

    for left, right in zip(CENTERS[:-1], CENTERS[1:]):
        ax.add_patch(
            FancyArrowPatch(
                (left + BOX_WIDTH / 2 + 0.4, BOX_BOTTOM + BOX_HEIGHT / 2),
                (right - BOX_WIDTH / 2 - 0.4, BOX_BOTTOM + BOX_HEIGHT / 2),
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0.8,
                color="#666666",
                shrinkA=0,
                shrinkB=0,
            )
        )

    ax.text(
        50,
        6.4,
        "α=0 drops representativeness; α=1 drops diversity.",
        ha="center",
        va="center",
        fontsize=8,
    )
    ax.text(
        50,
        3.8,
        "λ = (1−α)/(αm) rewrites the MMD + λS objective as α-MMD.",
        ha="center",
        va="center",
        fontsize=8,
    )
    ax.text(
        50,
        1.4,
        "μ(x) is a kernel density, not a hyperparameter.",
        ha="center",
        va="center",
        fontsize=8,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f0_pipeline.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / 'f0_pipeline.pdf'}")


if __name__ == "__main__":
    main()
