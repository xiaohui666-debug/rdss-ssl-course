"""投影类图：被选样本在特征空间中的形态。

一次运行产出三张图，对应指导书「图表」一栏的三项要求里与本脚本相关的前两项，
以及 §5.2 选择端诊断的可视化补充：

- `f3_projection.pdf`：三方法 × 两预算的被选样本分布（复刻原论文 Fig. 3 的面板形式）
- `f8_alpha_projection.pdf`：特征可视化 α 敏感性（行=预算，列=α 端点）
- `f9_duplicate_outlier.pdf`：重复/离群样本分析（离群占比、选中集内部最近邻距离）

三张图共用同一套视觉规范：2×3 或 1×2 的无坐标轴面板、底图按类别着色、
被选样本用空心黑圈、子图标签在面板下方、预算写在行首。

面板标签一律用英文：Times 系列没有中文字形，写中文会渲染成方框。
坐标用 1–99 分位裁剪并各自缩放（非等比），图注中必须写明这一点。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import METHOD_LABELS, apply, panel_title

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "figures" / "data"
INDICES = ROOT / "results" / "indices"
OUT = ROOT / "paper" / "figures"

METHODS = ["random", "kcenter", "rdss"]
BUDGETS = [250, 1000]
# (索引文件后缀, 面板标签)：α=0 / 官方默认（无后缀）/ α=1
ALPHA_COLUMNS = [("a0", "alpha=0"), (None, "alpha=default"), ("a1", "alpha=1")]
BG_SAMPLE = 15000
SEED = 0


def load_coords():
    meta = json.loads((DATA / "f3_pca_meta.json").read_text("utf-8"))
    coords = pd.read_csv(DATA / "f3_pca_coords.csv")
    return meta, coords


def load_background(coords: pd.DataFrame) -> pd.DataFrame:
    # 底图固定抽样，保证同一脚本每次得到同一张图
    rng = np.random.default_rng(SEED)
    take = rng.choice(len(coords), size=min(BG_SAMPLE, len(coords)), replace=False)
    return coords.iloc[take]


def load_indices(
    budget: int, suffix: str | None = None, method: str = "rdss", seed: int = 0
):
    stem = f"{method}_m{budget}_seed{seed}" + (f"_{suffix}" if suffix else "")
    payload = json.loads((INDICES / f"{stem}.json").read_text("utf-8"))
    return np.asarray(payload["indices"], dtype=int)


def load_selected_table() -> pd.DataFrame:
    return pd.read_csv(DATA / "f3_pca_selected.csv")


def draw_background(ax, background: pd.DataFrame, class_cmap) -> None:
    for class_id in range(10):
        part = background[background["label"] == class_id]
        rgb = class_cmap(class_id)[:3]
        # 不用 alpha：带透明通道的位图压缩率差，改为向白色混合出浅色，体积小得多
        light = tuple(0.55 * c + 0.45 for c in rgb)
        ax.scatter(
            part["pc1"],
            part["pc2"],
            s=1.2,
            color=light,
            linewidths=0,
            # 底图近十万点若全走矢量，PDF 会涨到 2 MB 以上；栅格化后整册约 1.6 MB
            rasterized=True,
        )


def draw_selected(ax, chosen: pd.DataFrame, budget: int) -> None:
    # 空心黑圈：比实心黑点容易辨认，又不会把底图盖住；预算越大圈越小，避免糊成一片
    # 不栅格化：被选样本以矢量叠加在 300 dpi 的底图上，放大印刷也清晰
    size = 15.0 if budget == 250 else 5.5
    ax.scatter(
        chosen["pc1"],
        chosen["pc2"],
        s=size,
        facecolors="none",
        edgecolors="black",
        linewidths=0.5,
        zorder=3,
        rasterized=False,
    )


def set_panel(ax, coords: pd.DataFrame, label: str) -> None:
    # 方形面板；坐标取 1–99 分位，避免极少数离群点把点云压成一条窄带
    ax.set_xlim(*np.percentile(coords["pc1"], [1, 99]))
    ax.set_ylim(*np.percentile(coords["pc2"], [1, 99]))
    ax.set_box_aspect(1)
    ax.set_axis_off()
    ax.text(
        0.5,
        -0.04,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
    )


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # 300 dpi：点云是位图嵌入，150 dpi 时标记发糊，提高到 300 dpi
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {OUT / (name + '.pdf')}")


def fig_projection(
    coords: pd.DataFrame, background: pd.DataFrame, selected: pd.DataFrame
) -> None:
    """三方法 × 两预算的被选样本分布，复刻原论文 Fig. 3 的面板形式。"""
    class_cmap = plt.get_cmap("tab10")
    by_index = coords.set_index("index")
    meta = json.loads((DATA / "f3_pca_meta.json").read_text("utf-8"))
    var1, var2 = (100.0 * v for v in meta["explained_variance_ratio"])

    fig, axes = plt.subplots(2, 3, figsize=(5.5, 4.5))
    for row, budget in enumerate(BUDGETS):
        for col, method in enumerate(METHODS):
            ax = axes[row][col]
            draw_background(ax, background, class_cmap)
            mask = (
                (selected["method"] == method)
                & (selected["budget"] == budget)
                & (selected["seed"] == 0)
            )
            draw_selected(
                ax, by_index.loc[selected.loc[mask, "index"].to_numpy()], budget
            )
            set_panel(ax, coords, panel_title(row * 3 + col, METHOD_LABELS[method]))
        axes[row][0].text(
            -0.06,
            0.5,
            f"m={budget}",
            transform=axes[row][0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8,
        )

    fig.text(
        0.5,
        0.005,
        f"PCA of CLIP features: PC1 {var1:.1f}% / PC2 {var2:.1f}%; "
        f"background = {BG_SAMPLE} pool samples by class "
        f"(axes scaled independently), black = selected",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    fig.tight_layout(pad=0.3, rect=(0, 0.04, 1, 1))
    save(fig, "f3_projection")


def fig_alpha(coords: pd.DataFrame, background: pd.DataFrame) -> None:
    """特征可视化 α 敏感性：行=预算，列=α 端点。"""
    class_cmap = plt.get_cmap("tab10")
    by_index = coords.set_index("index")
    meta = json.loads((DATA / "f3_pca_meta.json").read_text("utf-8"))
    var1, var2 = (100.0 * v for v in meta["explained_variance_ratio"])

    fig, axes = plt.subplots(2, 3, figsize=(5.5, 4.5))
    for row, budget in enumerate(BUDGETS):
        for col, (suffix, label) in enumerate(ALPHA_COLUMNS):
            ax = axes[row][col]
            draw_background(ax, background, class_cmap)
            draw_selected(ax, by_index.loc[load_indices(budget, suffix)], budget)
            set_panel(ax, coords, panel_title(row * 3 + col, label))
        axes[row][0].text(
            -0.06,
            0.5,
            f"m={budget}",
            transform=axes[row][0].transAxes,
            ha="right",
            va="center",
            rotation=90,
            fontsize=8,
        )

    fig.text(
        0.5,
        0.005,
        f"PCA of CLIP features: PC1 {var1:.1f}% / PC2 {var2:.1f}%; "
        f"background = {BG_SAMPLE} pool samples by class "
        f"(axes scaled independently), black = selected",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    fig.tight_layout(pad=0.3, rect=(0, 0.04, 1, 1))
    save(fig, "f8_alpha_projection")


def fig_duplicate_outlier() -> None:
    """重复/离群样本分析，数值取 768 维特征上的选择端指标（与表 8 同源）。

    不用二维投影距离：PCA 两轴只解释 19.8% 方差，二维最近邻会放大距离差异，
    方向上与 768 维指标不一致（二维下 k-center 并非最分散），
    因此只用已入库的 768 维数值。
    """
    # 与表 8 同口径：对选择种子取均值，而不是只取种子 0
    buckets: dict[tuple[str, int], dict[str, object]] = {}
    for budget in BUDGETS:
        payload = json.loads(
            (ROOT / "results" / f"selection_analysis_m{budget}.json").read_text("utf-8")
        )
        for row in payload["rows"]:
            if row["method"] in METHODS and row["alpha"] is None:
                bucket = buckets.setdefault(
                    (row["method"], budget), {"nn": [], "cov": [], "dup": 0}
                )
                bucket["nn"].append(row["selected_nn_median"])
                bucket["cov"].append(row["pool_coverage_median"])
                bucket["dup"] += row["duplicate_feature_copies"]

    rows = {
        key: {
            "nn": sum(value["nn"]) / len(value["nn"]),
            "cov": sum(value["cov"]) / len(value["cov"]),
            "dup": value["dup"],
            "n": len(value["nn"]),
        }
        for key, value in buckets.items()
    }

    print("768 维选择端指标（选择种子均值，与表 8 同口径）：")
    for (method, budget), row in sorted(rows.items()):
        print(
            f"{method:>7s} m={budget:<5d} 最近邻 {row['nn']:.4f}"
            f"  池覆盖 {row['cov']:.4f}"
            f"  重复副本 {row['dup']}  种子数 {row['n']}"
        )

    colors = [plt.get_cmap("Greys")(0.45), plt.get_cmap("Greys")(0.75), "#C0392B"]
    panels = [
        ("(a) selected-set NN distance", "Median NN distance", "nn"),
        (
            "(b) pool coverage distance",
            "Median coverage distance (lower is better)",
            "cov",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4))
    width = 0.26
    for ax, (title, ylabel, key) in zip(axes, panels):
        for index, method in enumerate(METHODS):
            xs = [i + (index - 1) * width for i in range(len(BUDGETS))]
            vals = [rows[(method, b)][key] for b in BUDGETS]
            ax.bar(
                xs, vals, width=width, color=colors[index], label=METHOD_LABELS[method]
            )
            for x, value in zip(xs, vals):
                ax.annotate(
                    f"{value:.2f}",
                    (x, value),
                    textcoords="offset points",
                    xytext=(0, 2),
                    ha="center",
                    fontsize=8,
                )
        ax.set_xticks(range(len(BUDGETS)))
        ax.set_xticklabels([f"m={b}" for b in BUDGETS])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.05, -0.42), ncol=3)
    fig.tight_layout(pad=0.4)
    save(fig, "f9_duplicate_outlier")


def main():
    apply()
    _, coords = load_coords()
    background = load_background(coords)
    selected = load_selected_table()

    fig_projection(coords, background, selected)
    fig_alpha(coords, background)
    fig_duplicate_outlier()


if __name__ == "__main__":
    main()
