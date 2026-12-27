"""二维玩具数据检查：随机 / k-center / RDSS 的“代表性 vs 多样性”直觉。

指导书第 3 步要求“先实现随机选择和 k-center，用二维玩具数据检查'代表性/
多样性'直觉”。本脚本用可控的二维分布做这件事，并把结论落成图与 JSON。

## 数据设计

所有簇都放在**同一半径**上（单位圆附近），只让“密度”和“簇大小”不同：

- 3 个稠密团（各 180 点，角度 90°/210°/330°）；
- 8 个孤立点，散落在稠密团之间的空档里，代表“稀有模式 / 离群样本”。

把稀有样本做成“孤立点”而不是“小簇”，是为了让 k-center 的病态一眼可见：
它按“最小化最大距离”贪心推进，孤立点会最先被吸走，而随机选择几乎不会碰到。

同半径这一约束是刻意的。生产流程里三种方法消费的是 L2 归一化特征
（`docs/course_deviations.md` D-02），而 L2 归一化只保留方向、丢弃半径；
如果玩具里让簇半径差异很大，归一化会把它们塌到同一圈上，随机 / k-center /
RDSS 的对比就不再是同一几何下的对比。同半径时归一化不改变簇的方位结构，
三种方法可被公平比较；脚本仍会打印“归一化前后选中集合的重合度”，用来判断
归一化对这一具体玩具的影响有多大（random 恒为 100%，k-center 对距离微扰敏感）。

## 判别指标（均在选样所用几何里计算）

- **代表性**：选中点到最近稠密团中心的距离中位数，越小越贴近典型样本；
- **多样性**：选中集合内部最近邻距离均值，越大铺得越开；
- **稀有占比**：选中样本中落在孤立点上的比例，对照其在池中的占比。

用法::

    python scripts/toy_check.py
    python scripts/toy_check.py --budget 40 --seed 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rdss.features import l2_normalize  # noqa: E402
from rdss.selectors import select_kcenter, select_random, select_rdss  # noqa: E402

METHOD_STYLE = {
    "random": dict(label="随机选择"),
    "kcenter": dict(label="k-center"),
    "rdss": dict(label="RDSS (GKHR)"),
}
METHOD_ORDER = ["random", "kcenter", "rdss"]


def make_toy(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """同半径、密度不同的二维分布。

    返回 ``(points, group, centers)``；``group`` 0/1/2 为稠密团、3/4 为孤立点，
    ``centers`` 只含三个稠密团中心（代表性指标的参照）。
    """
    rng = np.random.default_rng(seed)
    points, group, centers = [], [], []
    for k, angle in enumerate([90, 210, 330]):
        theta = np.deg2rad(angle)
        c = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        centers.append(c)
        points.append(c + rng.normal(0, 0.085, size=(180, 2)))
        group.append(np.full(180, k))
    isolated = [18, 36, 54, 126, 144, 162, 198, 342]
    for k, angle in enumerate(isolated):
        theta = np.deg2rad(angle)
        c = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        points.append((c + rng.normal(0, 0.012, size=(1, 2))).astype(np.float32))
        group.append(np.array([3 + (k % 2)]))
    return (
        np.vstack(points).astype(np.float32),
        np.concatenate(group),
        np.array(centers),
    )


def metrics(
    space: np.ndarray, picked: np.ndarray, group: np.ndarray, centers: np.ndarray
) -> dict:
    """在**选样所用的几何**里计算指标，避免“用原始距离评价圆上的选择”。"""
    sel = space[picked]
    d_center = np.linalg.norm(sel[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    d_inner = np.linalg.norm(sel[:, None, :] - sel[None, :, :], axis=2)
    np.fill_diagonal(d_inner, np.inf)
    nn = d_inner.min(axis=1)
    hist = np.bincount(group[picked], minlength=5)
    return {
        "n_selected": int(picked.size),
        "representativeness": round(float(np.median(d_center)), 4),
        "diversity": round(float(nn.mean()), 4),
        "rare_share": round(float(np.mean(group[picked] >= 3)), 4),
        "group_counts": hist.tolist(),
        "group_cv": round(float(hist.std() / hist.mean()), 4)
        if hist.mean() > 0
        else None,
    }


def run(feats: np.ndarray, budget: int, seed: int) -> dict[str, np.ndarray]:
    return {
        "random": select_random(feats, budget=budget, seed=seed),
        "kcenter": select_kcenter(feats, budget=budget, seed=seed),
        "rdss": select_rdss(feats, budget=budget),
    }


def draw(ax, space, picked, group, title) -> None:
    ax.scatter(
        space[:, 0],
        space[:, 1],
        s=6,
        c="#CFCFCF",
        alpha=0.75,
        label="未标注池",
        zorder=1,
    )
    rare = group >= 3
    ax.scatter(
        space[rare, 0],
        space[rare, 1],
        s=16,
        c="#E45756",
        alpha=0.40,
        zorder=1,
        label="孤立点（稀有模式）",
    )
    sel = space[picked]
    g = group[picked]
    ax.scatter(
        sel[g < 3, 0],
        sel[g < 3, 1],
        s=46,
        c="#1F1F1F",
        marker="o",
        zorder=4,
        edgecolors="white",
        linewidths=0.5,
        label="选中（稠密团）",
    )
    ax.scatter(
        sel[g >= 3, 0],
        sel[g >= 3, 1],
        s=46,
        c="#E45756",
        marker="o",
        zorder=4,
        edgecolors="white",
        linewidths=0.5,
        label="选中（孤立点）",
    )
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), lw=0.6, c="#AAAAAA", ls=":", zorder=0)
    lim = 1.16
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10.5)
    ax.tick_params(labelsize=7)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budget", type=int, default=30, help="选样预算")
    ap.add_argument("--seed", type=int, default=0, help="数据与随机选择种子")
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "figures" / "toy_selection.png",
    )
    args = ap.parse_args(argv)

    points, group, centers = make_toy(seed=args.seed)
    space = l2_normalize(points)  # 生产几何
    ring_centers = l2_normalize(centers)

    picked_prod = run(space, args.budget, args.seed)
    picked_raw = run(points, args.budget, args.seed)  # 验证归一化是否近似恒等

    report = {
        "budget": args.budget,
        "seed": args.seed,
        "n_pool": int(points.shape[0]),
        "rare_share_in_pool": round(float(np.mean(group >= 3)), 4),
        "geometry": "L2 归一化（生产几何）",
        "methods": {
            k: metrics(space, v, group, ring_centers) for k, v in picked_prod.items()
        },
        "l2_near_identity_overlap": {
            k: round(
                float(np.intersect1d(picked_prod[k], picked_raw[k]).size / args.budget),
                4,
            )
            for k in METHOD_ORDER
        },
    }

    pool_rare = report["rare_share_in_pool"]
    print(
        f"=== 二维玩具检查（池 {points.shape[0]} 点，"
        f"预算 {args.budget}，种子 {args.seed}）==="
    )
    print(f"孤立点在池中占比 {pool_rare:.1%}；指标均在 L2 归一化后计算\n")
    header = (
        f"{'方法':12s} {'代表性↓':>9s} {'多样性↑':>9s}"
        f" {'稀有占比':>9s} {'组分布变异↓':>12s}"
    )
    print(header)
    print("-" * 66)
    for k in METHOD_ORDER:
        m = report["methods"][k]
        print(
            f"{k:12s} {m['representativeness']:9.4f} {m['diversity']:9.4f} "
            f"{m['rare_share']:9.1%} {m['group_cv']:12.3f}"
        )
    print()
    print("归一化前后选中集合重合度（random 恒为 100%；k-center 对距离微扰敏感）：")
    for k in METHOD_ORDER:
        print(f"  {k:12s} {report['l2_near_identity_overlap'][k]:.0%}")
    print()

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.3))
    for ax, k in zip(axes, METHOD_ORDER, strict=False):
        m = report["methods"][k]
        draw(
            ax,
            space,
            picked_prod[k],
            group,
            f"{METHOD_STYLE[k]['label']}\n"
            f"代表性 {m['representativeness']:.3f} · 多样性 {m['diversity']:.3f}"
            f" · 稀有 {m['rare_share']:.0%}",
        )
    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.92)
    fig.suptitle(
        "二维玩具检查：随机最贴近典型样本，k-center 铺得最开却被孤立点吸走，"
        "RDSS 落在两者之间",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=175, bbox_inches="tight", pad_inches=0.15)
    json_path = args.out.with_suffix(".json")
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"图已保存：{args.out.relative_to(REPO_ROOT)}")
    print(f"指标已保存：{json_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
