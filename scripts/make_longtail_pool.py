"""构造 CIFAR-10 长尾训练池（「类别不平衡」拓展用）。

每个类按指数衰减保留 ``n_c = round(Nmax * rho^(-c/(C-1)))`` 张，固定随机种子
抽取子集，其余丢弃。产物写到 ``results_exp/longtail/pool.json``，格式与
``results/indices/*.json`` 相同（``count`` + ``indices``），可直接作为
``configs/*_lt_m250.yaml`` 里 ``pool`` 字段的候选池，选样与 FixMatch 的
无标注池都只在这个池内进行；测试集仍是原本平衡的 CIFAR-10 测试集。

用法（在仓库根目录）::

    python scripts/make_longtail_pool.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rdss.data import load_cifar10, save_indices
from rdss.pool import build_longtail_pool

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="构造 CIFAR-10 长尾训练池")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results_exp" / "longtail" / "pool.json"
    )
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--max-per-class", type=int, default=5000)
    parser.add_argument("--imbalance-ratio", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    _, labels, _, _ = load_cifar10(args.data_root)
    indices, counts = build_longtail_pool(
        labels,
        num_classes=args.num_classes,
        max_per_class=args.max_per_class,
        imbalance_ratio=args.imbalance_ratio,
        seed=args.seed,
    )
    extra = {
        "kind": "longtail_pool",
        "num_classes": args.num_classes,
        "imbalance_ratio": args.imbalance_ratio,
        "max_per_class": args.max_per_class,
        "seed": args.seed,
        "class_counts": counts,
    }
    save_indices(args.out, indices, extra=extra)
    print(f"class_counts={counts}")
    print(f"pool_size={indices.size} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
