"""小规模试跑，用于测真实 step 时间，不写 results/runs。

示例::

    python scripts/smoke_test.py --config configs/random_m1000.yaml --steps 200 --mu 7
    python scripts/smoke_test.py --config configs/random_m1000.yaml --mu 1 \\
        --num-workers 0

只做一件事：在真实数据、真实主干、真实增强下跑 N 步，报告单步耗时，
以便在开跑 18 组全矩阵之前确定配方（mu 与 num_workers）。
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rdss.config import load_config
from rdss.data import load_cifar10, load_indices
from rdss.fixmatch import run_fixmatch

FULL_STEPS = 32768


def main() -> int:
    parser = argparse.ArgumentParser(description="FixMatch 小规模试跑测速")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="选择种子，用于定位索引")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--mu", type=int, default=None, help="覆盖配置中的 mu")
    parser.add_argument(
        "--num-workers", type=int, default=None, help="覆盖配置中的 num_workers"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    indices_path = (
        config.indices_dir
        / f"{config.selection.method}_m{config.selection.budget}_seed{args.seed}.json"
    )
    if not indices_path.exists():
        raise SystemExit(f"缺少索引文件 {indices_path}，请先运行 select")

    labeled = load_indices(indices_path)
    images, labels, test_images, test_labels = load_cifar10(config.data_root)
    mask = np.ones(labels.size, dtype=bool)
    mask[labeled] = False
    unlabeled = np.flatnonzero(mask)

    train = replace(
        config.train,
        steps=args.steps,
        mu=config.train.mu if args.mu is None else args.mu,
        num_workers=(
            config.train.num_workers if args.num_workers is None else args.num_workers
        ),
    )

    print(
        f"config={config.name} 索引={indices_path.name} labeled={labeled.size} "
        f"unlabeled={unlabeled.size}"
    )
    print(
        f"steps={train.steps} mu={train.mu} "
        f"unlabeled_batch={train.batch_size * train.mu} "
        f"num_workers={train.num_workers} device={args.device}"
    )

    started = time.perf_counter()
    metrics = run_fixmatch(
        images=images,
        labels=labels,
        labeled_indices=labeled,
        unlabeled_indices=unlabeled,
        test_images=test_images,
        test_labels=test_labels,
        config=train,
        seed=config.seed_train,
        device_name=args.device,
        num_classes=config.num_classes,
    )
    elapsed = time.perf_counter() - started

    per_step = elapsed / train.steps
    print()
    print(f"总耗时 {elapsed:.1f}s（含测试集评估约 1-2s 与首步 cuDNN 预热）")
    print(f"单步约 {per_step * 1000:.1f} ms")
    print(f"按此推算 {FULL_STEPS} 步：{per_step * FULL_STEPS / 60:.1f} 分钟/组")
    print(f"18 组串行：{per_step * FULL_STEPS * 18 / 3600:.1f} 小时")
    print(
        f"试跑指标（{train.steps} 步，仅用于确认流程能通，不代表最终性能）：{metrics}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
