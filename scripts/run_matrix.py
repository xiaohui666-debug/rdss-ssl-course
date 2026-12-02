"""按 配置 x 种子 批量运行 select 与 train。

示例::

    python scripts/run_matrix.py --configs configs/random_m250.yaml \
        --configs configs/kcenter_m250.yaml --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="批量运行选样与训练")
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--skip-select",
        action="store_true",
        help="跳过选样，直接使用已验收的索引训练（索引已生成时必须加，避免重复计算）",
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=None,
        help="训练种子；缺省时使用配置中的 seed_train，只跑一组内层种子",
    )
    args = parser.parse_args()

    train_seeds: list[int | None] = (
        list(args.train_seeds) if args.train_seeds is not None else [None]
    )

    for config in args.configs:
        for seed in args.seeds:
            common = ["--config", str(config), "--seed", str(seed)]
            if not args.skip_select:
                print(f"[select] {config} seed={seed}")
                subprocess.run(
                    [sys.executable, "-m", "rdss.cli", "select", *common], check=True
                )
            for train_seed in train_seeds:
                command = [
                    sys.executable,
                    "-m",
                    "rdss.cli",
                    "train",
                    *common,
                    "--device",
                    args.device,
                ]
                if train_seed is not None:
                    command += ["--train-seed", str(train_seed)]
                print(f"[train] {config} select_seed={seed} train_seed={train_seed}")
                subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
