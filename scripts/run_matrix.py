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
    args = parser.parse_args()

    for config in args.configs:
        for seed in args.seeds:
            common = ["--config", str(config), "--seed", str(seed)]
            print(f"[select] {config} seed={seed}")
            subprocess.run(
                [sys.executable, "-m", "rdss.cli", "select", *common], check=True
            )
            print(f"[train] {config} seed={seed}")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rdss.cli",
                    "train",
                    *common,
                    "--device",
                    args.device,
                ],
                check=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
