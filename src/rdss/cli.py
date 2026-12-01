"""命令行入口。

用法示例::

    python -m rdss.cli download-data --config configs/fixmatch_base.yaml
    python -m rdss.cli extract-features --config configs/random_m250.yaml
    python -m rdss.cli select --config configs/random_m250.yaml --seed 0
    python -m rdss.cli train --config configs/random_m250.yaml --seed 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rdss.config import ExperimentConfig, load_config
from rdss.data import load_cifar10, load_indices, save_indices
from rdss.selectors import select_kcenter, select_random, select_rdss, standardize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rdss", description="RDSS + FixMatch 课程复现"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download-data", help="下载并解压 CIFAR-10")
    download.add_argument("--config", type=Path, required=True)

    extract = subparsers.add_parser("extract-features", help="导出 CLIP 冻结特征")
    _add_common(extract)
    extract.add_argument("--batch-size", type=int, default=256)
    extract.add_argument("--device", default="cuda")
    extract.add_argument(
        "--l2",
        action="store_true",
        help="额外保存 L2 归一化版特征（文件名追加 _l2）",
    )
    extract.add_argument(
        "--clip-model",
        default="clip-vit-base-patch32",
        help="clip-vit-base-patch32 权重目录（官方默认 ./clip-vit-base-patch32）",
    )

    select = subparsers.add_parser("select", help="生成或校验选样索引")
    _add_common(select)

    train = subparsers.add_parser("train", help="运行 FixMatch 训练与测试")
    _add_common(train)
    train.add_argument(
        "--train-seed", type=int, default=None, help="训练种子，缺省取配置中的值"
    )
    train.add_argument("--device", default="cuda")

    return parser


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="实验配置路径")
    parser.add_argument(
        "--seed", type=int, default=None, help="选择种子，缺省取配置中的值"
    )


def _indices_path(config: ExperimentConfig, seed: int) -> Path:
    method = config.selection.method
    budget = config.selection.budget
    return config.indices_dir / f"{method}_m{budget}_seed{seed}.json"


def _download(config: ExperimentConfig) -> None:
    images, labels, test_images, test_labels = load_cifar10(config.data_root)
    print(f"train={images.shape} labels={labels.shape}")
    print(f"test={test_images.shape} labels={test_labels.shape}")


def _extract_features(
    config: ExperimentConfig,
    batch_size: int,
    device: str,
    clip_model: str,
    l2: bool = False,
) -> None:
    from rdss.features import extract_features, l2_normalize, save_features

    images, _, _, _ = load_cifar10(config.data_root)
    matrix = extract_features(
        images, batch_size=batch_size, device=device, model_dir=clip_model
    )
    output = config.selection.features
    if l2:
        matrix = l2_normalize(matrix)
        output = output.with_name(f"{output.stem}_l2{output.suffix}")
    save_features(output, matrix, model_dir=clip_model, l2_normalized=l2)
    print(f"features={matrix.shape} -> {output}")


def _select(config: ExperimentConfig, seed: int) -> None:
    method = config.selection.method
    budget = config.selection.budget
    output = _indices_path(config, seed)

    if method == "rdss":
        features = np.load(config.selection.features)
        started = time.perf_counter()
        indices = select_rdss(features, budget=budget)
        selection_seconds = round(time.perf_counter() - started, 4)
        save_indices(
            output,
            indices,
            extra={
                "method": method,
                "budget": budget,
                "seed": seed,
                "selection_seconds": selection_seconds,
            },
        )
    elif method in {"random", "kcenter"}:
        features = standardize(np.load(config.selection.features))
        selector = select_random if method == "random" else select_kcenter
        started = time.perf_counter()
        indices = selector(features, budget=budget, seed=seed)
        selection_seconds = round(time.perf_counter() - started, 4)
        save_indices(
            output,
            indices,
            extra={
                "method": method,
                "budget": budget,
                "seed": seed,
                "selection_seconds": selection_seconds,
            },
        )
    else:
        raise SystemExit(f"未知选择方法：{method}")

    if indices.size != budget:
        raise SystemExit(f"索引数量 {indices.size} 与预算 {budget} 不一致")
    print(f"{method} budget={budget} seed={seed} -> {output} ({indices.size} 条)")


def _train(
    config: ExperimentConfig, seed_select: int, seed_train: int, device: str
) -> None:
    from rdss.fixmatch import run_fixmatch

    indices_path = _indices_path(config, seed_select)
    if not indices_path.exists():
        raise SystemExit(f"缺少索引文件 {indices_path}，请先运行 select")

    payload = json.loads(indices_path.read_text(encoding="utf-8"))
    selection_seconds = payload.get("selection_seconds")
    labeled = load_indices(indices_path)
    images, labels, test_images, test_labels = load_cifar10(config.data_root)
    mask = np.ones(labels.size, dtype=bool)
    mask[labeled] = False
    unlabeled = np.flatnonzero(mask)

    started = time.time()
    metrics = run_fixmatch(
        images=images,
        labels=labels,
        labeled_indices=labeled,
        unlabeled_indices=unlabeled,
        test_images=test_images,
        test_labels=test_labels,
        config=config.train,
        seed=seed_train,
        device_name=device,
        num_classes=config.num_classes,
    )
    metrics["selection_seconds"] = selection_seconds
    metrics["train_seconds"] = round(time.time() - started, 1)
    _write_run(config, seed_select, seed_train, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def _write_run(
    config: ExperimentConfig,
    seed_select: int,
    seed_train: int,
    metrics: dict[str, float | None],
) -> None:
    run_dir = Path("results/runs") / f"{config.name}_sel{seed_select}_trn{seed_train}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": config.name,
        "seed_select": seed_select,
        "seed_train": seed_train,
        "git_commit": _git_commit(),
        "command": " ".join(sys.argv),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection": {
            "method": config.selection.method,
            "budget": config.selection.budget,
            "features": str(config.selection.features),
        },
        "train": asdict(config.train),
        "metrics": metrics,
    }
    target = run_dir / "metrics.json"
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"metrics -> {target}")


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    if args.command == "download-data":
        _download(config)
        return 0

    seed = config.seed_select if args.seed is None else args.seed
    if args.command == "extract-features":
        _extract_features(
            config, args.batch_size, args.device, args.clip_model, l2=args.l2
        )
    elif args.command == "select":
        _select(config, seed)
    elif args.command == "train":
        train_seed = config.seed_train if args.train_seed is None else args.train_seed
        _train(config, seed, train_seed, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
