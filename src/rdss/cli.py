"""命令行入口。

用法示例::

    python -m rdss.cli download-data --config configs/fixmatch_base.yaml
    python -m rdss.cli extract-features --config configs/random_m250.yaml
    python -m rdss.cli select --config configs/random_m250.yaml --seed 0
    python -m rdss.cli train --config configs/random_m250.yaml --seed 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rdss.config import ExperimentConfig, load_config
from rdss.data import load_cifar10, load_indices, save_indices
from rdss.oracle import select_uniform_by_class
from rdss.selectors import select_kcenter, select_random, select_rdss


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
    train.add_argument(
        "--save-model",
        action="store_true",
        help="训练结束后保存 state_dict 到 run 目录的 model.pt（默认不保存）",
    )
    train.add_argument(
        "--detailed-eval",
        action="store_true",
        help="最终评估额外输出混淆矩阵与每类召回率（默认只输出 acc / macro F1）",
    )
    train.add_argument(
        "--save-preds",
        action="store_true",
        help="把测试集逐样本预测保存为 run 目录的 predictions.npy（默认不保存）",
    )

    return parser


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="实验配置路径")
    parser.add_argument(
        "--seed", type=int, default=None, help="选择种子，缺省取配置中的值"
    )


def _indices_path(config: ExperimentConfig, seed: int) -> Path:
    method = config.selection.method
    budget = config.selection.budget
    # α 消融的索引必须与默认 α 分开存放，否则同名文件会被覆盖。
    alpha = config.selection.alpha
    suffix = "" if alpha is None else f"_a{alpha:g}".replace(".", "p")
    if config.pool is not None:
        # 自定义候选池（长尾）与主矩阵同方法同预算，必须用实验名区分，
        # 否则会覆盖 results/indices/ 下主矩阵的索引。
        return config.indices_dir / f"{config.name}_seed{seed}{suffix}.json"
    return config.indices_dir / f"{method}_m{budget}_seed{seed}{suffix}.json"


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_pool(config: ExperimentConfig) -> NDArray[np.int64] | None:
    """读取自定义候选池；未配置时返回 None（即完整的 CIFAR-10 训练集）。"""
    if config.pool is None:
        return None
    if not config.pool.exists():
        raise SystemExit(f"缺少候选池文件 {config.pool}")
    return load_indices(config.pool)


def _select(config: ExperimentConfig, seed: int) -> None:
    method = config.selection.method
    budget = config.selection.budget
    output = _indices_path(config, seed)

    features_path = config.selection.features
    if config.selection.l2:
        features_path = features_path.with_name(
            f"{features_path.stem}_l2{features_path.suffix}"
        )
    if not features_path.exists():
        raise SystemExit(f"缺少特征文件 {features_path}，请先运行 extract-features")

    # 三种方法统一消费 L2 归一化特征，保证选样几何一致；l2: true 时
    # 特征文件本身已归一化，不再重复处理。
    raw = np.load(features_path)
    if config.selection.l2:
        features = raw
    else:
        from rdss.features import l2_normalize

        features = l2_normalize(raw)

    # 长尾等自定义候选池：只在 pool 的行里选，选完映射回原始行号。
    pool = _load_pool(config)
    if pool is not None:
        features = features[pool]

    started = time.perf_counter()
    effective_alpha: float | None = None
    if method == "rdss":
        effective_alpha = config.selection.alpha
        if effective_alpha is None:
            effective_alpha = 1.0 - 1.0 / np.sqrt(budget)
        indices = select_rdss(features, budget=budget, alpha=effective_alpha)
    elif method in {"random", "kcenter"}:
        selector = select_random if method == "random" else select_kcenter
        indices = selector(features, budget=budget, seed=seed)
    elif method == "oracle_uniform":
        # 唯一会读标签的分支：仅分析用的类别均衡上界（见 rdss.oracle）。
        _, labels, _, _ = load_cifar10(config.data_root)
        labels_for_selection = labels if pool is None else labels[pool]
        indices = select_uniform_by_class(
            labels_for_selection,
            budget=budget,
            num_classes=config.num_classes,
            seed=seed,
        )
    else:
        raise SystemExit(f"未知选择方法：{method}")
    selection_seconds = round(time.perf_counter() - started, 4)
    if pool is not None:
        indices = np.sort(pool[indices])

    extra = {
        "method": method,
        "budget": budget,
        "seed": seed,
        "seed_used": method != "rdss",
        "selection_seconds": selection_seconds,
        "features": str(features_path),
        "features_sha256": _sha256(features_path),
        "l2_normalized": True,
        "git_commit": _git_commit(),
    }
    if pool is not None:
        extra.update(
            {
                "pool": str(config.pool),
                "pool_size": int(pool.size),
                "pool_sha256": _sha256(config.pool),
            }
        )
    if method == "rdss":
        extra.update(
            {
                "gamma": 0.5,
                "alpha": round(float(effective_alpha), 6),
                "alpha_is_default": config.selection.alpha is None,
                "block_size": 2048,
            }
        )
    if method == "oracle_uniform":
        extra.update({"label_aware": True, "oracle_rule": "per-class uniform"})
    save_indices(output, indices, extra=extra)

    if indices.size != budget:
        raise SystemExit(f"索引数量 {indices.size} 与预算 {budget} 不一致")
    print(f"{method} budget={budget} seed={seed} -> {output} ({indices.size} 条)")


def _run_dir(config: ExperimentConfig, seed_select: int, seed_train: int) -> Path:
    return Path("results/runs") / f"{config.name}_sel{seed_select}_trn{seed_train}"


def _train(
    config: ExperimentConfig,
    seed_select: int,
    seed_train: int,
    device: str,
    save_model: bool = False,
    save_preds: bool = False,
    detailed_eval: bool = False,
) -> None:
    from rdss.fixmatch import run_fixmatch

    indices_path = _indices_path(config, seed_select)
    if not indices_path.exists():
        raise SystemExit(f"缺少索引文件 {indices_path}，请先运行 select")

    payload = json.loads(indices_path.read_text(encoding="utf-8"))
    selection_seconds = payload.get("selection_seconds")
    labeled = load_indices(indices_path)
    images, labels, test_images, test_labels = load_cifar10(config.data_root)
    unlabeled = _unlabeled_pool(
        labels.size, labeled, config.train.unlabeled_pool, _load_pool(config)
    )

    model_path = None
    if save_model:
        model_path = _run_dir(config, seed_select, seed_train) / "model.pt"
    preds_path = None
    if save_preds:
        preds_path = _run_dir(config, seed_select, seed_train) / "predictions.npy"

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
        save_model_path=model_path,
        save_preds_path=preds_path,
        detailed_eval=detailed_eval,
    )
    metrics["selection_seconds"] = selection_seconds
    metrics["train_seconds"] = round(time.time() - started, 1)
    _write_run(config, seed_select, seed_train, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def _unlabeled_pool(
    total: int,
    labeled: NDArray[np.int64],
    mode: str,
    pool: NDArray[np.int64] | None = None,
) -> NDArray[np.int64]:
    """构造无标注池。

    ``full`` 与 FixMatch 官方实现一致——无标注池就是完整训练集，已标注样本
    仍留在池中，因此所有选样方法共享**完全相同**的池（指导书「相同未标注池」
    的字面要求）。``complement`` 是 USB 系列实现的补集口径，池 = 全集减去
    各自选中的样本，会随选样方法变化。

    传入 ``pool`` 时把「全集」换成这个自定义候选池（如长尾池），``full``
    即整个候选池，``complement`` 为候选池去掉已标注样本。
    """
    if mode == "full":
        if pool is None:
            return np.arange(total, dtype=np.int64)
        return pool.copy()
    mask = np.zeros(total, dtype=bool)
    mask[np.arange(total) if pool is None else pool] = True
    mask[labeled] = False
    return np.flatnonzero(mask)


def _write_run(
    config: ExperimentConfig,
    seed_select: int,
    seed_train: int,
    metrics: dict[str, Any],
) -> None:
    run_dir = _run_dir(config, seed_select, seed_train)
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
    if config.pool is not None:
        payload["pool"] = str(config.pool)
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
        _train(
            config,
            seed,
            train_seed,
            args.device,
            save_model=args.save_model,
            save_preds=args.save_preds,
            detailed_eval=args.detailed_eval,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
