"""实验配置加载。

配置文件支持 ``defaults`` 字段继承一个基础配置，避免同一组超参数在多个
文件里出现不同版本（单一事实来源）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SelectionConfig:
    """选样阶段配置。"""

    method: str = "random"
    budget: int = 250
    features: Path = Path("data/features/cifar10_clip_vit_b32.npy")
    l2: bool = False
    # RDSS 的 α（代表性项权重）。None 表示沿用论文默认 1 - 1/√m；
    # 显式取值用于 α 消融（论文 Table 4：α=0 去掉代表性项、α=1 去掉多样性项）。
    alpha: float | None = None


@dataclass(frozen=True)
class TrainConfig:
    """FixMatch 训练配置。"""

    steps: int = 32768
    batch_size: int = 64
    lr: float = 0.03
    weight_decay: float = 5e-4
    tau: float = 0.95
    lambda_u: float = 1.0
    mu: int = 1
    num_workers: int = 3
    eval_interval: int = 1024
    unlabeled_pool: str = "full"


@dataclass(frozen=True)
class ExperimentConfig:
    """一次实验的完整配置。"""

    name: str
    data_root: Path
    seed_select: int
    seed_train: int
    num_classes: int
    selection: SelectionConfig
    train: TrainConfig
    indices_dir: Path = Path("results/indices")
    # 候选池文件（长尾等自定义池）。None 表示完整的 CIFAR-10 训练集 0..49999。
    pool: Path | None = None


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _reject_unknown(section: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} config keys: {sorted(unknown)}")


def load_config(path: Path) -> ExperimentConfig:
    """读取 YAML 配置，解析继承关系并返回强类型配置对象。"""
    path = Path(path)
    raw = _read_yaml(path)
    base_name = raw.pop("defaults", None)
    if base_name is not None:
        raw = _merge(_read_yaml(path.parent / str(base_name)), raw)

    selection = raw.get("selection", {})
    train = raw.get("train", {})
    if not isinstance(selection, dict) or not isinstance(train, dict):
        raise ValueError(f"Invalid config sections in {path}")

    _reject_unknown(selection, set(SelectionConfig.__dataclass_fields__), "selection")
    _reject_unknown(train, set(TrainConfig.__dataclass_fields__), "train")

    selection = dict(selection)
    if "features" in selection:
        selection["features"] = Path(selection["features"])

    sequence_keys = ("seed_select", "seed_train", "num_classes")
    missing = [key for key in ("name", *sequence_keys) if key not in raw]
    if missing:
        raise ValueError(f"Missing required config keys in {path}: {missing}")

    train_config = TrainConfig(**train)
    if train_config.unlabeled_pool not in {"full", "complement"}:
        raise ValueError(
            f"{path}: unlabeled_pool 只能是 'full' 或 'complement'，"
            f"当前为 {train_config.unlabeled_pool!r}"
        )

    selection_config = SelectionConfig(**selection)
    alpha = selection_config.alpha
    if alpha is not None:
        if selection_config.method != "rdss":
            raise ValueError(
                f"{path}: selection.alpha 只对 method=rdss 生效，"
                f"当前 method={selection_config.method!r}"
            )
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                f"{path}: selection.alpha 必须落在 [0, 1]（论文 Table 4 的扫描区间），"
                f"当前为 {alpha!r}"
            )

    return ExperimentConfig(
        name=str(raw["name"]),
        data_root=Path(raw.get("data_root", "data/raw")),
        seed_select=int(raw["seed_select"]),
        seed_train=int(raw["seed_train"]),
        num_classes=int(raw["num_classes"]),
        selection=selection_config,
        train=train_config,
        indices_dir=Path(raw.get("indices_dir", "results/indices")),
        pool=Path(raw["pool"]) if raw.get("pool") else None,
    )
