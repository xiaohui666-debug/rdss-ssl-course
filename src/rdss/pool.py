"""自定义候选池（长尾训练池）的构造工具。

「类别不平衡」拓展用：把 CIFAR-10 训练集按指数衰减裁成每个类数量不等的长尾池，
再在池内做选样与 FixMatch；测试集仍用原本平衡的 CIFAR-10 测试集。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def longtail_counts(
    num_classes: int, max_per_class: int, imbalance_ratio: float
) -> list[int]:
    """返回每个类的样本数：按类号递减，首类最多，末类最少，末/首 = 1/rho。"""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if imbalance_ratio < 1:
        raise ValueError(f"imbalance_ratio must be >= 1, got {imbalance_ratio}")
    decay = imbalance_ratio ** (-1.0 / (num_classes - 1))
    counts = [int(round(max_per_class * decay**index)) for index in range(num_classes)]
    return [max(1, count) for count in counts]


def build_longtail_pool(
    labels: NDArray[np.int64],
    num_classes: int,
    max_per_class: int,
    imbalance_ratio: float,
    seed: int,
) -> tuple[NDArray[np.int64], list[int]]:
    """按 ``longtail_counts`` 从每个类无放回抽样，返回 (排序后的索引, 每类数量)。"""
    counts = longtail_counts(num_classes, max_per_class, imbalance_ratio)
    rng = np.random.default_rng(seed)
    picked: list[NDArray[np.int64]] = []
    for cls, count in enumerate(counts):
        members = np.flatnonzero(labels == cls)
        if members.size < count:
            raise ValueError(
                f"Class {cls} has only {members.size} samples, need {count}"
            )
        if count == members.size:
            picked.append(members)
        else:
            picked.append(rng.choice(members, size=count, replace=False))
    return np.sort(np.concatenate(picked)).astype(np.int64), counts
