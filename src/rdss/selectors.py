"""未标注样本选择策略。

设计约束：选择函数只接收特征矩阵，拿不到标签。这样“选择阶段不读标签”由
函数签名保证，而不是靠口头约定。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def select_random(
    features: NDArray[np.float32], budget: int, seed: int = 0
) -> NDArray[np.int64]:
    """随机选择 baseline。"""
    _check_budget(features, budget)
    rng = np.random.default_rng(seed)
    picked = rng.choice(features.shape[0], size=budget, replace=False)
    return np.sort(picked).astype(np.int64)


def select_kcenter(
    features: NDArray[np.float32], budget: int, seed: int = 0
) -> NDArray[np.int64]:
    """k-center 贪心选择（最远点采样）。

    只追求覆盖度，不考虑类别与密度，因此容易选到重复样本。调用前应先对
    特征做标准化，否则距离会被量纲大的维度主导。

    特征完全重复时，重复行的最近距离恒为 0；用 ``available`` 掩码排除已选
    索引，保证返回的索引本身不重复（指导书第 4 步要求“输出索引无重复”）。
    """
    _check_budget(features, budget)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(features.shape[0]))
    chosen = [first]
    available = np.ones(features.shape[0], dtype=bool)
    available[first] = False
    min_distance = _squared_distance(features, features[first])

    for _ in range(budget - 1):
        candidates = np.where(available, min_distance, -np.inf)
        next_index = int(np.argmax(candidates))
        chosen.append(next_index)
        available[next_index] = False
        distance = _squared_distance(features, features[next_index])
        np.minimum(min_distance, distance, out=min_distance)

    return np.sort(np.asarray(chosen, dtype=np.int64))


def standardize(features: NDArray[np.float32]) -> NDArray[np.float32]:
    """按维度做 z-score，避免不同维度尺度差异影响距离。"""
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True) + 1e-6
    return ((features - mean) / std).astype(np.float32, copy=False)


def _check_budget(features: NDArray[np.float32], budget: int) -> None:
    if features.ndim != 2:
        raise ValueError(f"Expected 2D features, got shape={features.shape}")
    if budget <= 0:
        raise ValueError(f"Budget must be positive, got {budget}")
    if budget > features.shape[0]:
        raise ValueError(f"Budget {budget} exceeds pool size {features.shape[0]}")


def _squared_distance(
    features: NDArray[np.float32], vector: NDArray[np.float32]
) -> NDArray[np.float64]:
    difference = features - vector
    return np.einsum("ij,ij->i", difference, difference)
