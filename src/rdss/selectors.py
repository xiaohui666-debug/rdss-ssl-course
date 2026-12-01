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


def select_rdss(
    features: NDArray[np.float32],
    budget: int,
    gamma: float = 0.5,
    alpha: float | None = None,
    block_size: int = 2048,
) -> NDArray[np.int64]:
    """RDSS 的 GKHR 选样，分块实现以对齐官方 ``khsample``。

    官方实现（Apache-2.0）会一次性构造 ``(N, N)`` 高斯核矩阵，50000 个样本时
    约 20 GB，超出容器内存。这里分块累加 ``mu``，每轮只计算被选样本与剩余
    样本的核值，峰值内存约 ``block_size * N * 4`` 字节。

    与官方脚本的差异：官方直接使用未归一化的 CLIP ``pooler_output``，本实现
    先做 L2 归一化，避免 ``exp(-0.5 * d^2)`` 下溢导致选样静默退化。
    """
    _check_budget(features, budget)
    data = _l2_normalize(np.asarray(features, dtype=np.float32))
    n = data.shape[0]
    if alpha is None:
        alpha = 1.0 - 1.0 / np.sqrt(budget)

    mu = _kernel_mean(data, gamma=gamma, block_size=block_size)
    cumulative = np.zeros(n, dtype=np.float64)
    available = np.ones(n, dtype=bool)
    selected: list[int] = []

    for step in range(budget):
        score = np.where(available, cumulative - alpha * mu, np.inf)
        index = int(np.argmin(score))
        selected.append(index)
        available[index] = False
        if step == budget - 1:
            break
        coefficient = 1.0 / (step + 1)
        kernel_row = _gaussian_kernel(data[index : index + 1], data, gamma)[0]
        cumulative[available] = (
            (1.0 - coefficient) * cumulative[available]
            + coefficient * kernel_row[available]
        )

    return np.sort(np.asarray(selected, dtype=np.int64))


def _l2_normalize(features: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-12
    return (features / norms).astype(np.float32, copy=False)


def _gaussian_kernel(
    left: NDArray[np.float32], right: NDArray[np.float32], gamma: float
) -> NDArray[np.float32]:
    """高斯核 ``exp(-gamma * ||a - b||^2)``，返回 (len(left), len(right))。"""
    squared = (
        np.sum(left * left, axis=1)[:, None]
        + np.sum(right * right, axis=1)[None, :]
        - 2.0 * (left @ right.T)
    )
    return np.exp(-gamma * np.maximum(squared, 0.0)).astype(np.float32)


def _kernel_mean(
    data: NDArray[np.float32], gamma: float, block_size: int
) -> NDArray[np.float64]:
    """``mu_j = (1/N) * sum_{i != j} k(x_i, x_j)``，分块累加避免 N×N 矩阵。"""
    n = data.shape[0]
    total = np.zeros(n, dtype=np.float64)
    for start in range(0, n, block_size):
        block = data[start : start + block_size]
        kernel_block = _gaussian_kernel(block, data, gamma)
        local = np.arange(kernel_block.shape[0])
        kernel_block[local, start + local] = 0.0
        total += kernel_block.sum(axis=0, dtype=np.float64)
    return total / n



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
