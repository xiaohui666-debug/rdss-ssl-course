"""选样质量诊断：类分布、最近邻距离与覆盖度。

指导书项目 3 第 7 步要求：分析所选样本的类分布、最近邻距离、覆盖度，
标签只允许用于实验后的诊断。本模块因此在“标签已揭示”之后运行，
``selectors`` 中的选样函数仍然只接收特征，拿不到标签。

用法::

    from rdss.diagnostics import diagnose_selection

    report = diagnose_selection(
        features, labels, selected_indices, unselected_indices, num_classes=10
    )
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def class_distribution(
    labels: NDArray[np.int64],
    indices: NDArray[np.int64],
    num_classes: int = 10,
) -> NDArray[np.int64]:
    """返回每个类被选中的样本数，长度固定为 ``num_classes``。"""
    selected = np.asarray(labels)[np.asarray(indices)]
    if selected.size:
        if selected.min() < 0 or selected.max() >= num_classes:
            raise ValueError(
                f"Labels must be in [0, {num_classes}), got "
                f"[{selected.min()}, {selected.max()}]"
            )
    return np.bincount(selected, minlength=num_classes).astype(np.int64)


def duplicate_feature_count(
    features: NDArray[np.float32], indices: NDArray[np.int64]
) -> int:
    """统计被选样本中“特征完全相同的多余副本”个数（每组保留 1 个）。"""
    selected = np.asarray(features, dtype=np.float64)[np.asarray(indices)]
    unique_rows, counts = np.unique(selected, axis=0, return_counts=True)
    return int(counts.sum() - unique_rows.shape[0])


def nearest_neighbor_distance(
    features: NDArray[np.float32], indices: NDArray[np.int64]
) -> dict[str, float]:
    """被选样本到“其余被选样本”的最近邻欧氏距离分布。

    只追求代表性的方法容易选到彼此很近的样本，这组统计用于识别
    “代表性退化成扎堆”的情况。
    """
    selected = np.asarray(features, dtype=np.float32)[np.asarray(indices)]
    if selected.shape[0] < 2:
        raise ValueError("At least 2 selected samples are required")

    squared = _squared_distance(selected, selected)
    np.fill_diagonal(squared, np.inf)
    nearest = np.sqrt(squared.min(axis=1))
    return _summarize(nearest)


def coverage(
    features: NDArray[np.float32],
    selected_indices: NDArray[np.int64],
    unselected_indices: NDArray[np.int64],
    block_size: int = 2048,
) -> dict[str, float]:
    """未标注池到最近被选样本的距离分布；数值越小说明覆盖越好。

    分块计算，避免 ``(n_unselected, m)`` 的完整距离矩阵占满内存。
    """
    features = np.asarray(features, dtype=np.float32)
    selected = features[np.asarray(selected_indices)]
    unselected = np.asarray(unselected_indices)
    if unselected.size == 0:
        raise ValueError("Unselected indices must not be empty")
    if selected.shape[0] == 0:
        raise ValueError("Selected indices must not be empty")

    distances = []
    for start in range(0, unselected.size, block_size):
        chunk = features[unselected[start : start + block_size]]
        best = np.full(chunk.shape[0], np.inf, dtype=np.float32)
        for offset in range(0, selected.shape[0], 256):
            squared = _squared_distance(chunk, selected[offset : offset + 256])
            np.minimum(best, squared.min(axis=1), out=best)
        distances.append(np.sqrt(best))
    return _summarize(np.concatenate(distances))


def diagnose_selection(
    features: NDArray[np.float32],
    labels: NDArray[np.int64],
    selected_indices: NDArray[np.int64],
    unselected_indices: NDArray[np.int64] | None = None,
    num_classes: int = 10,
) -> dict[str, object]:
    """汇总一次选样的诊断报告，可直接写进实验记录。"""
    selected = np.asarray(selected_indices, dtype=np.int64)
    counts = class_distribution(labels, selected, num_classes)
    report: dict[str, object] = {
        "budget": int(selected.size),
        "class_counts": counts.tolist(),
        "class_coverage": int(np.count_nonzero(counts)),
        "duplicate_feature_copies": duplicate_feature_count(features, selected),
        "selected_nn_distance": nearest_neighbor_distance(features, selected),
    }
    if unselected_indices is not None:
        report["pool_coverage"] = coverage(features, selected, unselected_indices)
    return report


def _squared_distance(
    left: NDArray[np.floating], right: NDArray[np.floating]
) -> NDArray[np.float32]:
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    left_norm = np.einsum("ij,ij->i", left, left)
    right_norm = np.einsum("ij,ij->i", right, right)
    squared = left_norm[:, None] + right_norm[None, :] - 2.0 * (left @ right.T)
    return np.maximum(squared, 0.0)


def _summarize(values: NDArray[np.floating]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
