"""评估指标。

标签与预测都使用一维整数数组，方向约定：越大越好。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def accuracy(labels: NDArray[np.int64], predictions: NDArray[np.int64]) -> float:
    """Top-1 准确率。"""
    labels, predictions = _check_pair(labels, predictions)
    return float(np.mean(labels == predictions))


def macro_f1(
    labels: NDArray[np.int64], predictions: NDArray[np.int64], num_classes: int
) -> float:
    """宏平均 F1，缺失类别按 0 计（与 sklearn 的 zero_division=0 一致）。"""
    labels, predictions = _check_pair(labels, predictions)
    scores = []
    for label in range(num_classes):
        true_positive = np.sum((predictions == label) & (labels == label))
        false_positive = np.sum((predictions == label) & (labels != label))
        false_negative = np.sum((predictions != label) & (labels == label))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def _check_pair(
    labels: NDArray[np.int64], predictions: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.shape != predictions.shape:
        raise ValueError("labels and predictions must have the same length")
    if labels.size == 0:
        raise ValueError("labels must not be empty")
    return labels, predictions
