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


def confusion_matrix(
    labels: NDArray[np.int64], predictions: NDArray[np.int64], num_classes: int
) -> list[list[int]]:
    """混淆矩阵，行是真实类别、列是预测类别。"""
    labels, predictions = _check_pair(labels, predictions)
    if labels.min() < 0 or predictions.min() < 0:
        raise ValueError("labels and predictions must be non-negative")
    if labels.max() >= num_classes or predictions.max() >= num_classes:
        raise ValueError("labels and predictions must be smaller than num_classes")
    flat = np.bincount(
        labels * num_classes + predictions, minlength=num_classes * num_classes
    )
    return flat.reshape(num_classes, num_classes).astype(int).tolist()


def per_class_recall(
    labels: NDArray[np.int64], predictions: NDArray[np.int64], num_classes: int
) -> list[float | None]:
    """每类召回率；该类在标签中完全缺席时返回 ``None``（不是 0）。"""
    labels, predictions = _check_pair(labels, predictions)
    recalls: list[float | None] = []
    for label in range(num_classes):
        mask = labels == label
        support = int(mask.sum())
        recalls.append(
            None if support == 0 else float((predictions[mask] == label).mean())
        )
    return recalls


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
