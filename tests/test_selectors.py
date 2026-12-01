import numpy as np
import pytest

from rdss.selectors import select_kcenter, select_random, select_rdss, standardize


def _toy_features(seed: int = 0, samples: int = 200, dims: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(samples, dims))


def _reference_rdss(
    features: np.ndarray, budget: int, gamma: float = 0.5
) -> np.ndarray:
    """官方 khsample 的小规模直译，用于对拍。

    来源：YanhuiAILab/RDSS（Apache-2.0），仅取核心迭代逻辑，不做性能优化。
    """
    data = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
    n = data.shape[0]
    distance = ((data[:, None, :] - data[None, :, :]) ** 2).sum(axis=-1)
    kernel = np.exp(-gamma * distance)
    mu = (kernel.sum(axis=0) - np.diag(kernel)) / n
    cumulative = np.zeros(n)
    available = np.ones(n, dtype=bool)
    alpha = 1.0 - 1.0 / np.sqrt(budget)
    selected = []

    for step in range(budget):
        score = np.where(available, cumulative - alpha * mu, np.inf)
        index = int(np.argmin(score))
        selected.append(index)
        available[index] = False
        if step == budget - 1:
            break
        coefficient = 1.0 / (step + 1)
        cumulative[available] = (
            (1.0 - coefficient) * cumulative[available]
            + coefficient * kernel[index][available]
        )

    return np.sort(np.asarray(selected))


def test_random_selection_returns_unique_indices() -> None:
    features = _toy_features()
    indices = select_random(features, budget=20, seed=0)
    assert indices.size == 20
    assert np.unique(indices).size == 20
    assert indices.min() >= 0
    assert indices.max() < features.shape[0]


def test_random_selection_is_deterministic() -> None:
    features = _toy_features()
    first = select_random(features, budget=20, seed=3)
    second = select_random(features, budget=20, seed=3)
    np.testing.assert_array_equal(first, second)


def test_kcenter_selection_returns_unique_indices() -> None:
    features = standardize(_toy_features())
    indices = select_kcenter(features, budget=20, seed=0)
    assert indices.size == 20
    assert np.unique(indices).size == 20


def test_kcenter_keeps_indices_unique_when_features_repeat() -> None:
    """重复特征会让最近距离恒为 0，索引仍不允许重复。"""
    base = np.random.default_rng(0).normal(size=(5, 4))
    features = np.repeat(base, 10, axis=0)
    indices = select_kcenter(features, budget=20, seed=0)

    assert indices.size == 20
    assert np.unique(indices).size == 20


def test_selection_rejects_budget_above_pool_size() -> None:
    features = _toy_features(samples=10)
    with pytest.raises(ValueError, match="exceeds pool size"):
        select_random(features, budget=11, seed=0)


def test_rdss_selection_returns_unique_indices() -> None:
    features = _toy_features()
    indices = select_rdss(features, budget=20)

    assert indices.size == 20
    assert np.unique(indices).size == 20
    assert indices.min() >= 0
    assert indices.max() < features.shape[0]


def test_rdss_matches_official_khsample_logic() -> None:
    features = _toy_features(seed=1, samples=120, dims=6)
    indices = select_rdss(features, budget=12)

    np.testing.assert_array_equal(indices, _reference_rdss(features, budget=12))
