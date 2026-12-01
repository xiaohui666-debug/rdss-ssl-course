import numpy as np
import pytest

from rdss.selectors import select_kcenter, select_random, standardize


def _toy_features(seed: int = 0, samples: int = 200, dims: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(samples, dims))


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
