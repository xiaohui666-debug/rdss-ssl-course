"""标签知情上界选择器（仅分析用）的单元测试。"""

import numpy as np
import pytest

from rdss.oracle import select_uniform_by_class


def _toy_labels(count_per_class: int = 500) -> np.ndarray:
    return np.repeat(np.arange(10, dtype=np.int64), count_per_class)


@pytest.mark.parametrize(("budget", "per_class"), [(250, 25), (40, 4)])
def test_uniform_by_class_covers_every_class_evenly(
    budget: int, per_class: int
) -> None:
    labels = _toy_labels()
    picked = select_uniform_by_class(labels, budget=budget, num_classes=10, seed=0)

    assert picked.size == budget
    assert np.unique(picked).size == budget
    assert np.bincount(labels[picked], minlength=10).tolist() == [per_class] * 10


def test_uniform_by_class_is_deterministic_given_seed() -> None:
    labels = _toy_labels()
    first = select_uniform_by_class(labels, budget=250, num_classes=10, seed=3)
    second = select_uniform_by_class(labels, budget=250, num_classes=10, seed=3)
    np.testing.assert_array_equal(first, second)


def test_uniform_by_class_depends_on_seed() -> None:
    labels = _toy_labels()
    first = select_uniform_by_class(labels, budget=250, num_classes=10, seed=0)
    second = select_uniform_by_class(labels, budget=250, num_classes=10, seed=1)
    assert not np.array_equal(first, second)


def test_uniform_by_class_rejects_indivisible_budget() -> None:
    labels = _toy_labels()
    with pytest.raises(ValueError, match="not divisible"):
        select_uniform_by_class(labels, budget=15, num_classes=10, seed=0)


def test_uniform_by_class_rejects_class_with_too_few_samples() -> None:
    labels = _toy_labels(count_per_class=3)
    with pytest.raises(ValueError, match="needs 4"):
        select_uniform_by_class(labels, budget=40, num_classes=10, seed=0)
