"""长尾候选池与池内无标注池的单元测试。"""

import numpy as np
import pytest

from rdss.cli import _indices_path, _unlabeled_pool
from rdss.config import load_config
from rdss.pool import build_longtail_pool, longtail_counts

POOL_CONFIG = """
name: t
seed_select: 0
seed_train: 0
num_classes: 10
pool: results_exp/longtail/pool.json
selection:
  method: random
  budget: 10
  features: f.npy
"""

PLAIN_CONFIG = """
name: random_m250
seed_select: 0
seed_train: 0
num_classes: 10
selection:
  method: random
  budget: 250
  features: f.npy
"""

POOLED_CONFIG = """
name: random_lt_m250
seed_select: 0
seed_train: 0
num_classes: 10
pool: results_exp/longtail/pool.json
selection:
  method: random
  budget: 250
  features: f.npy
"""


def test_longtail_counts_decays_from_head_to_tail() -> None:
    counts = longtail_counts(num_classes=10, max_per_class=5000, imbalance_ratio=100)

    assert counts[0] == 5000
    assert counts[-1] == 50
    assert counts == sorted(counts, reverse=True)
    assert all(count >= 1 for count in counts)


def test_build_longtail_pool_has_requested_class_counts() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 5000)
    indices, counts = build_longtail_pool(
        labels, num_classes=10, max_per_class=5000, imbalance_ratio=100, seed=0
    )

    assert indices.size == sum(counts)
    assert np.unique(indices).size == indices.size
    assert np.bincount(labels[indices], minlength=10).tolist() == counts


def test_build_longtail_pool_is_deterministic_given_seed() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 5000)
    first, _ = build_longtail_pool(labels, 10, 5000, 100, seed=0)
    second, _ = build_longtail_pool(labels, 10, 5000, 100, seed=0)

    np.testing.assert_array_equal(first, second)


def test_build_longtail_pool_rejects_more_than_available() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 10)
    with pytest.raises(ValueError, match="only 10 samples"):
        build_longtail_pool(labels, 10, 5000, 100, seed=0)


def test_pool_config_is_loaded(tmp_path) -> None:
    path = tmp_path / "base.yaml"
    path.write_text(POOL_CONFIG.lstrip(), encoding="utf-8")

    config = load_config(path)
    assert config.pool is not None
    assert config.pool.as_posix() == "results_exp/longtail/pool.json"


def test_pool_config_gets_its_own_indices_file(tmp_path) -> None:
    plain_path = tmp_path / "plain.yaml"
    plain_path.write_text(PLAIN_CONFIG.lstrip(), encoding="utf-8")
    pooled_path = tmp_path / "pooled.yaml"
    pooled_path.write_text(POOLED_CONFIG.lstrip(), encoding="utf-8")

    plain = load_config(plain_path)
    pooled = load_config(pooled_path)

    assert _indices_path(plain, 0).name == "random_m250_seed0.json"
    assert _indices_path(pooled, 0).name == "random_lt_m250_seed0.json"


def test_unlabeled_pool_uses_custom_pool() -> None:
    pool = np.array([2, 4, 6, 8], dtype=np.int64)
    labeled = np.array([4], dtype=np.int64)

    np.testing.assert_array_equal(_unlabeled_pool(10, labeled, "full", pool), pool)
    np.testing.assert_array_equal(
        _unlabeled_pool(10, labeled, "complement", pool),
        np.array([2, 6, 8], dtype=np.int64),
    )
