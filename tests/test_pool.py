"""无标注池构造：``full`` 必须与选样无关，``complement`` 必须排除已标注样本。"""

import numpy as np
import pytest

from rdss.cli import _unlabeled_pool
from rdss.config import TrainConfig, load_config

BAD_CONFIG = """
name: t
seed_select: 0
seed_train: 0
num_classes: 10
selection:
  method: random
  budget: 10
  features: f.npy
train:
  unlabeled_pool: everything
"""


def test_full_pool_is_identical_across_selections() -> None:
    left = np.array([1, 5, 9], dtype=np.int64)
    right = np.array([2, 7, 11], dtype=np.int64)

    pool_left = _unlabeled_pool(20, left, "full")
    pool_right = _unlabeled_pool(20, right, "full")

    np.testing.assert_array_equal(pool_left, pool_right)
    assert pool_left.size == 20


def test_complement_pool_excludes_labeled_samples() -> None:
    labeled = np.array([1, 5, 9], dtype=np.int64)
    pool = _unlabeled_pool(20, labeled, "complement")

    assert pool.size == 17
    assert not set(labeled.tolist()) & set(pool.tolist())


def test_default_pool_mode_is_full() -> None:
    assert TrainConfig().unlabeled_pool == "full"


def test_unknown_pool_mode_is_rejected(tmp_path) -> None:
    path = tmp_path / "base.yaml"
    path.write_text(BAD_CONFIG.lstrip(), encoding="utf-8")

    with pytest.raises(ValueError, match="unlabeled_pool"):
        load_config(path)
