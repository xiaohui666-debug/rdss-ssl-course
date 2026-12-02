"""证明选样接口拿不到标签，并且只依赖特征几何结构。"""

import inspect

import numpy as np

from rdss import selectors
from rdss.features import l2_normalize
from rdss.selectors import select_kcenter, select_random


def test_selectors_do_not_accept_labels() -> None:
    for name in ("select_random", "select_kcenter", "select_rdss"):
        parameters = inspect.signature(getattr(selectors, name)).parameters
        assert "labels" not in parameters
        assert "y" not in parameters


def test_random_selection_ignores_feature_values() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(120, 4))
    zeros = np.zeros_like(features)

    np.testing.assert_array_equal(
        select_random(features, budget=12, seed=5),
        select_random(zeros, budget=12, seed=5),
    )


def test_kcenter_selection_is_scale_invariant() -> None:
    rng = np.random.default_rng(0)
    features = l2_normalize(rng.normal(size=(150, 5)))

    plain = select_kcenter(features, budget=15, seed=7)
    scaled = select_kcenter(features * 3.0, budget=15, seed=7)

    np.testing.assert_array_equal(plain, scaled)
