import numpy as np
import pytest

from rdss.diagnostics import (
    class_distribution,
    coverage,
    diagnose_selection,
    duplicate_feature_count,
    nearest_neighbor_distance,
)


def _two_clusters(samples_per_cluster: int = 20, dims: int = 4):
    rng = np.random.default_rng(0)
    left = rng.normal(loc=0.0, scale=0.1, size=(samples_per_cluster, dims))
    right = rng.normal(loc=10.0, scale=0.1, size=(samples_per_cluster, dims))
    features = np.vstack([left, right]).astype(np.float32)
    labels = np.array([0] * samples_per_cluster + [1] * samples_per_cluster)
    return features, labels


def test_class_distribution_counts_each_class() -> None:
    _, labels = _two_clusters()
    counts = class_distribution(labels, np.array([0, 1, 20, 21, 22]), num_classes=3)

    np.testing.assert_array_equal(counts, np.array([2, 3, 0]))


def test_class_distribution_rejects_out_of_range_label() -> None:
    labels = np.array([0, 5])
    with pytest.raises(ValueError, match="Labels must be in"):
        class_distribution(labels, np.array([0, 1]), num_classes=3)


def test_duplicate_feature_count_detects_repeated_rows() -> None:
    base = np.random.default_rng(1).normal(size=(4, 3))
    features = np.repeat(base, 2, axis=0).astype(np.float32)

    assert duplicate_feature_count(features, np.array([0, 1, 2, 3])) == 2
    assert duplicate_feature_count(features, np.array([0, 2, 4, 6])) == 0


def test_nearest_neighbor_distance_is_zero_for_identical_features() -> None:
    features = np.ones((4, 3), dtype=np.float32)
    stats = nearest_neighbor_distance(features, np.array([0, 1, 2]))

    assert stats["mean"] == pytest.approx(0.0)
    assert stats["max"] == pytest.approx(0.0)


def test_nearest_neighbor_distance_rejects_single_sample() -> None:
    features = np.zeros((3, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="At least 2"):
        nearest_neighbor_distance(features, np.array([0]))


def test_coverage_is_smaller_when_selection_spans_all_clusters() -> None:
    features, _ = _two_clusters()
    unselected = np.arange(2, 40)

    both = coverage(features, np.array([0, 20]), unselected)
    one_side = coverage(features, np.array([0, 1]), unselected)

    assert both["p90"] < one_side["p90"]


def test_diagnose_selection_reports_all_sections() -> None:
    features, labels = _two_clusters()
    selected = np.array([0, 1, 20, 21])
    unselected = np.setdiff1d(np.arange(labels.size), selected)

    report = diagnose_selection(features, labels, selected, unselected, num_classes=2)

    assert report["budget"] == 4
    assert report["class_counts"] == [2, 2]
    assert report["class_coverage"] == 2
    assert "selected_nn_distance" in report
    assert "pool_coverage" in report
