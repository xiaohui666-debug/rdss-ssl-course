import numpy as np
import pytest

from rdss.metrics import accuracy, macro_f1


def test_accuracy_is_one_for_identical_labels() -> None:
    labels = np.array([0, 1, 1])
    assert accuracy(labels, labels) == pytest.approx(1.0)


def test_accuracy_rejects_different_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        accuracy(np.array([0, 1]), np.array([0]))


def test_macro_f1_is_one_for_perfect_predictions() -> None:
    labels = np.array([0, 1, 2, 2])
    assert macro_f1(labels, labels, num_classes=3) == pytest.approx(1.0)


def test_macro_f1_penalises_missing_class() -> None:
    labels = np.array([0, 0, 1, 1])
    predictions = np.array([0, 0, 0, 0])
    value = macro_f1(labels, predictions, num_classes=2)
    assert 0.0 < value < 1.0
