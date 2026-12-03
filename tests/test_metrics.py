import numpy as np
import pytest

from rdss.metrics import accuracy, confusion_matrix, macro_f1, per_class_recall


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


def test_confusion_matrix_counts_rows_as_truth() -> None:
    labels = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])
    matrix = confusion_matrix(labels, predictions, num_classes=2)

    assert matrix == [[1, 1], [0, 2]]
    assert sum(sum(row) for row in matrix) == labels.size


def test_confusion_matrix_rejects_out_of_range_labels() -> None:
    with pytest.raises(ValueError, match="smaller than num_classes"):
        confusion_matrix(np.array([0, 3]), np.array([0, 1]), num_classes=2)


def test_per_class_recall_marks_absent_class_as_none() -> None:
    labels = np.array([0, 0, 1, 1])
    predictions = np.array([0, 0, 1, 0])
    recalls = per_class_recall(labels, predictions, num_classes=3)

    assert recalls[0] == pytest.approx(1.0)
    assert recalls[1] == pytest.approx(0.5)
    assert recalls[2] is None
