import numpy as np
import pytest

from unlearnbench.metrics import (
    aligned_proba,
    classification_metrics,
    mean_std,
    mean_total_variation,
    prediction_agreement,
)

LABELS = np.array([0, 1, 2])


def test_classification_metrics_hand_computed():
    y = np.array([0, 0, 1, 2])
    proba = np.array(
        [
            [0.8, 0.1, 0.1],  # pred 0, correct
            [0.2, 0.7, 0.1],  # pred 1, wrong
            [0.1, 0.8, 0.1],  # pred 1, correct
            [0.1, 0.1, 0.8],  # pred 2, correct
        ]
    )
    m = classification_metrics(y, proba, LABELS)
    assert m["n"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    # per-class F1: class0 P=1,R=0.5 -> 2/3; class1 P=0.5,R=1 -> 2/3; class2 -> 1
    assert m["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    expected_ll = -np.mean(np.log([0.8, 0.2, 0.8, 0.8]))
    assert m["log_loss"] == pytest.approx(expected_ll)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_log_loss_finite_with_zero_probability():
    y = np.array([2])
    proba = np.array([[0.5, 0.5, 0.0]])
    m = classification_metrics(y, proba, LABELS)
    assert np.isfinite(m["log_loss"]) and m["log_loss"] > 20


def test_macro_f1_ignores_labels_absent_from_subset():
    # Subset contains only class 2 and is predicted perfectly -> macro F1 must be 1, not 1/3.
    y = np.array([2, 2])
    proba = np.array([[0.1, 0.1, 0.8], [0.0, 0.2, 0.8]])
    assert classification_metrics(y, proba, LABELS)["macro_f1"] == 1.0


def test_macro_f1_label_set_independent_of_predictions():
    # Same subset (all class 0); model B mispredicts into class 2. Both must be averaged
    # over the same label set {0}: A -> F1=1, B -> recall 0.5, precision 1 -> F1=2/3.
    y = np.array([0, 0])
    a = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05]])
    b = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])
    assert classification_metrics(y, a, LABELS)["macro_f1"] == 1.0
    assert classification_metrics(y, b, LABELS)["macro_f1"] == pytest.approx(2 / 3)


def test_empty_set_rejected():
    with pytest.raises(ValueError):
        classification_metrics(np.array([], dtype=int), np.zeros((0, 3)), LABELS)


class _FakeModel:
    """Model that never saw class 1."""

    classes_ = np.array([0, 2])

    def predict_proba(self, X):
        return np.tile([0.3, 0.7], (len(X), 1))


def test_aligned_proba_inserts_missing_class():
    p = aligned_proba(_FakeModel(), np.zeros((2, 4)), LABELS)
    np.testing.assert_allclose(p, [[0.3, 0.0, 0.7], [0.3, 0.0, 0.7]])


def test_aligned_proba_rejects_unknown_class():
    with pytest.raises(ValueError):
        aligned_proba(_FakeModel(), np.zeros((1, 4)), np.array([0, 1]))


def test_agreement_and_total_variation():
    a = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    b = np.array([[0.0, 1.0], [0.5, 0.5], [0.0, 1.0]])
    assert prediction_agreement(a, b) == pytest.approx(2 / 3)  # argmax tie -> index 0 for both
    assert mean_total_variation(a, b) == pytest.approx((1.0 + 0.0 + 0.0) / 3)
    assert mean_total_variation(a, a) == 0.0


def test_mean_std():
    assert mean_std([1.0, 3.0]) == {"mean": 2.0, "std": pytest.approx(np.sqrt(2)), "n": 2}
    assert mean_std([5.0])["std"] == 0.0
