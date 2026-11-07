import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from intent_router.metrics import (
    confusion_matrix,
    evaluate_probs,
    expected_calibration_error,
    macro_f1,
    per_class_f1,
    softmax,
    top_confused_pairs,
)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_macro_f1_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 7, 400)
    p = np.where(rng.random(400) < 0.6, y, rng.integers(0, 7, 400))
    assert macro_f1(y, p, 7) == pytest.approx(f1_score(y, p, average="macro"), abs=1e-12)
    assert per_class_f1(y, p, 7) == pytest.approx(f1_score(y, p, average=None, labels=range(7)), abs=1e-12)


def test_macro_f1_counts_classes_that_are_only_predicted():
    # class 2 never appears in y_true but is predicted -> F1 0 that drags the macro average (sklearn rule)
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 2, 1, 1])
    assert macro_f1(y, p, 3) == pytest.approx(f1_score(y, p, average="macro"))


def test_softmax_rows_sum_to_one_and_temperature_flattens():
    z = np.array([[2.0, 1.0, 0.0], [10.0, -10.0, 0.0]])
    p1, p3 = softmax(z), softmax(z, temperature=3.0)
    np.testing.assert_allclose(p1.sum(1), 1.0)
    assert (p3.max(1) < p1.max(1)).all()
    assert (p1.argmax(1) == p3.argmax(1)).all()


def test_ece_zero_when_confidence_equals_accuracy():
    # 10 samples at confidence 0.8, of which exactly 8 are correct -> perfectly calibrated
    probs = np.tile([0.8, 0.2], (10, 1))
    y = np.array([0] * 8 + [1] * 2)
    assert expected_calibration_error(probs, y) == pytest.approx(0.0, abs=1e-12)


def test_ece_overconfident_by_hand():
    # all predictions at confidence 0.9 but only half correct -> ECE = |0.5 - 0.9| = 0.4
    probs = np.tile([0.9, 0.1], (4, 1))
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(probs, y) == pytest.approx(0.4)


def test_confusion_and_top_pairs():
    y = np.array([0, 0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0, 2])
    cm = confusion_matrix(y, p, 3)
    assert cm[0, 1] == 2 and cm[1, 0] == 1 and cm.sum() == 6
    pairs = top_confused_pairs(y, p, ["a", "b", "c"], k=5)
    assert pairs[0] == {"true": "a", "predicted": "b", "count": 2}
    assert len(pairs) == 2  # zero-count pairs are not reported


def test_evaluate_probs_bundle():
    probs = softmax(np.array([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0]]))
    y = np.array([0, 1, 1])
    m = evaluate_probs(probs, y, ["x", "y"])
    assert m["accuracy"] == pytest.approx(accuracy_score(y, probs.argmax(1)))
    assert set(m["per_class_f1"]) == {"x", "y"}
    assert m["n"] == 3 and 0 <= m["ece"] <= 1
