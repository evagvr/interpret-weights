import numpy as np
import pytest

from src.evaluation import (accuracy_estimation_error, classification_metrics,
                            contribution_sign_accuracy, corrupt_weights,
                            performance_change, prediction_agreement)


def test_metrics_on_hand_example():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert np.isclose(m["macro_f1"], (2 / 3 + 0.8) / 2)


def test_agreement_and_estimation_error():
    assert prediction_agreement([1, 0, 1, 1], [1, 1, 1, 1]) == 0.75
    assert np.isclose(accuracy_estimation_error(0.9, 0.82), 0.08)
    with pytest.raises(ValueError):
        accuracy_estimation_error(82, 0.82)  # procente in loc de fractie


def test_corruption_is_reproducible():
    w = np.arange(1, 101, dtype=float)
    a, ia = corrupt_weights(w, 0.2, seed=7)
    b, ib = corrupt_weights(w, 0.2, seed=7)
    c, ic = corrupt_weights(w, 0.2, seed=8)
    assert np.array_equal(ia, ib) and np.array_equal(a, b)
    assert len(ia) == 20 and not np.array_equal(ia, ic)
    assert (a[ia] < 0).all() and (np.delete(a, ia) > 0).all()
    assert np.array_equal(w, np.arange(1, 101, dtype=float))  # originalul nu se modifica


def test_sign_accuracy():
    contrib = {0: 0.5, 3: -0.2}
    assert contribution_sign_accuracy(contrib, {0: 1, 3: -1}) == 1.0
    assert contribution_sign_accuracy(contrib, {0: -1, 5: 1}) == 0.0


def test_full_sign_flip_hurts_real_classifier(P):
    w, b = P["lr_w"], P["lr_b"]
    X, y = P["X"]["validation"], P["y"]["validation"]
    w_bad, _ = corrupt_weights(w, 1.0, seed=0)
    change = performance_change(X, y, w, b, w_bad, b)
    assert change["accuracy_after"] < change["accuracy_before"]
