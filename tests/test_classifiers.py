import numpy as np
import pytest

from src.classifiers import (check_lr_equivalence, lr_weights, parse_external_weights,
                             predict_from_weights, weights_to_payload)


def test_manual_prediction_reproduces_sklearn(P):
    for split in ("train", "validation"):
        eq = check_lr_equivalence(P["models"]["logistic_regression"], P["X"][split])
        assert eq["n_prediction_mismatches"] == 0
        assert eq["max_abs_logit_diff"] < 1e-10


def test_exported_weights_are_aligned_with_vocabulary(P):
    import pandas as pd
    from src.config import ARTIFACTS_DIR
    table = pd.read_csv(ARTIFACTS_DIR / "lr_weights_100.csv", keep_default_na=False)
    w, _ = lr_weights(P["models"]["logistic_regression"])
    assert table["feature"].tolist() == list(P["feature_names"])
    assert np.allclose(table["weight"].to_numpy(), w)


NAMES = np.array(["bun", "nu", "rau"])


def test_roundtrip_payload():
    w, b = np.array([1.0, -2.0, 0.5]), 0.1
    w2, b2 = parse_external_weights(weights_to_payload(w, b, NAMES), NAMES)
    assert np.allclose(w, w2) and b == b2


def test_order_of_entries_does_not_matter():
    payload = {"weights": [{"index": 2, "weight": 3.0}, {"index": 0, "weight": 1.0},
                           {"index": 1, "weight": 2.0}], "intercept": 0}
    w, _ = parse_external_weights(payload, NAMES)
    assert w.tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("payload, message", [
    ({"weights": [{"index": 0, "weight": 1}, {"index": 1, "weight": 1}], "intercept": 0}, "Lipsesc"),
    ({"weights": [{"index": 0, "weight": 1}, {"index": 0, "weight": 1}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}], "intercept": 0}, "duplicat"),
    ({"weights": [{"index": 0, "weight": "mare"}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}], "intercept": 0}, "Pondere invalida"),
    ({"weights": [{"index": 0, "weight": float("nan")}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}], "intercept": 0}, "Pondere invalida"),
    ({"weights": [{"index": 0, "weight": True}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}], "intercept": 0}, "Pondere invalida"),
    ({"weights": [{"index": 0, "weight": 1}, {"index": 1, "weight": 1},
                  {"index": 3, "weight": 1}], "intercept": 0}, "Index invalid"),
    ({"weights": [{"index": 0, "feature": "nu", "weight": 1}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}], "intercept": 0}, "Nealiniere"),
    ({"weights": [{"index": 0, "weight": 1}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}]}, "intercept"),
    ({"weights": [{"index": 0, "weight": 1}, {"index": 1, "weight": 1},
                  {"index": 2, "weight": 1}], "intercept": "zero"}, "Intercept invalid"),
])
def test_invalid_weights_are_rejected(payload, message):
    with pytest.raises(ValueError, match=message):
        parse_external_weights(payload, NAMES)


def test_predict_from_weights_simple_case():
    X = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert predict_from_weights(X, [2.0, -2.0, 0.0], 0.0).tolist() == [1, 0]
    with pytest.raises(ValueError):
        predict_from_weights(X, [1.0, 2.0], 0.0)
