"""Clasificatoarele baseline si lucrul direct cu ponderile unui model liniar.

Ce inseamna "parametrii" fiecarui model (interpretarea difera):
- LogisticRegression: z = w.x + b este log-odds pentru clasa 1;
  P(pozitiv | x) = sigmoid(z). Ponderile au interpretare probabilistica.
- LinearSVC: tot z = w.x + b, dar z este un scor de margine (hinge loss),
  nu un log-odds. Semnul conteaza, marimea nu este o probabilitate.
- SGDClassifier(loss="hinge"): un SVM liniar antrenat stochastic; acelasi tip
  de scor ca LinearSVC, dar rezultatul depinde de seed si de ordinea datelor.
- MultinomialNB: nu are un singur w. Are log P(cuvant | clasa) pentru fiecare
  clasa (feature_log_prob_) si log P(clasa). Diferenta dintre cele doua randuri
  seamana cu o pondere, dar provine din numarari, nu din optimizare.
- DummyClassifier: ignora complet textul; prezice clasa majoritara.

Logistic Regression este modelul central pentru experimentele cu ponderi.
"""
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import ARTIFACTS_DIR, load_config

CLASS_MAPPING = {0: "negativ", 1: "pozitiv"}


def build_baselines(config=None):
    """Intoarce un dictionar nume -> model neantrenat (aceleasi setari pentru toti)."""
    config = config or load_config()
    c = config["classifiers"]
    seed = config["seed"]
    return {
        "logistic_regression": LogisticRegression(random_state=seed, **c["logistic_regression"]),
        "linear_svm": LinearSVC(random_state=seed, **c["linear_svm"]),
        "multinomial_nb": MultinomialNB(**c["multinomial_nb"]),
        "sgd": SGDClassifier(random_state=seed, **c["sgd"]),
        "dummy": DummyClassifier(**c["dummy"]),
    }


def train_baselines(X_train, y_train, config=None):
    """Antreneaza toate modelele pe ACELEASI date. Intoarce dictionarul de modele."""
    models = build_baselines(config)
    for model in models.values():
        model.fit(X_train, y_train)
    return models


# ---------------------------------------------------------------------------
# Ponderi: export, calcul manual al predictiei, import din surse externe
# ---------------------------------------------------------------------------

def lr_weights(model):
    """Extrage (w, b) dintr-o LogisticRegression binara antrenata."""
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"Ma astept la clasele [0, 1], am gasit {model.classes_}")
    return model.coef_.ravel().copy(), float(model.intercept_[0])


def export_lr_weights(model, feature_names, vectorizer_config=None, out_dir=None, tag="100"):
    """Salveaza ponderile LR intr-un CSV si un JSON complet.

    CSV:  feature_index, feature, weight
    JSON: weights (lista indexata explicit), intercept, class_mapping,
          vectorizer_config, model_config
    """
    out_dir = out_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    w, b = lr_weights(model)
    if len(w) != len(feature_names):
        raise ValueError("Numarul de ponderi difera de numarul de feature-uri.")
    table = pd.DataFrame({"feature_index": np.arange(len(w)),
                          "feature": list(feature_names), "weight": w})
    table.to_csv(out_dir / f"lr_weights_{tag}.csv", index=False)
    payload = {
        "weights": [{"index": int(i), "feature": str(f), "weight": float(x)}
                    for i, f, x in zip(table.feature_index, table.feature, table.weight)],
        "intercept": b,
        "class_mapping": {str(k): v for k, v in CLASS_MAPPING.items()},
        "decision_rule": "z = sum_i w_i * x_i + intercept; prezice 1 (pozitiv) daca z > 0",
        "vectorizer_config": vectorizer_config,
        "model_config": {k: v for k, v in model.get_params().items()
                         if isinstance(v, (str, int, float, bool, type(None)))},
    }
    with open(out_dir / f"lr_weights_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return table


# Toleranta pentru compararea ponderilor reantrenate cu cele din artifacts/.
# Pe alt sistem de operare sau cu alta biblioteca BLAS, lbfgs (tol=1e-4) poate da
# diferente de ordinul 1e-6..1e-4; prompturile rotunjesc ponderile la 4 zecimale.
# Efectul maxim pe logit: |dz| <= ||dw||_2 * ||x||_2 + |db| <= sqrt(n) * 1e-3 + 1e-3
# (x are norma L2 1 sau 0), adica ~0.011 la 100 de feature-uri.
WEIGHT_ATOL = 1e-3


def load_common_weights(max_features=100, in_dir=None):
    """Ponderile comune originale (w, b) din artifacts/lr_weights_<k>.json.

    Clasificatorul de referinta, fara reantrenare: z = X @ w + b
    (vezi logits_from_weights).
    """
    in_dir = in_dir or ARTIFACTS_DIR
    with open(in_dir / f"lr_weights_{max_features}.json", encoding="utf-8") as f:
        payload = json.load(f)
    items = sorted(payload["weights"], key=lambda d: d["index"])
    if [d["index"] for d in items] != list(range(len(items))):
        raise ValueError("Indicii ponderilor salvate nu sunt 0..n-1.")
    return np.array([d["weight"] for d in items], dtype=float), float(payload["intercept"])


def check_weights_match(w_new, b_new, w_saved, b_saved, atol=WEIGHT_ATOL):
    """Verifica faptul ca ponderile reantrenate sunt (practic) cele comune.

    Intoarce diferenta maxima absoluta; ridica ValueError daca depaseste toleranta.
    """
    w_new, w_saved = np.asarray(w_new, float), np.asarray(w_saved, float)
    if w_new.shape != w_saved.shape:
        raise ValueError(f"Numar diferit de ponderi: {w_new.shape} vs {w_saved.shape} salvate.")
    diff = float(max(np.max(np.abs(w_new - w_saved)), abs(float(b_new) - float(b_saved))))
    if not np.isfinite(diff) or diff > atol:
        raise ValueError(
            f"Ponderile LR reantrenate difera de cele comune din artifacts/ (diferenta maxima "
            f"{diff:.2e} > toleranta {atol:.0e}). Experimentele nu mai sunt comparabile cu ale "
            "echipei. Instalati versiunile din requirements-lock.txt si rulati din nou; nu "
            "regenerati artifacts/. Vezi START_HERE.md, sectiunea 9.")
    return diff


def logits_from_weights(X, w, b):
    """z = X w + b pentru toate documentele (X poate fi sparse)."""
    w = np.asarray(w, dtype=float).ravel()
    if X.shape[1] != w.shape[0]:
        raise ValueError(f"X are {X.shape[1]} coloane, dar w are {w.shape[0]} valori.")
    return np.asarray(X @ w).ravel() + float(b)


def predict_from_weights(X, w, b):
    """Predictia unui clasificator liniar binar: 1 daca z > 0, altfel 0.

    Aceeasi regula ca LogisticRegression.predict din scikit-learn
    (care foloseste decision_function > 0).
    """
    return (logits_from_weights(X, w, b) > 0).astype(int)


def probabilities_from_weights(X, w, b):
    """P(pozitiv) = sigmoid(z). Are sens doar pentru Logistic Regression."""
    z = logits_from_weights(X, w, b)
    return 1.0 / (1.0 + np.exp(-z))


def contributions(x_row, w):
    """Contributia locala a fiecarui feature: w_i * x_i (vector de lungime d)."""
    if hasattr(x_row, "toarray"):
        x_row = x_row.toarray().ravel()
    return np.asarray(x_row, dtype=float).ravel() * np.asarray(w, dtype=float).ravel()


def check_lr_equivalence(model, X):
    """Verifica numeric ca predict_from_weights reproduce scikit-learn.

    Intoarce dictionar cu diferenta maxima a logitului si numarul de predictii diferite.
    """
    w, b = lr_weights(model)
    z_manual = logits_from_weights(X, w, b)
    z_sklearn = model.decision_function(X)
    pred_diff = int((predict_from_weights(X, w, b) != model.predict(X)).sum())
    return {"max_abs_logit_diff": float(np.max(np.abs(z_manual - z_sklearn))),
            "n_prediction_mismatches": pred_diff}


def parse_external_weights(payload, feature_names, check_names=True, require_intercept=True):
    """Valideaza ponderi venite din afara (LLM, fisier manual) si intoarce (w, b).

    Formatul asteptat (JSON indexat explicit, ordinea nu conteaza):
        {"weights": [{"index": 0, "feature": "bun", "weight": 1.2}, ...],
         "intercept": 0.1}

    Respinge (ValueError): lipsa cheilor, indici lipsa/duplicati/in afara
    intervalului, valori nenumerice sau infinite, si (daca check_names=True)
    nume de feature care nu corespund indexului.

    require_intercept=False: pentru repararea ponderilor, unde interceptul
    ramane cel original. Atunci b intors este None.
    """
    d = len(feature_names)
    if not isinstance(payload, dict) or "weights" not in payload:
        raise ValueError("Lipseste cheia 'weights'.")
    if require_intercept and "intercept" not in payload:
        raise ValueError("Lipseste cheia 'intercept'.")
    entries = payload["weights"]
    if not isinstance(entries, list):
        raise ValueError("'weights' trebuie sa fie o lista.")
    w = np.full(d, np.nan)
    seen = set()
    for e in entries:
        if not isinstance(e, dict) or "index" not in e or "weight" not in e:
            raise ValueError(f"Intrare invalida: {e!r}")
        idx = e["index"]
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < d:
            raise ValueError(f"Index invalid: {idx!r} (trebuie intreg intre 0 si {d - 1})")
        if idx in seen:
            raise ValueError(f"Index duplicat: {idx}")
        seen.add(idx)
        value = e["weight"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Pondere invalida la indexul {idx}: {value!r}")
        if check_names and "feature" in e and e["feature"] != feature_names[idx]:
            raise ValueError(
                f"Nealiniere la indexul {idx}: primit '{e['feature']}', "
                f"vocabularul are '{feature_names[idx]}'")
        w[idx] = float(value)
    missing = [i for i in range(d) if i not in seen]
    if missing:
        raise ValueError(f"Lipsesc {len(missing)} ponderi, de ex. indicii {missing[:5]}")
    if not require_intercept:
        return w, None
    b = payload["intercept"]
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not np.isfinite(b):
        raise ValueError(f"Intercept invalid: {b!r}")
    return w, float(b)


def weights_to_payload(w, b, feature_names):
    """Inversul lui parse_external_weights."""
    return {"weights": [{"index": i, "feature": str(f), "weight": float(x)}
                        for i, (f, x) in enumerate(zip(feature_names, w))],
            "intercept": float(b)}
