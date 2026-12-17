"""Metrici comune, deteriorarea controlata a ponderilor si salvarea rezultatelor.

Doua obiective de evaluare diferite:
1. Fata de eticheta reala (y_true): cat de bine clasifica un model sau un LLM
   sentimentul (accuracy, macro F1).
2. Fata de predictia clasificatorului (y_clf): cat de fidel reproduce un LLM
   decizia modelului (prediction agreement, eroare de logit), indiferent daca
   modelul avea dreptate.
"""
import json
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.classifiers import logits_from_weights, predict_from_weights
from src.config import ROOT, RESULTS_DIR


# --- Obiectivul 1: fata de eticheta reala ----------------------------------

def classification_metrics(y_true, y_pred):
    """accuracy, macro F1 si matricea de confuzie (randuri = adevar, coloane = predictie)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def evaluate_model(model, X, y):
    """Evalueaza un model scikit-learn antrenat."""
    return classification_metrics(y, model.predict(X))


def evaluate_weights(X, y, w, b):
    """Evalueaza un clasificator liniar dat doar prin ponderi (w, b)."""
    return classification_metrics(y, predict_from_weights(X, w, b))


def compare_models(models, X, y, split_name):
    """Tabel cu metricile tuturor modelelor pe acelasi split."""
    rows = []
    for name, model in models.items():
        m = evaluate_model(model, X, y)
        rows.append({"model": name, "split": split_name, "accuracy": m["accuracy"],
                     "macro_f1": m["macro_f1"], "confusion_matrix": m["confusion_matrix"]})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)


# --- Obiectivul 2: fata de predictia clasificatorului -----------------------

def prediction_agreement(pred_a, pred_b):
    """Fractiunea de documente pe care doua surse dau aceeasi predictie."""
    pred_a, pred_b = np.asarray(pred_a), np.asarray(pred_b)
    if pred_a.shape != pred_b.shape:
        raise ValueError("Vectori de lungimi diferite.")
    return float(np.mean(pred_a == pred_b))


def accuracy_estimation_error(estimated, real):
    """Eroarea absoluta |acc_estimat - acc_real| (ambele in [0, 1])."""
    for v in (estimated, real):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Accuracy trebuie sa fie intre 0 si 1, am primit {v}")
    return float(abs(estimated - real))


def logit_reconstruction_error(z_true, z_estimated):
    """Eroare medie absoluta intre logitul real si cel estimat."""
    z_true, z_estimated = np.asarray(z_true, float), np.asarray(z_estimated, float)
    return float(np.mean(np.abs(z_true - z_estimated)))


def contribution_sign_accuracy(true_contrib, claimed_signs):
    """Cat de des semnul declarat (+1 / -1) al unei contributii este corect.

    true_contrib: dict {feature_index: w_i * x_i}
    claimed_signs: dict {feature_index: +1 sau -1}, doar pentru indicii mentionati.
    Indicii mentionati care nu exista in true_contrib (contributie 0) sunt gresiti.
    """
    if not claimed_signs:
        return float("nan")
    correct = sum(1 for i, s in claimed_signs.items()
                  if np.sign(true_contrib.get(i, 0.0)) == s)
    return correct / len(claimed_signs)


def topk_reference(true_contrib, k, sign):
    """Contributiile dominante reale de un anumit semn, pentru top-k overlap.

    Reguli:
    - se iau doar contributiile nenule cu semnul cerut (sign=+1 sau -1);
      contributiile zero nu sunt niciodata "dominante";
    - se sorteaza dupa valoarea absoluta; k_eff = min(k, cate contributii exista);
    - egalitati la granita: toti indicii egali (in valoare absoluta) cu a k_eff-a
      contributie sunt acceptati (setul de referinta poate avea > k_eff indici).
    Intoarce (set_de_referinta, k_eff).
    """
    vals = [(i, c) for i, c in true_contrib.items() if c * sign > 0]
    if not vals:
        return set(), 0
    vals.sort(key=lambda t: -abs(t[1]))
    k_eff = min(k, len(vals))
    threshold = abs(vals[k_eff - 1][1])
    return {i for i, c in vals if abs(c) >= threshold - 1e-12}, k_eff


def topk_overlap(true_contrib, claimed, k, sign):
    """Cati dintre indicii declarati de LLM sunt printre cele k contributii dominante reale.

    - scor = (indici declarati care sunt in referinta) / k_eff, intre 0 si 1;
    - daca LLM-ul da mai putini indici decat k_eff, lipsurile conteaza ca ratari;
    - se iau in calcul doar primii k indici declarati;
    - daca documentul nu are nicio contributie de acel semn (k_eff = 0), scorul
      este NaN (nedefinit) si se raporteaza separat, nu ca 0 sau 1.
    Diferit de contribution_sign_accuracy: un indice cu semn corect, dar mic,
    are semnul corect si totusi nu este o contributie dominanta.
    """
    reference, k_eff = topk_reference(true_contrib, k, sign)
    if k_eff == 0:
        return float("nan")
    hits = len(set(list(claimed)[:k]) & reference)
    return min(hits, k_eff) / k_eff


def repair_metrics(w_original, w_damaged, w_repaired, damaged_idx):
    """Cat de aproape de original sunt ponderile reparate (separat de performanta).

    Recuperarea performantei != recuperarea ponderilor originale: un LLM poate
    obtine accuracy bun cu ponderi destul de diferite de cele originale.
    """
    w_original, w_damaged, w_repaired = (np.asarray(a, float) for a in (w_original, w_damaged, w_repaired))
    damaged = np.zeros(len(w_original), bool)
    damaged[np.asarray(damaged_idx, int)] = True
    sign_restored = np.sign(w_repaired) == np.sign(w_original)
    changed = ~np.isclose(w_repaired, w_damaged)
    return {
        "n_damaged": int(damaged.sum()),
        "damaged_sign_restored": int((sign_restored & damaged).sum()),
        "intact_weights_changed": int((changed & ~damaged).sum()),
        "intact_sign_broken": int((~sign_restored & ~damaged).sum()),
        "mean_abs_diff_to_original_before": float(np.mean(np.abs(w_damaged - w_original))),
        "mean_abs_diff_to_original_after": float(np.mean(np.abs(w_repaired - w_original))),
    }


def make_lr_variants(w, b, seed=42):
    """Patru variante ale aceluiasi clasificator LR, cu performante diferite.

    Toate pastreaza vocabularul si interceptul; difera doar printr-o
    interventie controlata (inversarea semnului unei fractiuni de ponderi).
    Numele neutre (V1..V4) si ordinea amestecata ascund nivelul de corupere;
    descrierea reala ramane doar local, pentru evaluare.
    """
    recipes = [("original", 0.0, 0), ("sign_flip_10pct_seed1", 0.10, 1),
               ("sign_flip_25pct_seed2", 0.25, 2), ("sign_flip_50pct_seed1", 0.50, 1)]
    order = np.random.default_rng(seed).permutation(len(recipes))
    variants = []
    for position, r in enumerate(order):
        name, fraction, s = recipes[r]
        w_v, idx = corrupt_weights(w, fraction, seed=s) if fraction > 0 else (np.asarray(w, float).copy(), np.array([], int))
        variants.append({"variant_id": f"V{position + 1}", "hidden_description": name,
                         "w": w_v, "b": float(b), "damaged_idx": idx})
    return variants


def performance_change(X, y, w_before, b_before, w_after, b_after):
    """Accuracy / macro F1 inainte si dupa o modificare a ponderilor."""
    before = evaluate_weights(X, y, w_before, b_before)
    after = evaluate_weights(X, y, w_after, b_after)
    return {
        "accuracy_before": before["accuracy"], "accuracy_after": after["accuracy"],
        "delta_accuracy": after["accuracy"] - before["accuracy"],
        "macro_f1_before": before["macro_f1"], "macro_f1_after": after["macro_f1"],
        "prediction_agreement": prediction_agreement(
            predict_from_weights(X, w_before, b_before), predict_from_weights(X, w_after, b_after)),
        "mean_abs_logit_change": logit_reconstruction_error(
            logits_from_weights(X, w_before, b_before), logits_from_weights(X, w_after, b_after)),
    }


# --- Deteriorare controlata a ponderilor -----------------------------------

def corrupt_weights(w, fraction, seed, mode="sign_flip"):
    """Deterioreaza reproductibil o fractiune din ponderi.

    mode="sign_flip": w_i -> -w_i ; mode="zero": w_i -> 0.
    Acelasi (fraction, seed) -> aceiasi indici. Intoarce (w_nou, indici_sortati).
    """
    w = np.asarray(w, dtype=float)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction trebuie sa fie intre 0 si 1")
    k = int(round(fraction * len(w)))
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(w), size=k, replace=False))
    w_new = w.copy()
    if mode == "sign_flip":
        w_new[idx] = -w_new[idx]
    elif mode == "zero":
        w_new[idx] = 0.0
    else:
        raise ValueError(f"Mod necunoscut: {mode}")
    return w_new, idx


# --- Salvarea rezultatelor -------------------------------------------------

def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def save_result(record, name, subdir=""):
    """Adauga un rezultat (dict) ca o linie JSON in results/<subdir>/<name>.jsonl.

    Adauga automat timestamp-ul si commit-ul git. Un rezultat identic deja salvat
    nu se adauga a doua oara. Chei uzuale in record: experiment, member, model_id,
    condition, seed, split si source ("run" | "illustrative" | "manual_llm" | "api_llm").
    """
    out_dir = RESULTS_DIR / subdir if subdir else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    record = dict(record)
    record.setdefault("timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    record.setdefault("git_commit", _git_commit())
    path = out_dir / f"{name}.jsonl"
    line = json.dumps(record, ensure_ascii=False, default=_to_builtin)
    # Un rezultat identic (ignorand timestamp si git_commit) nu se scrie a doua oara.
    meta = ("timestamp", "git_commit")
    new = {k: v for k, v in json.loads(line).items() if k not in meta}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for old in f:
                if old.strip() and {k: v for k, v in json.loads(old).items() if k not in meta} == new:
                    return path
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return path


def load_results(name, subdir=""):
    """Citeste un fisier .jsonl de rezultate intr-un DataFrame."""
    path = (RESULTS_DIR / subdir if subdir else RESULTS_DIR) / f"{name}.jsonl"
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def load_all_results():
    """Toate fisierele results/<subfolder>/*.jsonl intr-un singur tabel.

    Coloana "file" spune de unde vine fiecare rand. Nu filtreaza nimic: randurile
    cu source = "illustrative" se exclud separat.
    """
    frames = []
    for path in sorted(RESULTS_DIR.glob("*/*.jsonl")):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if rows:
            frames.append(pd.DataFrame(rows).assign(file=str(path.relative_to(RESULTS_DIR))))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _to_builtin(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Nu pot salva tipul {type(obj)}")
