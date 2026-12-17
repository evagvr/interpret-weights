"""Construirea prompturilor din sabloanele din prompts/.

Sabloanele folosesc variabile de forma $nume (string.Template), ca acoladele
JSON din prompt sa nu trebuiasca escapate. Versiunea promptului se identifica
prin prompt_sha256, salvat de src/llm.py.

Nicio functie de aici nu primeste etichete de validation/test sau accuracy-ul
real: ce trebuie estimat nu intra in prompt.
"""
import math
from string import Template

import numpy as np

from src.classifiers import parse_external_weights
from src.config import PROMPTS_DIR
from src.representation import anonymized_names, nonzero_features

# Schemele asteptate in raspunsuri (folosite de llm.parse_response).
SCHEMAS = {
    "decision_reconstruction": {"logit": (int, float), "prediction": int,
                                "top_positive": list, "top_negative": list},
    "weight_generation": {"weights": list, "intercept": (int, float)},
    "accuracy_estimation": {"estimated_accuracy": (int, float), "reasoning": str},
    "tfidf_interpretation": {"sentiment": int, "confidence": (int, float),
                             "key_features": list, "explanation": str},
    "weight_repair": {"weights": list},
}

# Numarul maxim de indici ceruti in prompt.
MAX_LISTED = {"top_positive": 3, "top_negative": 3, "key_features": 5}


# ---------------------------------------------------------------------------
# Validare semantica (dupa ce JSON-ul are cheile si tipurile corecte)
# ---------------------------------------------------------------------------
# - raspuns invalid: nu respecta protocolul (NaN, index 999, prediction = 2...).
#   Se numara ca invalid si nu intra in metrici.
# - raspuns valid, dar gresit: de ex. un logit finit calculat gresit. Acesta
#   este un rezultat experimental si intra in metrici.

def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite_number(obj, key, errors, low=None, high=None):
    v = obj[key]
    if not _is_number(v) or not math.isfinite(v):
        errors.append(f"'{key}' nu este un numar finit: {v!r}")
    elif (low is not None and v < low) or (high is not None and v > high):
        errors.append(f"'{key}' = {v} este in afara intervalului [{low}, {high}]")


def _binary(obj, key, errors):
    v = obj[key]
    if isinstance(v, bool) or v not in (0, 1) or not isinstance(v, int):
        errors.append(f"'{key}' trebuie sa fie 0 sau 1, nu {v!r}")


def _index_list(obj, key, n_features, errors):
    """Lista de indici: intregi (nu bool), in [0, n_features), fara duplicate."""
    values = obj[key]
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < n_features:
            errors.append(f"'{key}' contine un index invalid: {v!r}")
            return set()
    if len(set(values)) != len(values):
        errors.append(f"'{key}' contine indici duplicati")
    if key in MAX_LISTED and len(values) > MAX_LISTED[key]:
        errors.append(f"'{key}' are {len(values)} indici, maximul cerut este {MAX_LISTED[key]}")
    return set(values)


def validate_semantics(task, obj, feature_names):
    """Lista de erori semantice pentru un raspuns deja corect ca tipuri (goala = valid).

    feature_names: vocabularul (real), folosit pentru numarul de feature-uri si,
    la ponderi, pentru verificarea alinierii index -> cuvant.
    """
    n_features = len(feature_names)
    errors = []
    if task == "decision_reconstruction":
        _finite_number(obj, "logit", errors)
        _binary(obj, "prediction", errors)
        pos = _index_list(obj, "top_positive", n_features, errors)
        neg = _index_list(obj, "top_negative", n_features, errors)
        if pos & neg:
            errors.append(f"indici atat in top_positive cat si in top_negative: {sorted(pos & neg)}")
    elif task == "tfidf_interpretation":
        _binary(obj, "sentiment", errors)
        _finite_number(obj, "confidence", errors, 0.0, 1.0)
        _index_list(obj, "key_features", n_features, errors)
    elif task == "accuracy_estimation":
        _finite_number(obj, "estimated_accuracy", errors, 0.0, 1.0)
    elif task in ("weight_generation", "weight_repair"):
        if len(obj["weights"]) != n_features:
            errors.append(f"'weights' are {len(obj['weights'])} intrari, trebuie {n_features}")
        else:
            try:
                parse_external_weights(obj, list(feature_names),
                                       require_intercept=(task == "weight_generation"))
            except ValueError as exc:
                errors.append(str(exc))
    else:
        raise ValueError(f"Sarcina necunoscuta: {task}")
    return errors


def load_template(name):
    return Template((PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8"))


def feature_names_for(feature_names, anonymize):
    """Numele reale sau anonimizate (f_000...). Indicii raman aceiasi."""
    return anonymized_names(len(feature_names)) if anonymize else np.asarray(feature_names)


def vector_table(x_row, names, decimals=4):
    rows = nonzero_features(x_row, names)
    if not rows:
        return "(none: no vocabulary word occurs in this document)"
    return "\n".join(f"{i} | {f} | {v:.{decimals}f}" for i, f, v in rows)


def weights_table(w, names, decimals=4):
    return "\n".join(f"{i} | {f} | {x:.{decimals}f}" for i, (f, x) in enumerate(zip(names, w)))


def vocab_table(names):
    return "\n".join(f"{i} | {f}" for i, f in enumerate(names))


def build_decision_reconstruction_prompt(x_row, w, b, feature_names, anonymize=False, decimals=4):
    names = feature_names_for(feature_names, anonymize)
    return load_template("decision_reconstruction").substitute(
        weights_table=weights_table(w, names, decimals),
        intercept=f"{b:.{decimals}f}",
        vector_table=vector_table(x_row, names, decimals))


def build_weight_generation_prompt(feature_names):
    """Conditia zero-shot: doar vocabularul si sarcina.

    Vocabularul a fost extras din datele de train (cele mai frecvente cuvinte),
    deci conditia nu este complet "fara date".
    """
    return load_template("weight_generation").substitute(
        n_features=len(feature_names), last_index=len(feature_names) - 1,
        vocab_table=vocab_table(feature_names))


def build_weight_repair_prompt(w_damaged, b, feature_names, decimals=4):
    """Repararea ponderilor: LLM-ul vede doar ponderile deteriorate si vocabularul.

    Nu primeste ponderile originale, indicii deteriorati, fractiunea sau
    performanta. Interceptul ramane cel original.
    """
    return load_template("weight_repair").substitute(
        n_features=len(feature_names), last_index=len(feature_names) - 1,
        intercept=f"{b:.{decimals}f}",
        weights_table=weights_table(w_damaged, feature_names, decimals))


def build_tfidf_interpretation_prompt(x_row, feature_names, anonymize=False):
    names = feature_names_for(feature_names, anonymize)
    note = ("Feature names have been replaced by anonymous identifiers (f_000, f_001, ...)."
            if anonymize else "Feature names are the actual words.")
    return load_template("tfidf_interpretation").substitute(
        vocab_note=note, vector_table=vector_table(x_row, names))


def build_accuracy_information(condition, w, b, feature_names, train_stats=None,
                               train_examples=None):
    """Textul cu informatiile date LLM-ului, pentru fiecare conditie.

    Conditii:
    - "weights_anonymized": ponderi + intercept, nume anonimizate
    - "weights_vocab":      ponderi + intercept + cuvinte
    - "weights_vocab_train_stats": + statistici calculate doar pe train
    - "weights_vocab_examples":    + cateva exemple etichetate din train
    """
    anonymize = condition == "weights_anonymized"
    names = feature_names_for(feature_names, anonymize)
    parts = [f"Weights (index | feature | weight):\n{weights_table(w, names)}",
             f"Intercept: {b:.4f}"]
    if condition == "weights_vocab_train_stats":
        if not train_stats:
            raise ValueError("Conditia cere train_stats.")
        parts.append("Training-set statistics:\n" +
                     "\n".join(f"- {k}: {v}" for k, v in train_stats.items()))
    if condition == "weights_vocab_examples":
        if not train_examples:
            raise ValueError("Conditia cere train_examples [(x_row, label), ...].")
        for j, (x_row, label) in enumerate(train_examples):
            parts.append(f"Training example {j + 1} (true label {label}), non-zero TF-IDF values:\n"
                         + vector_table(x_row, names))
    if condition not in {"weights_anonymized", "weights_vocab",
                         "weights_vocab_train_stats", "weights_vocab_examples"}:
        raise ValueError(f"Conditie necunoscuta: {condition}")
    return "\n\n".join(parts)


def build_accuracy_estimation_prompt(information):
    return load_template("accuracy_estimation").substitute(information=information)
