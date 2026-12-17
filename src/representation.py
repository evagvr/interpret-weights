"""Reprezentarea TF-IDF comuna.

Vectorizatorul se ajusteaza (fit) doar pe train; validation si test sunt doar
transformate. Vocabularul comun este salvat in artifacts/.

Fisiere salvate (pentru max_features=100 -> sufixul "_100"):
- artifacts/vocabulary_100.csv : feature_index, feature, idf (in ordinea coloanelor)
- artifacts/vectorizer_config_100.json : parametrii vectorizatorului
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import ARTIFACTS_DIR, load_config


def build_vectorizer(config=None, max_features=None):
    """Creeaza (fara sa antreneze) un TfidfVectorizer din config.json."""
    config = config or load_config()
    t = config["tfidf"]
    return TfidfVectorizer(
        max_features=max_features or t["max_features"],
        ngram_range=tuple(t["ngram_range"]),
        lowercase=t["lowercase"],
        strip_accents=t["strip_accents"],  # None = diacriticele raman
        stop_words=t["stop_words"],        # None = "nu", "foarte" etc. raman
        token_pattern=t["token_pattern"],
        sublinear_tf=t["sublinear_tf"],
        norm=t["norm"],
    )


def fit_tfidf(train_texts, config=None, max_features=None):
    """Ajusteaza TF-IDF pe textele de train. Intoarce (vectorizer, X_train)."""
    vectorizer = build_vectorizer(config, max_features)
    X_train = vectorizer.fit_transform(train_texts)
    return vectorizer, X_train


def vocabulary_table(vectorizer):
    """Tabel feature_index -> feature -> idf, in ordinea coloanelor din X."""
    names = vectorizer.get_feature_names_out()
    return pd.DataFrame({
        "feature_index": np.arange(len(names)),
        "feature": names,
        "idf": vectorizer.idf_,
    })


def vectorizer_config(vectorizer):
    """Parametrii vectorizatorului, intr-o forma care se poate salva in JSON."""
    params = {key: (list(v) if isinstance(v, tuple) else v)
              for key, v in vectorizer.get_params().items()
              if isinstance(v, (str, int, float, bool, tuple, type(None)))}
    params["n_features_actual"] = len(vectorizer.get_feature_names_out())
    params["fitted_on"] = "train (fara validation si test)"
    return params


def save_vectorizer_artifacts(vectorizer, out_dir=None):
    """Salveaza vocabularul (cu IDF) si configuratia vectorizatorului."""
    out_dir = out_dir or ARTIFACTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    k = len(vectorizer.get_feature_names_out())
    vocab_path = out_dir / f"vocabulary_{k}.csv"
    vocabulary_table(vectorizer).to_csv(vocab_path, index=False)
    with open(out_dir / f"vectorizer_config_{k}.json", "w", encoding="utf-8") as f:
        json.dump(vectorizer_config(vectorizer), f, indent=2, ensure_ascii=False)
    return vocab_path


def load_vocabulary(max_features=100, in_dir=None):
    """Citeste vocabularul salvat. Intoarce DataFrame (feature_index, feature, idf)."""
    in_dir = in_dir or ARTIFACTS_DIR
    vocab = pd.read_csv(in_dir / f"vocabulary_{max_features}.csv", keep_default_na=False)
    if not (vocab["feature_index"].to_numpy() == np.arange(len(vocab))).all():
        raise ValueError("Vocabularul salvat nu are indici 0..d-1 in ordine.")
    return vocab


def check_vocabulary_matches(vectorizer, vocab_df):
    """Verifica faptul ca un vectorizator si un vocabular salvat sunt identice."""
    names = list(vectorizer.get_feature_names_out())
    if names != vocab_df["feature"].tolist():
        raise ValueError("Vocabularul vectorizatorului difera de cel salvat.")
    if not np.allclose(vectorizer.idf_, vocab_df["idf"].to_numpy()):
        raise ValueError("Valorile IDF difera de cele salvate.")
    return True


def nonzero_features(x_row, feature_names):
    """Lista (index, cuvant, valoare) pentru valorile nenule ale unui vector.

    x_row poate fi un rand dintr-o matrice sparse (1 x d) sau un vector numpy.
    Ordinea este dupa indexul feature-ului (nu dupa valoare).
    """
    if hasattr(x_row, "toarray"):
        x_row = x_row.toarray().ravel()
    x_row = np.asarray(x_row).ravel()
    idx = np.flatnonzero(x_row)
    return [(int(i), str(feature_names[i]), float(x_row[i])) for i in idx]


def anonymized_names(n_features):
    """Nume neutre pentru conditia 'vocabular anonimizat': f_000, f_001, ...

    Maparea ramane coerenta: f_007 inseamna mereu coloana 7.
    """
    width = max(3, len(str(n_features - 1)))
    return np.array([f"f_{i:0{width}d}" for i in range(n_features)])
