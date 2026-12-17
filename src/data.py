"""Incarcarea datasetului LaRoSeDa si impartirea train / validation / test.

Sursa datelor
-------------
Cardul Hugging Face `universityofbucharest/laroseda` foloseste un "loading
script" care descarca doua fisiere JSON din repo-ul GitHub al autorilor
(ancatache/LaRoSeDa, folderul data_splitted/). Biblioteca `datasets` >= 4.0 nu
mai ruleaza astfel de scripturi, deci implicit descarcam EXACT aceleasi doua
fisiere direct de pe GitHub si le verificam suma SHA256 (din config.json).
Daca suma nu se potriveste, executia se opreste.

Etichete
--------
starRating 1 sau 2 -> eticheta 0 (negativ)
starRating 4 sau 5 -> eticheta 1 (pozitiv)
Nu exista recenzii cu 3 stele. Orice alt rating opreste executia.

Ce nu folosim ca feature
-----------------------
- starRating (este practic eticheta);
- index (in fisierele originale pozitivele au index 1-7500 si negativele
  7501-15000, deci indexul dezvaluie eticheta);
- title (nu este interzis, dar experimentul comun foloseste doar `content`).
"""
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ROOT, load_config

LABEL_NAMES = {0: "negativ", 1: "pozitiv"}
RATING_TO_LABEL = {1: 0, 2: 0, 4: 1, 5: 1}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw_files(config=None):
    """Descarca (o singura data) fisierele oficiale si verifica SHA256.

    Intoarce un dictionar {"train": Path, "test": Path}.
    """
    config = config or load_config()
    dcfg = config["data"]
    cache_dir = ROOT / dcfg["cache_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, info in dcfg["files"].items():
        path = cache_dir / info["name"]
        if not path.exists():
            url = dcfg["github_base_url"] + info["name"]
            print(f"Descarc {url} ...")
            urllib.request.urlretrieve(url, path)
        digest = _sha256(path)
        if digest != info["sha256"]:
            raise ValueError(
                f"SHA256 diferit pentru {path.name}: {digest}. Fisierul nu este cel "
                "verificat. Stergeti-l si descarcati din nou, sau investigati sursa."
            )
        paths[split] = path
    return paths


def _reviews_to_dataframe(reviews):
    df = pd.DataFrame(reviews)
    df["starRating"] = df["starRating"].astype(int)
    unknown = set(df["starRating"]) - set(RATING_TO_LABEL)
    if unknown:
        raise ValueError(f"Ratinguri neasteptate: {sorted(unknown)}")
    df["label"] = df["starRating"].map(RATING_TO_LABEL).astype(int)
    return df[["index", "title", "content", "starRating", "label"]]


def _load_from_github(config):
    paths = download_raw_files(config)
    frames = {}
    for split, path in paths.items():
        with open(path, encoding="utf-8") as f:
            frames[split] = _reviews_to_dataframe(json.load(f)["reviews"])
    return frames["train"], frames["test"]


def _load_from_hf(config):
    """Incercare optionala prin Hugging Face Datasets.

    Cu datasets >= 4.0 aceasta incercare esueaza ("Dataset scripts are no
    longer supported"), deoarece repo-ul HF foloseste un loading script.
    """
    from datasets import load_dataset  # import local: biblioteca e optionala

    ds = load_dataset(config["data"]["hf_dataset_id"])
    return (_reviews_to_dataframe(ds["train"].to_list()),
            _reviews_to_dataframe(ds["test"].to_list()))


def load_laroseda(config=None):
    """Intoarce (train_df, test_df) cu splitul oficial (12000 / 3000)."""
    config = config or load_config()
    source = config["data"]["source"]
    if source == "github":
        train_df, test_df = _load_from_github(config)
    elif source == "hf":
        train_df, test_df = _load_from_hf(config)
    else:
        raise ValueError(f"Sursa necunoscuta: {source}")
    return train_df, test_df


def make_splits(config=None):
    """Imparte train-ul oficial in train + validation (stratificat, seed fix).

    Test-ul oficial ramane neschimbat. Intoarce un dictionar cu trei DataFrame-uri:
    {"train": ..., "validation": ..., "test": ...}. Fiecare are coloanele
    index, title, content, starRating, label.
    """
    config = config or load_config()
    train_full, test_df = load_laroseda(config)
    train_df, val_df = train_test_split(
        train_full,
        test_size=config["data"]["validation_size"],
        stratify=train_full["label"],
        random_state=config["seed"],
    )
    return {
        "train": train_df.reset_index(drop=True),
        "validation": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def get_texts_and_labels(df, config=None):
    """Singurul loc unde alegem ce text intra in model (implicit `content`)."""
    config = config or load_config()
    field = config["data"]["text_field"]
    return df[field].tolist(), df["label"].to_numpy()


def sample_fixed_documents(df, n, seed):
    """Esantion mic, fix si echilibrat (n/2 pozitive, n/2 negative).

    Folosit in pilot: acelasi seed -> aceleasi documente pentru toate LLM-urile.
    """
    per_class = n // 2
    parts = [df[df["label"] == c].sample(per_class, random_state=seed) for c in (0, 1)]
    out = pd.concat(parts)
    return out.sample(frac=1.0, random_state=seed)  # amestecam ordinea


def dataset_report(splits):
    """Raport de verificare (dimensiuni, clase, duplicate)."""
    rows = []
    for name, df in splits.items():
        rows.append({
            "split": name,
            "n": len(df),
            "pozitive": int((df["label"] == 1).sum()),
            "negative": int((df["label"] == 0).sum()),
            "rating_counts": df["starRating"].value_counts().sort_index().to_dict(),
            "content_gol": int((df["content"].str.strip() == "").sum()),
            "content_duplicat_in_split": int(df["content"].duplicated().sum()),
        })
    report = pd.DataFrame(rows)
    train_texts = set(splits["train"]["content"]) | set(splits["validation"]["content"])
    overlap = int(np.sum([t in train_texts for t in splits["test"]["content"]]))
    print(f"Texte din test care apar identic si in train+validation: {overlap}")
    return report
