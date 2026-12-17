"""Pipeline-ul comun: date -> TF-IDF -> clasificatoare -> artefacte.

Rulare din terminal (din folderul proiectului):
    python -m src.pipeline                  # max_features din config (100)
    python -m src.pipeline --max-features 500

In notebook-uri:
    from src.pipeline import prepare_all
    P = prepare_all()
    P["X"]["validation"], P["y"]["validation"], P["models"]["logistic_regression"], ...

Test set-ul nu este evaluat aici; evaluarea pe test se face separat, cu --final-test.
"""
import argparse

import numpy as np

from src.classifiers import (check_lr_equivalence, check_weights_match, export_lr_weights,
                             load_common_weights, lr_weights, train_baselines)
from src.config import ARTIFACTS_DIR, load_config
from src.data import get_texts_and_labels, make_splits
from src.evaluation import compare_models
from src.representation import (check_vocabulary_matches, fit_tfidf, load_vocabulary,
                                save_vectorizer_artifacts, vectorizer_config)


def prepare_all(config=None, max_features=None, save=True, verbose=True):
    """Ruleaza tot pipeline-ul comun si intoarce un dictionar cu rezultatele.

    Artefactele din artifacts/ nu se suprascriu. Daca exista:
    - vocabularul si IDF-ul nou calculate trebuie sa fie identice cu cele salvate;
    - ponderile si interceptul LR reantrenate trebuie sa fie egale cu cele salvate,
      in toleranta WEIGHT_ATOL (src/classifiers.py); apoi se folosesc exact
      ponderile salvate. Altfel executia se opreste.
    Daca lipsesc, se creeaza (cu save=True).
    """
    config = config or load_config()
    k = max_features or config["tfidf"]["max_features"]
    splits = make_splits(config)
    texts, y = {}, {}
    for name, df in splits.items():
        texts[name], y[name] = get_texts_and_labels(df, config)

    vectorizer, X_train = fit_tfidf(texts["train"], config, max_features=k)
    X = {"train": X_train,
         "validation": vectorizer.transform(texts["validation"]),
         "test": vectorizer.transform(texts["test"])}
    feature_names = vectorizer.get_feature_names_out()

    # Daca artefactele exista, doar le verificam.
    vocab_path = ARTIFACTS_DIR / f"vocabulary_{k}.csv"
    if vocab_path.exists():
        check_vocabulary_matches(vectorizer, load_vocabulary(k))
    elif save:
        save_vectorizer_artifacts(vectorizer)

    models = train_baselines(X["train"], y["train"], config)
    lr = models["logistic_regression"]
    weights_path = ARTIFACTS_DIR / f"lr_weights_{k}.json"
    weight_diff = None
    if weights_path.exists():
        # Reantrenarea trebuie sa dea acelasi clasificator (in toleranta WEIGHT_ATOL);
        # apoi se folosesc ponderile salvate.
        w_saved, b_saved = load_common_weights(k)
        w_new, b_new = lr_weights(lr)
        weight_diff = check_weights_match(w_new, b_new, w_saved, b_saved)
        lr.coef_ = w_saved.reshape(1, -1).copy()
        lr.intercept_ = np.array([b_saved])
    elif save:
        export_lr_weights(lr, feature_names, vectorizer_config=vectorizer_config(vectorizer),
                          tag=str(k))
    w, b = lr_weights(lr)
    equivalence = check_lr_equivalence(lr, X["validation"])
    if equivalence["n_prediction_mismatches"] != 0 or equivalence["max_abs_logit_diff"] > 1e-8:
        raise AssertionError(f"Predictia manuala difera de scikit-learn: {equivalence}")

    comparison = compare_models(models, X["validation"], y["validation"], "validation")
    if verbose:
        print({name: len(df) for name, df in splits.items()})
        print(f"Vocabular: {len(feature_names)} feature-uri. Echivalenta LR: {equivalence}")
        print(comparison[["model", "accuracy", "macro_f1"]].to_string(index=False))
    return {"config": config, "splits": splits, "texts": texts, "y": y, "X": X,
            "vectorizer": vectorizer, "feature_names": feature_names, "models": models,
            "lr_w": w, "lr_b": b, "comparison_validation": comparison,
            "lr_equivalence": equivalence, "lr_weight_diff_vs_saved": weight_diff}


def main():
    parser = argparse.ArgumentParser(description="Pipeline-ul comun Interpret Weights")
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--final-test", action="store_true",
                        help="Evalueaza si pe test (evaluarea finala).")
    args = parser.parse_args()
    P = prepare_all(max_features=args.max_features)
    if args.final_test:
        print("\nEvaluare pe test:")
        test_cmp = compare_models(P["models"], P["X"]["test"], P["y"]["test"], "test")
        print(test_cmp[["model", "accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
