"""Experimentul pilot comun: pot LLM-urile reconstrui decizia Logistic Regression?

Protocol (identic pentru toate LLM-urile):
- acelasi clasificator (LR, vocabular de 100 de cuvinte, artefactele din artifacts/);
- aceleasi documente din validation (seed fix, jumatate pozitive / jumatate negative);
- acelasi prompt (prompts/decision_reconstruction.txt), conditia "vocab"
  (cuvinte reale) sau "anon" (f_000, f_001, ...);
- tinta = predictia clasificatorului, nu eticheta reala (raportata separat).

Implicit: 10 documente, conditia "vocab". Cele 10 documente sunt primele 5 pozitive
+ primele 5 negative din esantionul fix de 20, deci raspunsurile se refolosesc si
la rularea pe 20 de documente.

Rulare (din folderul proiectului):
    python -m src.pilot                                  # 10 documente, vocab, modelele din pilot.models
    python -m src.pilot --models claude-web              # un singur model (tabel cu sufix)
    python -m src.pilot --n-documents 20 --condition anon

Modelele participante sunt in config.json -> pilot.models. Rularea merge si in modul
offline, doar cu raspunsurile salvate, din
results/llm_responses/pilot_reconstruction_<cond>/<model_name>/<prompt_id>.txt
(un folder separat pentru fiecare model).
"""
import argparse

import numpy as np
import pandas as pd

from src.classifiers import contributions, logits_from_weights, predict_from_weights
from src.config import RESULTS_DIR, load_config
from src.data import sample_fixed_documents
from src.evaluation import contribution_sign_accuracy, topk_overlap
from src.llm import check_response, get_response, load_dotenv_file
from src.pipeline import prepare_all
from src.prompting import build_decision_reconstruction_prompt

POOL_SIZE = 20  # esantionul fix; cel de 10 documente este inclus in el
TOP_K = 3


def pilot_documents(df, n, seed):
    """Primele n/2 documente din fiecare clasa, din esantionul fix de 20."""
    if n > POOL_SIZE or n % 2:
        raise ValueError(f"n trebuie sa fie par si cel mult {POOL_SIZE}")
    pool = sample_fixed_documents(df, POOL_SIZE, seed)
    keep = pd.concat([pool[pool["label"] == c].head(n // 2) for c in (0, 1)]).index
    return pool.loc[pool.index.isin(keep)]  # pastram ordinea din esantionul de 20


def participant_models(config, names=None):
    """Configuratiile modelelor participante (config["pilot"]["models"]), in ordinea lor.

    Cu names, intoarce doar acele modele (oricare din llm.models, inclusiv rezerve).
    """
    by_name = {m["name"]: m for m in config["llm"]["models"]}
    names = names if names is not None else config["pilot"].get("models", list(by_name))
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"Modele necunoscute in config.json: {unknown}. Disponibile: {list(by_name)}")
    return [by_name[n] for n in names]


def run_pilot(condition="vocab", models=None, config=None, P=None, n_documents=None):
    config = config or load_config()
    P = P or prepare_all(config, save=False, verbose=False)
    models = models if models is not None else participant_models(config)
    split = config["pilot"]["split"]
    if split == "test":
        raise ValueError("Pilotul nu are voie sa foloseasca test set-ul.")
    n = n_documents or config["pilot"]["n_documents"]
    df = P["splits"][split]
    sample = pilot_documents(df, n, config["seed"])
    positions = sample.index.to_numpy()          # pozitiile randurilor in X[split]
    X, y = P["X"][split][positions], P["y"][split][positions]
    w, b, names = P["lr_w"], P["lr_b"], P["feature_names"]
    z_clf = logits_from_weights(X, w, b)
    pred_clf = predict_from_weights(X, w, b)
    experiment = f"pilot_reconstruction_{condition}"

    rows = []
    for model_cfg in models or [{"name": "_doar_export", "provider": "manual"}]:
        for j, pos in enumerate(positions):
            doc_id = str(df.loc[pos, "index"])
            prompt = build_decision_reconstruction_prompt(
                X[j], w, b, names, anonymize=(condition == "anon"))
            record = get_response(prompt, experiment, f"doc_{doc_id}", model_cfg, config)
            status, obj, err = check_response(record, "decision_reconstruction", names)
            c = contributions(X[j], w)
            contrib = {i: float(c[i]) for i in np.flatnonzero(c)}
            row = {
                "model_name": model_cfg["name"], "model_id": model_cfg.get("model_id"),
                "condition": condition, "doc_id": doc_id, "true_label": int(y[j]),
                "clf_logit": float(z_clf[j]), "clf_prediction": int(pred_clf[j]),
                "status": status, "error": err,
                "llm_logit": np.nan, "llm_prediction": np.nan, "logit_prediction_consistent": np.nan,
                "agrees_with_classifier": np.nan, "correct_vs_label": np.nan,
                "sign_accuracy": np.nan, "top3_overlap_pos": np.nan, "top3_overlap_neg": np.nan,
            }
            if status == "valid":
                pred = obj["prediction"]
                claimed = {**{i: 1 for i in obj["top_positive"]}, **{i: -1 for i in obj["top_negative"]}}
                row.update({
                    "llm_logit": float(obj["logit"]), "llm_prediction": pred,
                    # logit pozitiv cu prediction 0: valid, dar incoerent
                    "logit_prediction_consistent": (obj["logit"] > 0) == (pred == 1),
                    "agrees_with_classifier": pred == pred_clf[j],
                    "correct_vs_label": pred == y[j],
                    "sign_accuracy": contribution_sign_accuracy(contrib, claimed),
                    "top3_overlap_pos": topk_overlap(contrib, obj["top_positive"], TOP_K, +1),
                    "top3_overlap_neg": topk_overlap(contrib, obj["top_negative"], TOP_K, -1),
                })
            rows.append(row)
    table = pd.DataFrame(rows)
    summary = summarize(table)
    out_dir = RESULTS_DIR / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Tabelul comun (fara sufix) contine modelele din pilot.models; orice alta
    # selectie de modele primeste un sufix.
    names = [m["name"] for m in models]
    suffix = "" if names == config["pilot"].get("models", names) else "__" + "+".join(names)
    table.to_csv(out_dir / f"pilot_{condition}_{n}docs{suffix}_per_document.csv", index=False)
    summary.to_csv(out_dir / f"pilot_{condition}_{n}docs{suffix}_summary.csv", index=False)
    # CSV-urile se regenereaza complet la fiecare rulare, din raspunsurile salvate.
    return table, summary


def summarize(table):
    """Un rand per model:

    - acoperirea (coverage) = raspunsuri valide / toate documentele;
    - agreement_valid = acord cu clasificatorul pe raspunsurile valide;
    - agreement_all = acord pe toate documentele (lipsa/eroare/invalid = ratare);
    - accuracy fata de eticheta reala este raportata separat.
    """
    out = []
    for name, g in table.groupby("model_name", sort=False):
        v = g[g["status"] == "valid"]
        counts = g["status"].value_counts()
        n_doc = len(g)

        def mean(col):
            return float(v[col].astype(float).mean()) if len(v) else np.nan

        out.append({
            "model_name": name, "model_id": g["model_id"].iloc[0], "n_documents": n_doc,
            "n_valid": int(counts.get("valid", 0)), "n_invalid": int(counts.get("invalid", 0)),
            "n_api_error": int(counts.get("api_error", 0)), "n_missing": int(counts.get("missing", 0)),
            "coverage": len(v) / n_doc,
            "agreement_valid": mean("agrees_with_classifier"),
            "agreement_all": float(v["agrees_with_classifier"].astype(float).sum() / n_doc),
            "accuracy_vs_label_valid": mean("correct_vs_label"),
            "logit_mae_valid": float((v.llm_logit - v.clf_logit).abs().mean()) if len(v) else np.nan,
            "n_inconsistent_logit_prediction": int((v["logit_prediction_consistent"] == False).sum()),  # noqa: E712
            "mean_sign_accuracy": mean("sign_accuracy"),
            "mean_top3_overlap_pos": float(v["top3_overlap_pos"].mean()) if len(v) else np.nan,
            "mean_top3_overlap_neg": float(v["top3_overlap_neg"].mean()) if len(v) else np.nan,
            "classifier_accuracy_on_same_docs": float((g.clf_prediction == g.true_label).mean()),
        })
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description="Pilot comun: reconstructia deciziei LR")
    parser.add_argument("--condition", choices=["vocab", "anon"], default="vocab")
    parser.add_argument("--n-documents", type=int, default=None, help="10 (implicit) sau 20")
    parser.add_argument("--models", default=None, help="nume din config.json, separate prin virgula")
    args = parser.parse_args()
    load_dotenv_file()
    config = load_config()
    try:
        models = participant_models(config, args.models.split(",") if args.models else None)
    except ValueError as exc:
        raise SystemExit(str(exc))
    table, summary = run_pilot(args.condition, models, config, n_documents=args.n_documents)
    cols = ["model_name", "n_valid", "n_invalid", "n_api_error", "n_missing", "coverage",
            "agreement_valid", "agreement_all", "logit_mae_valid"]
    print(summary[cols].to_string(index=False))
    print(f"Prompturi: {RESULTS_DIR / 'llm_prompts' / ('pilot_reconstruction_' + args.condition)}")
    print(f"Tabele:    {RESULTS_DIR / 'pilot'}")


if __name__ == "__main__":
    main()
