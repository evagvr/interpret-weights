# Verificare

Mediu de referință: Python 3.11.18, versiunile din `requirements-lock.txt` (principalele: numpy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1,
scipy 1.17.1, matplotlib 3.11.2, pytest 9.2.0, nbconvert 7.17.2).

## Comenzi și rezultate așteptate

| Verificare | Comandă | Rezultat așteptat |
|---|---|---|
| Suita de teste | `python -m pytest -q` | 87 passed (fără acces la date: 71 passed, 16 skipped) |
| Pipeline 100 / 500 / 1000 de feature-uri | `python -m src.pipeline --max-features N` | LR 0.8172 / 0.8783 / 0.8928 pe validation; echivalența LR: diferență maximă de logit 0.0, 0 predicții diferite; vocabularele identice cu cele din `artifacts/` |
| Pilotul comun | `python -m src.pilot --condition vocab --n-documents 10` | tabelele din `results/pilot/` regenerate din răspunsurile salvate |
| Notebook-urile | `jupyter nbconvert --execute --inplace notebooks/<notebook>.ipynb` | rulează fără erori |

## Ce acoperă testele

- Datele: descărcarea și SHA256, dimensiunile și etichetele, splituri disjuncte / stratificate / reproductibile, doar `content` ca text.
- TF-IDF doar pe train și formula IDF; alinierea vocabular–ponderi; predicția din `(w, b)` identică cu scikit-learn.
- Metricile pe exemple calculate de mână; coruperea reproductibilă; `repair_metrics`; variantele LR reproductibile.
- Validarea semantică a răspunsurilor LLM (NaN, Infinity, indici în afara vocabularului, duplicate, același indice pozitiv și negativ,
  `prediction` diferit de 0/1, booleeni în loc de numere, liste prea lungi); un logit greșit, dar bine formatat, rămâne valid.
- Cele patru statusuri: missing / api_error / invalid / valid. Top-k overlap, inclusiv egalitățile la limită și documentele fără contribuții de un semn.
- Cache-ul LLM: refolosire pentru aceeași configurație, refuz pentru alt model sau altă temperatură, reîncercarea după un apel eșuat,
  repetări cu `run_id`, importul manual cu `model_id` completat.
- Protecțiile API: fără `ALLOW_API_CALLS=1` și `enabled` nu se face niciun apel; OpenRouter doar `:free`; modelele dezactivate rămân `missing`;
  `.env` se încarcă fără suprascriere și fără afișarea valorilor; formatul cererii Gemini (simulat, cheia în antet, nu în URL).
  Rețeaua este blocată în teste (`requests.post` interzis).
- Artefactele comune nu se suprascriu; o diferență peste `WEIGHT_ATOL` oprește execuția.
- Pilotul: rularea pe un singur model scrie un tabel cu sufix; rularea implicită folosește exact modelele din `pilot.models`.

## Limitări cunoscute

- Încărcarea prin Hugging Face Datasets eșuează cu `datasets` ≥ 4.0 (loading script); de aceea datele se descarcă direct de pe GitHub.
- Licența datelor diferă între GitHub și Hugging Face (se folosește varianta cea mai restrictivă).
- Limitele free tier și ID-urile modelelor se schimbă în timp.
- Eșantioanele sunt mici (10 documente în pilot, 4 variante LR la estimare): rezultatele sunt preliminare.