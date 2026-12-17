# Arhitectura și riscurile metodologice

## Arhitectura, pe scurt

```
LaRoSeDa (GitHub oficial, SHA256 verificat)
   |  src/data.py          splitul oficial 12000/3000 + validation stratificat (15%, seed 42)
   v
TF-IDF (doar pe train)     src/representation.py   -> artifacts/vocabulary_100.csv, vectorizer_config_100.json
   |                                                  (vocabularul nou trebuie să fie identic cu cel salvat)
   v
5 clasificatoare           src/classifiers.py      -> artifacts/lr_weights_100.csv / .json
   |                                                  predict_from_weights(X, w, b) == sklearn
   v
Evaluare comună            src/evaluation.py       accuracy, macro F1, agreement, erori, corupere, reparare, top-k, variante LR
   |
   v
Prompturi + LLM            src/prompting.py, prompts/*.txt, src/llm.py
                           offline / manual / api  -> results/llm_prompts, results/llm_responses
                           validare structurală + semantică -> missing / api_error / invalid / valid
   |
   v
Experimente                notebooks/01–04 (individual), src/pilot.py (comun)
                           -> results/<membru>/*.jsonl, results/pilot/*.csv
```

`src/pipeline.py` leagă primii trei pași: `prepare_all()` întoarce tot ce trebuie unui notebook.

**Test set-ul** este încărcat și vectorizat în `prepare_all()` (aceeași reprezentare pentru evaluarea finală), dar nu este folosit pentru evaluare:
pipeline-ul evaluează doar pe validation, iar testul se evaluează doar cu `python -m src.pipeline --final-test`. Pilotul refuză `split = test`.

### Două categorii de „modele”

Proiectul folosește două categorii de modele, fără produs cartezian între ele:

- **4 clasificatoare** (+ Dummy) pe aceeași reprezentare: comparația din `00_shared_baseline.ipynb`.
- **4 LLM-uri** pe același protocol: pilotul comun (10 documente, `python -m src.pilot`).
- Experimentele individuale folosesc Logistic Regression ca model central și 1–2 LLM-uri fiecare.

### Cele două obiective de evaluare

1. **Față de eticheta reală** (sentimentul): accuracy, macro F1.
2. **Față de predicția clasificatorului** (fidelitatea reconstrucției): agreement, eroarea logitului, semnul contribuțiilor, top-3 overlap.

Un LLM poate fi bun la (1) și slab la (2), de exemplu dacă urmează sensul cuvintelor în loc să refacă calculul. Diferența dintre cele două e un indiciu, nu o dovadă.

## Riscuri metodologice

| Risc | Cum este tratat |
|---|---|
| Încărcarea prin Hugging Face nu merge (`datasets` ≥ 4.0 nu mai rulează loading scripts) | Descărcăm aceleași fișiere direct de pe GitHub și verificăm SHA256. Fără date sintetice. |
| Licență neclară (GitHub: CC BY-NC-SA 4.0; cardul HF: CC BY 4.0 / CC BY-SA 4.0) | Folosim varianta cea mai restrictivă. Datele brute nu intră în Git și nici în arhivă (`data/` este în `.gitignore`). |
| `index` dezvăluie eticheta (pozitive 1–7500, negative 7501–15000) | Doar `content` intră în model (`get_texts_and_labels`). Testul `test_only_content_is_used_as_text`. |
| Duplicate (30 în train după split; 10 texte din validation și 22 din test apar și în train / train + validation) | Le raportăm (`dataset_report`, `docs/dataset.md`), nu le ștergem: splitul și testul oficial rămân intacte. |
| Etichete zgomotoase (vin automat din stele; recenziile de 2 și 4 stele sunt mai ambigue) | Accuracy pe 2/4 stele (0.742) < pe 1/5 stele (0.838) cu LR-ul comun. |
| Vocabular de 100 de cuvinte: multe cuvinte funcționale, 155 de documente din train fără niciun cuvânt din vocabular (vector zero, norma 0) | Asumat pentru lizibilitatea prompturilor. Opțional: 500 / 1000 (`--max-features`). |
| Versiuni diferite de biblioteci / alt sistem de operare → alt vocabular sau alt clasificator | `requirements-lock.txt` cu versiunile exacte. `prepare_all()` **nu suprascrie** `artifacts/`: verifică vocabularul și IDF-ul (identice) și ponderile + interceptul LR reantrenate (toleranță `WEIGHT_ATOL = 1e-3`, justificată în `src/classifiers.py`: efect pe logit ≤ ~0.011 la 100 de cuvinte, sub rotunjirea din prompturi), apoi folosește exact ponderile comune salvate. Peste toleranță, execuția se oprește (START_HERE, secțiunea 7). |
| Vocabularul vine din train, deci condiția „zero-shot” nu e complet fără date | Menționat în notebook-ul 01. |
| Folosirea repetată a test set-ului | Evaluare doar pe validation; `--final-test` o singură dată. |
| Scurgerea răspunsului corect în prompt | Funcțiile din `src/prompting.py` nu primesc etichete, accuracy real sau ponderile originale (la reparare); verificări automate în notebook-urile 01 și 02. |
| LLM-uri nedeterministe, modele care dispar (preview) | `temperature = 0` (unde se poate), salvăm răspunsul brut, `model_id`, `prompt_sha256`, setările, data. Cache-ul se refolosește doar pentru aceeași configurație; repetările intenționate au `run_id` propriu. |
| Apeluri eșuate | Se păstrează în `.errors.jsonl`, nu se salvează ca răspuns, deci se reîncearcă la rularea următoare. |
| Cost | Doar free tier; OpenRouter acceptă doar ID-uri `:free`; fără fallback; apelurile reale cer `enabled`, cheie și `ALLOW_API_CALLS=1`; toate modelele sunt dezactivate implicit. |
| Confidențialitate | Free tier Gemini: Google folosește conținutul pentru îmbunătățirea produselor. Datele trimise sunt recenzii publice, fără date personale. |
| Răspunsuri invalide | Validare structurală și semantică; se numără ca invalide și se raportează separat de cele lipsă sau cu eroare; nu se „repară” manual. |
| Rotunjirea ponderilor în prompt (4 zecimale) | Eroare de logit neglijabilă: maxim 0.00098 pe cele 1800 de documente din validation. |
| Recuperarea performanței ≠ recuperarea ponderilor (la reparare) | `repair_metrics` raportează separat ponderile stricate reparate și ponderile intacte modificate. |
| Eșantioane mici (10 sau 20 de documente; 4 variante LR) | Rezultate preliminare; se raportează numărul de documente și coverage-ul; Spearman pe 4 puncte e doar exploratoriu. |
