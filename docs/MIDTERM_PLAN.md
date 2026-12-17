# Evaluarea intermediară (18 decembrie 2026)

## Cerințe, responsabili și artefacte

| Cerință | Responsabil | Artefact |
|---|---|---|
| Minimum 5 articole + cercetare existentă | toți (1 articol fiecare, Claudiu 2) | fișele din `docs/notes/`; `docs/literature_plan.md` |
| Datele: sursă, validitate, colectare, utilizări anterioare | Claudiu | `docs/dataset.md` |
| Exploratory Data Analysis | Claudiu | graficele EDA (notebook 03 / notebook propriu) |
| Minimum 4 modele | Eva | 4 clasificatoare + Dummy (notebook 00, tabelul din README); 4 LLM-uri în pilot |
| Minimum 2 metode de evaluare | Eva | accuracy, macro F1, MAE, agreement, eroarea logitului |
| Cod care rulează, rezultate reproductibile | Eva | `python -m pytest -q` → 87 passed; `python -m src.pipeline`; notebook-urile rulate |
| Rezultate preliminare | fiecare | tabelele și figurile din `results/`; pilotul comun (Mara) |

## Pilotul comun

**Protocol:** 10 documente fixe din validation (5 pozitive + 5 negative, subset al celor 20 din eșantionul fix), condiția `vocab`,
4 LLM-uri distincte = 40 de răspunsuri.

| Membru | Model (nume în `config.json`) | Interfață |
|---|---|---|
| Mihai | `gpt-oss-120b` | API Groq |
| Eva | `gemini` | API Google AI Studio |
| Claudiu | `chatgpt-web` | manual, chatgpt.com |
| Mara | `claude-web` | manual, claude.ai |

**Colectare (un model):** `python -m src.pilot --condition vocab --n-documents 10 --models <model>`.
Prima rulare exportă prompturile în `results/llm_prompts/pilot_reconstruction_vocab/doc_<id>.txt`.
- Manual: fiecare prompt într-o conversație nouă, independentă (fără memorie și fără contextul proiectului);
  răspunsul se lipește integral în `results/llm_responses/pilot_reconstruction_vocab/<model>/doc_<id>.txt`, apoi aceeași comandă îl importă și îl validează.
- API: `"enabled": true` pentru model, `"mode": "api"`, `ALLOW_API_CALLS=1` (vezi `docs/llm_access.md`).
- Rularea pe un singur model scrie un tabel cu sufixul modelului (`pilot_vocab_10docs__<model>_*.csv`), fără să atingă tabelul comun.

**Tabelul comun** (modul `offline`, fără chei): `python -m src.pilot --condition vocab --n-documents 10`, cu folderele tuturor modelelor
în `results/llm_responses/pilot_reconstruction_vocab/`. Tabelele `results/pilot/pilot_vocab_10docs_*.csv` se regenerează complet.
Config-ul trebuie să fie același pentru toți (modelul și setările sunt verificate la fiecare răspuns salvat).

Pentru fiecare model se raportează: `n_valid`, `n_invalid`, `n_api_error`, `n_missing`, `coverage`, `agreement_valid`, `logit_mae_valid`
și, separat, `accuracy_vs_label_valid`. Cu 10 documente, rezultatele sunt preliminare.

Varianta extinsă: 20 de documente × 2 condiții (`--n-documents 20`, `--condition anon`); răspunsurile pentru cele 10 documente se refolosesc.
