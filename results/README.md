# results/

| Subfolder / fișier | Ce conține | Cine scrie |
|---|---|---|
| `llm_prompts/<experiment>/<prompt_id>.txt` | promptul exact trimis (sau de copiat manual) | `src/llm.py` |
| `llm_responses/<experiment>/<model>/<prompt_id>.txt` | răspuns lipit manual din interfața web | manual |
| `llm_responses/<experiment>/<model>/<prompt_id>.json` | răspunsul brut + metadate (prompt SHA256, furnizor, model, temperatură, `run_id`, dată) | `src/llm.py` |
| `llm_responses/<experiment>/<model>/<prompt_id>__r2.json` | o repetare intenționată a aceluiași prompt (`run_id="r2"`) | `src/llm.py` |
| `llm_responses/<experiment>/<model>/<prompt_id>.errors.jsonl` | apelurile API eșuate, o linie pe eroare | `src/llm.py` |
| `pilot/pilot_<cond>_<n>docs_per_document.csv` | pilotul comun: un rând pe model × document, cu statusul | `src/pilot.py` |
| `pilot/pilot_<cond>_<n>docs_summary.csv` | pilotul comun: un rând pe model (coverage, agreement, MAE logit, invalide…) | `src/pilot.py` |
| `<membru>/*.jsonl` | rezultatele experimentelor individuale, o linie JSON pe rezultat | `save_result(...)` |
| `centralizare_rezultate_echipa.csv`, `centralizare_pilot.csv` | tabelele centralizate ale echipei | `notebooks/eva_centralizare.ipynb` |

Tabelele `pilot/pilot_<cond>_<n>docs__<model>_*.csv` (rulări pe un singur model, cu `--models`) sunt locale și nu intră în repository.

## Statusuri

Fiecare răspuns LLM are unul din patru statusuri: `missing` (încă nu există), `api_error` (apelul a eșuat), `invalid` (nu respectă formatul
sau regulile semantice), `valid` (formatat corect; poate fi totuși greșit ca valoare). Metricile se calculează pe răspunsurile valide
și se raportează împreună cu coverage-ul (valide / total).

## Proveniența rezultatelor

Fiecare rezultat din `<membru>/*.jsonl` are câmpul `source`: `run` (calcul fără LLM), `illustrative` (exemplu din notebook, nu rezultat),
`manual_llm` / `api_llm` (răspunsuri reale). Tabelele finale folosesc doar `run`, `manual_llm` și `api_llm`.

## Regenerarea tabelelor

În modul `offline`, fără chei:
- pilotul: `python -m src.pilot --condition vocab --n-documents 10` (modelele din `pilot.models`); CSV-urile se rescriu complet din răspunsurile salvate;
- restul: `load_all_results()` din `src/evaluation.py` sau `notebooks/eva_centralizare.ipynb`.
