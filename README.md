# Interpret Weights

**Can Language Models read and interpret weights?** Proiect de echipa pentru materia *Arheologia Mașinilor Inteligente*
(Facultatea de Matematica si Informatica, Universitatea din București, 2026–2027). Echipa: Popescu Mihai Vlad, Gavriliu Eva-Mihaela, Zăgan Claudiu Gabriel, Cărămidaru Mara Andreea.

Pe recenzii de produse în română (LaRoSeDa), cu o reprezentare TF-IDF de 100 de cuvinte și un clasificator liniar,
testăm dacă LLM-urile pot **genera și repara** ponderi, **estima** accuracy-ul, **interpreta** vectori TF-IDF și **reconstrui** decizia clasificatorului.

## Raport

[`report/Can_Language_Models_read_and_interpret_weights_.pdf`](report/Can_Language_Models_read_and_interpret_weights_.pdf)

## Prezentare

[`presentation/interpret_weights-presentation.pptx`](presentation/interpret_weights-presentation.pptx).


Instalarea și rularea pas cu pas sunt în [`START_HERE.md`](START_HERE.md).

## Pornire rapidă (local)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
python -m pytest -q                              # 87 passed
python -m src.pipeline                           # date -> TF-IDF -> 5 clasificatoare -> artifacts/
python -m src.pilot --condition vocab --n-documents 10   # tabelul pilotului din răspunsurile salvate (fără chei API)
```

## Structura

```
interpret-weights/
  README.md  START_HERE.md  requirements.txt  requirements-lock.txt  config.json  .env.example  .gitignore
  src/
    config.py          căile proiectului și citirea config.json
    data.py            LaRoSeDa (GitHub oficial + SHA256), etichete, splituri, eșantion fix
    representation.py  TF-IDF (fit doar pe train), vocabular salvat și verificat, valori nenule, anonimizare
    classifiers.py     LR / SVM / NB / SGD / Dummy, export ponderi, predicție din (w, b), validarea ponderilor externe
    evaluation.py      metrici, corupere reproductibilă, metrici de reparare, variante LR, top-k overlap, salvarea rezultatelor
    prompting.py       prompturile din prompts/*.txt, validarea structurală și semantică a răspunsurilor
    llm.py             moduri offline / manual / api, cache pe prompt + model + setări, run_id, erori păstrate
    pipeline.py        prepare_all(): pipeline-ul comun (python -m src.pipeline)
    pilot.py           pilotul comun: 10 documente × 4 LLM-uri (python -m src.pilot)
  notebooks/           00 baseline comun, 01 Mihai, 02 Eva, 03 Claudiu, 04 Mara, plus notebook-urile proprii
  prompts/             șabloanele de prompt (în engleză)
  artifacts/           vocabular, IDF, configurație și ponderi LR pentru 100 / 500 / 1000 de feature-uri
  results/             prompturi exportate, răspunsuri LLM, rezultate (vezi results/README.md)
  tests/               87 de teste pytest
  docs/                arhitectură și riscuri, dataset, acces LLM, bibliografie, fișe de lectură, verificare
```

`data/` (datele descărcate) și `.env` (cheile) nu se afla in git.

## Rezultate de bază (validation, 1800 de recenzii)

| Model | 100 feature-uri | 500 | 1000 |
|---|---|---|---|
| Logistic Regression | 0.817 | 0.878 | 0.893 |
| Linear SVM | 0.817 | 0.876 | 0.889 |
| SGD (hinge) | 0.819 | 0.878 | 0.888 |
| Multinomial NB | 0.778 | 0.862 | 0.867 |
| Dummy (clasa majoritară) | 0.500 | 0.500 | 0.500 |

Test set-ul este încărcat și vectorizat (aceeași reprezentare pentru evaluarea finală), dar nu este folosit pentru evaluare.
Rezultatele cu LLM-uri sunt în `results/` (vezi `results/README.md`).

## Date și licență

LaRoSeDa: Tache, Găman, Ionescu, EACL 2021 (https://aclanthology.org/2021.eacl-main.81). Licența din repository-ul autorilor: CC BY-NC-SA 4.0
(pagina de pe Hugging Face indică altă licență; vezi `docs/dataset.md`). Datele nu sunt incluse; se descarcă automat din
https://github.com/ancatache/LaRoSeDa și se verifică prin SHA256.
