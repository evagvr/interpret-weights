# START HERE

Instalarea și prima rulare a proiectului.

## 1. Cerințe

- Python 3.11 (testat cu 3.11.18) sau un cont Google pentru Colab.
- Internet la prima rulare: datele (~5 MB) se descarcă automat de pe GitHub-ul autorilor LaRoSeDa și rămân în `data/raw/`.
- Pentru partea de ML clasic nu sunt necesare chei API.

## 2. Instalare locală (terminal, PyCharm sau VS Code)

În folderul `interpret-weights/`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
```

`requirements-lock.txt` conține versiunile exacte cu care au fost obținute rezultatele. `requirements.txt` are doar limite minime
și se folosește numai dacă lock-ul nu se poate instala (vezi secțiunea 7).

**PyCharm:** File > Open pe folderul `interpret-weights`; Settings > Project > Python Interpreter > Add Interpreter > Virtualenv,
cu `.venv` (Python 3.11); click dreapta pe folder > Mark Directory as > Sources Root. Testele: click dreapta pe `tests/` > Run 'pytest in tests'
(sau `python -m pytest -q` în terminal). În PyCharm Community, notebook-urile se deschid cu `jupyter notebook` din terminal.

**VS Code + Jupyter:** extensiile *Python* și *Jupyter*; File > Open Folder; `Ctrl+Shift+P` > „Python: Select Interpreter” > `.venv`.
Pentru notebook-uri: *Select Kernel* > *Python Environments* > `.venv`. Celula de pornire găsește singură folderul proiectului.

## 3. Google Colab

1. File > Upload notebook, cu notebook-ul dorit din `notebooks/`.
2. În panoul **Files** se încarcă arhiva proiectului (`interpret-weights*.zip`), nedezarhivată. O singură arhivă în panou.
3. Prima celulă de cod dezarhivează proiectul în `/content/interpret-weights/` și afișează `Folderul proiectului: /content/interpret-weights`.
4. Restul celulelor se rulează în ordine. Colab are deja numpy, pandas, scikit-learn și matplotlib.

Fișierele din `/content` se șterg la închiderea sesiunii. Rezultatele se descarcă înainte:
```
!cd /content/interpret-weights && zip -qr /content/rezultate.zip results
```
Notebook-ul editat se salvează separat (File > Save a copy in Drive sau File > Download).

Pentru un repository privat nu se scrie niciun token în notebook. Dacă e nevoie de clonare, tokenul (fine-grained, doar citire) se citește cu `getpass`:
```python
from getpass import getpass
import subprocess
token = getpass("Token GitHub (doar citire): ")
url = "github.com/<echipa>/interpret-weights.git"
subprocess.run(["git", "clone", "-q", f"https://{token}@{url}", "/content/interpret-weights"], check=True, capture_output=True)
subprocess.run(["git", "-C", "/content/interpret-weights", "remote", "set-url", "origin", f"https://{url}"], check=True)
del token
```

## 4. Verificare

```bash
python -m pytest -q          # 87 passed
python -m src.pipeline       # train 10200, validation 1800, test 3000; LR accuracy 0.817222
```
Fără acces la date, testele care au nevoie de LaRoSeDa sunt omise (`71 passed, 16 skipped`); pipeline-ul și notebook-urile au nevoie de date.

## 5. Notebook-urile

`jupyter notebook` (sau direct din IDE). Notebook-ul comun este `notebooks/00_shared_baseline.ipynb`; apoi:

| Membru | Notebook |
|---|---|
| Mihai | `01_weight_generation_editing.ipynb` |
| Eva | `02_accuracy_estimation.ipynb`, `eva_centralizare.ipynb` |
| Claudiu | `03_tfidf_understanding.ipynb` |
| Mara | `04_decision_reconstruction.ipynb` |

## 6. Unde găsești ce

| Folder | Conținut |
|---|---|
| `src/` | codul comun (vezi `README.md`) |
| `config.json` | setările (seed, TF-IDF, modele, LLM-uri) |
| `artifacts/` | vocabularul, IDF-ul și ponderile LR (100 / 500 / 1000 de feature-uri) |
| `prompts/` | șabloanele de prompt |
| `results/` | prompturi exportate, răspunsuri LLM, rezultate (vezi `results/README.md`) |
| `docs/` | arhitectură și riscuri, dataset, acces LLM, bibliografie, verificare |

## 7. Dacă versiunile bibliotecilor diferă

Vocabularul și ponderile comune sunt salvate în `artifacts/` și nu se suprascriu automat. La fiecare rulare, `src.pipeline` (și notebook-urile)
reconstruiește vocabularul și reantrenează LR, apoi:
- vocabularul și IDF-ul trebuie să fie identice cu cele salvate;
- ponderile și interceptul reantrenate trebuie să fie egale cu cele salvate, cu toleranța `1e-3` (`WEIGHT_ATOL` în `src/classifiers.py`);
  dacă da, se folosesc exact ponderile salvate;
- altfel execuția se oprește cu un mesaj de eroare.

Ponderile comune se pot folosi și direct, fără reantrenare:
`from src.classifiers import load_common_weights, logits_from_weights; w, b = load_common_weights(100)`.

Dacă apare eroarea: `artifacts/` nu se șterge și nu se regenerează; se instalează versiunile din `requirements-lock.txt`
(în Colab: `!pip install -q -r /content/interpret-weights/requirements-lock.txt`, apoi *Runtime > Restart session*) și se rulează din nou.

## 8. LLM-uri

Detalii în `docs/llm_access.md`. Codul nu face apeluri reale decât dacă modelul are `"enabled": true`, `"mode": "api"` în `config.json`,
`ALLOW_API_CALLS=1` și cheia în `.env` (copiat din `.env.example`). `.env` se citește automat înainte de un apel API, fără să afișeze cheile.
Modul manual (promptul copiat într-o interfață web, răspunsul salvat într-un fișier) nu are nevoie de chei.
