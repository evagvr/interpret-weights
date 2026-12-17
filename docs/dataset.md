# Datasetul LaRoSeDa

Aici e tot ce stim despre datele folosite in proiect: de unde vin, cum au fost adunate, ce licenta au, cum arata si ce probleme au. Cifrele de mai jos le-am obtinut ruland codul din proiect, nu le-am luat doar din articol.

## De unde vine

- **Nume:** LaRoSeDa (A Large Romanian Sentiment Data Set).
- **Autori:** Anca Maria Tache, Mihaela Gaman, Radu Tudor Ionescu (Universitatea din Bucuresti).
- **Articol:** "Clustering Word Embeddings with Self-Organizing Maps. Application on LaRoSeDa - A Large Romanian Sentiment Data Set", EACL 2021, pp. 949-956, https://aclanthology.org/2021.eacl-main.81 (DOI 10.18653/v1/2021.eacl-main.81).
- **Cum au fost adunate datele:** sunt recenzii de produse de pe unul dintre cele mai mari site-uri de e-commerce din Romania. Etichetele nu au fost puse de oameni, ci vin automat din numarul de stele.
- **Numele de persoane/firme:** pe cardul de pe Hugging Face scrie ca au fost scoase, dar in articol nu am gasit asta. Oricum, cuvantul "emag" apare in vocabularul nostru. Daca scriem asta in raport, trebuie sa spunem ca informatia e de pe Hugging Face, nu din articol.
- **De unde le ia codul nostru:** `https://raw.githubusercontent.com/ancatache/LaRoSeDa/main/data_splitted/` (`laroseda_train.json` si `laroseda_test.json`). Ultimul commit in repo-ul lor e din 27 aprilie 2021.
- **De ce nu folosim Hugging Face:** `universityofbucharest/laroseda` foloseste un script care descarca tot aceste doua fisiere, iar `datasets` >= 4.0 nu mai accepta scripturi ("Dataset scripts are no longer supported").
- **Verificare:** in `config.json` avem hash-ul SHA256 al fisierelor si codul se opreste daca fisierul descarcat e diferit.
- **Cine l-a mai folosit:** benchmark-ul LiRo (Dumitrescu et al., NeurIPS Datasets and Benchmarks 2021) foloseste LaRoSeDa pentru sentiment analysis si spune ca e singurul dataset public de acest tip pentru limba romana. In Tabelul 1 din LiRo, rezultatul pentru LaRoSeDa e **F1 = 54.30**, luat din articolul LaRoSeDa. Nu il putem compara direct cu accuracy-ul de 90.90% din articolul original (Tabelul 2 din LaRoSeDa) si nici cu LR-ul nostru, pentru ca e alta metrica. Fisele de lectura sunt in `docs/notes/claudiu_laroseda.md` si `docs/notes/claudiu_liro.md`.

## Licenta

- Pe GitHub, in README, scrie **CC BY-NC-SA 4.0** (trebuie citat, nu e voie comercial, lucrarile derivate au aceeasi licenta).
- Pe Hugging Face apare altceva: in metadate `cc-by-4.0`, iar in text "CC BY-SA 4.0".
- Ca sa fim siguri, mergem pe varianta cea mai stricta (NC-SA). Proiectul nostru nu e comercial si citam articolul. **Nu punem datele brute** nici in Git, nici in vreo arhiva.

## Ce campuri are

| Camp | Tip | Il folosim ca feature? |
|---|---|---|
| `index` | string | **Nu**, pentru ca pozitivele au index 1-7500 si negativele 7501-15000, deci ar da eticheta de gol |
| `title` | string | Nu in experimentul comun (poate mai tarziu) |
| `content` | string | **Da**, e singurul text pe care il folosim |
| `starRating` | string in JSON, il transformam in int | **Nu**, din el facem eticheta |

Eticheta: 1 sau 2 stele = 0 (negativ), 4 sau 5 stele = 1 (pozitiv). Recenzii cu 3 stele nu exista.

## Cifre (verificate in cod)

| | train oficial | test oficial |
|---|---|---|
| recenzii | 12000 | 3000 |
| negative / pozitive | 6000 / 6000 | 1500 / 1500 |
| 1 / 2 / 4 / 5 stele | 4459 / 1541 / 1018 / 4982 | 1102 / 398 / 244 / 1256 |
| `content` gol | 0 | 0 |
| recenzii cu diacritice | 0 | 0 |
| recenzii cu litere mari | 0 | 0 |

Dupa ce am impartit noi datele (seed 42): train 10200 (5100/5100), validation 1800 (900/900), test 3000.
**Test set-ul** e incarcat si vectorizat, ca sa fie gata pentru evaluarea finala, dar **nu il folosim la nicio evaluare** pana la final.

- **Duplicate** (texte identice in `content`, verificat pe 9 decembrie): 41 in train-ul oficial. Dupa impartirea noastra: 30 in train, 1 in validation, 1 in test. 10 texte din validation apar identic si in train, iar 22 de texte din test apar identic in train + validation. Niciun duplicat nu are etichete diferite.
  **Ce am decis:** nu scoatem duplicatele in experimentul principal (pastram impartirea asa cum e descrisa aici). Dupa mid-term putem rula din nou baseline-urile fara duplicatele dintre seturi si vedem cat se schimba rezultatele.
- 155 de recenzii din train nu contin niciunul din cele 100 de cuvinte din vocabular, deci vectorul lor e plin de zerouri (norma 0).
- Lungimea medie in cuvinte (train): 41.1 la negative si 31.6 la pozitive (mediana 27 fata de 16).

## Probleme / limitari

- Toate recenziile sunt dintr-un singur domeniu (e-commerce, mai ales electronice) si de pe un singur site.
- Etichetele sunt puse automat din stele, iar la 2 si 4 stele e mai greu de zis daca recenzia e chiar negativa sau pozitiva. Chiar autorii spun ca numarul de stele nu se potriveste mereu cu textul.
- Textul e deja curatat (litere mici, fara diacritice), deci nu putem vedea ce efect au diacriticele.
- Impartirea 50/50 a fost aleasa de autori, nu asa arata recenziile in realitate.
- Duplicatele dintre seturi pot face rezultatele pe validation si test putin mai bune decat sunt de fapt.

## Analiza exploratorie (EDA)

Graficele sunt facute cu `figures/claudiu_eda_ro/eda.py`, doar pe train si validation (test set-ul nu e folosit). Varianta in engleza pentru raport e `figures/claudiu_eda.png`.

| Grafic | Ce arata |
|---|---|
| `figures/claudiu_eda_ro/1_clase_si_stele.png` | clasele sunt egale (5100 / 5100 in train, 900 / 900 in validation), cele mai multe recenzii au 1 sau 5 stele |
| `figures/claudiu_eda_ro/2_lungime_texte.png` | recenziile negative sunt mai lungi (mediana 27 de cuvinte, fata de 16 la pozitive) |
| `figures/claudiu_eda_ro/3_acoperire_vocabular.png` | cate din cele 100 de cuvinte apar in fiecare recenzie; 155 de recenzii din train au vector zero |
| `figures/claudiu_eda_ro/4_duplicate.png` | 30 de texte repetate in train, 1 in validation, 10 texte din validation apar identic in train |
