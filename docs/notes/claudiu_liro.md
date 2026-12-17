# Fisa: LiRo: Benchmark and leaderboard for Romanian language tasks (Dumitrescu et al., NeurIPS Datasets and Benchmarks 2021)

- **Link:** https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/5f93f983524def3dca464469d2cf9f3e-Paper-round1.pdf
- **Am citit:** sectiunea 1 + partea despre sentiment analysis (LaRoSeDa)

## 1. Intrebarea articolului

Autorii propun o platforma pentru evaluarea si compararea modelelor NLP pentru limba romana, folosind aceleasi sarcini si seturi de date. Platforma ofera clasamente separate pentru fiecare sarcina, cu rezultate de referinta (baseline) pentru comparatie.

## 2. Cum foloseste LiRo datasetul LaRoSeDa

LiRo foloseste datasetul LaRoSeDa pentru partea de sentiment analysis, unde clasificam textul in functie de afectivitate, si anume pozitiv sau negativ, iar dataset-ul LaRoSeDa este singurul care exista pentru acest task in romana.

## 3. Rezultatul

Din Tabelul 1 reiese faptul ca s-a folosit F1 score, cu valoarea de 54,30%.

## 4. Limitari

- Pentru LaRoSeDa s-a folosit metrica F1, care are un scor de 54,30%, mult sub cel de 90,90% din articolul LaRoSeDa (Tabelul 2 din LaRoSeDa); nu sunt oferite explicatii suplimentare (Tabelul 1 din LiRo).
- La sentiment analysis, LiRo are un singur dataset, care contine date de la un singur site; deci un model poate fi bun pe acest tip de site-uri (e-commerce), dar pentru alte tipuri de site-uri poate sa nu fie la fel de precis.

## 5. Legatura cu proiectul nostru

Este a doua lucrare care foloseste dataset-ul nostru si mentioneaza ca este singurul dataset valabil in romana pentru sentiment analysis, folosit in cercetare. Scorul obtinut aici nu se poate compara cu scorul obtinut de noi, intrucat metrica folosita este diferita (accuracy vs. F1).
