# Fisa: LaRoSeDa (Tache, Gaman, Ionescu, EACL 2021)

- **Link:** https://aclanthology.org/2021.eacl-main.81.pdf
- **Am citit:** sectiunile 1, 3, 5

## 1. Intrebarea articolului

Putem face un model de sentiment analysis pentru o limba studiata mai putin, cum este limba romana, si care nu dispune de un dataset foarte mare? Articolul compara mai multe metode de clasificare a textelor in limba romana.

## 2. Datele (de unde, cate, cum s-a pus eticheta)

Datele au fost colectate din review-urile unor produse de pe unul dintre cele mai mari site-uri de e-commerce din Romania si constau in 15.000 de review-uri negative si pozitive ale produselor respective. Avem 7500 de review-uri pozitive si 7500 de review-uri negative. Avem un total de 235.474 de cuvinte in textele pozitive si 304.813 in textele negative. Datele contin:

- textul fiecarui review;
- numarul de stele (rating-ul), care ajuta la asignarea unei etichete textului review-ului, si anume: review-urile cu 4–5 stele au primit eticheta pozitiva, iar cele cu 1–2 stele eticheta negativa.

Din cele 7500 de review-uri negative, 5561 sunt notate cu 1 stea, in timp ce dintre cele 7500 pozitive, 6238 sunt notate cu 5 stele. Avem in medie 36 de cuvinte/review. In general, in review-urile negative avem mai multe cuvinte, deoarece utilizatorii incearca sa explice ce este in neregula cu produsul.

In ceea ce priveste prelucrarea datelor, literele au fost transformate in lowercase si au fost eliminate semnele de punctuatie.

## 3. Ce au facut si ce rezultate au

Pentru rezultatele de benchmark s-au comparat k-means si SOM. Pe LaRoSeDa avem 2 seturi de rezultate:

- unul bazat pe train-test split;
- unul bazat pe 10-fold cross-validation.

In primul tabel cu rezultate observam ca cel mai bun rezultat este dat de HISK + BOWE-BERT + SOM = 90,90% accuracy pe test (Tabelul 2).

Pe MOROCO, un dataset cu articole de stiri in romana si in dialectul moldovenesc, SOM depaseste k-means si pe acest dataset. Cel mai bun rezultat este din nou obtinut prin combinarea HISK + BOWE-BERT + SOM (73,35%) (Tabelul 3).

SOM functioneaza mai bine decat k-means deoarece in limbajul natural unele cuvinte apar foarte des, iar majoritatea apar mult mai rar. SOM tine cont mai bine de distributia si densitatea reprezentarilor cuvintelor; in schimb, k-means nu modeleaza explicit aceasta densitate. Astfel, clusterele generate de SOM se apropie mai mult de distributia naturala a cuvintelor.

## 4. Limitari

- Dataset relativ mic (doar 15.000 de review-uri); pe un dataset mai mare rezultatele s-ar putea schimba.
- Toate recenziile sunt de pe un singur site.
- Recenziile cu 3 stele lipsesc, iar impartirea este perfect 50/50, ceea ce nu ar fi conform cu realitatea.
- Articolul nu prezinta si diferentele de cost computational.
- Dataset-ul poate contine etichete incorecte; de exemplu, in review-urile de 4–5 stele putem avea si aspecte negative, nu doar pozitive.

## 5. Legatura cu proiectul nostru

Pentru proiectul nostru am folosit acelasi dataset: https://github.com/ancatache/LaRoSeDa.

In acest articol se ajunge la ~90% accuracy, in timp ce LR-ul nostru ajunge la ~70–75%. Ei voiau cel mai bun clasificator posibil, asa ca au folosit BERT, un model care intelege limba, si tot vocabularul, adica zeci de mii de cuvinte. Noi folosim doar 100 de cuvinte si un model foarte simplu (TF-IDF + LR). Pierdem multa informatie: cu 100 de cuvinte, majoritatea cuvintelor dintr-un review nu sunt vazute.

Noi am ales intentionat un model mai slab, pentru ca scopul nostru era ca un LLM sa poata citi si intelege ponderile unui model. Noi avem doar 100 de ponderi, care incap usor intr-un prompt, pe cand BERT are sute de milioane. De asemenea, la LR fiecare pondere apartine unui cuvant, deci se poate interpreta, pe cand la BERT nu exista asa ceva. Pe scurt, sacrificam din accuracy ca sa avem un model pe care un LLM sa-l poata citi.

Din articol putem vedea cat de bine se poate clasifica acest dataset (90% accuracy), deci este un punct de referinta. Ne spune si ca sarcina e rezolvabila: diferenta de la 90 la 70 vine din reprezentarea noastra simplificata, nu din date slabe.
