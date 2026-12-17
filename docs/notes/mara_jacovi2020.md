# Fișă de lectură: Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?

- Referința: Alon Jacovi, Yoav Goldberg (2020). Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness? ACL 2020, paginile 4198–4205. https://aclanthology.org/2020.acl-main.386
- Am verificat referința pe: ACL Anthology, 15.12.2026
- Tip: articol publicat la conferința ACL. E un articol de opinie, nu are experimente.
- Ce am citit: secțiunile 1, 2, 6, 8, 9 și secțiunea 5 (pentru întrebarea 3)

## 1. Întrebarea articolului

Când un model ne dă o explicație pentru decizia lui, de unde știm că explicația spune adevărul despre cum a decis modelul? Și cum ar trebui să verificăm asta?

## 2. Metoda și datele

Autorii nu fac experimente și nu folosesc date. Ei adună ce s-a scris înainte despre explicațiile modelelor, pun ordine în termeni și spun cum ar trebui făcute evaluările de acum înainte.

## 3. Cum au evaluat și ce au obținut

Articolul nu are cifre sau tabele, pentru că e un articol de opinie. Ideile principale sunt:

Există două lucruri diferite pe care le putem cere de la o explicație. Poate fi plauzibilă, adică să sune convingător pentru un om, sau poate fi fidelă, adică să descrie ce a făcut cu adevărat modelul. O explicație poate să sune foarte bine și totuși să nu aibă legătură cu ce s-a întâmplat în model. Autorii spun că e periculos să le confunzi, mai ales în situații importante, și dau exemplul unui judecător care ar avea încredere într-o explicație care doar sună bine.

În secțiunea 6 arată că testele de fidelitate de până acum se bazează pe trei idei: două modele care decid la fel ar trebui să aibă aceeași explicație, intrări asemănătoare ar trebui să aibă explicații asemănătoare, și unele cuvinte din text contează mai mult decât altele, independent unele de altele. Pe ultima o numesc presupunerea de liniaritate și spun că a fost criticată.

În secțiunea 8 spun că nu are sens să zicem doar „fidelă” sau „nefidelă”, pentru că orice explicație a unui model complicat e o simplificare și va avea mereu excepții. Propun să măsurăm cât de fidelă e o explicație, pe o scară, nu cu da sau nu.

În concluzie, fidelitatea trebuie verificată separat de cât de convingătoare pare explicația, și trebuie judecată în trepte.

## 4. Limitări

Autorii spun că ideea de fidelitate „pe trepte” nu e încă definită clar și lasă asta ca problemă deschisă. Eu am observat că nu testează nimic din ce propun și că se gândesc mai ales la rețele neuronale, unde nu știi ce se întâmplă înăuntru. La un model liniar ca al nostru problema e mult mai simplă, pentru că știm exact cum se ia decizia.

## 5. Legătura cu proiectul nostru

Ce putem prelua: comparăm răspunsul LLM-ului cu ce a calculat clasificatorul, nu cu eticheta reală și nu cu ce i s-ar părea unui om. Explicăm și cazurile în care clasificatorul greșește, cum recomandă autorii. Și măsurăm în mai multe feluri, nu doar „corect / greșit”: dacă a nimerit decizia, cât de aproape e logitul și dacă a ales cuvintele care chiar au contat.

Ce e diferit la noi: clasificatorul nostru e liniar, deci pentru el presupunerea de liniaritate chiar e adevărată și știm exact contribuția fiecărui cuvânt. Nu încercăm să explicăm o rețea neuronală, ci verificăm dacă un LLM poate citi corect un model simplu. Datele sunt în română, iar LLM-urile le-am folosit gratuit, din interfața web sau API-uri gratuite.

Un exemplu din pilotul nostru (10 documente, rezultate preliminare): Claude, ChatGPT, Gemini și GPT-OSS au luat toate aceeași decizie ca clasificatorul, dar doar Claude, ChatGPT și GPT-OSS au calculat și logitul aproape exact. Gemini a greșit logitul în medie cu aproape 0.9. Deci toate sunt fidele la nivelul deciziei, dar nu toate la nivelul calculului, ceea ce se potrivește cu ideea de fidelitate pe trepte din articol.

## 6. Răspunsurile mele la întrebările urmărite

1. Diferența dintre plauzibil și fidel: o explicație plauzibilă convinge un om, una fidelă spune ce a făcut de fapt modelul. Se poate să ai una fără cealaltă.
2. De ce nu întrebăm oamenii dacă explicația sună bine: pentru că un om nu știe ce s-a întâmplat în model, deci poate să judece doar dacă explicația e convingătoare, nu dacă e adevărată.
3. Ce recomandă autorii și ce se aplică la noi: să spunem clar că evaluăm fidelitatea, să nu ne bazăm pe părerea oamenilor sau pe etichetele lor, să explicăm și predicțiile greșite și să măsurăm pe trepte. La noi, listele top_positive și top_negative le comparăm cu contribuțiile reale din clasificator, nu cu ce cuvinte ni s-ar părea nouă importante.
4. De ce ajută că modelul e liniar: decizia e doar suma contribuțiilor plus interceptul, deci știm sigur motivul fiecărei predicții și putem verifica direct dacă explicația LLM-ului e corectă. La o rețea neuronală n-am putea face asta.

## 7. Ce nu am înțeles / ce vreau să discut cu echipa

Cum am putea spune concret cât de fidel e un LLM la noi? E suficient să ne uităm împreună la agreement, la eroarea logitului și la cuvintele alese?
