# Reaction-Diffusion - plan pentru un benchmark util și reproductibil

## Ce este proiectul

Titlu de lucru: „Simularea unei rețele FitzHugh-Nagumo în Python: verificarea numerică și comparația NumPy-Numba CPU”. Titlul original se poate păstra dacă secțiunile descriu această delimitare.

Scop: să arăt cum se schimbă implementarea și timpul de execuție când trec de la operații vectorizate cu temporare la un kernel compilat, fără să schimb ecuațiile și starea inițială. Utilitatea este un exemplu inspectabil de optimizare a unei simulări, nu o nouă metodă reaction-diffusion.

Întrebarea principală: „În ce condiții varianta Numba este mai rapidă și cât de apropiate sunt rezultatele numerice?” Întrebarea secundară: „Cât de mult depind concluziile de cronometrare, numărul de thread-uri și dimensiunea grilei?”

## Situația inițială

Această secțiune descrie punctul de plecare, înainte de implementarea P0.

Există două backend-uri, seed comun, warm-up Numba, export CSV și grafice. Cele 60 de măsurători istorice susțin mediile raportate, dar unele au variație mare. NumPy rulează primul în fiecare pereche. Copiile și alocările nu intră identic în ferestrele cronometrate. Nu există o demonstrație independentă a convergenței schemei doar prin acordul dintre backend-uri.

Fișier principal: `src/rd_benchmark.py` din repository-ul Reaction-Diffusion-Benchmark. Statisticile recalculate sunt disponibile în dosarul S1, dar trebuie integrate în fluxul proiectului pentru a deveni parte a versiunii distribuite.

## P0 - implementări înainte de o nouă versiune cu rezultate de benchmark

| Pas | Implementare propusă | Dovada de acceptare | Efort activ estimat |
|---|---|---|---|
| 1 | Export `environment.json`: CPU exact, OS, Python, biblioteci, backend threading și thread-uri efective | Fiecare rulare are metadate proprii; valorile lipsă sunt marcate explicit | 5-10 min |
| 2 | Opțiune de alternare NumPy/Numba și logarea ordinii; warm-up pentru ambele | CSV-ul include ordinea și numărul repetării; seed-ul ordinii este salvat | 5-10 min |
| 3 | Același contract de timing: pregătire în afara cronometrului pentru ambele sau timp total inclus pentru ambele | Codul și documentația precizează exact ce operații sunt cronometrate | 5-10 min pentru o abordare simplă; separarea kernel/end-to-end poate cere mai mult |
| 4 | Export mediană, percentile și CV, pe lângă medie | Aceleași agregări se pot reface automat din CSV-ul brut | 5-10 min |
| 5 | Verificări numerice mici: o actualizare pe o grilă cunoscută, margini periodice, input nemodificat și comparație cu o referință scalară | Erorile detectează schimbarea intenționată a unui vecin sau semn; toleranța float32 este explicată | 2-3 intervenții de 5-10 min |
| 6 | O rulare nouă controlată, pe aceleași trei grile și un număr declarat de repetări | CSV, configurație și grafice provin din aceeași rulare, fără selectarea doar a măsurătorilor favorabile | Lansare/analiză 5-10 min; execuția se măsoară separat |

Testele numerice sunt importante aici deoarece o optimizare care schimbă dinamica nu răspunde întrebării proiectului. Nu sunt necesare teste pentru fiecare linie sau fiecare etichetă de grafic.

## P1 - implementări care întăresc explicația

- [x] Un mod fără fastmath și unul cu fastmath, pentru a separa efectul aproximărilor numerice de restul optimizării. Păstrăm același număr de thread-uri în comparație.
- [x] Un exemplu mic cu Numba serial și Numba paralel, pentru a observa costul paralelizării. Nu atribuim tot câștigul paralelismului dacă nu l-am izolat.
- [x] Grafic cu distribuția timpilor individuali și mediane; graficul mediei singure poate ascunde variația.
- [x] Compararea erorilor pentru u și v separat, inclusiv eroare relativă cu tratament explicit aproape de zero.
- [x] Verificare prin înjumătățirea pasului de timp la același timp fizic, nu la același număr de iterații. Dacă schimbăm rezoluția spațială pe un domeniu fizic fix, trebuie definit dx și factorul 1/dx²; nu tratăm automat schimbarea lui N ca studiu de convergență spațială.

Fiecare opțiune poate începe ca intervenție de 5-10 minute, dar executarea și interpretarea tuturor comparațiilor depășesc un singur interval. Pentru prima versiune publică nu este necesară explorarea tuturor regimurilor dinamice.

## Modificări în documentație, în structura existentă

- Introducere: motivul personal pentru alegerea simulării și ce problemă practică de implementare urmăresc. Atribuirea modelului și a materialelor Prof. Dogaru.
- Model: ecuațiile, convenția de semne, domeniul discret, condițiile periodice, dtype și ce înseamnă o iterație. Nu numim regimul „excitabil” numai pe baza unei imagini.
- Metodologie: comanda exactă, warm-up, pregătirea stării, ordinea rulărilor, thread-uri și operațiile cronometrate.
- Rezultate: o singură ediție identificabilă a datelor; tabel cu medie, mediană și variație, plus erori numerice.
- Discuție: observațiile separate de explicațiile posibile despre cache/SIMD. Un p-value mic nu validează protocolul în sine.
- Limite: sistemul local, dimensiunile testate, lipsa profilării și limitele validării numerice.
- Concluzie: ce am construit, ce am măsurat și în ce situații poate reutiliza altcineva implementarea.

Formulare propusă pentru contribuție: „Am implementat aceeași actualizare numerică în două variante CPU și am construit un flux care salvează configurația, măsurătorile și eroarea dintre rezultate. Exemplul poate fi folosit pentru studierea compromisurilor dintre vectorizare și compilarea buclelor.”

## Ce nu merită adăugat acum

Un backend GPU, animații elaborate sau un dashboard nou ar extinde proiectul fără să rezolve incertitudinile actuale de timing. Sunt P2, după ce experimentul CPU este clar și repetabil.

## Prag pentru distribuire

- [x] O comandă de exemplu funcționează într-un mediu documentat.
- [x] Verificările numerice de bază trec.
- [x] Tabelele și graficele se generează din aceeași rulare salvată.
- [x] Afirmațiile de accelerare menționează protocolul și configurația.
- [x] Codul și PDF-ul se referă la aceeași versiune.

Dacă rularea nouă nu este gata, materialul poate rămâne un raport al experimentului istoric, declarat astfel. Nu amestecăm statisticile istorice cu un protocol nou prezentat ca și cum ar fi fost folosit atunci.

## Starea implementării

P0 și toate cele cinci extensii P1 sunt implementate. Edițiile rămân separate:

| Experiment | Director | Conținut |
|---|---|---|
| Comparația principală | `results/p0-controlled-20261108-v2/` | 60 de măsurători, metadate, ordine alternată și statistici |
| Fastmath | `results/p1-fastmath-controlled-20261108/` | 108 măsurători cu opțiunea activată/dezactivată |
| Serial–paralel | `results/p1-parallel-controlled-20261108/` | 144 de măsurători, inclusiv grila mică |
| Erori pe câmp | `results/p1-errors-controlled-20261109/` | 54 de măsurători și câmpurile finale ale ultimei repetări |
| Rafinare temporală | `results/p1-timestep-controlled-20261109/` | 18 simulări la același timp final |

Exemplele mici, piloții și ediția P0 inițială sunt păstrate. Graficele distribuțiilor sunt reconstruibile din CSV, fără rularea simulărilor.

Documentul destinat publicării este articolul pe două coloane din `output/portfolio/revised/`, cu sursa în `portfolio_article_template.tex`. El citează repository-ul lui Radu și Ioana Dogaru și repository-ul propriu. Raportul separat din `output/pdf/` este material de lucru anterior. Documentația curentă nu mai tratează bibliografia sau P1 ca fiind incomplete.

## Pregătirea versiunii publice

- [x] Diacritice românești vizibile și corecte la extragerea textului PDF.
- [x] Revizie de redactare și bibliografie, cu forma C. Colăcel.
- [x] Instrucțiuni separate pentru mediul Python și pentru generarea articolului cu LaTeX.
- [x] Opțiune de generare într-un director nou și manifest cu căi relative.
- [x] Verificare automată a provenienței și a textului documentului.
- [x] Flux CI pentru teste, exemplu mic și verificarea PDF-ului salvat.

Validarea într-un mediu curat și identificarea ediției sunt descrise în `reproducere.md`. Execuția CI pe GitHub se verifică după încărcarea commit-ului. Publicarea online este un pas separat.

## Experimente ulterioare, opționale

Profilarea timpului și a alocărilor poate orienta o eventuală implementare NumPy cu mai puține temporare. Scalarea aceluiași kernel paralel la numere diferite de thread-uri poate izola mai bine efectul echipei de execuție. Ambele necesită experimente distincte, exemplu mic și verificări numerice, fără înlocuirea datelor actuale.
