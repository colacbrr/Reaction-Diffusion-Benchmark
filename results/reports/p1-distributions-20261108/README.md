# Distribuții ale măsurătorilor salvate — 2026-11-08

Acestea sunt rapoarte derivate din experimente existente, fără simulări noi. Directoarele experimentelor sursă nu au fost modificate.

| Raport | Experiment sursă | Măsurători | Grafic |
|---|---|---:|---|
| P0 | `p0-controlled-20261108-v2` | 60 | [Distribuție P0](p0/runtime_distribution.png) |
| Fastmath | `p1-fastmath-controlled-20261108` | 108 | [Distribuție fastmath](fastmath/runtime_distribution.png) |
| Serial–paralel | `p1-parallel-controlled-20261108` | 144 | [Distribuție serial–paralel](parallel/runtime_distribution.png) |

În fiecare panou: o grilă, toate măsurătorile ca puncte, cutia între percentilele 25 și 75, linia neagră la mediană, mustăți de la minim la maxim. Nu se elimină outlieri. Axa timpului este logaritmică în ms; limitele diferă între panouri. Deplasarea verticală a punctelor nu codifică repetarea sau ordinea backend-urilor.

Fiecare raport păstrează CSV-ul brut ca `source_measurements.csv`, copii ale surselor de raportare, tabele reconstruite și `report_metadata.json`. Manifestul înregistrează hash-ul intrării, identificatorul rulării sursă, numărul de rânduri, versiunile bibliotecilor și faptul că nu s-a repetat simularea. Sursa de postprocesare poate diferi de copia sursei benchmark-ului arhivată la experiment; ecuațiile și măsurătorile nu sunt recalculate.

Exemplu de reproducere, din rădăcina repository-ului, într-un director nou:

```bash
python src/rd_report.py results/p1-parallel-controlled-20261108 \
  --output-dir /tmp/rd-distributii-refacute
```

Comanda poate fi aplicată și celorlalte două directoare sursă. Statisticile sunt calculate din măsurătorile copiate, nu din valori rotunjite în README. Schemele tabelelor folosesc versiunea curentă a raportorului; pentru schema originală a unei ediții se consultă sursa arhivată a acelei ediții.
