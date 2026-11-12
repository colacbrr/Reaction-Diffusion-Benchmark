# Reaction-Diffusion Benchmark

Am construit acest exemplu ca să compar două feluri de a scrie aceeași simulare pe CPU: operații vectorizate NumPy și bucle compilate cu Numba. Întrebarea mea este cât durează fiecare implementare și cât de apropiate rămân rezultatele numerice când păstrez ecuațiile și starea inițială.

Contribuția proprie este implementarea celor două variante și fluxul care salvează configurația, mediul, ordinea măsurătorilor, statisticile și erorile. Modelul FitzHugh–Nagumo și explorarea implementărilor din [repository-ul lui Radu și Ioana Dogaru](https://github.com/radu-dogaru/fast-fhn-rd-cnn-simulators) oferă punctul de plecare; proiectul nu propune un model nou.

Raportul tehnic educațional și protocolul sunt descrise în [metodologie](docs/methodology.md). Exemplul poate fi reutilizat pentru studierea compromisurilor dintre vectorizare, compilarea buclelor și paralelizare.

Versiunea pregătită pentru distribuire este **1.0.0**. [PDF-ul final](output/portfolio/revised/Reaction-Diffusion%20Benchmark.pdf) și [instrucțiunile de reproducere](docs/publicare/reproducere.md) însoțesc codul și datele. Cele 13 teste și exemplul mic au fost verificate într-un mediu Python nou, instalat din lock-ul ediției P0.

## Utilizare

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/rd_benchmark.py --sizes 16 --iterations 20 --repeats 2 --threads 4
```

Începe cu acest caz mic. Experimentul complet folosit aici este:

```bash
python src/rd_benchmark.py --sizes 64 128 256 --iterations 300 --repeats 10 \
  --threads 4 --seed 42 --order alternate --order-seed 2026
```

Fiecare comandă creează automat `results/<timestamp-UTC>/`. Poți seta `--run-id nume-unic`; un director existent este refuzat. Rezultatele istorice din rădăcina `results/` și `figures/` rămân separate. `--output-dir` schimbă directorul părinte; graficele stau în interiorul aceleiași rulări.

Un experiment conține `config.json`, `environment.json`, copia sursei executate, `requirements-lock.txt`, CSV brut, sumar, statistici și `figures/`. Versiunile generale sunt în `requirements.txt`; pentru mediul ediției măsurate folosește lock-ul acesteia într-un mediu nou compatibil (Python 3.14.9 în această ediție).

Pentru a reface tabelele și graficele de timing din CSV, fără simulare:

```bash
python src/rd_report.py results/p0-controlled-20261108-v2 --output-dir /tmp/rd-report-refacut
```

Directorul de ieșire trebuie să fie nou. Imaginile câmpului final sunt generate în timpul simulării, nu reconstruite din CSV-ul de timing. `--help` descrie și `--vary-seed`, `--skip-numba` și ordinea fixă `--order numpy-first`.

## Rezultatul ediției P0

Ediția v2 corectează o etichetă tăiată în grafic; prima ediție este păstrată separat, iar alegerea ediției nu s-a făcut după timpi.

Date: [p0-controlled-20261108-v2](results/p0-controlled-20261108-v2/), 60 de măsurători, fără eliminarea vreuneia. CPU Intel Core i5-13600KF, Linux, Python 3.14.9, NumPy 2.4.6, Numba 0.66.0, TBB, 4 thread-uri Numba. Fiecare simulare are 300 de pași, cu seed 42; fiecare backend rulează primul de 5 ori pe grilă. Timing-ul include copiile, alocările și pașii simulării după warm-up pentru ambele backend-uri.

| N | NumPy medie / mediană (ms) | Numba medie / mediană (ms) | CV NumPy / Numba | Raport medii NumPy/Numba |
|---|---:|---:|---:|---:|
| 64 | 16.947 / 16.849 | 3.371 / 3.370 | 2.94% / 4.14% | 5.03 |
| 128 | 29.800 / 29.345 | 6.838 / 6.919 | 4.24% / 4.18% | 4.36 |
| 256 | 91.897 / 90.807 | 18.485 / 19.407 | 3.90% / 9.81% | 4.97 |

Eroarea absolută maximă între backend-uri, peste ambele câmpuri și toate repetările, este `2.563e-6`. Toate verificările de finitudine și apropiere au trecut. Percentilele și abaterea standard sunt în [sumarul complet](results/p0-controlled-20261108-v2/rd_benchmark_summary.csv).

Aceste rapoarte descriu această configurație și acest protocol. Nu izolează câștigul produs de paralelizare de cel produs de compilare, temporare sau `fastmath`. Nu generalizez la alte procesoare sau alte regimuri dinamice.

![Timpii medii ai ediției P0](results/p0-controlled-20261108-v2/figures/runtime_by_size.png)

## Limite

Acordul backend-urilor și testele pe o referință scalară verifică implementarea în cazurile testate; nu demonstrează convergența sau fidelitatea modelului fizic. Nu am făcut profilare. Studiul temporal de mai jos verifică sensibilitatea la dt în cazurile declarate; nu demonstrează convergența generală. Ediția P0 folosește numai `fastmath=True`; extensia P1 de mai jos compară cele două moduri. Nu numesc dinamica „excitabilă” doar din imagine. Timpii se pot schimba cu încărcarea sistemului, frecvența CPU și versiunile bibliotecilor.

Codul principal este în `src/rd_benchmark.py`, verificările în `tests/test_numerics.py`, iar [planul](docs/publicare/plan_imbunatatiri.md) documentează pașii P0 și P1 realizați. Documentul destinat publicării este [articolul revizuit pe două coloane](output/portfolio/revised/Reaction-Diffusion%20Benchmark.pdf), reconstruit după PDF-ul de prezentare al autorului. [Sursa LaTeX](docs/publicare/portfolio_article_template.tex) și [manifestul reviziei](output/portfolio/revised/revision_manifest.json) permit verificarea legăturii cu datele.

## Extensie P1: efectul fastmath

Am adăugat `--fastmath on|off|both` (implicit `on`, ca în P0). `off` selectează `numba_cpu_strict`; `both` compară NumPy, `numba_cpu` și `numba_cpu_strict` în aceeași rulare. Cele două variante Numba compilează același corp de funcție și folosesc aceeași echipă de thread-uri.

```bash
python src/rd_benchmark.py --sizes 16 --iterations 20 --repeats 6 --threads 4 --fastmath both
python src/rd_benchmark.py --sizes 64 128 256 --iterations 300 --repeats 12 \
  --threads 4 --seed 42 --order alternate --order-seed 2026 --fastmath both
```

Cu trei backend-uri, ordinea parcurge ciclic toate cele șase permutări, pornind de la un indice ales cu `order-seed`. Folosește un multiplu de șase repetări pentru echilibrare completă. Toate variantele au warm-up separat înaintea măsurătorilor.

[Experimentul P1](results/p1-fastmath-controlled-20261108/) are 108 măsurători și păstrează ediția P0 separată. Același CPU, 4 thread-uri Numba, 300 de pași, 12 repetări:

| N | Numba fără fastmath, medie (ms) | Numba cu fastmath, medie (ms) | Raport fără/cu fastmath |
|---|---:|---:|---:|
| 64 | 3.308 | 3.067 | 1.079 |
| 128 | 7.725 | 6.496 | 1.189 |
| 256 | 20.362 | 17.330 | 1.175 |

În această rulare, varianta cu `fastmath` a avut timpi medii mai mici. La N=256, CV este aproximativ 10.2% fără și 11.1% cu `fastmath`, deci variația trebuie citită alături de raport. Ambele moduri au trecut criteriul numeric; maximul comun al erorii față de NumPy este `2.563e-6`. Dezactivarea `fastmath` nu garantează egalitate bit cu bit cu expresiile NumPy.

`rd_fastmath_comparison.csv` exportă comparația directă pe repetări comune; `rd_benchmark_statistics.csv` identifică acum backend-ul Numba pe fiecare rând. Comanda `rd_report.py` reface și această comparație. Rezultatul izolează opțiunea de compilare în protocolul local, fără să explice ce transformări de instrucțiuni au produs diferența.

## Extensie P1: Numba serial și paralel

`--numba-mode parallel|serial|both` selectează modul de execuție (implicit `parallel`). Varianta serială compilează același corp de funcție cu `parallel=False`; nu folosește un kernel paralel limitat la un singur thread. `--fastmath` se aplică independent fiecărui mod.

```bash
python src/rd_benchmark.py --sizes 16 --iterations 20 --repeats 6 \
  --threads 4 --fastmath off --numba-mode both
python src/rd_benchmark.py --sizes 16 64 128 256 --iterations 300 --repeats 12 \
  --threads 4 --seed 42 --order alternate --order-seed 2026 \
  --fastmath off --numba-mode both
```

[Experimentul serial–paralel](results/p1-parallel-controlled-20261108/) conține toate cele 144 de măsurători: NumPy și două variante Numba fără fastmath, pe patru grile, cu 12 repetări. Numba serial execută bucla pe un thread, iar cel paralel are o echipă configurată de 4 thread-uri. Fiecare backend ocupă fiecare poziție de patru ori pe grilă.

| N | Numba serial, medie (ms) | Numba paralel, medie (ms) | Raport serial/paralel |
|---|---:|---:|---:|
| 16 | 0.272 | 1.504 | 0.181 |
| 64 | 4.142 | 3.474 | 1.192 |
| 128 | 16.131 | 7.212 | 2.237 |
| 256 | 63.654 | 21.167 | 3.007 |

La 16×16, serialul are timp mediu mai mic; la celelalte grile testate, paralelul are timp mediu mai mic. Aceste date arată de ce nu presupun că paralelizarea ajută la orice dimensiune. CV-ul paralelului este între 4.2% și 11.1%, iar al serialului între 1.0% și 3.7%. Compilarea serială și cea paralelă pot produce și alte transformări diferite; rapoartele nu reprezintă o măsurare pură a scalării cu numărul de thread-uri.

Toate verificările numerice au trecut; eroarea absolută maximă față de NumPy este `1.669e-6`. CSV-ul brut păstrează `parallel` și `numba_threads` per backend. `rd_parallel_comparison.csv` exportă mediile, medianele și comparația directă pe repetări comune, la aceeași valoare fastmath; `rd_report.py` îl reconstruiește fără simulare. `rd_fastmath_comparison.csv` identifică acum și `execution_mode`, pentru a separa comparațiile seriale de cele paralele.

Dacă selectezi simultan `--fastmath both --numba-mode both`, apar cinci backend-uri cu tot cu NumPy. Un ciclu complet al ordinii are atunci 120 de permutări; pentru experimente scurte este mai ușor de interpretat variația unui singur factor, ca în cele două extensii P1 de mai sus.

## Extensie P1: distribuția timpilor și medianele

Am generat [rapoarte derivate](results/reports/p1-distributions-20261108/README.md) pentru cele trei ediții controlate, folosind exclusiv CSV-urile salvate: 60 de puncte pentru P0, 108 pentru fastmath și 144 pentru serial–paralel. Nu am repetat simulările și nu am modificat directoarele experimentelor.

![Toate măsurătorile și medianele experimentului serial–paralel](results/reports/p1-distributions-20261108/parallel/runtime_distribution.png)

Fiecare panou reprezintă o grilă. Punctele arată timpii individuali, cutia intervalul dintre percentilele 25 și 75, linia neagră mediana, iar mustățile minimul și maximul. Numărul măsurătorilor apare lângă fiecare backend. Axa timpului este în milisecunde, pe scară logaritmică, cu limite proprii fiecărui panou; compară valorile de pe axe, nu distanțele între panouri. Deplasarea verticală a punctelor ajută doar la citire; nu codifică ordinea execuției.

În experimentul fastmath la N=256, intervalul observat este 14.948–20.616 ms cu fastmath și 17.057–24.459 ms fără. Medianele sunt 17.870 și 20.063 ms. Intervalele se suprapun, deși mediile diferă: raportul mediilor nu garantează că fiecare execuție cu fastmath este mai rapidă decât fiecare execuție fără. Acestea sunt intervale observate în 12 repetări, nu intervale de încredere sau estimări ale tuturor timpilor posibili.

```bash
python src/rd_report.py results/p1-parallel-controlled-20261108 \
  --output-dir /tmp/rd-distributii-refacute
```

Directorul de ieșire trebuie să fie nou. Rapoartele includ `runtime_distribution.png`, tabelele reconstruite, `source_measurements.csv`, copiile surselor și `report_metadata.json` cu hash-ul CSV-ului de intrare. Rulările viitoare ale benchmark-ului vor salva automat graficul distribuției în propriul director `figures/`.

## Extensie P1: erorile pentru u și v

CSV-ul brut salvează acum, separat pentru fiecare câmp, eroarea absolută maximă și medie, eroarea relativă maximă și medie și numărul de celule folosite. Calculez erorile în float64 din câmpurile float32, în afara timing-ului.

Eroarea relativă este `abs(actual-reference)/abs(reference)`, numai pentru `abs(reference) >= 1e-6`. Sub acest prag raportez eroarea absolută și numărul valorilor excluse din calculul relativ. Dacă nu există referințe eligibile, eroarea relativă este nedefinită (`NaN`, câmp gol în CSV), nu zero. Pragul este o convenție de raportare, distinctă de criteriul de acceptare `atol=1e-5`, `rtol=1e-4`.

```bash
python src/rd_benchmark.py --sizes 16 --iterations 20 --repeats 6 --threads 4 --fastmath both
python src/rd_benchmark.py --sizes 64 128 256 --iterations 300 --repeats 6 \
  --threads 4 --seed 42 --order alternate --order-seed 2026 --fastmath both
```

[Experimentul numeric](results/p1-errors-controlled-20261109/) păstrează 54 de măsurători cu ordine echilibrată. Toate verificările de finitudine și apropiere au trecut. Pentru N=256:

| Variantă Numba | Max. absolut u | Max. relativ u | Max. absolut v | Max. relativ v |
|---|---:|---:|---:|---:|
| cu fastmath | 2.325e-6 | 1.548e-4 | 7.749e-7 | 4.753e-5 |
| fără fastmath | 1.550e-6 | 3.461e-4 | 4.768e-7 | 3.079e-5 |

Valorile relative sunt fracții, nu procente. Maximele absolute și relative pot apărea în celule diferite. Varianta fără fastmath nu îmbunătățește uniform toate măsurile. Un maxim relativ peste `rtol` nu implică automat eșec: criteriul de acceptare include și componenta absolută.

[Sumarul numeric complet](results/p1-errors-controlled-20261109/rd_numerical_summary.csv) include toate grilele, mediile și numărătorile. În această ediție nu există referințe sub pragul `1e-6` în stările finale; politica pentru zero și valori mici este verificată prin teste cu valori cunoscute.

`final_fields_<N>.npz` păstrează ambele câmpuri ale fiecărui backend din ultima repetare; indexul este declarat în `config.json`. Am recalculat independent erorile acelei repetări din arhive. `rd_report.py` reconstruiește sumarul numeric din CSV. CSV-urile edițiilor vechi nu conțin informația necesară pentru calculul retrospectiv al erorilor relative; ele rămân neschimbate.

## Extensie P1: înjumătățirea pasului de timp

Am adăugat `src/rd_timestep.py` pentru compararea stărilor finale la același timp fizic. Pasul `dt` este transmis explicit către ambele implementări, fără modificarea parametrilor globali. Exemplul mic precedă studiul complet:

```bash
python src/rd_timestep.py --sizes 16 --base-steps 20 --threads 4
python src/rd_timestep.py --sizes 64 128 256 --base-dt 0.1 --base-steps 300 \
  --levels 3 --seed 42 --threads 4
```

[Studiul salvat](results/p1-timestep-controlled-20261109/) folosește `dt=0.1`, `0.05`, `0.025` și, respectiv, 300, 600, 1200 de pași. Timpul nominal este 30 în toate cazurile. NumPy și Numba paralel fără fastmath pornesc de la aceeași stare pentru fiecare grilă. Cele 18 simulări sunt un studiu numeric, cu o execuție per configurație; nu constituie un nou benchmark de performanță.

Comparam aproximările succesive, nu o soluție exactă. RMSE este rădăcina mediei pătratelor diferențelor element cu element. Pentru Numba fără fastmath:

| N | Câmp | RMSE: 0.1 vs 0.05 | RMSE: 0.05 vs 0.025 | Raport |
|---|---|---:|---:|---:|
| 64 | u | 0.024586 | 0.010628 | 2.313 |
| 64 | v | 0.007214 | 0.003391 | 2.128 |
| 128 | u | 0.024686 | 0.010680 | 2.311 |
| 128 | v | 0.007221 | 0.003396 | 2.126 |
| 256 | u | 0.024508 | 0.010617 | 2.308 |
| 256 | v | 0.007165 | 0.003372 | 2.125 |

La 256×256, diferența maximă pentru u între pașii 0.1 și 0.05 este aproximativ 0.0846, iar între 0.05 și 0.025 este 0.0428. Acordul foarte bun dintre backend-uri nu elimină această sensibilitate la discretizarea temporală.

Diferențele scad în cazurile testate. Ordinul observat `log2(D(dt,dt/2)/D(dt/2,dt/4))` variază aproximativ între 0.98 și 1.21, în funcție de câmp și normă. Trei niveluri, un timp final și o stare inițială nu demonstrează convergența generală sau o limită de eroare față de soluția continuă. Nu am făcut un studiu de convergență spațială.

Studiul salvează configurația și mediul, sursele, versiunile bibliotecilor, timpii informativi, verificările între backend-uri, diferențele și rapoartele de rafinare. Arhivele `fields_<N>.npz` conțin starea inițială și toate stările finale, pentru ambele backend-uri și toate nivelurile. Graficele și tabelele provin din aceeași rulare; rezultatele anterioare sunt păstrate.

![Diferențe între rafinări temporale succesive](results/p1-timestep-controlled-20261109/time_refinement.png)

## Refacerea documentului destinat publicării

```bash
python src/build_portfolio_pdf.py
```

Această comandă folosește Python standard și pdfLaTeX, cu pachetele LaTeX declarate în sursă. Generează articolul pe două coloane din tabelele și figurile edițiilor salvate, fără simulări noi. Rezultatul și sursa completă se află în `output/portfolio/revised/`; originalul autorului este păstrat în `output/portfolio/original/`. Nu înlocuiește automat fișiere din alte directoare.

Pentru o reconstrucție separată și verificarea provenienței și a textului PDF-ului:

```bash
python src/build_portfolio_pdf.py --output-dir /tmp/rd-articol-refacut
python src/verify_publication.py /tmp/rd-articol-refacut
```

Directorul indicat trebuie să fie nou. Sunt necesare și fonturile TeX Gyre Termes; verificatorul folosește `pdftotext` din Poppler. [Ghidul de reproducere](docs/publicare/reproducere.md) enumeră resursele LaTeX și comenzile de inspecție. Aspectul PDF-ului a fost verificat cu TeX Live 2026; alte versiuni de randare pot schimba paginarea.

## Verificări automate

[Fluxul CI](.github/workflows/checks.yml) execută testele, un exemplu mic și verificarea PDF-ului salvat. Folosește Python 3.14.9 și lock-ul P0. Nu aplică praguri de viteză pe runner-ul GitHub și nu publică automat artefacte. Configurația este pregătită; prima execuție pe GitHub se verifică după încărcarea versiunii.
