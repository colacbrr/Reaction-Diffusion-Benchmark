# Metodologie — protocol P0 și extensii P1

## Scop și contribuție

Compar aceeași actualizare numerică în NumPy și Numba CPU, cu verificări independente pe cazuri mici și cu date brute păstrate. Contribuția mea este implementarea și protocolul inspectabil. Modelul FitzHugh–Nagumo și [repository-ul lui Radu și Ioana Dogaru](https://github.com/radu-dogaru/fast-fhn-rd-cnn-simulators) constituie punctul de plecare. Nu revendic o metodă nouă de reaction-diffusion.

## Modelul discret

Domeniul este o grilă `N × N`, cu pas spațial convențional `dx=1` și condiții periodice pe ambele axe. Pentru fiecare câmp `w`:

```text
L(w)[i,j] = w[i-1,j] + w[i+1,j] + w[i,j-1] + w[i,j+1] - 4*w[i,j]
u_next = u + dt * (u*(c - u*u/3) - v + du*L(u))
v_next = v + dt * (-eps*(u - b*v + a) + dv*L(v))
```

Indicii vecinilor sunt luați modulo dimensiunea axei. Un pas Euler explicit calculează simultan ambele câmpuri din starea veche. Parametrii nominali sunt `dt=0.1`, `a=-0.1`, `b=1.3`, `eps=-0.1`, `c=1`, `du=0.5`, `dv=1`. Semnul minus din fața lui `eps` este parte a convenției implementate; `eps` este negativ. Configurația salvează valorile efectiv reprezentate în `float32`.

Câmpurile și parametrii sunt `float32`. Inițial, `v=0`; `u=0` în afara unei perturbații centrale uniforme în `[-0.5,0.5)`, generată cu `numpy.random.default_rng(seed)`. Raza peticului este `min(N//2, max(4,N//24))`. La repetări, starea este identică implicit; `--vary-seed` folosește `seed+repeat` și schimbă întrebarea experimentului.

Creșterea lui N mărește domeniul discret la `dx=1`; nu reprezintă rafinarea unui domeniu fizic fix și nu este un studiu de convergență spațială.

## Contractul de măsurare

NumPy folosește `np.roll`, expresii vectorizate și temporare la fiecare pas. Numba folosește bucle explicite, buffere reutilizate, `njit(parallel=True, fastmath=True)` și `prange` pe prima axă.

Pentru fiecare dimensiune, ambele backend-uri execută mai întâi două iterații neincluse în măsurători. Astfel, compilarea JIT și inițializarea runtime-ului sunt în afara timing-ului. Warm-up-ul nu garantează aceeași stare a cache-urilor sau aceeași temperatură CPU.

`time.perf_counter()` începe înaintea copierii lui `u0` și `v0` în fiecare backend și se oprește după ultima iterație. Include copiile interne, alocările necesare, lansarea kernelului Numba și toate calculele simulării. Generarea stării inițiale, warm-up-ul, comparațiile numerice și exporturile sunt în afară. Numărul alocărilor poate diferi: aceasta este o caracteristică a implementărilor comparate. Nu raportăm separat un timp de kernel fără alocări.

La fiecare dimensiune, `default_rng(order_seed)` alege primul backend al primei perechi; ordinea se inversează la fiecare repetare. Pentru un număr par de repetări, fiecare backend începe jumătate dintre perechi. CSV-ul păstrează `repeat` (de la 0), `initial_seed`, `order_seed`, `order`, `order_position` (de la 1) și `run_id`. Ordinea inițială depinde și de lista ordonată a dimensiunilor. `--order numpy-first` permite reproducerea unei ordini fixe, dar nu este protocolul ediției noi.

## Mediul și trasabilitatea

Comanda completă se află în [README](../README.md) și în `config.json`. Ediția `p0-controlled-20261108-v2` folosește 64, 128, 256, 300 de pași, 10 repetări per backend, seed 42, order-seed 2026 și 4 thread-uri Numba. Starea finală corespunde timpului convențional 30.

`environment.json` este colectat după warm-up: CPU exact, OS, Python, versiuni biblioteci, afinitate CPU, variabile de mediu pentru thread-uri, numărul configurat efectiv în runtime-ul Numba și stratul de threading (TBB în ediția nouă), configurația de compilare NumPy și rezoluția ceasului. Numărul Numba este dimensiunea echipei configurate, nu o măsurare a ocupării fiecărui nucleu. Operațiile NumPy din această simulare nu apelează produse matriceale BLAS. Inventarul pool-urilor native este opțional prin `threadpoolctl`; în mediul măsurat lipsește și este `null`. `null` marchează explicit informația indisponibilă, nu zero thread-uri.

Se salvează și o copie a scriptului executat, SHA-256, commit-ul de bază, starea Git și versiunile pachetelor instalate. Rularea a fost realizată cu modificări necomise: copia și hash-ul sursei identifică implementarea exactă, nu doar commit-ul de bază. Lock-ul nu garantează disponibilitatea acelorași pachete pe orice OS sau Python.

Fiecare rulare are un director nou; reutilizarea numelui este refuzată. CSV-ul brut este actualizat după fiecare pereche completă. `status=running` indică o rulare neterminată; `complete` sau `numerical_failure` sunt scrise după export. Un eșec numeric păstrează datele și returnează codul 1. Datele istorice din directoarele rădăcină nu sunt reinterpretate ca rezultate ale acestui protocol.

## Verificarea numerică

`python -m unittest discover -s tests -v` verifică:

- o grilă asimetrică, dreptunghiulară, cu o referință scalară în aritmetică float64, pentru 0, 1 și 7 pași;
- un impuls într-un colț, care trebuie să influențeze vecinii de peste ambele margini periodice;
- intrări nemodificate și ieșiri float32;
- finitudine și apropiere între backend-uri după 300 de pași pe 16×16.

Toleranța referinței mici este `atol=2e-7`, `rtol=2e-6`, pentru rotunjirea float32 și reordonarea operațiilor. La traiectorii de 300 de pași folosesc `atol=1e-5`, `rtol=1e-4`: erorile locale se pot acumula, iar `fastmath` permite reordonări. Criteriul este `abs(actual-reference) <= atol + rtol*abs(reference)` pentru fiecare element; componenta absolută tratează valorile apropiate de zero. Pragurile sunt criterii inginerești pentru aceste cazuri, nu limite de eroare demonstrate.

În pregătirea ediției am introdus separat, doar în memorie, un vecin greșit și semnul `+v` în loc de `-v` în NumPy. Testul grilei asimetrice a respins ambele mutații. Aceste modificări nu au fost păstrate în sursă.

La fiecare pereche măsurată, ambele câmpuri trebuie să fie finite și apropiate de rezultatul NumPy cu toleranțele lungi. CSV-ul păstrează verdictul, erorile absolute maxime pentru `u` și `v`, maximul comun, media erorilor absolute și extremele câmpurilor. NumPy este o referință de comparație, nu o soluție exactă. Imaginile finale reprezintă `u` din ultima repetare a grilei maxime.

## Statisticile și rezultatul

Măsurătorile individuale sunt în `rd_benchmark_results.csv`. Sumarul grupează după backend și dimensiune: medie, abatere standard de eșantion (`ddof=1`), mediană, percentile 5/25/75/95 cu interpolare liniară și `CV=std/mean`. Cu o singură repetare, std și CV nu sunt definite. Nu se elimină outlieri. Unitățile normalizate sunt ms/pas și ns/celulă/pas.

Tabelul statistic folosește perechi după repetare, raportul mediilor NumPy/Numba și, când SciPy este disponibil și există minimum două perechi, testul t pereche. P-value-ul nu validează protocolul sau independența observațiilor; repetările consecutive pot fi corelate. Graficele de timing și de raport folosesc mediile acelorași rânduri. `src/rd_report.py` reconstruiește aceste tabele și grafice din CSV într-un director nou.

În ediția controlată sunt toate cele 60 de măsurători. Rapoartele mediilor sunt 5.03, 4.36 și 4.97 pentru N=64,128,256; eroarea absolută maximă este `2.563e-6`. Tabelul complet cu medii, mediane și CV este în README. Aceste observații sunt locale: nu atribui câștigul exclusiv SIMD, cache-ului sau paralelizării fără experimente care să le izoleze.

Pilotul cu 30 de pași și două repetări pe cele trei grile a estimat circa 1.73 s de timing pentru experimentul complet. Suma măsurătorilor complete a fost circa 1.67 s; fluxul complet, de la parsarea argumentelor până la export, a durat circa 2.61 s (importurile sunt în afara acestui interval). Execuția experimentelor este separată de intervențiile active asupra codului și documentației. Exemplul mic și pilotul sunt păstrate separat ca `p0-smoke-20261108` și `p0-pilot-20261108`; ele nu intră în tabelul ediției controlate.

## Limite și reutilizare

Un singur sistem local, trei dimensiuni, un set de parametri și o stare inițială nu descriu toate regimurile dinamice. Nu am fixat frecvența CPU și nu am izolat sistemul de alte procese. Nu am măsurat ocuparea efectivă pe nuclee, memoria sau profilul instrucțiunilor. Studiul prin înjumătățirea lui dt și comparațiile `fastmath=False` și Numba serial–paralel sunt documentate în extensiile de mai jos. Acordul a două backend-uri poate coexista cu o eroare comună de model sau de discretizare.

Raportul poate servi drept exemplu educațional de comparație verificabilă și drept punct de plecare pentru alte configurații. Articolul destinat publicării este generat din edițiile identificate mai jos și citează repository-ul sursă în introducere și bibliografie.

Ediția inițială `p0-controlled-20261108` este păstrată. Am reluat întregul experiment ca `v2` după scurtarea etichetei verticale a graficului de raport, care era tăiată. Contractul de timing și verificările nu s-au schimbat; nu am selectat ediția după performanță.

## Extensie P1 — comparație controlată fastmath

Ediția `p1-fastmath-controlled-20261108` este un experiment separat, nu o înlocuire a rezultatelor P0. Sunt trei backend-uri: NumPy, Numba paralel cu `fastmath=True` și Numba paralel cu `fastmath=False`. Cele două dispatchere Numba sunt compilate din același corp Python; selecția dispatcher-ului este înaintea cronometrului. Ecuațiile, starea inițială și contractul de timing rămân identice. `strict` numește absența opțiunii fastmath, nu o soluție exactă sau o garanție de egalitate cu NumPy.

Comanda completă și rezultatul tabelar sunt în secțiunea P1 din README. Parametrii sunt cei P0: 64/128/256, 300 pași, seed 42, order-seed 2026, 4 thread-uri. Folosesc 12 repetări per backend și dimensiune, deci 108 măsurători. `--fastmath on` păstrează selecția implicită anterioară, `off` selectează doar Numba fără fastmath alături de NumPy, iar `both` include toate trei variantele.

Pentru trei backend-uri, `--order alternate` este extins la ciclul tuturor celor șase permutări, în ordinea produsă de `itertools.permutations` pe lista NumPy/cu fastmath/fără fastmath. RNG-ul alege indicele de pornire al ciclului pentru fiecare dimensiune. În 12 repetări, fiecare ordine apare de două ori, iar fiecare backend ocupă fiecare poziție de patru ori. Pentru două backend-uri, regula continuă să alterneze cele două ordini. Pentru `numpy-first`, lista rămâne fixă. CSV-ul include și valoarea `fastmath` per măsurătoare; `config.json` descrie opțiunile per backend în cheia `backends`.

Toate variantele primesc warm-up separat de două iterații la fiecare dimensiune. Testele numerice existente acoperă acum și varianta fără fastmath, inclusiv grila scalară independentă, marginile, intrările nemodificate și 300 de pași. Un test statistic suplimentar verifică faptul că o repetare lipsă nu asociază stări diferite: comparațiile sunt îmbinate după `repeat`, cu unicitate verificată. `rd_benchmark_statistics.csv` are o coloană `backend` suplimentară față de schema P0. Pentru date exclusiv NumPy exportă un tabel statistic fără rânduri; nu inventează o comparație cu Numba.

`rd_fastmath_comparison.csv` folosește repetările comune ale celor două moduri Numba și salvează mediile, medianele, diferența medie fără minus cu fastmath și raportul mediilor fără/cu fastmath. Nu folosim media rapoartelor individuale. Reconstrucția cu `rd_report.py` reproduce și acest tabel. Datele sau CSV-urile din edițiile P0 nu sunt modificate; pentru schema statistică originală se poate folosi copia sursei din acea ediție.

Pilotul `p1-fastmath-pilot-20261108` (30 de pași, șase repetări) a estimat circa 2.53 s de simulare pentru experimentul complet. Suma timpilor compleți este 2.37 s; fluxul de după importuri, inclusiv warm-up și exporturi, a durat 3.86 s. Exemplul mic `p1-fastmath-smoke-20261108` precede pilotul și nu intră în rezultatele finale.

Nu am eliminat nicio măsurătoare. Toate cele 108 verdicturi numerice sunt pozitive, cu eroare maximă comună `2.563e-6` față de NumPy. Rapoartele mediilor fără/cu fastmath sunt 1.079, 1.189 și 1.175. Acestea descriu efectul opțiunii în configurația măsurată, nu separă transformările individuale ale compilatorului și nu cuantifică eroarea față de soluția continuă. Absența fastmath nu elimină diferențele de ordine a operațiilor și de rotunjire față de NumPy. La N=256 variația de circa 10–11% la Numba limitează precizia unei concluzii despre mărimea câștigului.

## Extensie P1 — serial versus paralel

Ediția `p1-parallel-controlled-20261108` adaugă grila 16×16 la cele trei dimensiuni anterioare pentru a verifica și costul execuției paralele pe un caz mic. Sunt 300 de pași, 12 repetări per backend și dimensiune, seed 42, order-seed 2026. Cele 144 de măsurători includ NumPy, `numba_serial_strict` și `numba_cpu_strict`. Ambele variante Numba au `fastmath=False`, iar celelalte opțiuni și parametrii sunt identici. Comenzile și tabelul rezultatelor sunt în README.

`--numba-mode serial` compilează corpul numeric comun cu `parallel=False`; `prange` are atunci execuție serială. `parallel` folosește `parallel=True`, iar `both` include ambele variante. Selecția dispatcher-ului este în afara timing-ului. Nu echivalez Numba serial cu un kernel paralel lansat cu un singur thread: acestea pot avea costuri și transformări de compilare diferite. Implicit rămân `--numba-mode parallel --fastmath on`, ca în ediția P0.

În această ediție, serialul folosește un thread, iar paralelul are 4 thread-uri configurate prin Numba. Metadatele globale din `environment.json` descriu runtime-ul Numba. Configurația `backends` și coloanele brute `parallel`/`numba_threads` descriu fiecare variantă separat. Valoarea Numba pentru NumPy este absentă, nu 1; nu atribuim NumPy o echipă Numba. Numărul de thread-uri configurat nu este o măsurare a ocupării efective a nucleelor.

Toate variantele au warm-up înaintea măsurătorilor și același contract de timing cu copierea stării și alocările incluse. Pe fiecare grilă, cele șase ordine sunt folosite de două ori. Niciun rând nu este exclus. Testele pe referința scalară, marginile periodice, input nemodificat și 300 de pași acoperă toate cele patru combinații ale opțiunilor Numba. O verificare suplimentară compară direct serialul și paralelul la aceeași opțiune fastmath pe 16×16. Verificările pentru această extensie au trecut.

`rd_parallel_comparison.csv` unește timpii după dimensiune și repetare, separat pentru fiecare valoare fastmath. Salvează mediile, medianele, raportul mediilor serial/paralel și media diferențelor serial minus paralel. Numai repetările comune intră în acest tabel. Un test cu repetări lipsă și ambele moduri fastmath verifică separarea comparațiilor. `rd_report.py` reconstruiește acest export din datele brute. Comparația fastmath include acum `execution_mode` pentru a evita amestecarea modurilor serial și paralel.

Exemplul `p1-parallel-smoke-20261108` precede pilotul `p1-parallel-pilot-20261108`. Pilotul cu 30 de pași și șase repetări pe 64/128/256 a estimat 3.36 s pentru simulările complete pe acele grile; grila 16 a fost adăugată după verificarea exemplului mic. Suma măsurătorilor complete, inclusiv grila 16, a fost 3.26 s. Fluxul după importuri, cu warm-up și exporturi, a durat 4.60 s. Timpul de execuție al experimentului este separat de intervenția activă asupra codului și documentației.

Rapoartele serial/paralel sunt 0.181, 1.192, 2.237 și 3.007 pentru N=16,64,128,256. La grila mică, serialul are timp mediu mai mic; la celelalte grile testate, paralelul are timp mediu mai mic. Costul lansării și sincronizării paralele este o explicație posibilă pentru cazul mic, dar nu a fost măsurat separat. La N=256, CV-ul paralelului este aproximativ 11.1%, deci raportul nu trebuie prezentat cu precizie exagerată.

Toate cele 144 de verdicturi față de NumPy au trecut, cu eroare absolută maximă comună `1.669e-6`. Acest acord nu este o demonstrație a convergenței. Comparația reduce confuzia dintre fastmath și modul de execuție, însă nu izolează exclusiv efectul numărului de thread-uri: `parallel=True` și `False` pot produce cod diferit. Un studiu de scalare cu același kernel paralel și numere diferite de thread-uri ar fi un experiment distinct. Nici această ediție nu justifică atribuirea întregului câștig NumPy–Numba paralelismului.

## Extensie P1 — distribuții din măsurători brute

`save_runtime_distribution` produce un panou pentru fiecare dimensiune și o poziție categorială pentru fiecare backend. Punctele folosesc exact `runtime_s*1000`, fără perturbarea valorilor timpului. Pentru lizibilitate sunt deplasate determinist numai pe axa categorială. Punctele nu reprezintă un grafic al ordinii temporale; pentru aceasta sunt necesare `repeat` și `order_position` din CSV.

Cutia reprezintă quartilele, cu interpolare liniară, iar linia neagră mediana. Mustățile acoperă întregul interval minim–maxim (`whis=(0,100)`); toate măsurătorile, inclusiv cele îndepărtate de mediană, apar ca puncte. Nu se aplică filtrare sau identificare statistică a outlierilor. `n` este numărul efectiv al măsurătorilor din fiecare grup. O singură măsurătoare produce un punct și o cutie degenerată, fără să sugereze o distribuție estimată. Datele vide, timpii nepozitivi sau nefiniți sunt respinși explicit de funcția grafică, nu eliminați tacit.

Axa timpului este logaritmică în ms. Fiecare panou își stabilește propriile limite; lungimile vizuale nu trebuie comparate între panouri. Statisticile sunt calculate în unitățile originale ale timpului, nu după transformarea logaritmică. Intervalul minim–maxim observat și cutia nu sunt intervale de încredere.

Am verificat mai întâi graficul pentru exemplul mic serial–paralel, apoi am generat rapoartele din `results/reports/p1-distributions-20261108/`: P0 (60 măsurători), fastmath (108), serial–paralel (144). Nu am relansat experimentele și nu am schimbat artefactele sursă. Reconstrucția este postprocesare; nu are o nouă durată de simulare de raportat.

`rd_report.py` creează exclusiv un director nou. Păstrează o copie exactă a CSV-ului de intrare, hash SHA-256, identificatorii rulării, numărul rândurilor, versiunile bibliotecilor și copiile surselor de postprocesare. `report_metadata.json` distinge explicit acest raport de o rulare nouă prin `simulation_rerun=false`; statusul devine `complete` după export. Rulările viitoare ale benchmark-ului generează același tip de grafic în `figures/`, în afara ferestrelor cronometrate.

Distribuțiile completează comparația mediilor. De exemplu, la N=256 în ediția fastmath, intervalele observate sunt 14.948–20.616 ms cu fastmath și 17.057–24.459 ms fără; există suprapunere. Nu deduc din mediile diferite că fiecare execuție a uneia dintre variante trebuie să fie mai rapidă decât fiecare execuție a celeilalte. Nici aspectul graficului nu explică mecanismele hardware și nu rezolvă dependența dintre repetări.

## Extensie P1 — erori pe câmp și referințe apropiate de zero

`field_error_metrics` calculează separat pentru `u` și `v` diferența dintre câmpul backend-ului și referința NumPy, după conversia ambelor câmpuri la float64. Conversia aparține postprocesării și nu schimbă integrarea float32. Pentru fiecare element, eroarea absolută este `abs(actual-reference)`. Exportăm maximul și media pe întregul câmp.

Eroarea relativă este raportul dintre eroarea absolută și `abs(reference)`, numai unde referința are modulul de cel puțin `1e-6`. Comparația cu pragul se face pe valoarea reprezentată, convertită la float64. Acest prag este o convenție explicită, aleasă înaintea experimentului, nu o limită de eroare demonstrată și nici un prag universal pentru model. Celulele sub prag rămân incluse în statisticile absolute. Se salvează separat numărul lor și eroarea absolută maximă din această regiune.

Coloanele brute au sufixele `_u` și `_v`: `max_abs_error`, `mean_abs_error`, `max_rel_error`, `mean_rel_error`, `relative_sample_count`, `near_zero_sample_count`, `nonfinite_sample_count` și `max_abs_error_near_zero`. `relative_reference_floor` și configurația declară pragul. Dacă mulțimea relativă sau regiunea apropiată de zero este vidă, statisticile aferente sunt nedefinite (`NaN`, câmp gol în CSV), nu zero. Dacă există valori nefinite în actual sau referință, statisticile câmpului devin nedefinite și numărul perechilor nefinite rămâne explicit; nu rezumăm tacit doar partea finită.

`rd_numerical_summary.csv` grupează după backend, dimensiune și câmp. Maximele sunt peste toate repetările, iar media absolută este media mediilor pe repetări de aceeași dimensiune. Media relativă este ponderată cu numărul celulelor eligibile din fiecare repetare, astfel încât repetările cu puține referințe eligibile să nu primească o pondere nejustificată. Numărătorile totale însumează evaluările celulelor peste repetări: nu sunt numere de observații independente sau de celule spațiale distincte. Dacă un câmp are valori nefinite în oricare repetare, sumarul său nu raportează erori calculate doar din repetările reușite.

Testele cu valori cunoscute verifică referințe zero, referințe sub prag, exact la prag, negative, lipsa oricărei valori eligibile, valori nefinite și ponderarea mediei. Verificările pentru aceste metrici au trecut. Criteriul de acceptare rămâne verificarea finitudinii și `abs(actual-reference) <= 1e-5 + 1e-4*abs(reference)` pe fiecare element. O eroare relativă peste `1e-4` poate coexista cu acceptarea datorită termenului absolut; statisticile relative nu sunt folosite ca un criteriu separat ascuns.

Ediția `p1-errors-controlled-20261109` are 64/128/256, 300 de pași, șase repetări pentru NumPy și ambele moduri Numba paralele fastmath, cu 4 thread-uri, seed 42 și order-seed 2026. Cele șase permutări apar câte o dată pe fiecare dimensiune, iar fiecare backend ocupă fiecare poziție de două ori. Sunt păstrate toate cele 54 de măsurători. Exemplul `p1-errors-smoke-20261109` a fost rulat și verificat înainte. Pilotul fastmath anterior estima aproximativ 1.3 s de simulare pentru această configurație cu șase repetări; suma timpilor noi a fost 1.17 s. Fluxul de după importuri a durat 3.03 s, incluzând postprocesarea și exporturile suplimentare.

Toate verdicturile numerice sunt pozitive. Pe toate grilele, eroarea absolută maximă este `2.563e-6` pentru u și `7.749e-7` pentru v. La N=256, eroarea relativă maximă pentru u este aproximativ `1.548e-4` cu fastmath și `3.461e-4` fără, deși eroarea absolută maximă este mai mică fără fastmath. Statisticile răspund la întrebări diferite și maximele nu trebuie să apară în aceeași celulă. Pentru v, maximele relative la N=256 sunt `4.753e-5`, respectiv `3.079e-5`. Nu există valori finale ale referinței cu modulul sub `1e-6` în această ediție; tratamentul zerourilor este verificat în testele sintetice.

După ultima repetare a fiecărei grile se salvează `final_fields_<N>.npz`, cu u și v pentru fiecare backend. Arhiva reprezintă numai acea repetare, al cărei index apare în configurație, nu toate stările intermediare sau toate repetările. Copierea și compresia sunt în afara timing-ului. Aceste arhive au permis recalcularea independentă a metricilor ultimei repetări. CSV-ul brut păstrează metricile tuturor repetărilor.

Raportorul reconstruiește sumarul numeric pentru schema nouă. Pentru CSV-uri vechi fără informația necesară, nu produce un sumar relativ inventat. Edițiile anterioare nu sunt modificate. Apropierea dintre backend-uri continuă să fie o verificare a implementării; studiul prin înjumătățirea pasului de timp rămâne un experiment separat.

## Extensie P1 — rafinare temporală la același timp final

`rd_timestep.py` construiește nivelurile `dt0/2^k`, cu `base_steps*2^k` pași. Pasul de bază este reprezentat în float32 înaintea înjumătățirii. Programul verifică egalitatea produsului dintre pasul reprezentat și numărul de pași pentru toate nivelurile. În ediția `p1-timestep-controlled-20261109`, timpul nominal este 30, iar timpul rezultat din valorile float32 este identic la toate nivelurile: aproximativ 30.000000447. Diferența față de 30 este rotunjirea reprezentării pasului; nu există o diferență de timp final între niveluri.

Ediția folosește 64/128/256, seed 42, `dx=1`, margini periodice și trei niveluri: 0.1/300, 0.05/600, 0.025/1200 (pas/număr de pași). Pentru fiecare dimensiune, aceeași stare inițială este transmisă tuturor nivelurilor. Se execută NumPy și Numba paralel fără fastmath, cu 4 thread-uri configurate. `dt` este acum un argument explicit al runner-elor și al actualizării NumPy; nu se modifică `PARAMS` în timpul studiului. Rezolvarea și validarea pasului în runner-e au loc înaintea cronometrului; copiile, alocările și simularea rămân în interval. Această versiune a codului nu este folosită pentru a reinterpreta timpii edițiilor precedente.

Sunt 18 simulări și 18 verificări pe câmp între backend-uri, fără repetări pentru inferență statistică de performanță. Ambele variante primesc un warm-up de două iterații la fiecare dimensiune și pas. Ordinea backend-urilor se inversează la fiecare nivel, pornind cu NumPy. Cele trei niveluri nu echilibrează numărul de poziții, iar timpii sunt strict informativi. Nu raportăm speedup-uri din acest studiu numeric.

`timestep_runs.csv` păstrează dimensiunea, nivelul, pasul nominal și reprezentat, numărul de pași, timpul fizic, backend-ul, ordinea, finitudinea și timpul de execuție. `backend_checks.csv` compară Numba cu NumPy separat pentru u și v, cu politica numerică deja declarată: finitudine, `atol=1e-5`, `rtol=1e-4`, și statistici absolute/relative. Toate verificările au trecut. Verdictul `numerical_pass` se referă la aceste verificări între backend-uri, nu certifică independența rezultatului de dt.

`refinement_differences.csv` compară numai niveluri succesive ale aceluiași backend și aceleiași grile. Referința este aproximarea cu pasul imediat mai mic, nu o soluție exactă. Exportă maximul absolut, media absolută, statisticile relative cu pragul declarat și RMSE, calculată în float64 ca `sqrt(mean((coarse-fine)^2))`. `refinement_summary.csv` compară două diferențe succesive în normele maximă și RMSE: raportul lor și ordinul observat `p=log2(D01/D12)`. Pentru diferențe nule sau nedefinite nu se inventează un ordin: rezultatul este NaN. Cu numai două niveluri nu se exportă un tabel de ordine observate.

Arhivele `fields_<N>.npz` păstrează starea inițială și toate câmpurile finale pentru ambele backend-uri la fiecare nivel. Prin urmare, diferențele se pot recalcula fără simulare, folosind `refinement_tables` din copia sursei arhivate sau direct din aceste arrays. Configurația păstrează comanda, programul nivelurilor, opțiunile, parametrii, hash-urile ambelor surse și starea Git; se salvează mediul runtime și lock-ul pachetelor. Un nume de director existent este refuzat.

Cele 13 teste verifică inclusiv dublarea numărului de pași, egalitatea timpului final reprezentat, efectul unui dt explicit în ambele backend-uri pe o stare cunoscută, păstrarea valorii globale implicite și un caz sintetic cu diferențe de ordin unu. Exemplul `p1-timestep-smoke-20261109`, cu N=16 și 20/40/80 de pași până la timpul nominal 2, a precedat studiul complet. Estimarea de 1.18 s pentru simulările complete s-a bazat pe timpii NumPy și Numba strict din experimentul anterior, scalați cu numărul total de pași. Suma noilor timpi este 1.17 s; fluxul după importuri, cu warm-up și exporturi, a durat 2.04 s.

Diferențele succesive scad în ambele norme pentru ambele câmpuri și toate grilele, în ambele backend-uri. În Numba fără fastmath, rapoartele RMSE sunt aproximativ 2.31 pentru u și 2.13 pentru v. La N=256, rapoartele în norma maximă sunt aproximativ 1.975 pentru u și 1.971 pentru v. Ordinul observat este astfel între aproximativ 0.98 și 1.21 în normele și cazurile măsurate. Valorile nu sunt rotunjite la un ordin exact și nu sunt folosite ca dovadă generală a convergenței.

La N=256, diferența maximă pentru u scade de la 0.0846 la 0.0428 între perechile de niveluri. Această sensibilitate temporală este mult mai mare decât diferențele între backend-uri la același dt. Optimizarea și discretizarea răspund unor întrebări diferite: un acord între implementări nu stabilește eroarea față de soluția continuă.

Graficul arată RMSE pentru Numba strict; datele NumPy sunt păstrate în CSV-uri. Atât dt, cât și diferențele sunt pe axe logaritmice, iar fiecare punct reprezintă diferența față de nivelul imediat următor. Punctele nu sunt erori față de o soluție exactă. Cazul testat are un singur seed, un singur timp final și numai trei niveluri; efectele neliniare și rotunjirea float32 pot influența rapoartele. Nu estimăm un prag universal de dt, nu demonstrăm stabilitatea tuturor parametrilor și nu rafinăm domeniul spațial.

## Documentul destinat publicării

Articolul `Reaction-Diffusion Benchmark.pdf` păstrează formatul pe două coloane. `src/build_portfolio_pdf.py` completează sursa `docs/publicare/portfolio_article_template.tex` din CSV-urile salvate, fără simulări noi. Fișierele rezultate și manifestul se află în `output/portfolio/revised/`; originalul este păstrat separat. Bibliografia include repository-ul `radu-dogaru/fast-fhn-rd-cnn-simulators` și repository-ul proiectului, cu forma de autor C. Colăcel.

Manifestul distinge intrările din repository de artefactele generate și înregistrează amprente SHA-256 și versiunea pdfLaTeX. Căile figurilor sunt relative la rădăcina proiectului. Documentul folosește glife complete pentru diacritice, inclusiv ș și ț cu virgulă dedesubt, pentru a păstra textul căutabil și copiabil. Comanda `python src/verify_publication.py` verifică amprentele și câteva expresii românești extrase din PDF. Revizia vizuală a paginilor rămâne necesară după modificări de conținut sau de randare.

[Instrucțiunile de reproducere](publicare/reproducere.md) descriu mediul Python, dependențele LaTeX, exemplul mic, refacerea statisticilor și generarea într-un director nou. Mediul Python curat validează instalarea și calculele; reproducerea aspectului PDF-ului a fost verificată cu distribuția LaTeX instalată, nu cu o instalare nouă de sistem. Timpii depind în continuare de hardware, runtime și încărcarea sistemului.

Raportul separat din `output/pdf/`, construit cu ReportLab, este material de lucru anterior; documentul ales pentru publicare este articolul din `output/portfolio/revised/`. Copiile surselor din fiecare experiment identifică implementările măsurate atunci. Extensiile codului curent nu modifică retroactiv acele rezultate.

## Verificări automate

Fluxul `.github/workflows/checks.yml` execută cele 13 teste, un exemplu mic și verificarea manifestului și a textului PDF-ului. Folosește lock-ul ediției P0 și un număr explicit de thread-uri. Nu compară timpii cu praguri de performanță: mediul CI nu este sistemul experimentelor publicate. Fluxul va putea fi confirmat pe GitHub după încărcarea versiunii; verificările echivalente se execută și local.
