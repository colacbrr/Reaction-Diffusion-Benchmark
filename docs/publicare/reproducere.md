# Reproducerea versiunii publice

Documentul de publicat este `output/portfolio/revised/Reaction-Diffusion Benchmark.pdf`. Sursa sa este `portfolio_article_template.tex`, completată automat cu tabele din edițiile salvate. Comenzile de mai jos se execută din rădăcina repository-ului.

## Mediul Python

Ediția măsurată folosește Python 3.14.9 pe Linux x86_64. Pentru verificarea cu aceleași versiuni de biblioteci:

```bash
python3 --version
python3 -m venv /tmp/rd-verificare-env
/tmp/rd-verificare-env/bin/python -m pip install \
  -r results/p0-controlled-20261108-v2/requirements-lock.txt
/tmp/rd-verificare-env/bin/python -m pip check
/tmp/rd-verificare-env/bin/python -m unittest discover -s tests -v
```

Folosește Python 3.14.9 pentru această verificare exactă. `requirements.txt` rămâne lista generală, fără fixarea versiunilor; instalarea sa poate selecta alte versiuni. Lock-urile experimentelor sunt păstrate neschimbate. Disponibilitatea pachetelor și a backend-ului de threading depinde de platformă; compară `environment.json` al rulării noi cu cel al ediției măsurate.

## Exemplul mic

```bash
/tmp/rd-verificare-env/bin/python src/rd_benchmark.py \
  --sizes 16 --iterations 20 --repeats 6 --threads 2 --fastmath both \
  --output-dir /tmp/rd-verificare --run-id exemplu-mic
```

Sunt 18 măsurători: NumPy și cele două variante Numba, fiecare cu șase repetări. Criteriile numerice trebuie să treacă. Pentru o nouă execuție alege alt `run-id`; un director existent este refuzat. Acest exemplu verifică fluxul și nu înlocuiește benchmark-ul publicat. Comenzile experimentelor complete sunt în README. Durata simulării este distinctă de timpul necesar instalării și compilării JIT.

## Reconstrucția statisticilor

```bash
/tmp/rd-verificare-env/bin/python src/rd_report.py \
  results/p0-controlled-20261108-v2 \
  --output-dir /tmp/rd-statistici-refacute
```

Directorul de ieșire trebuie să fie nou. Sumarul și coloanele statistice comune cu ediția P0 pot fi comparate astfel:

```python
from pathlib import Path
import pandas as pd

original = Path("results/p0-controlled-20261108-v2")
refacut = Path("/tmp/rd-statistici-refacute")
for nume in ("rd_benchmark_summary.csv", "rd_benchmark_statistics.csv"):
    a = pd.read_csv(original / nume)
    b = pd.read_csv(refacut / nume)
    pd.testing.assert_frame_equal(
        a, b[a.columns], check_exact=False, rtol=1e-12, atol=1e-14
    )
```

Raportorul curent adaugă identificatorul `backend` în tabelul statistic față de schema inițială P0. Compararea coloanelor comune verifică valorile istorice fără să rescrie fișierele originale.

## Generarea PDF-ului

Generarea articolului folosește numai biblioteca standard Python și o distribuție TeX Live cu pdfLaTeX și `kpsewhich`. Nu necesită ReportLab. Pentru verificarea textului și randarea paginilor sunt necesare instrumentele Poppler: `pdftotext`, `pdfinfo` și `pdftoppm`.

Resursele LaTeX sunt: clasele și fonturile de bază, PSNFSS (`mathptmx`), AMSMath, Graphics, Booktabs, Xurl, TeX Gyre (`tgtermes`, fontul Termes cu metricile T1 și QX), Microtype, Geometry, Caption, Titlesec, Placeins, Flushend și Hyperref. Maparea Unicode folosește `glyphtounicode.tex`. Builder-ul verifică resursele principale înainte de generare și indică numele celor lipsă. Numele pachetelor de sistem care le furnizează diferă între distribuțiile Linux.

```bash
pdflatex --version
kpsewhich tgtermes.sty
kpsewhich qx-qtmr.tfm
/tmp/rd-verificare-env/bin/python src/build_portfolio_pdf.py \
  --output-dir /tmp/rd-articol-refacut
/tmp/rd-verificare-env/bin/python src/verify_publication.py \
  /tmp/rd-articol-refacut
pdftoppm -scale-to 1600 -png \
  '/tmp/rd-articol-refacut/Reaction-Diffusion Benchmark.pdf' \
  /tmp/rd-articol-refacut/pagina
```

Cu `--output-dir`, directorul trebuie să fie nou. Fără acest argument, builder-ul actualizează numai artefactele generate din `output/portfolio/revised/`. Nu modifică experimentele, copia originală sau PDF-uri din alte proiecte.

Manifestul are două grupuri: `inputs`, cu căi relative la repository, și `artifacts`, cu căi relative la directorul rezultat. Amprentele SHA-256 verifică legătura dintre surse, configurații, date, câmpurile arhivate, figuri și document. Versiunea pdfLaTeX este înregistrată. Alte versiuni LaTeX pot schimba despărțirea pe rânduri și aspectul; reproducerea numerică nu presupune identitate binară între PDF-uri.

Amprenta articolului original este păstrată în `original_provenance.json`. Copia sa de siguranță și raportul alternativ anterior sunt materiale locale, excluse din distribuție; generarea articolului final nu depinde de ele.

`verify_publication.py` verifică amprentele, textul românesc căutabil și avertismentele relevante din log, dacă acesta este prezent. Inspecția imaginilor fiecărei pagini verifică separat tabelele, figurile, spațierea și bibliografia.

## Validarea efectuată

Într-un mediu virtual Python nou, fără pachetele mediului proiectului, instalarea din PyPI a lock-ului P0 a reușit. `pip check` și cele 13 teste au trecut. Exemplul mic a produs 18 măsurători cu toate verificările numerice satisfăcute; sumarul și statisticile P0 au fost reconstruite și comparate cu toleranțele de mai sus. Backend-ul Numba selectat în acest mediu a fost TBB.

Articolul a fost reconstruit cu Python din mediul nou și TeX Live 2026 instalat în sistem. Toate cele cinci pagini au fost inspectate, iar textul extras păstrează diacriticele. Această verificare nu include reinstalarea sistemului de operare sau a distribuției LaTeX și nu reprezintă o nouă măsurare a performanței experimentelor complete.

## Identificarea ediției

Ediția pregătită pentru distribuire este `v1.0.0`: codul, testele, edițiile de date, sursa LaTeX și PDF-ul final se păstrează împreună în Git. Manifestul identifică exact artefactele PDF-ului; sursele arhivate identifică implementările experimentelor. O modificare ulterioară a documentului sau a datelor necesită regenerarea și verificarea manifestului.

Fluxul CI execută verificările la push și pull request, fără publicare automată. Versiunile acțiunilor urmează documentația [Checkout](https://github.com/actions/checkout) și [Setup Python](https://github.com/actions/setup-python). Rezultatul unei execuții pe GitHub se confirmă după încărcarea versiunii.
