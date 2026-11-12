#!/usr/bin/env python3
"""Build the educational report from saved data; no simulation or data overwrites."""
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import statistics
from render_report import render_markdown, distribution_drawing
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    'p0': 'p0-controlled-20261108-v2',
    'fastmath': 'p1-fastmath-controlled-20261108',
    'parallel': 'p1-parallel-controlled-20261108',
    'errors': 'p1-errors-controlled-20261109',
    'timestep': 'p1-timestep-controlled-20261109',
}


def read_csv(run, name='rd_benchmark_results.csv'):
    with (ROOT/'results'/RUNS[run]/name).open(newline='') as f:
        return list(csv.DictReader(f))


def times(rows, size, backend):
    return [float(r['runtime_s']) for r in rows if int(r['size']) == size and r['backend'] == backend]


def main():
    p0, fast, parallel, errors = (read_csv(key) for key in ('p0', 'fastmath', 'parallel', 'errors'))
    if [len(x) for x in (p0, fast, parallel, errors)] != [60,108,144,54]:
        raise ValueError('Unexpected sample counts for this report edition')
    for rows in (p0, fast, parallel, errors):
        if not all(r['numerical_pass'] == 'True' for r in rows):
            raise ValueError('Numerical failure in source run')
    p0_table=['| N | Backend | Medie (ms) | Mediană (ms) | CV (%) |',
              '|---|---|---:|---:|---:|']
    ratios=[]
    for size in (64,128,256):
        for backend in ('numpy','numba_cpu'):
            values=times(p0,size,backend)
            p0_table.append(f'| {size} | {"NumPy" if backend=="numpy" else "Numba"} | {statistics.mean(values)*1000:.3f} | {statistics.median(values)*1000:.3f} | {statistics.stdev(values)/statistics.mean(values)*100:.2f} |')
        ratios.append(statistics.mean(times(p0,size,'numpy'))/statistics.mean(times(p0,size,'numba_cpu')))
    fast_table=['| N | Fără fastmath (ms) | Cu fastmath (ms) | Raport fără/cu |','|---|---:|---:|---:|']
    for size in (64,128,256):
        a,b=(statistics.mean(times(fast,size,name))*1000 for name in ('numba_cpu_strict','numba_cpu'))
        fast_table.append(f'| {size} | {a:.3f} | {b:.3f} | {a/b:.3f} |')
    parallel_table=['| N | Serial (ms) | Paralel (ms) | Raport serial/paralel |','|---|---:|---:|---:|']
    for size in (16,64,128,256):
        a,b=(statistics.mean(times(parallel,size,name))*1000 for name in ('numba_serial_strict','numba_cpu_strict'))
        parallel_table.append(f'| {size} | {a:.3f} | {b:.3f} | {a/b:.3f} |')
    error_table=['| Fastmath | Max. abs. u | Max. rel. u | Max. abs. v | Max. rel. v |','|---|---:|---:|---:|---:|---:|']
    for backend in ('numba_cpu','numba_cpu_strict'):
        group=[r for r in errors if int(r['size'])==256 and r['backend']==backend]
        values=[max(float(r[f'{metric}_{field}']) for r in group) for field in ('u','v') for metric in ('max_abs_error','max_rel_error')]
        error_table.append('| '+('on' if backend=='numba_cpu' else 'off')+' | '+' | '.join(f'{v:.3e}' for v in values)+' |')
    dt_rows=read_csv('timestep','refinement_summary.csv')
    dt_table=['| N | Raport RMSE u | Raport RMSE v |','|---|---:|---:|']
    for size in (64,128,256):
        values=[float(next(r for r in dt_rows if int(r['size'])==size and r['backend']=='numba_cpu_strict' and r['field']==field)['rmse_ratio']) for field in ('u','v')]
        dt_table.append(f'| {size} | {values[0]:.3f} | {values[1]:.3f} |')
    content=r'''---
title: "Aceeași simulare, două implementări CPU"
subtitle: "FitzHugh-Nagumo: verificare numerică și comparație NumPy-Numba"
date: "Raport tehnic educațional - ediția 9 noiembrie 2026"
lang: ro-RO
fontsize: 10pt
papersize: a4
geometry: margin=21mm
mainfont: DejaVu Serif
sansfont: DejaVu Sans
monofont: DejaVu Sans Mono
colorlinks: true
linkcolor: teal
urlcolor: teal
---

# 1. Scopul și contribuția

Am construit acest proiect pentru a compara două feluri de a implementa aceeași simulare: operații vectorizate NumPy și bucle compilate Numba pe CPU. Întrebarea este cât durează fiecare variantă și cât de apropiate sunt rezultatele când ecuațiile și starea inițială rămân aceleași.

Contribuția mea este implementarea celor două variante și fluxul care păstrează configurația, mediul, ordinea măsurătorilor, datele brute și verificările numerice. Modelul FitzHugh-Nagumo și repository-ul Prof. Dogaru este punctul de plecare. Nu propun un model nou. Adresa exactă a repository-ului sursă nu este încă identificată; această ediție educațională are bibliografia incompletă și nu este prezentată ca ediție academică finală.

# 2. Modelul discret

Fiecare celulă a unei grile N × N stochează u și v în float32. Folosesc un pas Euler explicit, vecinătate cu patru vecini și margini periodice pe ambele axe. La fiecare pas, ambele câmpuri sunt calculate din starea veche.

```text
L(w)[i,j] = w[i-1,j] + w[i+1,j]
         + w[i,j-1] + w[i,j+1] - 4*w[i,j]
u_next = u + dt * (u*(c - u*u/3) - v + du*L(u))
v_next = v + dt * (-eps*(u - b*v + a) + dv*L(v))
```

Indicii sunt luați modulo dimensiunea axei. Parametrii nominali sunt dt=0.1, a=-0.1, b=1.3, eps=-0.1, c=1, du=0.5 și dv=1. Semnul minus din fața lui eps și valoarea negativă a lui eps aparțin convenției implementate.

Inițial v=0, iar u=0 în afara unui petic central cu valori uniforme în [-0.5, 0.5), generat cu seed 42. Raza peticului este min(N//2, max(4, N//24)). Cu dx=1 fix, schimbarea lui N mărește domeniul discret; nu este rafinare spațială a unui domeniu fizic fix.

\newpage

# 3. Protocolul și mediul

NumPy folosește expresii vectorizate și np.roll, cu temporare la fiecare pas. Numba folosește bucle explicite și două perechi de buffere reutilizate. În comparația principală Numba este paralel, cu fastmath activat.

Ambele backend-uri au warm-up de două iterații pentru fiecare dimensiune, înaintea măsurătorilor. Compilarea JIT este exclusă. Cronometrul perf_counter include copiile interne ale stării, alocările și toți pașii simulării. Generarea stării inițiale, verificările numerice și exporturile sunt în afară. Numărul alocărilor diferă între implementări și face parte din comparație.

Ordinea backend-urilor alternează. Pentru trei backend-uri, parcurg toate cele șase permutări, cu indice de pornire determinat de order-seed 2026. Repetările din experimentele de timing folosesc aceeași stare inițială. Nu elimin măsurători după rezultat și nu presupun că repetările consecutive sunt independente.

Mediul edițiilor măsurate: Intel Core i5-13600KF, Linux, Python 3.14.9, NumPy 2.4.6, Numba 0.66.0, TBB și 4 thread-uri Numba configurate. Numărul configurat nu măsoară ocuparea efectivă pe nuclee. Inventarul opțional al pool-urilor native lipsește în acest mediu și este marcat null; configurația de compilare NumPy este salvată.

## Reproducerea protocolului principal

Din rădăcina repository-ului, într-un mediu compatibil:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/rd_benchmark.py --sizes 16 --iterations 20 \
  --repeats 2 --threads 4
python src/rd_benchmark.py --sizes 64 128 256 \
  --iterations 300 --repeats 10 --threads 4 \
  --seed 42 --order alternate --order-seed 2026
```

Versiunile exacte sunt în lock-ul fiecărei rulări. Un director existent este refuzat. Fiecare experiment păstrează mediul, configurația, sursa executată și hash-ul ei. Rulările au fost făcute cu modificări necomise: commit-ul de bază singur nu identifică sursa exactă; copia arhivată o identifică.

\newpage

# 4. Rezultatul principal și efectul fastmath

## NumPy și Numba: ediția P0

Sursa este ediția p0-controlled-20261108-v2: 60 de măsurători, 300 de pași, 10 repetări per backend și dimensiune. Fiecare backend rulează primul de cinci ori pe grilă. Prima ediție este păstrată separat; reluarea v2 a corectat o etichetă de grafic, fără selectare după timpi.

@P0_TABLE@

CV este abaterea standard de eșantion împărțită la medie. Rapoartele mediilor NumPy/Numba sunt @RATIOS@ pentru N=64/128/256. Eroarea absolută maximă între backend-uri este 2.563e-6. Toate verdicturile de finitudine și apropiere au trecut. Aceste rapoarte descriu sistemul și protocolul de aici.

## Izolarea opțiunii fastmath

Ediția p1-fastmath-controlled-20261108 conține 108 măsurători, cu 12 repetări și 4 thread-uri pentru ambele variante Numba. Același corp de funcție este compilat cu fastmath activat, respectiv dezactivat.

@FAST_TABLE@

Tabelul arată mediile pentru 300 de pași. La N=256, CV este aproximativ 10.2% fără și 11.1% cu fastmath. Intervalele observate se suprapun: 17.057-24.459 ms fără și 14.948-20.616 ms cu fastmath. Un raport al mediilor nu garantează ordinea fiecărei perechi de execuții și nu explică transformările individuale ale compilatorului.

\newpage

# 5. Serial, paralel și distribuția timpilor

Ediția p1-parallel-controlled-20261108 conține 144 de măsurători: NumPy și două variante Numba cu fastmath dezactivat, câte 12 repetări per dimensiune. Compilarea serială folosește parallel=False; nu este un kernel paralel limitat la un thread. Paralelul are 4 thread-uri configurate.

@PARALLEL_TABLE@

La grila 16 × 16, serialul are timp mediu mai mic. La celelalte grile testate, paralelul are timp mediu mai mic. Compilarea paralelă poate modifica și alte transformări; raportul nu este o măsurare pură a scalării cu numărul de thread-uri. CV-ul paralelului ajunge la aproximativ 11.1% pe grila maximă.

![](distribution_n256.svg)

Figura arată grila 256 × 256. Fiecare punct este o măsurătoare. Cutia arată quartilele, linia neagră mediana, iar mustățile minimul și maximul. Timpii sunt în ms, pe scară logaritmică; distribuțiile pentru toate grilele sunt în repository. Deplasarea verticală a punctelor ajută numai la citire. Cele 144 de valori ale experimentului sunt păstrate în CSV, fără eliminarea outlierilor.

\newpage

# 6. Verificare numerică și pasul de timp

Testele includ o referință scalară pe grilă asimetrică, margini periodice, input nemodificat și comparații mai lungi. Cele 13 teste trec. Pentru comparația backend-urilor cer finitudine și abs(actual-reference) <= 1e-5 + 1e-4*abs(reference), pentru fiecare element. Pragurile sunt criterii inginerești, nu limite demonstrate ale erorii schemei.

În ediția p1-errors-controlled-20261109, 54 de măsurători păstrează metricile pe câmp. La N=256:

@ERROR_TABLE@

Relativ înseamnă abs(actual-reference)/abs(reference), numai unde abs(reference) >= 1e-6; valorile sunt fracții. Sub prag păstrez eroarea absolută și numărul de celule excluse din calculul relativ. O mulțime relativă vidă produce NaN, nu zero. În această ediție nu există referințe finale sub prag; regula este verificată în testele sintetice. Dezactivarea fastmath nu îmbunătățește uniform toate metricile.

## Același timp fizic, pași înjumătățiți

Ediția p1-timestep-controlled-20261109 compară dt=0.1/0.05/0.025, cu 300/600/1200 de pași, în NumPy și Numba fără fastmath. Timpul nominal este 30; timpul reprezentat este identic la toate nivelurile. Toate cele 18 verificări pe câmp între backend-uri trec.

@DT_TABLE@

Raportul este D(0.1,0.05)/D(0.05,0.025), unde D este RMSE între aproximări succesive ale aceluiași backend. Tabelul folosește Numba fără fastmath. Diferențele scad și în norma maximă. Ordinul observat log2 al raportului variază aproximativ între 0.98 și 1.21, după câmp și normă.

La N=256, diferența maximă pentru u scade de la 0.0846 la 0.0428. Această sensibilitate la dt este mult mai mare decât diferența dintre backend-uri. Aproximarea mai fină nu este o soluție exactă. Trei niveluri, un seed și un timp final nu demonstrează convergența generală.

\newpage

# 7. Reutilizare, proveniență și limite

Datele brute și artefactele fiecărei ediții rămân separate în results/. Rapoartele derivate din CSV sunt în results/reports/p1-distributions-20261108/. Ele păstrează copiile măsurătorilor, hash-ul intrării și sursele de postprocesare. Nu sunt experimente noi.

Pentru refacerea tabelelor și graficelor de timing, fără simulare:

```bash
python src/rd_report.py \
  results/p1-parallel-controlled-20261108 \
  --output-dir /tmp/rd-raport-refacut
```

Pentru studiul temporal, începe cu un caz mic și apoi rulează:

```bash
python src/rd_timestep.py --sizes 16 --base-steps 20
python src/rd_timestep.py --sizes 64 128 256 \
  --base-dt 0.1 --base-steps 300 --levels 3 \
  --seed 42 --threads 4
```

Arhivele finale din studiul temporal păstrează toate nivelurile pentru ambele backend-uri; cele din studiul erorilor păstrează ultima repetare. CSV-urile vechi nu permit reconstruirea retrospectivă a unor metrici care nu au fost salvate. Copiile surselor din fiecare ediție permit inspectarea protocolului folosit atunci.

Am măsurat un singur sistem, câteva dimensiuni și un singur set de parametri. Nu am izolat sistemul de alte procese, nu am fixat frecvența CPU și nu am făcut profilare hardware. Nu atribui întregul câștig SIMD, cache-ului sau paralelismului. Nu am validat toate regimurile dinamice, stabilitatea tuturor parametrilor sau convergența spațială. Un p-value mic nu validează protocolul.

## Sursele raportului și statutul bibliografiei

Sursele primare ale cifrelor sunt CSV-urile și configurațiile celor cinci ediții identificate în secțiunile 4-6. Metodologia completă este în docs/methodology.md, iar comenzile și limitele sunt și în README.md. Raportul este generat de src/build_publication.py direct din datele salvate. Manifestul de lângă PDF identifică prin SHA-256 documentația, codul curent, datele, figurile și PDF-ul acestei ediții. Codul curent include extensiile P1; sursa fiecărui experiment rămâne în arhiva lui.

Atribuirea repository-ului Prof. Dogaru este păstrată explicit, conform precizării autorului proiectului. Lipsește încă adresa exactă a repository-ului sursă. Nu am inventat o intrare bibliografică. Această lipsă trebuie rezolvată înainte de prezentarea unei ediții academice finale. Raportul poate fi folosit între timp ca exemplu educațional inspectabil de comparație NumPy-Numba, cu rezultate limitate la configurațiile declarate.
'''
    replacements={'@P0_TABLE@':'\n'.join(p0_table),'@FAST_TABLE@':'\n'.join(fast_table),
                  '@PARALLEL_TABLE@':'\n'.join(parallel_table),'@ERROR_TABLE@':'\n'.join(error_table),
                  '@DT_TABLE@':'\n'.join(dt_table),'@RATIOS@':', '.join(f'{r:.2f}' for r in ratios)}
    for key,value in replacements.items():
        content=content.replace(key,value)
    md=ROOT/'docs/publicare/raport_tehnic.md'
    md.write_text(content,encoding='utf-8')
    output=ROOT/'output/pdf'
    output.mkdir(parents=True,exist_ok=True)
    pdf=output/'reaction_diffusion_raport_tehnic_20261109.pdf'
    from reportlab.graphics import renderSVG
    render_markdown(md, pdf, ROOT)
    renderSVG.drawToFile(distribution_drawing(ROOT), str(ROOT/'docs/publicare/distribution_n256.svg'))
    publication_versions={name:version(name) for name in ('reportlab','pillow','charset-normalizer')}
    lock=output/'requirements-publication-lock.txt'
    lock.write_text('\n'.join(f'{name}=={v}' for name,v in publication_versions.items())+'\n')
    inputs=[lock,ROOT/'docs/publicare/plan_imbunatatiri.md',ROOT/'README.md' , ROOT/'docs/methodology.md', ROOT/'PROJECT_STRUCTURE.md',
            ROOT/'requirements-publication.txt',ROOT/'docs/publicare/distribution_n256.svg',md]
    inputs.extend(sorted((ROOT/'src').glob('*.py')))
    inputs.extend(sorted((ROOT/'tests').glob('*.py')))
    for run_id in RUNS.values():
        inputs.extend(sorted(p for p in (ROOT/'results'/run_id).rglob('*') if p.is_file()))
    inputs.append(ROOT/'results/reports/p1-distributions-20261108/parallel/runtime_distribution.png')
    inputs.append(pdf)
    manifest={'edition':'2026-11-09','status':'educational_report_bibliography_incomplete',
              'simulation_rerun':False,'runs':RUNS,'renderer': 'ReportLab',
              'publication_versions':publication_versions,
              'python':__import__('sys').version,
              'files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}
    (output/'publication_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(pdf.relative_to(ROOT))


if __name__=='__main__':
    main()
