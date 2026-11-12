#!/usr/bin/env python3
"""Rebuild the user's two-column publication from the saved experiment editions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import shutil

ROOT=Path(__file__).resolve().parents[1]
RUNS={'p0':'p0-controlled-20261108-v2','fastmath':'p1-fastmath-controlled-20261108',
      'parallel':'p1-parallel-controlled-20261108','errors':'p1-errors-controlled-20261109',
      'timestep':'p1-timestep-controlled-20261109'}


def read(key,name='rd_benchmark_results.csv'):
    with (ROOT/'results'/RUNS[key]/name).open(newline='') as f:return list(csv.DictReader(f))


def values(rows,size,backend,column='runtime_s'):
    return [float(r[column]) for r in rows if int(r['size'])==size and r['backend']==backend]


def table(caption,label,columns,header,rows):
    return ('\\begin{table}[!htbp]\n\\centering\\caption{'+caption+'}\\label{'+label+'}\n'
            '\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{'+columns+'}\\toprule\n'+header+'\\\\\\midrule\n'+
            '\n'.join(' & '.join(row)+'\\\\' for row in rows)+'\n\\bottomrule\\end{tabular}\n\\end{table}\n')


def figure(path,label,caption):
    return ('\\begin{figure}[!htbp]\\centering\n\\includegraphics[width=\\columnwidth]{\\detokenize{'+
            path.relative_to(ROOT).as_posix()+'}}\n\\caption{'+caption+'}\\label{'+label+'}\\end{figure}\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        help='New output directory; default rebuilds output/portfolio/revised.')
    parser.add_argument('--template', type=Path, default=ROOT/'docs/publicare/portfolio_article_template.tex',
                        help='LaTeX template; docs/publicare/articol_ieee.tex builds the IEEE edition.')
    parser.add_argument('--decimal-comma', action='store_true',
                        help='Format table numbers with a decimal comma (Romanian typography).')
    args = parser.parse_args()
    if not shutil.which('pdflatex') or not shutil.which('kpsewhich'):
        raise RuntimeError('Install pdfLaTeX and kpsewhich; see docs/publicare/reproducere.md.')
    resources = ('article.cls', 'fontenc.sty', 'inputenc.sty', 'mathptmx.sty',
                 'amsmath.sty', 'graphicx.sty', 'booktabs.sty', 'xurl.sty',
                 'tgtermes.sty', 'microtype.sty', 'glyphtounicode.tex', 'qxqtm.fd',
                 'geometry.sty', 'caption.sty', 'titlesec.sty', 'placeins.sty',
                 'flushend.sty', 'hyperref.sty', 'ec-qtmr.tfm', 'qx-qtmr.tfm', 'qtmr.pfb')
    missing = [name for name in resources if not subprocess.run(
        ['kpsewhich', name], capture_output=True, text=True).stdout.strip()]
    if missing:
        raise RuntimeError('Missing LaTeX resources: ' + ', '.join(missing))
    p0,fast,parallel,errors=(read(k) for k in ('p0','fastmath','parallel','errors'))
    env=json.loads((ROOT/'results'/RUNS['p0']/'environment.json').read_text())
    expected=(60,108,144,54)
    if tuple(map(len,(p0,fast,parallel,errors)))!=expected:raise ValueError('Unexpected input edition')
    if not all(r['numerical_pass']=='True' for rows in (p0,fast,parallel,errors) for r in rows):
        raise ValueError('Numerical failure in input data')
    replacement={}
    ratios=[statistics.mean(values(p0,n,'numpy'))/statistics.mean(values(p0,n,'numba_cpu')) for n in (64,128,256)]
    replacement['RATIOS']=', '.join(f'{r:.2f}' for r in ratios)
    replacement['MAX_ERROR']=f"{max(float(r['max_abs_error_vs_numpy']) for r in p0):.3e}"
    replacement['ENV_TABLE']=table('Mediul de execuție al experimentului','tab:env','lp{0.56\\columnwidth}','Componentă & Valoare',[
        ['CPU',env['cpu_model']],['Nuclee logice',str(env['logical_cpu_count'])],['Thread-uri Numba',str(env['numba_threads'])],
        ['Threading',env['numba_threading_layer']],['Python',env['python'].split()[0]],['NumPy / Numba',env['libraries']['numpy']+' / '+env['libraries']['numba']],
        ['SciPy',env['libraries']['scipy']],['Matplotlib',env['libraries']['matplotlib']],['OS','Linux x86\\_64']])
    rows=[];cv=[];norm=[]
    for n in (64,128,256):
        a,b=values(p0,n,'numpy'),values(p0,n,'numba_cpu')
        rows.append([str(n),f'{statistics.mean(a)*1000:.3f}',f'{statistics.median(a)*1000:.3f}',f'{statistics.mean(b)*1000:.3f}',f'{statistics.median(b)*1000:.3f}',f'{statistics.mean(a)/statistics.mean(b):.2f}'])
        cv.append([str(n),f'{statistics.stdev(a)/statistics.mean(a)*100:.2f}',f'{statistics.stdev(b)/statistics.mean(b)*100:.2f}'])
        norm.append([str(n),f"{statistics.mean(values(p0,n,'numpy','ns_per_cell_iter')):.3f}",f"{statistics.mean(values(p0,n,'numba_cpu','ns_per_cell_iter')):.3f}"])
    replacement['RUNTIME_TABLE']=table('Timpi pentru 300 de pași, în ms. NP=NumPy; NB=Numba; med=mediana; R=raportul mediilor NP/NB.','tab:runtime','rrrrrr',r'$N$ & NP medie & NP med & NB medie & NB med & R',rows)
    replacement['CV_TABLE']=table('Coeficient de variație, în procente','tab:cv','rrr',r'$N$ & NumPy & Numba',cv)
    replacement['NORMALIZED_TABLE']=table('Timp mediu normalizat, ns/celulă/pas','tab:normalized','rrr',r'$N$ & NumPy & Numba',norm)
    rows=[]
    for mode,name in [('on','numba_cpu'),('off','numba_cpu_strict')]:
        group=[r for r in errors if r['size']=='256' and r['backend']==name]
        vals=[max(float(r[f'{metric}_{field}']) for r in group) for field in ('u','v') for metric in ('max_abs_error','max_rel_error')]
        rows.append([mode]+[f'{v:.2e}' for v in vals])
    replacement['ERROR_TABLE']=table('Erori maxime la N=256, experiment numeric separat. Relativul este o fracție, nu procent.','tab:errors','lrrrr',r'Fastmath & Abs. $u$ & Rel. $u$ & Abs. $v$ & Rel. $v$',rows)
    rows=[]
    for n in (64,128,256):
        a,b=(statistics.mean(values(fast,n,k))*1000 for k in ('numba_cpu_strict','numba_cpu'))
        rows.append([str(n),f'{a:.3f}',f'{b:.3f}',f'{a/b:.3f}'])
    replacement['FASTMATH_TABLE']=table('Numba la 4 thread-uri: medii în ms, 300 de pași; raport off/on','tab:fastmath','rrrr',r'$N$ & Fastmath off & Fastmath on & Raport',rows)
    rows=[]
    for n in (16,64,128,256):
        a,b=(statistics.mean(values(parallel,n,k))*1000 for k in ('numba_serial_strict','numba_cpu_strict'))
        rows.append([str(n),f'{a:.3f}',f'{b:.3f}',f'{a/b:.3f}'])
    replacement['PARALLEL_TABLE']=table('Numba fără fastmath: medii în ms, 300 de pași; serial/paralel','tab:parallel','rrrr',r'$N$ & Serial & Paralel & Raport',rows)
    dt=read('timestep','refinement_summary.csv');rows=[]
    for n in (64,128,256):
        vals=[float(next(r for r in dt if r['size']==str(n) and r['backend']=='numba_cpu_strict' and r['field']==field)[metric]) for metric in ('rmse_ratio','max_abs_ratio') for field in ('u','v')]
        rows.append([str(n)]+[f'{v:.3f}' for v in vals])
    replacement['TIMESTEP_TABLE']=table('Raportul diferențelor la înjumătățirea pasului (RMSE și normă maximă)','tab:timestep','rrrrr',r'$N$ & RMSE $u$ & RMSE $v$ & Max. $u$ & Max. $v$',rows)
    p=ROOT/'results'/RUNS['p0']/'figures'
    replacement['PATTERNS']=figure(p/'pattern_numpy_256.png','fig:numpy',r'Câmp final $u$, NumPy, $256\times256$, 300 de pași.')+figure(p/'pattern_numba_cpu_256.png','fig:numba',r'Câmp final $u$, Numba, $256\times256$, 300 de pași.')
    replacement['TIMING_FIGURES']=figure(p/'runtime_by_size.png','fig:runtime','Timpii medii în funcție de dimensiunea grilei.')+figure(p/'speedup_numba_vs_numpy.png','fig:speedup','Accelerarea Numba, calculată ca raport al timpilor medii NumPy/Numba.')
    template=args.template.resolve()
    source=template.read_text()
    if args.decimal_comma:
        import re as _re
        comma=lambda text:_re.sub(r'(?<=\d)\.(?=\d)','{,}',text)
        replacement['RATIOS']=comma(replacement['RATIOS']).replace(', ','; ')
        mant,exp=replacement['MAX_ERROR'].split('e')
        replacement['MAX_ERROR']='$'+mant.replace('.','{,}')+'\\cdot 10^{'+str(int(exp))+'}$'
        for key in replacement:
            if key.endswith('_TABLE') and key!='ENV_TABLE':
                head,_,body=replacement[key].partition('\\midrule')
                replacement[key]=head+'\\midrule'+comma(body)
    for key,value in replacement.items():source=source.replace('@'+key+'@',value)
    import re
    if re.search(r'@[A-Z_]+@',source):raise ValueError('Unexpanded article field')
    output=(args.output_dir or ROOT/'output/portfolio/revised').resolve()
    output.mkdir(parents=True,exist_ok=args.output_dir is None)
    tex=output/'Reaction-Diffusion Benchmark.tex';tex.write_text(source)
    with tempfile.TemporaryDirectory(prefix='rd-portfolio-') as build:
        for _ in range(2):
            process=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory='+build,str(tex)],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace")
            if process.returncode:
                raise RuntimeError(process.stdout[-7000:])
        pdf=output/'Reaction-Diffusion Benchmark.pdf'
        pdf.write_bytes((Path(build)/(tex.stem+'.pdf')).read_bytes())
        (output/'build.log').write_text((Path(build)/(tex.stem+'.log')).read_text(encoding='utf-8',errors='replace'))
    inputs=[Path(__file__).resolve(),template,ROOT/'VERSION']
    inputs.extend(ROOT/'results'/run/name for run in RUNS.values()
                  for name in ('config.json','environment.json','rd_benchmark.py','requirements-lock.txt'))
    inputs.append(ROOT/'results'/RUNS['timestep']/'rd_timestep.py')
    for run in RUNS.values():
        inputs.extend((ROOT/'results'/run).glob('*.csv'))
        inputs.extend((ROOT/'results'/run).glob('*.npz'))
    inputs.extend(p.glob('*.png'))
    provenance=ROOT/'docs/publicare/original_provenance.json'
    inputs.append(provenance)
    manifest={'schema_version':2,'edition':(ROOT/'VERSION').read_text().strip(),
              'purpose':'revision_of_existing_user_publication',
              'simulation_rerun':False,'runs':RUNS,
              'original_sha256':json.loads(provenance.read_text())['sha256'],
              'renderer':subprocess.check_output(['pdflatex','--version'],text=True).splitlines()[0],
              'inputs':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
              'artifacts':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (tex,pdf)}}
    (output/'revision_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pdf)


if __name__=='__main__':main()
