#!/usr/bin/env python3
"""Figurile în limba română pentru articolul IEEE, construite din rezultatele salvate.

Nu reia simularea. Timpii provin din CSV-ul experimentului principal, iar câmpurile
finale sunt imaginile salvate de experiment, fără titlul în engleză.
"""
from pathlib import Path
import csv
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results' / 'p0-controlled-20261108-v2'
OUT = ROOT / 'docs' / 'publicare' / 'figuri_ro'
NUME = {'numpy': 'NumPy', 'numba_cpu': 'Numba CPU'}
CULORI = {'numpy': '#E07A5F', 'numba_cpu': '#2A6F97'}

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Nimbus Roman', 'DejaVu Serif'],
                     'font.size': 9, 'axes.formatter.use_locale': False,
                     'axes.spines.top': False, 'axes.spines.right': False})


def virgula(x, _=None):
    return f'{x:g}'.replace('.', ',')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((RUN / 'rd_benchmark_results.csv').open(newline='')))
    marimi = (64, 128, 256)
    medii = {b: [statistics.mean(float(r['runtime_s']) * 1000 for r in rows
                                 if r['backend'] == b and int(r['size']) == n) for n in marimi] for b in NUME}

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for b, v in medii.items():
        ax.plot(marimi, v, 'o-', color=CULORI[b], label=NUME[b], ms=4, lw=1.4)
    ax.set_xlabel('dimensiunea grilei $N$ (grilă $N\\times N$)')
    ax.set_ylabel('timp mediu, 300 de pași [ms]')
    ax.set_xticks(marimi)
    ax.yaxis.set_major_formatter(virgula)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / 'timpi_medii.pdf', metadata={'CreationDate': None})
    plt.close(fig)

    raport = [a / b for a, b in zip(medii['numpy'], medii['numba_cpu'])]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    bare = ax.bar([str(n) for n in marimi], raport, color=CULORI['numba_cpu'], width=0.55)
    for bar, r in zip(bare, raport):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 0.08, f'{r:.2f}'.replace('.', ','), ha='center', fontsize=8)
    ax.set_xlabel('dimensiunea grilei $N$')
    ax.set_ylabel('raport timpi medii NumPy/Numba')
    ax.set_ylim(0, max(raport) * 1.18)
    ax.yaxis.set_major_formatter(virgula)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'accelerare.pdf', metadata={'CreationDate': None})
    plt.close(fig)

    # Câmpurile finale: se elimină doar banda de titlu (text în engleză) a imaginilor salvate.
    for nume in ('numpy', 'numba_cpu'):
        im = Image.open(RUN / 'figures' / f'pattern_{nume}_256.png')
        im.crop((0, 72, im.width, im.height - 20)).save(OUT / f'camp_final_{nume}.png')
    print(OUT)


if __name__ == '__main__':
    main()
