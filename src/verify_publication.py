#!/usr/bin/env python3
"""Check the publication's provenance and searchable Romanian text."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata

ROOT = Path(__file__).resolve().parents[1]


def verify(directory):
    manifest = json.loads((directory / 'revision_manifest.json').read_text())
    if manifest['schema_version'] != 2:
        raise ValueError('Rebuild the publication to obtain manifest schema 2.')
    for base, entries in ((ROOT, manifest['inputs']), (directory, manifest['artifacts'])):
        for name, expected in entries.items():
            actual = hashlib.sha256((base / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Hash mismatch: {name}')
    pdf = directory / 'Reaction-Diffusion Benchmark.pdf'
    text = subprocess.check_output(['pdftotext', str(pdf), '-'], text=True)
    text = unicodedata.normalize('NFC', re.sub(r'\s+', ' ', text.replace('-\n', '')))
    for phrase in ('Simularea unei rețele FitzHugh-Nagumo',
                   'comparație NumPy și Numba CPU', 'Cristian-Adrian Colăcel',
                   'C. Colăcel', 'condiții inițiale', 'pot modifica rotunjirea',
                   'github.com/colacbrr/Reaction-Diffusion-Benchmark'):
        if phrase not in text:
            raise ValueError(f'Missing or incorrectly encoded PDF text: {phrase}')
    if any(char in text for char in 'şţŞŢ'):
        raise ValueError('Romanian letters must use comma below, not cedilla.')
    log = directory / 'build.log'
    if log.exists() and re.search(r'Overfull|Missing character|undefined references',
                                  log.read_text(), re.IGNORECASE):
        raise ValueError('Inspect LaTeX layout/font warnings in build.log.')
    print('Publication hashes, Romanian text and available build log: OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path,
                        default=ROOT / 'output/portfolio/revised')
    verify(parser.parse_args().directory.resolve())


if __name__ == '__main__':
    main()
