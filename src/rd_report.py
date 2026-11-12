#!/usr/bin/env python3
"""Rebuild tables and plots from one saved run without rerunning the simulation."""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import pandas as pd
from rd_benchmark import build_numerical_summary, build_parallel_comparison, build_fastmath_comparison, build_summary_tables, save_dataframe, save_runtime_plot, save_speedup_plot, save_runtime_distribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory; existing paths are refused.')
    args = parser.parse_args()
    csv_path = args.run_dir / 'rd_benchmark_results.csv'
    csv_bytes = csv_path.read_bytes()
    rows = pd.read_csv(csv_path).to_dict('records')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'source_measurements.csv').write_bytes(csv_bytes)
    source_hashes = {}
    for source_name in ('rd_report.py', 'rd_benchmark.py'):
        source_bytes = Path(__file__).with_name(source_name).read_bytes()
        (args.output_dir / source_name).write_bytes(source_bytes)
        source_hashes[source_name] = hashlib.sha256(source_bytes).hexdigest()
    libraries = {}
    for name in ('numpy', 'pandas', 'matplotlib', 'scipy'):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            libraries[name] = None
    metadata = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'command': sys.argv, 'simulation_rerun': False,
        'input_csv': str(csv_path.resolve()),
        'input_csv_sha256': hashlib.sha256(csv_bytes).hexdigest(),
        'sample_count': len(rows),
        'input_run_ids': sorted({str(row['run_id']) for row in rows if 'run_id' in row}),
        'source_sha256': source_hashes,
        'libraries': libraries,
        'status': 'running',
    }
    metadata_path = args.output_dir / 'report_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    summary, stats = build_summary_tables(rows)
    save_dataframe(summary, args.output_dir / 'rd_benchmark_summary.csv')
    save_dataframe(stats, args.output_dir / 'rd_benchmark_statistics.csv')
    numerical_summary = build_numerical_summary(rows)
    if not numerical_summary.empty:
        save_dataframe(numerical_summary, args.output_dir / 'rd_numerical_summary.csv')
    comparison = build_fastmath_comparison(rows)
    if not comparison.empty:
        save_dataframe(comparison, args.output_dir / 'rd_fastmath_comparison.csv')
    parallel_comparison = build_parallel_comparison(rows)
    if not parallel_comparison.empty:
        save_dataframe(parallel_comparison, args.output_dir / 'rd_parallel_comparison.csv')
    save_runtime_plot(rows, args.output_dir / 'runtime_by_size.png')
    save_runtime_distribution(rows, args.output_dir / 'runtime_distribution.png')
    if any(row['backend'] != 'numpy' for row in rows):
        save_speedup_plot(rows, args.output_dir / 'speedup_numba_vs_numpy.png')
    metadata['status'] = 'complete'
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
