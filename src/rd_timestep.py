#!/usr/bin/env python3
"""Compare time-step refinements at an identical represented physical time."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import math
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd

if __package__:
    from . import rd_benchmark as rd
else:
    import rd_benchmark as rd


def time_schedule(base_dt: float, base_steps: int, levels: int) -> list[dict]:
    if base_steps < 1 or levels < 2 or not math.isfinite(base_dt) or base_dt <= 0:
        raise ValueError('Require base_steps >= 1, levels >= 2 and finite positive base_dt')
    dt0 = rd.resolve_dt(base_dt)
    target = float(dt0) * base_steps
    result = []
    for level in range(levels):
        dt = rd.resolve_dt(float(dt0) / 2**level)
        steps = base_steps * 2**level
        if float(dt)*steps != target:
            raise ValueError('Float32 time steps do not represent the same final time')
        result.append(dict(level=level, nominal_dt=base_dt/2**level, dt_float32=float(dt),
                           steps=steps, physical_time=float(dt)*steps))
    return result


def refinement_tables(states: dict, schedule: list[dict]) -> tuple[list[dict], list[dict]]:
    differences, summary = [], []
    for (size, backend), outputs in states.items():
        for field_index, field in enumerate(('u', 'v')):
            measures = []
            for level in range(len(schedule)-1):
                coarse, fine = outputs[level][field_index], outputs[level+1][field_index]
                metrics = rd.field_error_metrics(coarse, fine)
                delta = coarse.astype(np.float64) - fine.astype(np.float64)
                rmse = float(np.sqrt(np.mean(delta*delta)))
                differences.append(dict(size=size, backend=backend, field=field,
                                        coarse_level=level, fine_level=level+1,
                                        coarse_dt=schedule[level]['dt_float32'],
                                        fine_dt=schedule[level+1]['dt_float32'],
                                        reference_role='next_finer_approximation', rmse=rmse, **metrics))
                measures.append((metrics['max_abs_error'], rmse))
            for level in range(len(measures)-1):
                row = dict(size=size, backend=backend, field=field,
                           coarse_level=level, middle_level=level+1, fine_level=level+2)
                for index, norm in enumerate(('max_abs', 'rmse')):
                    first, second = measures[level][index], measures[level+1][index]
                    ratio = first/second if first > 0 and second > 0 else math.nan
                    row.update({f'{norm}_difference_coarse': first, f'{norm}_difference_fine': second,
                                f'{norm}_ratio': ratio,
                                f'{norm}_observed_order': math.log2(ratio) if ratio > 0 else math.nan})
                summary.append(row)
    return differences, summary


def save_plot(differences: list[dict], path: Path) -> None:
    df = pd.DataFrame(differences)
    fig, axes = rd.plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, field in zip(axes, ('u', 'v')):
        # Only strict Numba curves; NumPy differences remain in the CSV.
        data = df[(df.field == field) & (df.backend == 'numba_cpu_strict')]
        for size, group in data.groupby('size'):
            ax.loglog(group.coarse_dt, group.rmse, 'o-', label=f'N={size}')
        ax.set_title(f'Field {field}: adjacent refinements')
        ax.set_xlabel('Coarse dt')
        ax.set_ylabel('RMSE of final-state difference')
        ax.grid(True, which='both', alpha=.2)
        ax.legend()
    fig.savefig(path, dpi=180)
    rd.plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[64, 128, 256])
    parser.add_argument('--base-dt', type=float, default=.1)
    parser.add_argument('--base-steps', type=int, default=300)
    parser.add_argument('--levels', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--run-id', default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    schedule = time_schedule(args.base_dt, args.base_steps, args.levels)
    if min(args.sizes) < 2 or len(set(args.sizes)) != len(args.sizes) or args.threads < 1:
        raise ValueError('Require unique sizes >= 2 and positive threads')
    if not rd.NUMBA_AVAILABLE:
        raise RuntimeError('Numba required for this study')
    import numba
    numba.set_num_threads(args.threads)
    run_id = args.run_id or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    if Path(run_id).name != run_id or run_id in ('.', '..'):
        raise ValueError('run-id must be one folder name')
    output = args.output_dir / run_id
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ('rd_timestep.py', 'rd_benchmark.py'):
        raw = Path(__file__).with_name(name).read_bytes()
        (output/name).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    (output/'requirements-lock.txt').write_text('\n'.join(sorted(
        f"{d.metadata['Name']}=={d.version}" for d in distributions()))+'\n')
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        git_status = subprocess.check_output(['git', 'status', '--short'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = git_status = None
    config = dict(run_id=run_id, started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                  arguments={**vars(args), 'output_dir': str(args.output_dir)}, schedule=schedule,
                  nominal_final_time=args.base_dt*args.base_steps,
                  parameters={k: float(v) for k, v in rd.PARAMS.items() if k != 'dt'},
                  dtype='float32', dx=1., boundary='periodic', scheme='explicit Euler',
                  fastmath=False, parallel=True, numba_threads=numba.get_num_threads(),
                  comparison_atol=1e-5, comparison_rtol=1e-4,
                  relative_reference_floor=rd.RELATIVE_REFERENCE_FLOOR,
                  experiment_type='time_refinement_not_performance_benchmark',
                  timing_contract='copies, allocations and steps; excludes warm-up, metrics and IO',
                  warmup='both backends, two steps per size and dt',
                  order='numpy/numba then numba/numpy alternating by level; no timing inference',
                  git_commit=commit, git_status=git_status, source_sha256=hashes, status='running')
    rd.save_json(config, output/'config.json')
    states, runs, checks = {}, [], []
    all_passed = True
    for size in args.sizes:
        u0, v0 = rd.make_initial_state(size, args.seed)
        archive = {'initial_u': u0, 'initial_v': v0}
        for backend in ('numpy', 'numba_cpu_strict'):
            states[(size, backend)] = []
        for entry in schedule:
            level, dt, steps = entry['level'], entry['dt_float32'], entry['steps']
            rd.run_numpy(u0, v0, 2, dt=dt)
            rd.run_numba(u0, v0, 2, dt=dt, fastmath=False)
            rd.save_json(rd.environment_info(), output/'environment.json')
            order = ['numpy', 'numba_cpu_strict']
            if level % 2:
                order.reverse()
            outputs = {}
            for position, backend in enumerate(order, 1):
                print(f'[RUN] size={size} level={level} steps={steps} backend={backend}', flush=True)
                result = (rd.run_numpy(u0, v0, steps, dt=dt) if backend == 'numpy' else
                          rd.run_numba(u0, v0, steps, dt=dt, fastmath=False))
                u, v, runtime = result
                finite = bool(np.isfinite(u).all() and np.isfinite(v).all())
                all_passed &= finite
                runs.append(dict(run_id=run_id, size=size, backend=backend, seed=args.seed,
                                 **entry, runtime_s=runtime, finite=finite, order='/'.join(order),
                                 order_position=position))
                outputs[backend] = (u, v)
                states[(size, backend)].append((u, v))
                archive.update({f'{backend}_level_{level}_u': u, f'{backend}_level_{level}_v': v})
            for index, field in enumerate(('u', 'v')):
                actual, reference = outputs['numba_cpu_strict'][index], outputs['numpy'][index]
                passed = bool(np.isfinite(actual).all() and np.isfinite(reference).all() and
                              np.allclose(actual, reference, atol=1e-5, rtol=1e-4))
                all_passed &= passed
                checks.append(dict(size=size, level=level, field=field, numerical_pass=passed,
                                   **rd.field_error_metrics(actual, reference)))
            rd.save_csv(runs, output/'timestep_runs.csv')
            rd.save_csv(checks, output/'backend_checks.csv')
        np.savez_compressed(output/f'fields_{size}.npz', **archive)
    differences, summary = refinement_tables(states, schedule)
    rd.save_csv(differences, output/'refinement_differences.csv')
    if summary:
        rd.save_csv(summary, output/'refinement_summary.csv')
    save_plot(differences, output/'time_refinement.png')
    config.update(status='complete' if all_passed else 'numerical_failure', numerical_pass=all_passed,
                  wall_elapsed_s=time.perf_counter()-started,
                  finished_utc=datetime.now(timezone.utc).isoformat())
    rd.save_json(config, output/'config.json')
    return 0 if all_passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
