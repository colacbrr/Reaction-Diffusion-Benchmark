# Reaction-Diffusion Benchmark

CPU benchmark for a two-dimensional FitzHugh-Nagumo reaction-diffusion simulation. The project compares a vectorized NumPy implementation with a parallel Numba implementation using the same initial state, equations, iteration count, and output metrics.

The goal is to make the performance tradeoff visible: NumPy keeps the implementation compact, while Numba exposes loop-level control and can reduce runtime significantly on larger grids.

Portfolio case study: https://cristiancolacel.com/projects/reaction-diffusion-benchmark

## What It Shows

- A reproducible simulation of an excitable reaction-diffusion system on a 2D grid.
- Two CPU backends: vectorized NumPy and `numba.njit(parallel=True)`.
- Comparable outputs from both implementations.
- Runtime metrics by grid size, iteration count, and repeat.
- Numerical error measurements between the Numba result and the NumPy reference.
- Generated CSV summaries and publication-ready plots.

## Stack

- Python
- NumPy
- Numba
- pandas
- SciPy
- Matplotlib

## Repository Layout

```text
src/rd_benchmark.py              Main simulation and benchmark script
results/                         Sample benchmark CSV outputs
figures/                         Sample generated plots and final patterns
docs/methodology.md              Model, metrics, and benchmark notes
requirements.txt                 Python dependencies
```

## Quick Start

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run a quick smoke benchmark:

```bash
python src/rd_benchmark.py --sizes 64 --iterations 50 --repeats 1
```

Run the full default benchmark:

```bash
python src/rd_benchmark.py --sizes 64 128 256 --iterations 300 --repeats 5
```

Outputs are written to:

- `results/rd_benchmark_results.csv`
- `results/rd_benchmark_summary.csv`
- `results/rd_benchmark_statistics.csv`
- `figures/runtime_by_size.png`
- `figures/speedup_numba_vs_numpy.png`
- `figures/pattern_numpy_<N>.png`
- `figures/pattern_numba_cpu_<N>.png`

## Example Results

The repository includes sample benchmark outputs generated from the default experiment. Exact timings depend on CPU, Python version, BLAS configuration, and Numba version, so rerunning locally is expected to produce different runtime values.

## Useful Options

```bash
python src/rd_benchmark.py --help
```

Common options:

- `--sizes 64 128 256`: grid sizes to test, interpreted as `N x N`.
- `--iterations 300`: simulation steps per run.
- `--repeats 5`: repeated measurements per backend and grid size.
- `--seed 42`: deterministic initial condition seed.
- `--vary-seed`: use a different initial seed for each repeat.
- `--skip-numba`: run only the NumPy backend.

## Notes

This is a compact benchmark project, not a production simulator. It favors readability, deterministic setup, and transparent measurements over a large framework or specialized GPU implementation.
