# Methodology

## Model

The benchmark simulates a FitzHugh-Nagumo-style reaction-diffusion system on a two-dimensional periodic grid. Each cell stores two state variables, `u` and `v`.

At every iteration:

- each variable receives a four-neighbor discrete Laplacian contribution;
- local reaction terms update the excitable dynamics;
- both backends advance the same initial state for the same number of iterations.

The script stores parameters in `PARAMS` inside `src/rd_benchmark.py`.

## Implementations

The NumPy backend uses vectorized array operations and `np.roll` for periodic boundary conditions.

The Numba backend uses explicit nested loops compiled with:

```python
@njit(parallel=True, fastmath=True)
```

The Numba backend is warmed up separately for each grid size before timing so that JIT compilation does not pollute benchmark measurements.

## Initial Conditions

The initial state is deterministic by default:

- `u` and `v` start as zero arrays;
- a small random perturbation is placed at the grid center;
- `seed=42` is used unless overridden.

By default, repeats use the same initial condition to measure timing variation. Use `--vary-seed` to measure sensitivity across different starting perturbations.

## Metrics

Each benchmark row records:

- backend name;
- grid size;
- iteration count;
- repeat index;
- total runtime in seconds;
- milliseconds per iteration;
- nanoseconds per cell per iteration;
- max and mean absolute error against the NumPy reference;
- final min/max values for `u` and `v`.

The summary table aggregates runtime and error by backend and grid size. The statistics table computes paired NumPy-vs-Numba speedup and a paired t-test when SciPy is available.

## Reproducibility

The script logs:

- Python version;
- platform and machine type;
- CPU count;
- NumPy, pandas, Matplotlib, SciPy, and Numba versions;
- backend availability.

Runtime values are machine-dependent. Numerical errors should remain small because both implementations use the same `float32` equations and initial conditions, but Numba uses `fastmath=True`, so bit-identical output is not expected.
