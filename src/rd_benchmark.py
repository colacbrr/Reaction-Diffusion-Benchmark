#!/usr/bin/env python3
"""Benchmark NumPy vs Numba for a FitzHugh-Nagumo reaction-diffusion grid.

The model is intentionally small and explicit: same initial state, same
equations, two CPU implementations, reproducible runtime and numerical-error
measurements.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        def decorator(func):
            return func

        return decorator

    range_alias = range
else:
    range_alias = prange


PARAMS = {
    "dt": np.float32(0.1),
    "a": np.float32(-0.1),
    "b": np.float32(1.3),
    "eps": np.float32(-0.1),
    "c": np.float32(1.0),
    "du": np.float32(0.5),
    "dv": np.float32(1.0),
}


def environment_info() -> dict[str, str | int | None]:
    info: dict[str, str | int | None] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "pandas": pd.__version__,
        "scipy_available": str(SCIPY_AVAILABLE),
        "numba_available": str(NUMBA_AVAILABLE),
    }
    if SCIPY_AVAILABLE:
        try:
            import scipy

            info["scipy"] = scipy.__version__
        except Exception:
            info["scipy"] = "unknown"
    if NUMBA_AVAILABLE:
        try:
            import numba

            info["numba"] = numba.__version__
        except Exception:
            info["numba"] = "unknown"
    return info


def print_environment_info() -> None:
    print("[ENV] Benchmark environment")
    for key, value in environment_info().items():
        print(f"[ENV] {key}={value}")


def make_initial_state(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = np.zeros((size, size), dtype=np.float32)
    v = np.zeros((size, size), dtype=np.float32)
    radius = max(4, size // 24)
    center = size // 2
    patch = rng.random((2 * radius, 2 * radius), dtype=np.float32) - np.float32(0.5)
    u[center - radius : center + radius, center - radius : center + radius] = patch
    return u, v


def step_numpy(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lap_u = np.roll(u, -1, axis=0) + np.roll(u, 1, axis=0) + np.roll(u, -1, axis=1) + np.roll(u, 1, axis=1) - 4 * u
    lap_v = np.roll(v, -1, axis=0) + np.roll(v, 1, axis=0) + np.roll(v, -1, axis=1) + np.roll(v, 1, axis=1) - 4 * v

    u_new = u + PARAMS["dt"] * (u * (PARAMS["c"] - u * u / np.float32(3.0)) - v + PARAMS["du"] * lap_u)
    v_new = v + PARAMS["dt"] * (-PARAMS["eps"] * (u - PARAMS["b"] * v + PARAMS["a"]) + PARAMS["dv"] * lap_v)
    return u_new.astype(np.float32), v_new.astype(np.float32)


def run_numpy(u0: np.ndarray, v0: np.ndarray, iterations: int) -> tuple[np.ndarray, np.ndarray, float]:
    u = u0.copy()
    v = v0.copy()
    start = time.perf_counter()
    for _ in range(iterations):
        u, v = step_numpy(u, v)
    runtime = time.perf_counter() - start
    return u, v, runtime


@njit(parallel=True, fastmath=True)
def run_numba_kernel(
    u0: np.ndarray,
    v0: np.ndarray,
    iterations: int,
    dt: np.float32,
    a: np.float32,
    b: np.float32,
    eps: np.float32,
    c: np.float32,
    du: np.float32,
    dv: np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    n = u0.shape[0]
    m = u0.shape[1]
    u = u0.copy()
    v = v0.copy()
    u_new = np.empty_like(u)
    v_new = np.empty_like(v)

    for _ in range(iterations):
        for i in range_alias(n):
            im = (i - 1) % n
            ip = (i + 1) % n
            for j in range(m):
                jm = (j - 1) % m
                jp = (j + 1) % m
                uij = u[i, j]
                vij = v[i, j]
                lap_u = u[im, j] + u[ip, j] + u[i, jm] + u[i, jp] - np.float32(4.0) * uij
                lap_v = v[im, j] + v[ip, j] + v[i, jm] + v[i, jp] - np.float32(4.0) * vij
                u_new[i, j] = uij + dt * (uij * (c - uij * uij / np.float32(3.0)) - vij + du * lap_u)
                v_new[i, j] = vij + dt * (-eps * (uij - b * vij + a) + dv * lap_v)
        tmp_u = u
        u = u_new
        u_new = tmp_u
        tmp_v = v
        v = v_new
        v_new = tmp_v
    return u, v


def run_numba(u0: np.ndarray, v0: np.ndarray, iterations: int) -> tuple[np.ndarray, np.ndarray, float]:
    start = time.perf_counter()
    u, v = run_numba_kernel(
        u0,
        v0,
        iterations,
        PARAMS["dt"],
        PARAMS["a"],
        PARAMS["b"],
        PARAMS["eps"],
        PARAMS["c"],
        PARAMS["du"],
        PARAMS["dv"],
    )
    runtime = time.perf_counter() - start
    return u, v, runtime


def metric_row(
    backend: str,
    size: int,
    iterations: int,
    repeat: int,
    runtime: float,
    ref_u: np.ndarray | None,
    ref_v: np.ndarray | None,
    u: np.ndarray,
    v: np.ndarray,
) -> dict[str, float | int | str]:
    cells = size * size
    ms_per_iter = 1000.0 * runtime / iterations
    ns_per_cell_iter = 1e9 * runtime / (cells * iterations)
    max_abs_error = 0.0
    mean_abs_error = 0.0
    if ref_u is not None and ref_v is not None:
        err_u = np.abs(u - ref_u)
        err_v = np.abs(v - ref_v)
        max_abs_error = float(max(np.max(err_u), np.max(err_v)))
        mean_abs_error = float((np.mean(err_u) + np.mean(err_v)) / 2.0)
    return {
        "backend": backend,
        "reference_backend": "numpy" if ref_u is not None and ref_v is not None else "self",
        "size": size,
        "iterations": iterations,
        "repeat": repeat,
        "runtime_s": runtime,
        "ms_per_iter": ms_per_iter,
        "ns_per_cell_iter": ns_per_cell_iter,
        "max_abs_error_vs_numpy": max_abs_error,
        "mean_abs_error_vs_numpy": mean_abs_error,
        "u_min": float(np.min(u)),
        "u_max": float(np.max(u)),
        "v_min": float(np.min(v)),
        "v_max": float(np.max(v)),
    }


def save_csv(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_summary_tables(rows: list[dict[str, float | int | str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["backend", "size"], as_index=False)
        .agg(
            runtime_s_mean=("runtime_s", "mean"),
            runtime_s_std=("runtime_s", "std"),
            ms_per_iter_mean=("ms_per_iter", "mean"),
            ns_per_cell_iter_mean=("ns_per_cell_iter", "mean"),
            max_abs_error=("max_abs_error_vs_numpy", "max"),
            mean_abs_error=("mean_abs_error_vs_numpy", "mean"),
            sample_count=("runtime_s", "size"),
        )
        .sort_values(["size", "backend"])
        .reset_index(drop=True)
    )
    summary["runtime_cv"] = summary["runtime_s_std"] / summary["runtime_s_mean"]

    stats_rows: list[dict[str, float | int | str]] = []
    for size in sorted(df["size"].unique()):
        numpy_times = (
            df[(df["backend"] == "numpy") & (df["size"] == size)]
            .sort_values("repeat")["runtime_s"]
            .to_numpy()
        )
        numba_times = (
            df[(df["backend"] == "numba_cpu") & (df["size"] == size)]
            .sort_values("repeat")["runtime_s"]
            .to_numpy()
        )
        paired_n = min(len(numpy_times), len(numba_times))
        numpy_times = numpy_times[:paired_n]
        numba_times = numba_times[:paired_n]
        speedup_mean = float(np.mean(numpy_times) / np.mean(numba_times)) if paired_n else math.nan
        mean_diff = float(np.mean(numpy_times - numba_times)) if paired_n else math.nan
        p_value = math.nan
        statistic = math.nan
        if paired_n >= 2 and SCIPY_AVAILABLE:
            test = scipy_stats.ttest_rel(numpy_times, numba_times)
            statistic = float(test.statistic)
            p_value = float(test.pvalue)
        stats_rows.append(
            {
                "size": int(size),
                "paired_samples": int(paired_n),
                "numpy_mean_s": float(np.mean(numpy_times)) if paired_n else math.nan,
                "numba_mean_s": float(np.mean(numba_times)) if paired_n else math.nan,
                "mean_diff_s_numpy_minus_numba": mean_diff,
                "speedup_mean_numpy_over_numba": speedup_mean,
                "ttest_rel_statistic": statistic,
                "ttest_rel_pvalue": p_value,
                "scipy_available": SCIPY_AVAILABLE,
            }
        )

    stats_df = pd.DataFrame(stats_rows)
    return summary, stats_df


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def save_pattern(u: np.ndarray, title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(u, cmap="viridis", interpolation="nearest")
    plt.colorbar(label="u")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_runtime_plot(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        key = (str(row["backend"]), int(row["size"]))
        grouped.setdefault(key, []).append(float(row["runtime_s"]))

    backends = sorted({key[0] for key in grouped})
    sizes = sorted({key[1] for key in grouped})
    plt.figure(figsize=(7, 4))
    for backend in backends:
        values = [float(np.mean(grouped[(backend, size)])) for size in sizes]
        plt.plot(sizes, values, marker="o", label=backend)
    plt.xlabel("Grid size N for NxN")
    plt.ylabel("Runtime [s]")
    plt.title("Reaction-diffusion runtime")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_speedup_plot(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        key = (str(row["backend"]), int(row["size"]))
        grouped.setdefault(key, []).append(float(row["runtime_s"]))

    sizes = sorted({key[1] for key in grouped})
    speedups = []
    for size in sizes:
        numpy_time = float(np.mean(grouped[("numpy", size)]))
        numba_time = float(np.mean(grouped[("numba_cpu", size)]))
        speedups.append(numpy_time / numba_time if numba_time > 0 else math.nan)

    plt.figure(figsize=(7, 4))
    plt.bar([str(size) for size in sizes], speedups)
    plt.xlabel("Grid size N for NxN")
    plt.ylabel("Numba speedup over NumPy [NumPy time / Numba time]")
    plt.title("Numba CPU speedup over NumPy")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FHN reaction-diffusion benchmark: NumPy vs Numba CPU.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--vary-seed",
        action="store_true",
        help="Use seed+repeat for sensitivity runs. By default, repeats use the same initial state for cleaner timing.",
    )
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--figure-dir", default="figures")
    parser.add_argument("--skip-numba", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / args.output_dir
    figure_dir = project_root / args.figure_dir

    print(f"[INFO] NUMBA_AVAILABLE={NUMBA_AVAILABLE}")
    print_environment_info()
    if args.skip_numba:
        print("[INFO] Numba backend skipped by argument.")
    elif not NUMBA_AVAILABLE:
        print("[WARN] Numba is not available. Only NumPy will run.")

    rows: list[dict[str, float | int | str]] = []
    final_outputs: dict[tuple[str, int], np.ndarray] = {}

    for size in args.sizes:
        if NUMBA_AVAILABLE and not args.skip_numba:
            warm_u, warm_v = make_initial_state(size, args.seed)
            print(f"[INFO] Warming up Numba JIT for size={size}...")
            run_numba(warm_u.copy(), warm_v.copy(), 2)

        for repeat in range(args.repeats):
            seed = args.seed + repeat if args.vary_seed else args.seed
            u0, v0 = make_initial_state(size, seed)

            print(f"[RUN] backend=numpy size={size} repeat={repeat} iterations={args.iterations}")
            u_np, v_np, runtime_np = run_numpy(u0.copy(), v0.copy(), args.iterations)
            rows.append(metric_row("numpy", size, args.iterations, repeat, runtime_np, None, None, u_np, v_np))
            final_outputs[("numpy", size)] = u_np

            if NUMBA_AVAILABLE and not args.skip_numba:
                print(f"[RUN] backend=numba_cpu size={size} repeat={repeat} iterations={args.iterations}")
                u_nb, v_nb, runtime_nb = run_numba(u0.copy(), v0.copy(), args.iterations)
                rows.append(metric_row("numba_cpu", size, args.iterations, repeat, runtime_nb, u_np, v_np, u_nb, v_nb))
                final_outputs[("numba_cpu", size)] = u_nb

    if not rows:
        raise RuntimeError("No benchmark rows were produced.")

    csv_path = output_dir / "rd_benchmark_results.csv"
    save_csv(rows, csv_path)
    print(f"[INFO] Saved CSV: {csv_path}")

    summary_df, stats_df = build_summary_tables(rows)
    summary_path = output_dir / "rd_benchmark_summary.csv"
    stats_path = output_dir / "rd_benchmark_statistics.csv"
    save_dataframe(summary_df, summary_path)
    save_dataframe(stats_df, stats_path)
    print(f"[INFO] Saved summary CSV: {summary_path}")
    print(f"[INFO] Saved statistics CSV: {stats_path}")

    save_runtime_plot(rows, figure_dir / "runtime_by_size.png")
    print(f"[INFO] Saved figure: {figure_dir / 'runtime_by_size.png'}")

    if NUMBA_AVAILABLE and not args.skip_numba:
        save_speedup_plot(rows, figure_dir / "speedup_numba_vs_numpy.png")
        print(f"[INFO] Saved figure: {figure_dir / 'speedup_numba_vs_numpy.png'}")

    largest_size = max(args.sizes)
    for backend in ["numpy", "numba_cpu"]:
        key = (backend, largest_size)
        if key in final_outputs:
            save_pattern(
                final_outputs[key],
                f"Final FHN u field - {backend}, {largest_size}x{largest_size}",
                figure_dir / f"pattern_{backend}_{largest_size}.png",
            )
            print(f"[INFO] Saved figure: {figure_dir / f'pattern_{backend}_{largest_size}.png'}")

    print("[INFO] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
