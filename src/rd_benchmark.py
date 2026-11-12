#!/usr/bin/env python3
"""Benchmark NumPy vs Numba for a FitzHugh-Nagumo reaction-diffusion grid.

The model is intentionally small and explicit: same initial state, same
equations, two CPU implementations, reproducible runtime and numerical-error
measurements.
"""

from __future__ import annotations

import argparse
import csv
import contextlib
import hashlib
import io
import itertools
from functools import partial
import json
import subprocess
import sys
from datetime import datetime, timezone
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


def environment_info() -> dict:
    """Collect after warm-up, when the actual Numba threading layer exists."""
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    info = {
        "python": sys.version, "executable": sys.executable,
        "os": platform.platform(), "machine": platform.machine(),
        "cpu_model": cpu_model or platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "libraries": {},
        "thread_environment": {key: os.environ.get(key) for key in (
            "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "numba_threads": None, "numba_threading_layer": None,
        "missing_values": "null means unavailable or not initialized; native pools require threadpoolctl",
        "timer": vars(time.get_clock_info("perf_counter")),
    }
    for name in ("numpy", "numba", "llvmlite", "matplotlib", "pandas", "scipy"):
        try:
            from importlib.metadata import version
            info["libraries"][name] = version(name)
        except Exception:
            info["libraries"][name] = None
    if NUMBA_AVAILABLE:
        import numba
        info["numba_threads"] = numba.get_num_threads()
        try:
            info["numba_threading_layer"] = numba.threading_layer()
        except ValueError:
            pass
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        np.show_config()
    info["numpy_build_configuration"] = stream.getvalue()
    try:
        from threadpoolctl import threadpool_info
        info["native_threadpools"] = threadpool_info()
    except ImportError:
        info["native_threadpools"] = None
    return info


def save_json(value: dict, path: Path) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_initial_state(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u = np.zeros((size, size), dtype=np.float32)
    v = np.zeros((size, size), dtype=np.float32)
    radius = min(size // 2, max(4, size // 24))
    center = size // 2
    patch = rng.random((2 * radius, 2 * radius), dtype=np.float32) - np.float32(0.5)
    u[center - radius : center + radius, center - radius : center + radius] = patch
    return u, v


def resolve_dt(dt: float | None) -> np.float32:
    value = PARAMS["dt"] if dt is None else dt
    with np.errstate(over="ignore", under="ignore"):
        value = np.float32(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("dt must be finite, positive and representable in float32")
    return value


def step_numpy(u: np.ndarray, v: np.ndarray, *, dt: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    dt = PARAMS["dt"] if dt is None else np.float32(dt)
    lap_u = np.roll(u, -1, axis=0) + np.roll(u, 1, axis=0) + np.roll(u, -1, axis=1) + np.roll(u, 1, axis=1) - 4 * u
    lap_v = np.roll(v, -1, axis=0) + np.roll(v, 1, axis=0) + np.roll(v, -1, axis=1) + np.roll(v, 1, axis=1) - 4 * v

    u_new = u + dt * (u * (PARAMS["c"] - u * u / np.float32(3.0)) - v + PARAMS["du"] * lap_u)
    v_new = v + dt * (-PARAMS["eps"] * (u - PARAMS["b"] * v + PARAMS["a"]) + PARAMS["dv"] * lap_v)
    return u_new.astype(np.float32), v_new.astype(np.float32)


def run_numpy(u0: np.ndarray, v0: np.ndarray, iterations: int, *,
              dt: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    dt = resolve_dt(dt)
    start = time.perf_counter()
    u = u0.copy()
    v = v0.copy()
    for _ in range(iterations):
        u, v = step_numpy(u, v, dt=dt)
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


# All variants compile the same body. With parallel=False, prange is serial.
NUMBA_KERNELS = {(True, True): run_numba_kernel}
for _parallel, _fastmath in ((True, False), (False, True), (False, False)):
    NUMBA_KERNELS[(_parallel, _fastmath)] = (
        njit(parallel=_parallel, fastmath=_fastmath)(run_numba_kernel.py_func)
        if NUMBA_AVAILABLE else run_numba_kernel
    )
run_numba_strict_kernel = NUMBA_KERNELS[(True, False)]


def run_numba(u0: np.ndarray, v0: np.ndarray, iterations: int, *,
              fastmath: bool = True, parallel: bool = True,
              dt: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    dt = resolve_dt(dt)
    kernel = NUMBA_KERNELS[(parallel, fastmath)]
    start = time.perf_counter()
    u, v = kernel(
        u0,
        v0,
        iterations,
        dt,
        PARAMS["a"],
        PARAMS["b"],
        PARAMS["eps"],
        PARAMS["c"],
        PARAMS["du"],
        PARAMS["dv"],
    )
    runtime = time.perf_counter() - start
    return u, v, runtime


RELATIVE_REFERENCE_FLOOR = 1e-6


def field_error_metrics(actual: np.ndarray, reference: np.ndarray) -> dict:
    """Relative error excludes small references; absolute error still covers them."""
    if actual.shape != reference.shape or actual.size == 0:
        raise ValueError("Expected nonempty fields of identical shape")
    actual64 = actual.astype(np.float64)
    reference64 = reference.astype(np.float64)
    finite = np.isfinite(actual64) & np.isfinite(reference64)
    relative = finite & (np.abs(reference64) >= RELATIVE_REFERENCE_FLOOR)
    near_zero = finite & ~relative
    result = {
        "relative_sample_count": int(relative.sum()),
        "near_zero_sample_count": int(near_zero.sum()),
        "nonfinite_sample_count": int((~finite).sum()),
    }
    for name in ("max_abs_error", "mean_abs_error", "max_rel_error", "mean_rel_error",
                 "max_abs_error_near_zero"):
        result[name] = math.nan
    if not finite.all():
        # Never summarize only the finite subset of a failed field.
        return result
    absolute = np.abs(actual64 - reference64)
    result.update(max_abs_error=float(absolute.max()), mean_abs_error=float(absolute.mean()))
    if relative.any():
        errors = absolute[relative] / np.abs(reference64[relative])
        result.update(max_rel_error=float(errors.max()), mean_rel_error=float(errors.mean()))
    if near_zero.any():
        result["max_abs_error_near_zero"] = float(absolute[near_zero].max())
    return result


def build_numerical_summary(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "relative_reference_floor" not in df:
        # Old CSVs do not contain enough information to reconstruct relative errors.
        return pd.DataFrame()
    result = []
    for (backend, size), group in df.groupby(["backend", "size"]):
        for field in ("u", "v"):
            count = group[f"relative_sample_count_{field}"]
            relative_means = group[f"mean_rel_error_{field}"]
            invalid = int(group[f"nonfinite_sample_count_{field}"].sum())
            row = {
                "backend": backend, "size": size, "field": field,
                "repeats": len(group), "relative_reference_floor": group.relative_reference_floor.iloc[0],
                "max_abs_error": group[f"max_abs_error_{field}"].max(),
                "mean_abs_error": group[f"mean_abs_error_{field}"].mean(),
                "max_rel_error": group[f"max_rel_error_{field}"].max(),
                "mean_rel_error": float((relative_means.fillna(0)*count).sum()/count.sum())
                                  if count.sum() else math.nan,
                "relative_sample_count_total": int(count.sum()),
                "near_zero_sample_count_total": int(group[f"near_zero_sample_count_{field}"].sum()),
                "nonfinite_sample_count_total": invalid,
                "max_abs_error_near_zero": group[f"max_abs_error_near_zero_{field}"].max(),
            }
            if invalid:
                for key in ("max_abs_error", "mean_abs_error", "max_rel_error", "mean_rel_error",
                            "max_abs_error_near_zero"):
                    row[key] = math.nan
            result.append(row)
    return pd.DataFrame(result)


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
    metrics_u = field_error_metrics(u, u if ref_u is None else ref_u)
    metrics_v = field_error_metrics(v, v if ref_v is None else ref_v)
    row = {
        "backend": backend,
        "reference_backend": "numpy" if ref_u is not None and ref_v is not None else "self",
        "size": size,
        "iterations": iterations,
        "repeat": repeat,
        "runtime_s": runtime,
        "ms_per_iter": ms_per_iter,
        "ns_per_cell_iter": ns_per_cell_iter,
        "max_abs_error_vs_numpy": float(np.maximum(metrics_u["max_abs_error"], metrics_v["max_abs_error"])),
        "mean_abs_error_vs_numpy": (metrics_u["mean_abs_error"] + metrics_v["mean_abs_error"]) / 2,
        "relative_reference_floor": RELATIVE_REFERENCE_FLOOR,
        "u_min": float(np.min(u)),
        "u_max": float(np.max(u)),
        "v_min": float(np.min(v)),
        "v_max": float(np.max(v)),
    }
    row.update({f"{key}_{field}": value
                for field, metrics in (("u", metrics_u), ("v", metrics_v))
                for key, value in metrics.items()})
    return row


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
            runtime_s_median=("runtime_s", "median"),
            runtime_s_p05=("runtime_s", lambda x: x.quantile(0.05)),
            runtime_s_p25=("runtime_s", lambda x: x.quantile(0.25)),
            runtime_s_p75=("runtime_s", lambda x: x.quantile(0.75)),
            runtime_s_p95=("runtime_s", lambda x: x.quantile(0.95)),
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
        group = df[df["size"] == size]
        numpy_times = group[group["backend"] == "numpy"][["repeat", "runtime_s"]]
        for backend in sorted(set(group["backend"]) - {"numpy"}):
            numba_times = group[group["backend"] == backend][["repeat", "runtime_s"]]
            paired = numpy_times.merge(numba_times, on="repeat", suffixes=("_numpy", "_numba"),
                                       validate="one_to_one")
            x = paired["runtime_s_numpy"].to_numpy()
            y = paired["runtime_s_numba"].to_numpy()
            p_value = statistic = math.nan
            if len(paired) >= 2 and SCIPY_AVAILABLE:
                test = scipy_stats.ttest_rel(x, y)
                statistic, p_value = float(test.statistic), float(test.pvalue)
            stats_rows.append({
                "size": int(size), "backend": backend, "paired_samples": len(paired),
                "numpy_mean_s": float(np.mean(x)) if len(x) else math.nan,
                "numba_mean_s": float(np.mean(y)) if len(y) else math.nan,
                "mean_diff_s_numpy_minus_numba": float(np.mean(x-y)) if len(x) else math.nan,
                "speedup_mean_numpy_over_numba": float(np.mean(x)/np.mean(y)) if len(x) else math.nan,
                "ttest_rel_statistic": statistic, "ttest_rel_pvalue": p_value,
                "scipy_available": SCIPY_AVAILABLE,
            })

    stats_df = pd.DataFrame(stats_rows, columns=[
        "size", "backend", "paired_samples", "numpy_mean_s", "numba_mean_s",
        "mean_diff_s_numpy_minus_numba", "speedup_mean_numpy_over_numba",
        "ttest_rel_statistic", "ttest_rel_pvalue", "scipy_available",
    ])
    return summary, stats_df


def build_backend_comparison(rows: list[dict], pairs: list[tuple[str, str, dict]],
                             left: str, right: str) -> pd.DataFrame:
    """Join repeated measurements by identity, never by row position."""
    df = pd.DataFrame(rows)
    result = []
    for size, group in df.groupby("size"):
        for left_backend, right_backend, labels in pairs:
            x_rows = group[group.backend == left_backend][["repeat", "runtime_s"]]
            y_rows = group[group.backend == right_backend][["repeat", "runtime_s"]]
            paired = x_rows.merge(y_rows, on="repeat", suffixes=("_left", "_right"),
                                  validate="one_to_one")
            if paired.empty:
                continue
            x, y = paired.runtime_s_left, paired.runtime_s_right
            result.append({
                "size": int(size), **labels, "paired_samples": len(paired),
                f"{left}_mean_s": x.mean(), f"{right}_mean_s": y.mean(),
                f"{left}_median_s": x.median(), f"{right}_median_s": y.median(),
                f"ratio_mean_{left}_over_{right}": x.mean()/y.mean(),
                f"mean_difference_s_{left}_minus_{right}": (x-y).mean(),
            })
    return pd.DataFrame(result)


def build_fastmath_comparison(rows: list[dict]) -> pd.DataFrame:
    return build_backend_comparison(rows, [
        ("numba_cpu_strict", "numba_cpu", {"execution_mode": "parallel"}),
        ("numba_serial_strict", "numba_serial", {"execution_mode": "serial"}),
    ], "strict", "fast")


def build_parallel_comparison(rows: list[dict]) -> pd.DataFrame:
    return build_backend_comparison(rows, [
        ("numba_serial", "numba_cpu", {"fastmath": True}),
        ("numba_serial_strict", "numba_cpu_strict", {"fastmath": False}),
    ], "serial", "parallel")


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def save_pattern(u: np.ndarray, title: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(u, cmap="viridis", interpolation="nearest")
    plt.colorbar(label="u")
    plt.title(title, fontsize=9)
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
    backends = sorted({key[0] for key in grouped} - {"numpy"})
    plt.figure(figsize=(7, 4))
    positions = np.arange(len(sizes))
    width = 0.8 / len(backends)
    for index, backend in enumerate(backends):
        speedups = [float(np.mean(grouped[("numpy", size)])) /
                    float(np.mean(grouped[(backend, size)])) for size in sizes]
        offset = (index - (len(backends)-1)/2) * width
        plt.bar(positions + offset, speedups, width=width, label=backend)
    plt.xticks(positions, [str(size) for size in sizes])
    plt.legend()
    plt.xlabel("Grid size N for NxN")
    plt.ylabel("Mean runtime ratio (NumPy / Numba)")
    plt.title("Numba CPU speedup over NumPy")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_runtime_distribution(rows: list[dict], output_path: Path) -> None:
    """Show every timing, quartiles, full range and median on per-grid log axes."""
    df = pd.DataFrame(rows)
    if df.empty or not np.isfinite(df["runtime_s"]).all() or (df["runtime_s"] <= 0).any():
        raise ValueError("Distribution requires finite, strictly positive timing measurements")
    sizes = sorted(df["size"].unique())
    backends = sorted(df["backend"].unique(), key=lambda name: (name != "numpy", name))
    labels = {
        "numpy": "NumPy",
        "numba_cpu": "Numba parallel\nfastmath on",
        "numba_cpu_strict": "Numba parallel\nfastmath off",
        "numba_serial": "Numba serial\nfastmath on",
        "numba_serial_strict": "Numba serial\nfastmath off",
    }
    ncols = min(2, len(sizes))
    nrows = math.ceil(len(sizes) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7*ncols, max(3.4, 0.85*len(backends)+1.3)*nrows),
                             squeeze=False, layout="constrained")
    for ax, size in zip(axes.flat, sizes):
        group = df[df["size"] == size]
        present = [backend for backend in backends if backend in set(group["backend"])]
        tick_labels = []
        for position, backend in enumerate(present):
            measurements = group[group["backend"] == backend].sort_values("repeat")
            values = measurements["runtime_s"].to_numpy() * 1000
            color = plt.get_cmap("tab10")(backends.index(backend) % 10)
            ax.boxplot([values], positions=[position], orientation="horizontal", widths=0.48,
                       whis=(0, 100), showfliers=False, patch_artist=True, manage_ticks=False,
                       boxprops={"facecolor": color, "alpha": 0.22},
                       medianprops={"color": "black", "linewidth": 2.2}, zorder=2)
            # Offset on the categorical axis only: runtime values are unchanged.
            offsets = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(values, position + offsets, color=color, edgecolors="white",
                       linewidths=0.4, s=27, alpha=0.9, zorder=3)
            tick_labels.append(f"{labels.get(backend, backend)} (n={len(values)})")
        ax.set_yticks(range(len(present)), tick_labels, fontsize=9)
        ax.set_ylim(len(present)-0.5, -0.5)
        ax.set_xscale("log")
        ax.set_xlabel("Runtime [ms] — log scale", fontsize=10)
        ax.set_title(f"Grid {size} × {size}")
        ax.grid(True, axis="x", which="both", alpha=0.18)
    for ax in list(axes.flat)[len(sizes):]:
        ax.set_visible(False)
    fig.suptitle("Every measurement • box: quartiles • black line: median • whiskers: min–max", fontsize=11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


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
    parser.add_argument("--output-dir", default="results", help="Parent directory for immutable run folders.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--order", choices=["alternate", "numpy-first"], default="alternate")
    parser.add_argument("--order-seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=None, help="Explicit Numba worker count.")
    parser.add_argument("--fastmath", choices=["on", "off", "both"], default="on",
                        help="Numba math mode; both compares the two compiled variants within one run.")
    parser.add_argument("--numba-mode", choices=["parallel", "serial", "both"], default="parallel",
                        help="Compiled execution mode; both compares serial and parallel at fixed math mode.")
    parser.add_argument("--skip-numba", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    experiment_start = time.perf_counter()
    project_root = Path(__file__).resolve().parents[1]
    if min(args.sizes) < 2 or args.iterations < 1 or args.repeats < 1:
        raise ValueError("sizes >= 2, iterations >= 1 and repeats >= 1 required")
    if len(set(args.sizes)) != len(args.sizes):
        raise ValueError("Grid sizes must be unique")
    if not args.skip_numba and not NUMBA_AVAILABLE:
        raise RuntimeError("Numba required for comparison; use --skip-numba explicitly for NumPy only")
    if args.threads is not None:
        if not NUMBA_AVAILABLE or args.threads < 1:
            raise ValueError("--threads requires Numba and a positive count")
        import numba
        numba.set_num_threads(args.threads)
    runners = {"numpy": run_numpy}
    backend_options = {"numpy": {"fastmath": False, "parallel": False, "numba_threads": None}}
    if not args.skip_numba:
        import numba
        for mode in ("parallel", "serial"):
            if args.numba_mode not in (mode, "both"):
                continue
            parallel = mode == "parallel"
            for math_mode in ("on", "off"):
                if args.fastmath not in (math_mode, "both"):
                    continue
                fastmath = math_mode == "on"
                name = ("numba_cpu" if parallel else "numba_serial") + ("" if fastmath else "_strict")
                runners[name] = partial(run_numba, fastmath=fastmath, parallel=parallel)
                backend_options[name] = {
                    "fastmath": fastmath, "parallel": parallel,
                    "numba_threads": numba.get_num_threads() if parallel else 1,
                }
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("run-id must be a single folder name")
    output_dir = project_root / args.output_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    figure_dir = output_dir / "figures"
    source = Path(__file__).resolve()
    source_bytes = source.read_bytes()
    (output_dir / "rd_benchmark.py").write_bytes(source_bytes)
    from importlib.metadata import distributions
    (output_dir / "requirements-lock.txt").write_text(
        "\n".join(sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())) + "\n",
        encoding="utf-8",
    )
    def git_output(*command):
        try:
            return subprocess.check_output(["git", *command], cwd=project_root, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    config = {
        "run_id": run_id, "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "arguments": vars(args),
        "parameters": {k: float(v) for k, v in PARAMS.items()},
        "dtype": "float32", "backends": backend_options,
        "timing_contract": "copies + allocations + all simulation steps; excludes initial state, warm-up, metrics and IO",
        "warmup": "all selected backends, 2 steps per size, before measured repeats",
        "comparison_atol": 1e-5, "comparison_rtol": 1e-4,
        "error_metrics": {
            "arithmetic": "float64 postprocessing of float32 fields",
            "relative_reference_floor": RELATIVE_REFERENCE_FLOOR,
            "relative_formula": "abs(actual-reference)/abs(reference), only abs(reference)>=floor",
            "near_zero": "absolute error only; excluded count recorded",
            "empty_relative_set": "NaN (blank CSV field), not zero",
        },
        "saved_final_fields_repeat": args.repeats - 1,
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--short"),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "status": "running",
    }
    save_json(config, output_dir / "config.json")
    rows = []
    final_outputs = {}
    order_rng = np.random.default_rng(args.order_seed)
    all_passed = True
    for size in args.sizes:
        warm_u, warm_v = make_initial_state(size, args.seed)
        for runner in runners.values():
            runner(warm_u, warm_v, 2)
        save_json(environment_info(), output_dir / "environment.json")
        schedules = list(itertools.permutations(runners))
        first = int(order_rng.integers(len(schedules)))
        for repeat in range(args.repeats):
            seed = args.seed + repeat if args.vary_seed else args.seed
            u0, v0 = make_initial_state(size, seed)
            order = list(schedules[(first + repeat) % len(schedules)]) if args.order == "alternate" else list(runners)
            outputs = {}
            for backend in order:
                print(f"[RUN] backend={backend} size={size} repeat={repeat}", flush=True)
                runner = runners[backend]
                outputs[backend] = runner(u0, v0, args.iterations)
            ref_u, ref_v, _ = outputs["numpy"]
            for position, backend in enumerate(order, start=1):
                u, v, runtime = outputs[backend]
                passed = bool(np.isfinite(u).all() and np.isfinite(v).all()
                              and np.allclose(u, ref_u, atol=1e-5, rtol=1e-4)
                              and np.allclose(v, ref_v, atol=1e-5, rtol=1e-4))
                all_passed &= passed
                row = metric_row(backend, size, args.iterations, repeat, runtime,
                                 ref_u, ref_v, u, v)
                row.update(run_id=run_id, initial_seed=seed, order_seed=args.order_seed,
                           order="/".join(order), order_position=position, numerical_pass=passed,
                           fastmath=backend_options[backend]["fastmath"],
                           parallel=backend_options[backend]["parallel"],
                           numba_threads=backend_options[backend]["numba_threads"])
                rows.append(row)
                final_outputs[(backend, size)] = u
            # Keep completed pairs if a later measurement is interrupted.
            save_csv(rows, output_dir / "rd_benchmark_results.csv")
        # Preserve both fields from the last repeat, outside all timing windows.
        np.savez_compressed(output_dir / f"final_fields_{size}.npz", **{
            f"{backend}_{field}": outputs[backend][index]
            for backend in outputs for index, field in enumerate(("u", "v"))
        })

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
    save_dataframe(build_numerical_summary(rows), output_dir / "rd_numerical_summary.csv")
    fastmath_comparison = build_fastmath_comparison(rows)
    if not fastmath_comparison.empty:
        save_dataframe(fastmath_comparison, output_dir / "rd_fastmath_comparison.csv")
    parallel_comparison = build_parallel_comparison(rows)
    if not parallel_comparison.empty:
        save_dataframe(parallel_comparison, output_dir / "rd_parallel_comparison.csv")
    print(f"[INFO] Saved summary CSV: {summary_path}")
    print(f"[INFO] Saved statistics CSV: {stats_path}")

    save_runtime_plot(rows, figure_dir / "runtime_by_size.png")
    save_runtime_distribution(rows, figure_dir / "runtime_distribution.png")
    print(f"[INFO] Saved figure: {figure_dir / 'runtime_by_size.png'}")

    if NUMBA_AVAILABLE and not args.skip_numba:
        save_speedup_plot(rows, figure_dir / "speedup_numba_vs_numpy.png")
        print(f"[INFO] Saved figure: {figure_dir / 'speedup_numba_vs_numpy.png'}")

    largest_size = max(args.sizes)
    for backend in runners:
        key = (backend, largest_size)
        if key in final_outputs:
            save_pattern(
                final_outputs[key],
                f"Final FHN u field - {backend}, {largest_size}x{largest_size}",
                figure_dir / f"pattern_{backend}_{largest_size}.png",
            )
            print(f"[INFO] Saved figure: {figure_dir / f'pattern_{backend}_{largest_size}.png'}")

    config.update(status="complete" if all_passed else "numerical_failure",
                  finished_utc=datetime.now(timezone.utc).isoformat(), numerical_pass=all_passed,
                  wall_elapsed_s=time.perf_counter() - experiment_start)
    save_json(config, output_dir / "config.json")
    print(f"[INFO] Done. numerical_pass={all_passed}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
