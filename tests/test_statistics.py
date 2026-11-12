"""Pair by repeat identity, including when a run has missing measurements."""
import unittest
from src.rd_benchmark import build_summary_tables, build_fastmath_comparison, build_parallel_comparison


class PairingChecks(unittest.TestCase):
    def test_missing_repeat_does_not_pair_different_initial_states(self):
        rows = []
        for backend, measurements in (
            ('numpy', [(0, 100.), (2, 20.)]),
            ('numba_cpu', [(1, 1000.), (2, 5.)]),
            ('numba_cpu_strict', [(0, 200.), (2, 10.)]),
        ):
            for repeat, runtime in measurements:
                rows.append(dict(backend=backend, size=16, repeat=repeat, runtime_s=runtime,
                                 ms_per_iter=runtime*1000, ns_per_cell_iter=runtime*1e9/256,
                                 max_abs_error_vs_numpy=0., mean_abs_error_vs_numpy=0.))
        _, stats = build_summary_tables(rows)
        fast = stats[stats.backend == 'numba_cpu'].iloc[0]
        self.assertEqual(fast.paired_samples, 1)
        self.assertEqual(fast.speedup_mean_numpy_over_numba, 4.)
        comparison = build_fastmath_comparison(rows).iloc[0]
        self.assertEqual(comparison.paired_samples, 1)
        self.assertEqual(comparison.ratio_mean_strict_over_fast, 2.)

    def test_parallel_comparison_keeps_math_modes_separate(self):
        rows = [dict(backend=backend, size=16, repeat=repeat, runtime_s=runtime)
                for backend, repeat, runtime in (
                    ("numba_serial", 0, 100.), ("numba_serial", 2, 8.),
                    ("numba_cpu", 1, 1000.), ("numba_cpu", 2, 4.),
                    ("numba_serial_strict", 2, 9.), ("numba_cpu_strict", 2, 3.),
                )]
        comparison = build_parallel_comparison(rows).set_index("fastmath")
        self.assertEqual(comparison.loc[True, "paired_samples"], 1)
        self.assertEqual(comparison.loc[True, "ratio_mean_serial_over_parallel"], 2.)
        self.assertEqual(comparison.loc[False, "ratio_mean_serial_over_parallel"], 3.)


if __name__ == '__main__':
    unittest.main()
