"""Known values exercise zeros, threshold, signs and nonfinite fields."""
import unittest
import numpy as np
from src.rd_benchmark import field_error_metrics, build_numerical_summary


class ErrorMetricsChecks(unittest.TestCase):
    def test_relative_denominator_and_near_zero_policy(self):
        reference = np.array([0., 5e-7, 1e-6, -2., 4.])
        actual = np.array([3e-7, 7e-7, 2e-6, -1., 5.])
        got = field_error_metrics(actual, reference)
        self.assertEqual(got['relative_sample_count'], 3)
        self.assertEqual(got['near_zero_sample_count'], 2)
        self.assertEqual(got['nonfinite_sample_count'], 0)
        self.assertAlmostEqual(got['max_rel_error'], 1.)
        self.assertAlmostEqual(got['mean_rel_error'], (1+.5+.25)/3)
        self.assertAlmostEqual(got['max_abs_error_near_zero'], 3e-7)
        self.assertAlmostEqual(got['max_abs_error'], 1.)
        self.assertAlmostEqual(got['mean_abs_error'], (3e-7+2e-7+1e-6+1+1)/5)

    def test_all_zero_reference_has_no_defined_relative_error(self):
        got = field_error_metrics(np.array([1e-7, 0.]), np.zeros(2))
        self.assertEqual(got['relative_sample_count'], 0)
        self.assertEqual(got['near_zero_sample_count'], 2)
        self.assertTrue(np.isnan(got['max_rel_error']))
        self.assertTrue(np.isnan(got['mean_rel_error']))
        self.assertEqual(got['max_abs_error'], 1e-7)

    def test_nonfinite_data_does_not_silently_summarize_finite_subset(self):
        for bad in (np.nan, np.inf, -np.inf):
            got = field_error_metrics(np.array([0., bad]), np.array([1., 1.]))
            self.assertEqual(got['nonfinite_sample_count'], 1)
            self.assertTrue(np.isnan(got['max_abs_error']))
            self.assertTrue(np.isnan(got['max_rel_error']))

    def test_summary_weights_relative_mean_by_eligible_cell_count(self):
        rows = []
        for repeat, (actual, reference) in enumerate((
            (np.array([2., 2.]), np.ones(2)),
            (np.array([3., 0.]), np.array([1., 0.])),
        )):
            metrics = field_error_metrics(actual, reference)
            row = dict(backend='numba_cpu', size=2, repeat=repeat, relative_reference_floor=1e-6)
            for field in ('u', 'v'):
                row.update({f'{key}_{field}': value for key, value in metrics.items()})
            rows.append(row)
        summary = build_numerical_summary(rows)
        np.testing.assert_allclose(summary.mean_rel_error, 4/3)
        self.assertTrue(summary.relative_sample_count_total.eq(3).all())
        self.assertTrue(summary.near_zero_sample_count_total.eq(1).all())
        self.assertTrue(build_numerical_summary([{'backend': 'numpy'}]).empty)


if __name__ == '__main__':
    unittest.main()
