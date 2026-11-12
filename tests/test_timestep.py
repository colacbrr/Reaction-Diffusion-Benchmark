import unittest
import numpy as np
from src import rd_benchmark as rd
from src.rd_timestep import time_schedule, refinement_tables


class TimeStepChecks(unittest.TestCase):
    def test_same_represented_time_and_doubled_steps(self):
        schedule = time_schedule(.1, 300, 3)
        self.assertEqual([r['steps'] for r in schedule], [300, 600, 1200])
        self.assertEqual(len(set(r['physical_time'] for r in schedule)), 1)
        for r in schedule:
            self.assertEqual(np.float32(r['dt_float32']), r['dt_float32'])
        for dt in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                time_schedule(dt, 300, 3)

    def test_dt_override_advances_both_backends_without_mutating_parameters(self):
        import numba
        numba.set_num_threads(2)
        original = rd.PARAMS['dt']
        u = np.zeros((3, 4), dtype=np.float32)
        v = np.zeros_like(u)
        for runner in (rd.run_numpy, rd.run_numba):
            for dt in (.1, .05, .025):
                a, b, _ = runner(u, v, 1, dt=dt)
                np.testing.assert_array_equal(a, u)
                expected = float(np.float32(dt)) * (-float(rd.PARAMS['eps'])*float(rd.PARAMS['a']))
                np.testing.assert_allclose(b, expected, rtol=2e-7, atol=1e-10)
                self.assertEqual(a.dtype, np.float32)
                self.assertEqual(b.dtype, np.float32)
            _, default, _ = runner(u, v, 1)
            np.testing.assert_allclose(default, -.001, rtol=2e-7)
        self.assertEqual(rd.PARAMS['dt'], original)
        np.testing.assert_array_equal(v, u)

    def test_first_order_differences_and_zero_difference(self):
        schedule = time_schedule(.1, 1, 3)
        # Known approximations with error proportional to dt: differences halve.
        states = {(2, 'numpy'): [(np.full((2, 2), x), np.zeros((2, 2))) for x in (1.1, 1.05, 1.025)]}
        _, summary = refinement_tables(states, schedule)
        self.assertAlmostEqual(summary[0]['rmse_ratio'], 2.)
        self.assertAlmostEqual(summary[0]['rmse_observed_order'], 1.)
        self.assertTrue(np.isnan(summary[1]['rmse_observed_order']))


if __name__ == '__main__':
    unittest.main()
