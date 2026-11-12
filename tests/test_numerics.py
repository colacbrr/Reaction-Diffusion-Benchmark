"""Independent scalar oracle: asymmetric fields exercise every periodic edge."""
import unittest
from functools import partial
import numpy as np
from src import rd_benchmark as rd


def scalar_step(u, v):
    # float64 arithmetic intentionally differs from the vectorized implementation.
    out_u, out_v = np.empty_like(u), np.empty_like(v)
    dt, a, b, eps, c, du, dv = (float(rd.PARAMS[k]) for k in
                                ('dt', 'a', 'b', 'eps', 'c', 'du', 'dv'))
    n, m = u.shape
    for i in range(n):
        for j in range(m):
            x, y = float(u[i, j]), float(v[i, j])
            lu = sum(float(u[ii % n, jj % m]) for ii, jj in
                     ((i-1,j), (i+1,j), (i,j-1), (i,j+1))) - 4*x
            lv = sum(float(v[ii % n, jj % m]) for ii, jj in
                     ((i-1,j), (i+1,j), (i,j-1), (i,j+1))) - 4*y
            out_u[i,j] = x + dt*(x*(c-x*x/3)-y+du*lu)
            out_v[i,j] = y + dt*(-eps*(x-b*y+a)+dv*lv)
    return out_u, out_v


class NumericalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if rd.NUMBA_AVAILABLE:
            import numba
            numba.set_num_threads(2)

    def runners(self):
        self.assertTrue(rd.NUMBA_AVAILABLE, 'Numba required for acceptance checks')
        return (rd.run_numpy, *(partial(rd.run_numba, fastmath=fastmath, parallel=parallel)
                                for parallel in (False, True) for fastmath in (False, True)))

    def test_known_asymmetric_grid_and_input_unchanged(self):
        u = np.array([[.1,.3,-.2,.7],[-.4,.6,.2,-.1],[.8,-.3,.4,.05]], dtype=np.float32)
        v = np.array([[.2,-.1,.5,.1],[.3,.4,-.2,.6],[-.5,.1,.7,-.4]], dtype=np.float32)
        before = (u.copy(), v.copy())
        for steps in (0, 1, 7):
            expected = (u.copy(), v.copy())
            for _ in range(steps):
                expected = scalar_step(*expected)
            for runner in self.runners():
                actual = runner(u, v, steps)[:2]
                for got, want in zip(actual, expected):
                    self.assertEqual(got.dtype, np.float32)
                    np.testing.assert_allclose(got, want, atol=2e-7, rtol=2e-6)
                np.testing.assert_array_equal(u, before[0])
                np.testing.assert_array_equal(v, before[1])

    def test_periodic_corner_impulse(self):
        u, v = np.zeros((4,5), np.float32), np.zeros((4,5), np.float32)
        u[0,0] = 1
        for runner in self.runners():
            got, _, _ = runner(u, v, 1)
            for index in ((3,0),(0,4),(1,0),(0,1)):
                self.assertAlmostEqual(float(got[index]), .05, places=7)
            self.assertEqual(float(got[2,2]), 0)

    def test_longer_same_state_finite_and_close(self):
        u, v = rd.make_initial_state(16, 42)
        reference = rd.run_numpy(u, v, 300)[:2]
        for runner in self.runners():
            actual = runner(u, v, 300)[:2]
            for got, want in zip(actual, reference):
                self.assertTrue(np.isfinite(got).all())
                np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-4)

    def test_serial_and_parallel_at_same_math_mode(self):
        u, v = rd.make_initial_state(16, 42)
        for fastmath in (False, True):
            serial = rd.run_numba(u, v, 300, fastmath=fastmath, parallel=False)[:2]
            parallel = rd.run_numba(u, v, 300, fastmath=fastmath, parallel=True)[:2]
            for got, want in zip(parallel, serial):
                np.testing.assert_allclose(got, want, atol=1e-5, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()
