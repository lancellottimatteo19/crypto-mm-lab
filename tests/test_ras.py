import math
import unittest

import numpy as np
import pandas as pd

from raven.eval import protocol as pr
from raven.eval import ras


class RasTests(unittest.TestCase):
    def test_pure_noise_passes_nothing_even_at_the_best(self):
        X = np.random.default_rng(1).normal(0, 1, (500, 200))
        t, r = ras.evaluate(X, draws=500)
        self.assertEqual(r['n_theoretical'], 0)
        self.assertEqual(r['n_practical'], 0)
        # the in-sample best of 200 noise columns looks good: about sqrt(2 log N / T) = 0.15
        self.assertGreater(r['theta_max'], .08)
        self.assertLess(t.practical_bound.max(), 0)

    def test_rademacher_of_independent_noise_is_near_sqrt_2logN_over_T(self):
        T, N = 1000, 100
        X = ras.standardise(np.random.default_rng(2).normal(0, 1, (T, N)))
        R = ras.rademacher(X, draws=500)
        self.assertAlmostEqual(R, math.sqrt(2 * math.log(N) / T), delta=.03)

    def test_correlated_family_pays_less_for_the_search(self):
        rng = np.random.default_rng(3)
        common = rng.normal(0, 1, (1000, 1))
        corr = ras.standardise(common + .3 * rng.normal(0, 1, (1000, 100)))
        indep = ras.standardise(rng.normal(0, 1, (1000, 100)))
        self.assertLess(ras.rademacher(corr, draws=300), ras.rademacher(indep, draws=300))

    def test_a_real_edge_passes_the_practical_bound(self):
        rng = np.random.default_rng(4)
        X = rng.normal(0, 1, (5000, 50))
        X[:, 7] += .3                                            # Sharpe 0.3 per period
        t, r = ras.evaluate(X, draws=300)
        self.assertEqual(r['best'], 7)
        self.assertTrue(t.set_index('variant').loc[7, 'passes_practical'])
        self.assertEqual(r['n_practical'], 1)

    def test_blocks_shrink_the_effective_sample(self):
        X = np.random.default_rng(5).normal(0, 1, (480, 10))
        _, a = ras.evaluate(X, block=1, draws=200)
        _, b = ras.evaluate(X, block=24, draws=200)
        self.assertEqual(b['blocks'], 20)
        self.assertGreater(b['theoretical_error'], a['theoretical_error'])

    def test_constant_column_is_harmless(self):
        X = np.random.default_rng(6).normal(0, 1, (200, 5))
        X[:, 2] = 0.
        t, _ = ras.evaluate(X, draws=100)
        self.assertEqual(float(t.set_index('variant').loc[2, 'theta']), 0.)


class ProtocolTests(unittest.TestCase):
    def test_q_is_the_organisers_formula(self):
        # Kolmogorov juniors, final board 6 Nov 2026: R -0.046%, sigma 0.575%, 18 returns -> q 0.0574
        R, sd, n = -.00046, .00575, 18
        self.assertAlmostEqual((max(R, 0) + .005) / (abs(R) + 1.5 * sd * math.sqrt(n) + .05), .0574, places=3)
        self.assertAlmostEqual(pr.q_score(np.full(18, .001)), (np.prod(np.full(18, 1.001)) - 1 + .005)
                               / (np.prod(np.full(18, 1.001)) - 1 + .05), places=6)

    def test_walk_forward_uses_only_the_past(self):
        idx = pd.RangeIndex(100)
        X = pd.DataFrame({'a': np.r_[np.ones(50), -np.ones(50)], 'b': np.r_[-np.ones(50), np.ones(50)]}, index=idx)
        X += np.random.default_rng(7).normal(0, .01, X.shape)
        wf = pr.walk_forward(X, train=20)
        self.assertEqual(wf.loc[49, 'choice'], 'a')               # chosen before the switch
        self.assertEqual(wf.loc[50, 'choice'], 'a')               # the switch is not known yet
        self.assertEqual(wf.loc[99, 'choice'], 'b')


if __name__ == '__main__':
    unittest.main()
