"""Regression checks for full-dashboard calculations."""
import unittest

import numpy as np
import pandas as pd

from monte_carlo import simulate_correlated_paths
from optimization import efficient_frontier


class DashboardRegressionTests(unittest.TestCase):
    def test_frontier_stays_inside_feasible_asset_returns(self):
        means = np.array([.01, .02])
        frontier = efficient_frontier(means, np.eye(2) * .01, n_points=8)
        self.assertTrue(frontier[["ret", "vol"]].notna().all().all())
        self.assertAlmostEqual(frontier.ret.iloc[-1], max(means))
        single = efficient_frontier(means[:1], np.array([[.01]]))
        self.assertEqual(len(single), 1)
        self.assertAlmostEqual(single.ret.iloc[0], .01)

    def test_first_step_keeps_correlation_and_nonzero_risk(self):
        sample = pd.DataFrame({"A": [-.02, .01, .03, -.01]})
        sample["B"] = sample["A"]
        spot = pd.Series({"A": 100, "B": 200})
        paths = simulate_correlated_paths(spot, sample, steps=2, n_sims=4000)["paths"]
        first_a, first_b = paths["A"][0] / spot["A"], paths["B"][0] / spot["B"]
        self.assertGreater(np.std(first_a), .01)
        self.assertGreater(np.corrcoef(first_a, first_b)[0, 1], .99)
        self.assertTrue((paths["A"] > 0).all())


if __name__ == "__main__":
    unittest.main()
