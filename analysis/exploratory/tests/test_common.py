"""Checks of the numpy implementations in analysis/exploratory/common.py against known results.

    python -m unittest discover -s analysis/exploratory/tests
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import anchor_index, circular_block_bootstrap, lowess, node_sharing_interval, ols_hc3  # noqa: E402


class AnchorIndex(unittest.TestCase):
    def test_probability_space_definition(self):
        a, m, d = math.log(0.2), math.log(0.5), math.log(0.1)
        self.assertAlmostEqual(anchor_index(a, m, d), (0.2 - 0.1) / (0.5 - 0.1), places=12)

    def test_anchors_map_to_zero_and_one(self):
        self.assertAlmostEqual(anchor_index(-3.0, -1.0, -3.0), 0.0, places=12)
        self.assertAlmostEqual(anchor_index(-1.0, -1.0, -3.0), 1.0, places=12)

    def test_stable_for_very_small_probabilities(self):
        # exp(-800) underflows to 0, so the naive ratio would be 0/0
        self.assertAlmostEqual(anchor_index(-799.0, -798.0, -800.0),
                               math.expm1(1.0) / math.expm1(2.0), places=12)


class HC3(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n = 40
        x = rng.normal(size=n)
        self.X = np.column_stack([np.ones(n), x, x ** 2])
        self.y = 0.5 + 0.3 * x - 0.2 * x ** 2 + rng.normal(size=n) * (0.5 + np.abs(x))

    def test_coefficients_are_least_squares(self):
        beta, _ = ols_hc3(self.X, self.y)
        np.testing.assert_allclose(beta, np.linalg.lstsq(self.X, self.y, rcond=None)[0], rtol=1e-10, atol=1e-12)

    def test_identity_with_brute_force_jackknife(self):
        # MacKinnon and White (1985): HC3 = n/(n-1) V_JK + (1/n) A X'e* e*'X A, with A = (X'X)^-1 and
        # e*_i = e_i / (1 - h_i). The jackknife here refits the model with each row left out.
        X, y = self.X, self.y
        n = len(y)
        A = np.linalg.inv(X.T @ X)
        beta = A @ X.T @ y
        h = np.einsum('ij,jk,ik->i', X, A, X)
        e_star = (y - X @ beta) / (1 - h)
        loo = np.array([np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0] for i in range(n)])
        dev = loo - loo.mean(axis=0)
        v_jk = (n - 1) / n * dev.T @ dev
        u = X.T @ e_star
        expected = n / (n - 1) * v_jk + A @ np.outer(u, u) @ A / n
        _, se = ols_hc3(X, y)
        np.testing.assert_allclose(se, np.sqrt(np.diag(expected)), rtol=1e-9)

    def test_intercept_only_closed_form(self):
        # With X a column of ones, h_i = 1/n and the HC3 standard error of the mean is s / sqrt(n - 1).
        y = np.array([1.0, 4.0, 2.0, 8.0, 5.0, 7.0])
        _, se = ols_hc3(np.ones((len(y), 1)), y)
        self.assertAlmostEqual(se[0], y.std(ddof=1) / math.sqrt(len(y) - 1), places=12)


class Lowess(unittest.TestCase):
    def test_reproduces_a_straight_line(self):
        # A locally linear smoother reproduces any line exactly.
        x = np.array([3.0, 0.5, 2.0, 7.5, 4.0, 1.0, 6.0, 9.0, 5.5, 8.0])
        y = 2.0 - 0.7 * x
        xs, fitted = lowess(x, y)
        np.testing.assert_allclose(xs, np.sort(x))
        np.testing.assert_allclose(fitted, 2.0 - 0.7 * xs, atol=1e-10)

    def test_robustness_steps_remove_a_gross_outlier(self):
        # Bisquare weights are zero for residuals above six median absolute residuals, so after the
        # robustness steps the fit is the line through the other points, also at the outlier.
        x = np.arange(30, dtype=float)
        y = 1.0 + 0.5 * x
        y[12] += 1000.0
        _, fitted = lowess(x, y, frac=2 / 3, iterations=3)
        np.testing.assert_allclose(fitted, 1.0 + 0.5 * x, atol=1e-8)
        _, no_robust = lowess(x, y, frac=2 / 3, iterations=0)
        self.assertGreater(abs(no_robust[12] - 7.0), 10.0)

    def test_neighbourhood_size_follows_r(self):
        # With f = 2/3 and n = 10, R's lowess uses int(6.67) = 6 nearest points (not 7); at x = 0 the 6th
        # nearest is at distance 5, so points at distance 5 and beyond get weight 0 and a step there is
        # invisible. With 7 points the point at distance 5 would get positive weight.
        x = np.arange(10, dtype=float)
        y = np.where(x >= 5, 100.0, 0.0)
        _, fitted = lowess(x, y, frac=2 / 3, iterations=0)
        self.assertAlmostEqual(fitted[0], 0.0, places=10)


class CircularBlockBootstrap(unittest.TestCase):
    def test_mean_and_variance_match_the_closed_form(self):
        # For n divisible by the block length L, the resample mean has expectation mean(x) and variance
        # (L / n) * mean over the n circular blocks of (block mean - mean(x))^2 (Politis and Romano 1992).
        x = np.array([0.3, 1.9, -0.4, 2.2, 0.8, 1.1, -1.3, 0.6, 2.7, -0.2, 0.9, 1.5])
        n, block = len(x), 3
        block_means = np.array([x[(i + np.arange(block)) % n].mean() for i in range(n)])
        expected_var = block / n * ((block_means - x.mean()) ** 2).mean()
        means = circular_block_bootstrap(x, block, reps=400_000, seed=7)
        self.assertAlmostEqual(means.mean(), x.mean(), delta=4 * math.sqrt(expected_var / 400_000))
        self.assertAlmostEqual(means.var() / expected_var, 1.0, delta=0.02)

    def test_block_of_one_is_the_ordinary_bootstrap(self):
        x = np.array([1.0, 5.0, 2.0, 9.0, 4.0, 6.0, 3.0, 8.0])
        means = circular_block_bootstrap(x, 1, reps=400_000, seed=3)
        self.assertAlmostEqual(means.var() / (x.var() / len(x)), 1.0, delta=0.02)

    def test_resamples_are_whole_blocks_along_the_ring(self):
        x = np.arange(10, dtype=float)
        means = circular_block_bootstrap(x, 10, reps=50, seed=0)
        np.testing.assert_allclose(means, x.mean())   # one block of length n is a rotation of the ring


class NodeSharing(unittest.TestCase):
    def test_disjoint_nodes_give_the_naive_variance(self):
        x = np.array([1.0, 3.0, 2.0, 6.0])
        mean, lo, hi = node_sharing_interval(x, [{i} for i in range(4)], level=0.95)
        se = math.sqrt(((x - x.mean()) ** 2).sum()) / len(x)
        self.assertAlmostEqual(mean, x.mean())
        self.assertAlmostEqual(hi - mean, 1.959963984540054 * se, places=10)

    def test_pairs_sharing_a_node_add_their_cross_products(self):
        x = np.array([1.0, 3.0, 2.0, 6.0])
        nodes = [{'a', 'b'}, {'b', 'c'}, {'d', 'e'}, {'e', 'f'}]   # 0-1 and 2-3 share a node
        e = x - x.mean()
        var = (e ** 2).sum() + 2 * e[0] * e[1] + 2 * e[2] * e[3]
        mean, lo, hi = node_sharing_interval(x, nodes, level=0.90)
        self.assertAlmostEqual(hi - mean, 1.6448536269514722 * math.sqrt(var) / len(x), places=10)


if __name__ == '__main__':
    unittest.main()
