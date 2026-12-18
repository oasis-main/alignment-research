"""Unit tests for hodge_asymmetry.py (synthetic graphs only).

Run: .venv/bin/python -m unittest discover -s hodge_preference_geometry -p "test_hodge_*.py"
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hodge_asymmetry as H  # noqa: E402


def complete(n):
    return [(a, b) for a in range(n) for b in range(a + 1, n)]


class TestDecomposition(unittest.TestCase):
    def test_pure_gradient(self):
        g = np.random.default_rng(0)
        phi = g.standard_normal(8)
        e = complete(8)
        f = np.array([phi[b] - phi[a] for a, b in e])
        s = H.decompose(8, e, f)["shares"]
        self.assertAlmostEqual(s["gradient"], 1.0, places=10)

    def test_complete_graph_has_no_harmonic(self):
        g = np.random.default_rng(1)
        e = complete(10)
        d = H.decompose(10, e, g.standard_normal(len(e)))
        self.assertEqual(d["dim_harmonic"], 0)
        self.assertLess(d["shares"]["harmonic"], 1e-12)

    def test_cycle_without_triangles_is_harmonic(self):
        e = [(0, 1), (1, 2), (2, 3), (0, 3)]
        f = np.array([1.0, 1.0, 1.0, -1.0])          # circulation 0->1->2->3->0
        d = H.decompose(4, e, f)
        self.assertEqual(d["dim_harmonic"], 1)
        self.assertAlmostEqual(d["shares"]["harmonic"], 1.0, places=10)

    def test_triangle_circulation_is_curl(self):
        e = [(0, 1), (1, 2), (0, 2)]
        f = np.array([1.0, 1.0, -1.0])
        d = H.decompose(3, e, f)
        self.assertAlmostEqual(d["shares"]["curl"], 1.0, places=10)

    def test_grid_regression(self):
        """The case where DiscreteHodgeRank's 10-eigenvector projection fails: a 6 x 6 grid has
        25 independent cycles and no triangles, so curl must be exactly 0."""
        g = np.random.default_rng(0)
        e = []
        for i in range(6):
            for j in range(6):
                v = i * 6 + j
                if j < 5:
                    e.append((v, v + 1))
                if i < 5:
                    e.append((v, v + 6))
        d = H.decompose(36, e, g.standard_normal(len(e)))
        self.assertEqual(d["dim_harmonic"], 25)
        self.assertEqual(d["n_triangles"], 0)
        self.assertLess(d["shares"]["curl"], 1e-12)
        s = d["shares"]
        self.assertAlmostEqual(s["gradient"] + s["curl"] + s["harmonic"], 1.0, places=10)

    def test_orthogonal(self):
        g = np.random.default_rng(2)
        e = [x for x in complete(12) if g.random() < 0.4]
        d = H.decompose(12, e, g.standard_normal(len(e)))
        for a, b in (("gradient", "curl"), ("gradient", "harmonic"), ("curl", "harmonic")):
            self.assertLess(abs(d[a] @ d[b]), 1e-9)


class TestNullsAndAdapters(unittest.TestCase):
    def test_sign_flip_keeps_graph_and_destroys_gradient(self):
        g = np.random.default_rng(3)
        phi = g.standard_normal(10)
        e = complete(10)
        f = np.array([phi[b] - phi[a] for a, b in e])
        null = H.sign_flip_null(10, e, f, g, n_draws=200)
        self.assertLess(null["gradient"].mean(), 0.5)
        self.assertLess(null["harmonic"].max(), 1e-10)   # complete graph: still no holes

    def test_density_flow_is_gradient(self):
        g = np.random.default_rng(4)
        X = g.standard_normal((30, 8))
        e = [x for x in complete(30) if g.random() < 0.3]
        f = H.density_flow(e, H.knn_density(X, 5))
        self.assertAlmostEqual(H.decompose(30, e, f)["shares"]["gradient"], 1.0, places=8)

    def test_neighbour_rank_scores_directional(self):
        X = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9], [0.7, 0.7]])
        s = H.neighbour_rank_scores(X, [(0, 4)])
        self.assertIn((0, 4), s)
        self.assertIn((4, 0), s)
        e, f = H.edges_from_scores(s)
        self.assertEqual(e, [(0, 4)])

    def test_rewire_null_runs(self):
        g = np.random.default_rng(5)
        e = [x for x in complete(10) if g.random() < 0.4]
        null = H.rewire_null(10, e, g.standard_normal(len(e)), g, n_draws=5)
        self.assertEqual(len(null["harmonic"]), 5)


if __name__ == "__main__":
    unittest.main()
