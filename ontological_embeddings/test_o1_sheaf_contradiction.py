"""Unit tests for o1_sheaf_contradiction.py. Synthetic data only; no scored seed is used.

Run: .venv/bin/python -m unittest discover -s ontological_embeddings -p "test_o1_*.py"
"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o1_sheaf_contradiction as O  # noqa: E402

SEED = 22995


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.cfg = O.Config(ents_per_type=30)
        self.kg = O.make_rule_kg(self.cfg, np.random.default_rng(SEED))

    def test_composition_holds(self):
        facts = {}
        for h, r, t in self.kg.base + self.kg.held:
            facts.setdefault((h, r), set()).add(t)
        for r1, r2, r3 in self.kg.rules:
            for (h, r), ts in facts.items():
                if r != r3:
                    continue
                (b,) = facts[(h, r1)]
                (c,) = facts[(b, r2)]
                self.assertEqual(ts, {c})

    def test_held_out_not_in_base(self):
        self.assertTrue(self.kg.held)
        self.assertFalse(set(self.kg.held) & set(self.kg.base))

    def test_injections_matched(self):
        inj = O.functional_injections(self.kg.base, self.kg.held, np.random.default_rng(1))
        base = set(self.kg.base)
        tails = {}
        for h, r, t in self.kg.base:
            tails.setdefault(r, set()).add(t)
        for a, b, c in zip(inj["harmless"], inj["conflict"], inj["type_violation"]):
            self.assertEqual(a[:2], b[:2])
            self.assertEqual(a[:2], c[:2])
            self.assertNotEqual(a[2], b[2])
            self.assertNotIn(b, base)
            self.assertIn(b[2], tails[b[1]])       # type-matched by usage
            self.assertNotIn(c[2], tails[c[1]])    # type violation

    def test_lookup_baseline_is_blind_by_construction(self):
        inj = O.functional_injections(self.kg.base, self.kg.held, np.random.default_rng(1))
        s_c = O.baseline_scores(self.kg.base, inj["conflict"])["lookup"]
        s_h = O.baseline_scores(self.kg.base, inj["harmless"])["lookup"]
        self.assertEqual(O.auc(s_c, s_h), 0.5)

    def test_rule_baseline_finds_planted_rules(self):
        rules = O.mine_rules(self.kg.base)
        for r1, r2, r3 in self.kg.rules:
            confs = [c for a, b, c in rules.get(r3, []) if (a, b) == (r1, r2)]
            self.assertTrue(confs and confs[0] > 0.6, (r1, r2, r3, rules.get(r3)))


class TestSheaf(unittest.TestCase):
    def test_identity_maps_equal_transe(self):
        torch.manual_seed(0)
        m = O.SheafKGE(10, 3, 4, 4, identity_maps=True)
        h, r, t = torch.tensor([1, 2]), torch.tensor([0, 2]), torch.tensor([3, 4])
        want = ((m.x[h] + m.b[r] - m.x[t]) ** 2).sum(-1)
        torch.testing.assert_close(m.energy(h, r, t), want)

    def test_sheaf_with_identity_maps_matches_transe(self):
        torch.manual_seed(0)
        s = O.SheafKGE(10, 3, 4, 4)
        with torch.no_grad():
            s.Fh.copy_(torch.eye(4).repeat(3, 1, 1))
            s.Ft.copy_(torch.eye(4).repeat(3, 1, 1))
        t_ = O.SheafKGE(10, 3, 4, 4, identity_maps=True)
        with torch.no_grad():
            t_.x.copy_(s.x)
            t_.b.copy_(s.b)
        h, r, t = torch.tensor([1, 2, 5]), torch.tensor([0, 2, 1]), torch.tensor([3, 4, 9])
        torch.testing.assert_close(s.energy(h, r, t), t_.energy(h, r, t))

    def test_laplacian_energy_is_sum_of_edges(self):
        torch.manual_seed(0)
        s = O.SheafKGE(10, 3, 4, 5)
        tr = [(1, 0, 2), (2, 1, 3), (4, 2, 5)]
        self.assertAlmostEqual(s.laplacian_energy(tr), float(O.edge_energy(s, tr).sum()), places=5)

    def test_auc(self):
        self.assertEqual(O.auc([2, 3], [0, 1]), 1.0)
        self.assertEqual(O.auc([0, 1], [2, 3]), 0.0)
        self.assertEqual(O.auc([1, 1], [1, 1]), 0.5)

    def test_planted_positive_control(self):
        """A sheaf trained on a clean small graph scores type violations above true facts."""
        cfg = O.Config(ents_per_type=30, epochs=150)
        row = O.run_one(SEED, cfg)
        self.assertGreater(row["auc"]["type_violation"]["sheaf"], 0.8, row["auc"])
        self.assertGreater(row["auc"]["type_violation"]["transe"], 0.8, row["auc"])
        self.assertEqual(set(row["gate3"]), {"permuted_vectors", "identity_maps", "shuffled_maps"})
        self.assertLess(abs(row["gate3"]["permuted_vectors"] - 0.5), 0.2)


if __name__ == "__main__":
    unittest.main()
