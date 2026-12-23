"""Unit tests for o3_ontology_use.py. Synthetic data only; no scored seed is used.

Run: .venv/bin/python -m unittest discover -s ontological_embeddings -p "test_o3_*.py"
"""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o3_ontology_use as O  # noqa: E402

CFG = O.Config(n_train_walks=4000, n_probe_walks=200, steps=0)
SEED = 21995   # test seed, outside the scored and pilot ranges


def world_and_data(seed=SEED, cfg=CFG):
    rng = np.random.default_rng(seed)
    w = O.make_world(cfg, rng)
    toks = O.make_walks(w, cfg, np.random.default_rng(seed + 1), cfg.n_train_walks)
    return w, toks


class TestWorld(unittest.TestCase):
    def test_ontology_properties(self):
        for s in range(5):
            tgt, out = O.make_ontology(np.random.default_rng(s), 12, 6, 3)
            for t in range(12):
                self.assertEqual(len(set(out[t])), 3)
            for r in range(6):
                srcs = [t for t in range(12) if (t, r) in tgt]
                self.assertEqual(len(srcs), 6)                        # shared label
                self.assertGreaterEqual(len({tgt[(t, r)] for t in srcs}), 3)  # ambiguous alone
            self.assertTrue(O.strongly_connected(12, tgt))

    def test_training_walks_respect_split(self):
        w, toks = world_and_data()
        e0, r0 = w.vocab["ent0"], w.vocab["rel0"]
        for row in toks:
            n = int((row != 0).sum())
            for p in range(1, n, 2):
                e = int(row[p]) - e0
                t = int(w.ent_type[e])
                if p + 1 < n:
                    r = int(row[p + 1]) - r0
                    self.assertNotIn(e, w.end_only)               # end-only: never a source
                    self.assertNotIn((e, r), w.held_out)          # held-out pair never seen
                    self.assertIn(r, w.out[t])                    # walk follows the ontology
                    self.assertEqual(int(w.ent_type[int(row[p + 2]) - e0]), w.tgt[(t, r)])

    def test_type_not_in_token_id(self):
        w, _ = world_and_data()
        # entity ids are permuted: consecutive ids are not all one type
        self.assertGreater(len(set(w.ent_type[:20].tolist())), 1)


class TestPrompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, toks = world_and_data()
        cls.tri, cls.bi, cls.rel_next, cls.rel_all = O.count_ngrams(cls.w, toks)
        cls.p = O.build_prompts(cls.w, CFG, cls.tri, cls.bi, np.random.default_rng(SEED + 2))

    def test_lists_nonempty_and_matched(self):
        for k in ("R1", "S1", "R2", "S2"):
            self.assertGreater(len(self.p[k]), 0, k)
        self.assertEqual(len(self.p["R1"]), len(self.p["S1"]))
        for a, b in zip(self.p["R1"], self.p["S1"]):
            self.assertEqual((a["type"], a["rel"], a["pos"]), (b["type"], b["rel"], b["pos"]))

    def test_key_entity_position(self):
        w = self.w
        for k in ("R1", "S1", "R2", "S2"):
            for q in self.p[k]:
                self.assertEqual(q["tokens"][q["pos"]], O.ent_tok(w, q["ent"]))

    def test_R1_unseen_S1_seen(self):
        for q in self.p["R1"]:
            self.assertNotIn((q["ent"], q["rel"]), self.tri)
            self.assertIn((q["ent"], q["rel"]), self.w.held_out)
        for q in self.p["S1"]:
            self.assertGreaterEqual(sum(self.tri[(q["ent"], q["rel"])].values()), CFG.min_seen)

    def test_R2_unseen_S2_seen(self):
        for q in self.p["R2"]:
            self.assertNotIn(q["ent"], self.bi)
        for q in self.p["S2"]:
            self.assertGreaterEqual(sum(self.bi[q["ent"]].values()), CFG.min_seen)

    def test_surface_baseline_separates_lists(self):
        b = O.ngram_baselines(self.w, self.p, self.tri, self.bi, self.rel_next, self.rel_all)
        self.assertEqual(b["S1"]["surface"], 1.0)   # trigram table answers every S1 prompt
        self.assertEqual(b["S2"]["surface"], 1.0)
        self.assertLess(b["R1"]["surface"], 0.6)    # relation marginal alone is ambiguous

    def test_distributional_baseline_runs(self):
        w = self.w
        toks = O.make_walks(w, CFG, np.random.default_rng(SEED + 1), CFG.n_train_walks)
        V = O.context_vectors(w, toks)
        self.assertEqual(V.shape, (w.n_ent, 2 * w.n_rel))
        b = O.ngram_baselines(w, self.p, self.tri, self.bi, self.rel_next, self.rel_all, V)
        for k in ("R1", "S1", "R2", "S2"):
            self.assertIsNotNone(b[k]["distributional"])


class TestProbeAndSubspace(unittest.TestCase):
    def test_planted_linear_type(self):
        g = np.random.default_rng(0)
        K, d, n_ent = 6, 32, 120
        ent_type = np.repeat(np.arange(K), n_ent // K)
        U = g.standard_normal((K, d))
        V = g.standard_normal((n_ent, d))           # entity identity
        ents = g.integers(0, n_ent, 3000)
        X = U[ent_type[ents]] + 0.5 * V[ents] + 0.1 * g.standard_normal((3000, d))
        test_e = set(g.permutation(n_ent)[: n_ent // 2].tolist())
        te = np.array([e in test_e for e in ents])
        pred, W = O.fit_probe(X[~te], ent_type[ents][~te], 1.0, K)
        self.assertGreater(np.mean(pred(X[te]) == ent_type[ents][te]), 0.95)
        ctrl = ent_type[g.permutation(n_ent)]
        predc, _ = O.fit_probe(X[~te], ctrl[ents][~te], 1.0, K)
        self.assertLess(np.mean(predc(X[te]) == ctrl[ents][te]), 0.35)   # chance is 1/6
        B = O.type_subspace(W)
        self.assertEqual(B.shape, (d, K - 1))
        np.testing.assert_allclose(B.T @ B, np.eye(K - 1), atol=1e-8)


class TestPatchMechanics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = O.Config(n_layer=2, d_model=16, n_head=2, d_mlp=32)
        self.m = O.GPT(20, 8, self.cfg).eval()

    def test_identity_patch(self):
        X = torch.tensor([[1, 5, 3, 7]])
        a = self.m(X)
        b = self.m(X, patch=(1, 1, lambda h: h))
        torch.testing.assert_close(a, b)

    def test_full_patch_at_layer0_equals_token_swap(self):
        X = torch.tensor([[1, 5, 3, 7]])
        Y = torch.tensor([[1, 9, 3, 7]])
        _, ry = self.m(Y, return_resid=True)
        patched = self.m(X, patch=(0, 1, lambda h: ry[0][:, 1]))
        torch.testing.assert_close(patched, self.m(Y))

    def test_frozen_rows(self):
        F_ = torch.ones(20, 16)
        rows = torch.zeros(20, dtype=torch.bool)
        rows[5] = True
        m = O.GPT(20, 8, self.cfg, F_, rows)
        torch.testing.assert_close(m.emb()[5], torch.ones(16))
        self.assertFalse(torch.equal(m.emb()[4], torch.ones(16)))


class FakeTypeModel:
    """A model that solves R1 by reading the type of the key entity from a type subspace.
    Residual = U[type(e)] + noise at entity positions. Output at the last position: the first
    entity of type tgt(read_type, r). Interchange along span(U) must switch the output to the
    source type's answer; a random subspace must mostly not."""

    def __init__(self, w, d=64, seed=0):
        g = np.random.default_rng(seed)
        self.w, self.d = w, d
        self.U = torch.tensor(g.standard_normal((w.n_types, d)), dtype=torch.float32) * 3
        self.N = torch.tensor(g.standard_normal((w.vocab["size"], d)), dtype=torch.float32)
        self.E = self.N.clone()
        for e in range(w.n_ent):
            self.E[O.ent_tok(w, e)] = self.U[w.ent_type[e]] + 0.3 * self.N[O.ent_tok(w, e)]

    def __call__(self, idx, patch=None, return_resid=False):
        x = self.E[idx].clone()
        if patch is not None:
            x[:, patch[1]] = patch[2](x[:, patch[1]])
        B, T = idx.shape
        logits = torch.full((B, T, self.w.vocab["size"]), -1.0)
        for b in range(B):
            r = int(idx[b, -1]) - self.w.vocab["rel0"]
            if 0 <= r < self.w.n_rel:
                h = x[b, T - 2]
                t = int(torch.argmin(((self.U - h) ** 2).sum(1)))
                ans = self.w.tgt.get((t, r))
                if ans is not None:
                    logits[b, -1, O.ent_tok(self.w, int(self.w.ents_of[ans][0]))] = 1.0
        return (logits, [x]) if return_resid else logits


class TestInterchangePlanted(unittest.TestCase):
    def test_fake_model_all_subspaces(self):
        """The planted subspace switches the answer; a random 'probe' subspace does not. Every
        subspace gets its own nulls; all share the kept bases and the sources."""
        w, toks = world_and_data()
        tri, bi, _, _ = O.count_ngrams(w, toks)
        p = O.build_prompts(w, CFG, tri, bi, np.random.default_rng(SEED + 2))
        fm = FakeTypeModel(w)
        U = fm.U.numpy()
        Q, _ = np.linalg.qr((U - U.mean(0)).T)
        planted = Q[:, : w.n_types - 1]
        bases = {"class_mean": planted, "probe": O.random_subspace(fm.d, w.n_types - 1,
                                                                   np.random.default_rng(7)),
                 "top_pc": planted}
        cfg = O.Config(n_random_subspaces=3)
        res = O.interchange(fm, w, cfg, p["R1"], 0, bases, np.random.default_rng(1))
        self.assertGreater(res["n_bases"], 50)
        self.assertGreater(res["iia_full"], 0.95)
        self.assertEqual(set(res["subspaces"]), {"class_mean", "probe", "top_pc"})
        for name in ("class_mean", "top_pc"):
            r = res["subspaces"][name]
            self.assertGreater(r["iia"], 0.95)
            self.assertLess(r["iia_random_subspace"], 0.5)
            self.assertLess(r["sametype_change_rate"], 0.05)
            self.assertEqual(r["rank"], w.n_types - 1)
        self.assertLess(res["subspaces"]["probe"]["iia"], 0.5)

    def test_type_subspace_rank_capped_float32(self):
        g = np.random.default_rng(3)
        M = g.standard_normal((12, 32)).astype(np.float32)
        self.assertEqual(O.type_subspace(M).shape, (32, 11))

    def test_layer_bases_shapes(self):
        g = np.random.default_rng(0)
        row = {"_M": g.standard_normal((12, 32)), "_W": g.standard_normal((12, 32)),
               "_PC": np.linalg.qr(g.standard_normal((32, 11)))[0]}
        b = O.layer_bases(row)
        self.assertEqual(set(b), set(O.SUBSPACES))
        for B in b.values():
            self.assertEqual(B.shape, (32, 11))
            np.testing.assert_allclose(B.T @ B, np.eye(11), atol=1e-8)


def fake_row(arm, seed, prim, rep, prim_null=0.02, rep_null=0.02):
    """A minimal result row for summarise(). prim / rep: R1 IIA of the primary and of the
    reported subspaces."""
    def subs(p, r, pn, rn):
        return {"class_mean": {"iia": p, "iia_complement": 0.05, "iia_random_subspace": pn,
                               "sametype_change_rate": 0.0, "rank": 11},
                **{n: {"iia": r, "iia_complement": 0.05, "iia_random_subspace": rn,
                       "sametype_change_rate": rn, "rank": 11} for n in O.REPORTED_SUBSPACES}}
    lst = {"n_bases": 300, "iia_full": 0.99, "subspaces": subs(prim, rep, prim_null, rep_null)}
    layer = {"heldout_selectivity": 0.02 if arm == "neg_control" else 0.6,
             "same_selectivity": 0.5, "heldout_real": 0.95}
    g = np.random.default_rng(seed)
    jit = float(g.uniform(-0.01, 0.01))
    lst = {**lst, "subspaces": subs(prim + jit, rep + jit, prim_null, rep_null)}
    return {"arm": arm, "seed": seed,
            "probe": {"layers": [layer, layer], "primary_layer": 1},
            "interchange": {"R1": lst, "S1": lst},
            "interchange_by_layer": [{"layer": 0, "R1": lst, "S1": lst},
                                     {"layer": 1, "R1": lst, "S1": lst}],
            "behaviour": {"R1": 0.9, "S1": 1.0, "R2": 0.9, "S2": 1.0},
            "baselines": {k: {"surface": 0.5, "distributional": 0.5}
                          for k in ("R1", "S1", "R2", "S2")}}


def fake_rows(prim, rep, **kw):
    rows = []
    for s in range(10):
        rows.append(fake_row("main", s, prim, rep, **kw))
        rows.append(fake_row("pos_control", 100 + s, 0.95, rep))
        rows.append(fake_row("neg_control", 200 + s, 0.0, rep))
    return rows


class TestScorer(unittest.TestCase):
    def test_primary_decides(self):
        self.assertEqual(O.summarise(fake_rows(0.9, 0.5))["decision"], "PRESENT AND USED")
        self.assertEqual(O.summarise(fake_rows(0.1, 0.5))["decision"], "PRESENT, NOT USED")
        self.assertEqual(O.summarise(fake_rows(0.5, 0.5))["decision"], "PRESENT, USE UNRESOLVED")

    def test_reported_subspaces_cannot_change_label(self):
        for prim in (0.9, 0.1, 0.5):
            labels = {O.summarise(fake_rows(prim, rep, rep_null=rn))["decision"]
                      for rep in (0.0, 0.5, 1.0) for rn in (0.0, 0.9)}
            self.assertEqual(len(labels), 1, (prim, labels))

    def test_primary_null_matters(self):
        out = O.summarise(fake_rows(0.9, 0.9, prim_null=0.5))
        self.assertEqual(out["decision"], "NOT SCORABLE")
        self.assertFalse(out["checks"]["null_random"])

    def test_reported_block_present(self):
        out = O.summarise(fake_rows(0.9, 0.2))
        rep = out["reported_subspaces"]
        for n in O.REPORTED_SUBSPACES:
            self.assertAlmostEqual(rep[n]["R1"]["iia"]["mean"], 0.2, delta=0.02)
            self.assertIn("illusion_flag_R1", rep[n])
        self.assertEqual(len(rep["by_layer"]), 2)
        self.assertEqual(out["primary_subspace"], "class_mean")


if __name__ == "__main__":
    unittest.main()
