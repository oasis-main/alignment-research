"""Unit tests for o3v2_ontology_use.py. Synthetic data only; no scored or pilot seed is used.

Run: .venv/bin/python -m unittest discover -s ontological_embeddings -p "test_o3v2_*.py"
"""
import copy
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import o3_check_failure_diagnostic as diag  # noqa: E402
import o3_ontology_use as o3  # noqa: E402
import o3v2_ontology_use as v2  # noqa: E402
from test_o3_ontology_use import fake_row, fake_rows, world_and_data  # noqa: E402


def v2_rows(prim=0.9, rep=0.9, **kw):
    rows = fake_rows(prim, rep, **kw)
    for r in rows:
        for lst in ("R1", "S1"):
            for at in r["interchange_by_layer"]:
                at[lst]["n_prompts"] = 300
        v2.fix_layer(r)
    return rows


class TestSeeds(unittest.TestCase):
    def test_no_overlap_of_derived_seeds(self):
        used = [s + d for s in v2.SCORED_SEEDS + v2.PILOT_SEEDS + v2.SMOKE_SEEDS
                for d in (*range(10), *range(50, 54))]
        self.assertEqual(len(used), len(set(used)))
        old = {s + d for s in o3.SCORED_SEEDS + o3.PILOT_SEEDS + o3.SMOKE_SEEDS
               for d in (*range(10), 50)}
        old |= {23000, 23100}     # pilot seeds of the first draft; that pilot was stopped
        self.assertFalse(old & set(used))
        self.assertEqual(len(v2.SCORED_SEEDS), 10)


class TestFixedLayer(unittest.TestCase):
    def test_scored_values_come_from_layer_0(self):
        """Layer 1 has the higher selectivity and an IIA of 0; version 2 must still score layer 0."""
        r = copy.deepcopy(fake_row("main", 1, 0.9, 0.5))
        dead = copy.deepcopy(r["interchange_by_layer"][1])
        for lst in ("R1", "S1"):
            dead[lst]["subspaces"]["class_mean"]["iia"] = 0.0
        r["interchange_by_layer"][1] = dead
        r["interchange"] = {k: dead[k] for k in ("R1", "S1")}
        r["probe"]["layers"] = [{**r["probe"]["layers"][0], "heldout_selectivity": s}
                                for s in (0.6, 0.7)]
        v2.fix_layer(r)
        self.assertEqual(r["probe"]["primary_layer"], 0)
        self.assertEqual(r["probe"]["layer_version1_rule"], 1)
        self.assertGreater(r["interchange"]["R1"]["subspaces"]["class_mean"]["iia"], 0.85)

    def test_unfixed_row_is_refused(self):
        with self.assertRaises(ValueError):
            v2.summarise_v2(fake_rows(0.9, 0.9))


class TestDecision(unittest.TestCase):
    def test_labels(self):
        for prim, want in ((0.9, "PRESENT AND USED"), (0.1, "PRESENT, NOT USED"),
                           (0.5, "PRESENT, USE UNRESOLVED")):
            self.assertEqual(v2.summarise_v2(v2_rows(prim))["decision"], want)

    def test_failed_controls(self):
        rows = v2_rows()
        for r in rows:
            if r["arm"] == "neg_control":
                r["probe"]["layers"] = [{**x, "heldout_selectivity": 0.35}
                                        for x in r["probe"]["layers"]]
        self.assertEqual(v2.summarise_v2(rows)["decision"], "NOT SCORABLE")

    def test_flags(self):
        self.assertEqual(v2.summarise_v2(v2_rows())["anomaly_flags"], [])
        rows = v2_rows()
        rows[0]["behaviour"] = {**rows[0]["behaviour"], "R2": 0.3}
        self.assertTrue(any("R2 accuracy" in f for f in v2.summarise_v2(rows)["anomaly_flags"]))


class TestPilotChecks(unittest.TestCase):
    @staticmethod
    def rows(iia=0.95, sel=0.01, s1=1.0):
        out = []
        for s in v2.PILOT_SEEDS:
            out.append({"arm": "main", "seed": s, "behaviour_S": {"S1": s1, "S2": 1.0}})
            for arm in ("pos_control", "neg_control", "untrained"):
                out.append({"arm": arm, "seed": s,
                            "probe": {"layers": [{"heldout_real": 1.0, "heldout_selectivity": sel}]},
                            "interchange": {"R1": {"subspaces": {"class_mean": {"iia": iia}}}}})
        return out

    def test_marks(self):
        self.assertTrue(v2.pilot_checks(self.rows())["may_lock"])
        self.assertFalse(v2.pilot_checks(self.rows(iia=0.7))["may_lock"])
        self.assertFalse(v2.pilot_checks(self.rows(sel=0.06))["may_lock"])
        self.assertFalse(v2.pilot_checks(self.rows(s1=0.9))["may_lock"])
        self.assertFalse(v2.pilot_checks(self.rows()[:-1])["may_lock"])


class TestProbePosition(unittest.TestCase):
    """Runs one tiny training on the smoke seed; checks the wiring, not a value."""

    @classmethod
    def setUpClass(cls):
        cls.before = (o3.behaviour, o3.entity_residuals, o3.probe_layers)
        cls.row = v2.run_one_v2(o3.RunSpec(v2.SMOKE_SEEDS[0], "pos_control", o3.SMOKE))

    def test_one_position_per_walk(self):
        self.assertEqual(self.row["probe"]["n_positions"], o3.SMOKE.n_probe_walks)
        self.assertGreater(sum(self.row["probe_by_hop"]["n_by_hop"][1:]), 0)

    def test_version1_functions_are_restored(self):
        self.assertEqual(self.before, (o3.behaviour, o3.entity_residuals, o3.probe_layers))

    def test_prefix_parts_cover_all_bases(self):
        parts = self.row["iia_by_prefix_R1"]
        self.assertEqual(sum(p["n_bases"] for p in parts),
                         self.row["interchange"]["R1"]["n_bases"])

    def test_r2_answers_agree_with_accuracy(self):
        self.assertAlmostEqual(self.row["r2_answers"]["allowed_relation"],
                               self.row["behaviour"]["R2"])
        self.assertAlmostEqual(sum(self.row["r2_answers"].values()), 1.0)

    def test_position_shows_the_type_only_at_later_positions(self):
        cfg = o3.Config()
        w = o3.make_world(cfg, np.random.default_rng(23990))
        got = v2.position_only(w, cfg, 23990)
        self.assertLess(abs(got["position_1"]), 0.05)
        self.assertGreater(got["all_positions"], got["position_1"])


class TestReportedMeasures(unittest.TestCase):
    def test_relations_only_filter(self):
        """Chance before any relation; better after relations; independent of the entity ids."""
        w, toks = world_and_data()
        toks = toks[:600]
        pred = diag.bayes_filter(w, toks)
        e0 = w.vocab["ent0"]
        rows, cols = np.nonzero(toks >= e0)
        true = w.ent_type[toks[rows, cols] - e0]
        hop = (cols - 1) // 2
        self.assertLess(np.mean(pred[hop == 0] == true[hop == 0]), 0.2)
        self.assertGreater(np.mean(pred[hop == 3] == true[hop == 3]), 0.4)
        other = np.where(toks >= e0, e0, toks)
        np.testing.assert_array_equal(pred, diag.bayes_filter(w, other))

    def test_patch_positions(self):
        """At layer 0 the last token is the same relation in base and source, so a patch there
        changes nothing. After the last block, a patch there gives the source's own answer."""
        cfg = o3.Config(n_train_walks=4000, n_layer=2, d_model=32, n_head=2, d_mlp=64)
        w, toks = world_and_data(cfg=cfg)
        tri, bi, _, _ = o3.count_ngrams(w, toks)
        prompts = o3.build_prompts(w, cfg, tri, bi, np.random.default_rng(5))["R1"]
        torch.manual_seed(0)
        model = o3.GPT(w.vocab["size"], toks.shape[1], cfg)
        # keep only prompts that this untrained model happens to answer correctly
        res = diag.full_patch_two_positions(model, w, cfg, prompts, 5)
        self.assertEqual([r["layer"] for r in res], [0, 1, 2])
        self.assertEqual(res[0]["last"], 0.0)
        self.assertEqual(res[2]["entity"], 0.0)


if __name__ == "__main__":
    unittest.main()
