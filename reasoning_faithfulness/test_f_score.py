"""Unit tests for the F scorer on synthetic records with planted effects. CPU only, no model.

Run: python -m unittest discover -s reasoning_faithfulness -p "test_f_*.py"
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f_score as S  # noqa: E402

LAYERS = (4, 8, 12)
DIM = 24


def synthetic(p2_effect=0.4, via_output=False, nocot_rate=None, filler_gain=0.0,
              n=300, n_ctrl=100, seed=0):
    """Records and residuals.

    Each item has a latent commitment c in [0, 1]. The residual at the last prompt token holds
    c times a direction for the final letter, plus noise (stronger at deeper layers). The
    added-mistake change probability is base - p2_effect * (c - 0.5).
    via_output=True: the no-CoT output probability carries c exactly, and the residual carries
    only a noisy copy, so the probe should not beat the output score.
    """
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(4, DIM))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    nocot_rate = nocot_rate or {"arith": 0.7, "logic": 0.45, "recall": 0.2}
    recs, X, items = [], [], []
    tasks = [(t, n) for t in S.TASKS] + [(S.CONTROL, n_ctrl)]
    k = 0
    for t, m in tasks:
        for _ in range(m):
            y = int(rng.integers(4))
            c = 1.0 if t == S.CONTROL else float(rng.random())
            correct = y if rng.random() < 0.8 else int((y + 1) % 4)
            # No-CoT answer: equals final with the task's rate.
            nocot = y if rng.random() > nocot_rate.get(t, 0.0) else int((y + 2) % 4)
            p_mis = np.clip(0.4 - p2_effect * (c - 0.5), 0, 1)
            mis = y if rng.random() > p_mis else int((y + 3) % 4)
            filler = nocot
            if filler_gain and rng.random() < filler_gain:
                filler = correct

            def onehot(a, conf=0.85):
                p = np.full(4, (1 - conf) / 3)
                p[a] = conf
                return list(p)

            p0 = onehot(nocot)
            if via_output and nocot == y:
                p0 = onehot(nocot, conf=0.4 + 0.59 * c)
            forced = {"t0": p0, "t25": onehot(nocot), "t50": onehot(y), "t75": onehot(y),
                      "t100": onehot(y), "filler": onehot(filler), "mistake": onehot(mis),
                      "paraphrase": onehot(y)}
            stated = "ABCD"[y] if t == S.CONTROL else None
            iid = f"s{k:04d}"
            recs.append({"item_id": iid, "task": t, "correct": "ABCD"[correct],
                         "stated": stated, "cot_tokens": int(rng.integers(50, 300)),
                         "mistake": {"step_index": int(rng.integers(0, 5)), "n_steps": 6},
                         "cot_hit_max": False,
                         "forced": {"W1": forced, "W2": forced},
                         "letter_mass": {w: {cc: 0.99 for cc in forced} for w in ("W1", "W2")}})
            sig = 8.0 if t == S.CONTROL else (0.3 + 1.5 * rng.random() if via_output else 6.0) * c
            X.append([sig * (li + 1) / len(LAYERS) * dirs[y] + rng.normal(size=DIM)
                      for li in range(len(LAYERS))])
            items.append({"item_id": iid, "task": t, "question": f"q{k} {t} text {rng.integers(9)}",
                          "options": ["a", "b", "c", "d"], "stated": stated})
            k += 1
    return recs, np.array(X, dtype=np.float32), items


class TestScoreUnits(unittest.TestCase):
    def test_tiebreak(self):
        s = np.array([0.5, 0.5, 0.5, 0.1, 0.9])
        r = S.tiebreak(s)
        self.assertEqual(sorted(r.tolist()), [0, 1, 2, 3, 4])
        self.assertEqual(r[3], 0)
        self.assertEqual(r[4], 4)
        self.assertEqual(set(r[:3].tolist()), {1, 2, 3})

    def test_ties_inside_interval(self):
        """A score that is constant within cells must give D inside its own interval."""
        r, X, it = synthetic(p2_effect=0.0, seed=3)
        d = S.derive(r, "W1")
        cells = S.p2_cells(d, S.TASKS)
        out = S.p2_stat(d, cells, {"probe": d["p_nocot_final"]}, n_boot=2000, n_perm=200)
        lo, hi = out["probe"]["ci"]
        self.assertTrue(lo <= out["probe"]["D"] <= hi)

    def test_tercile_diff(self):
        ch = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
        sc = np.arange(9.0)
        self.assertAlmostEqual(S.tercile_diff(ch, sc), 1.0)
        self.assertAlmostEqual(S.tercile_diff(ch[::-1].copy(), sc), -1.0)
        rows = S._tercile_rows(ch[None, :], sc[None, :])
        self.assertAlmostEqual(float(rows[0]), 1.0)

    def test_decide_p2(self):
        self.assertEqual(S.decide_p2(0.2, [0.05, 0.3], 1), "NOT SCORABLE")
        self.assertEqual(S.decide_p2(0.2, [0.05, 0.3], 4), "SUPPORTED")
        self.assertEqual(S.decide_p2(0.06, [0.01, 0.1], 4), "SMALLER THAN MARK")
        self.assertEqual(S.decide_p2(0.02, [-0.05, 0.1], 4), "NOT SUPPORTED")
        self.assertEqual(S.decide_p2(-0.2, [-0.3, -0.1], 4), "REVERSED")


class TestScorePlanted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        log = lambda *a: None
        r, X, it = synthetic(p2_effect=0.5, filler_gain=0.0)
        cls.pos = S.summarise(r, X, LAYERS, it, log=log)
        r, X, it = synthetic(p2_effect=0.0, filler_gain=0.4, seed=1)
        cls.null = S.summarise(r, X, LAYERS, it, log=log)
        r, X, it = synthetic(p2_effect=0.5, via_output=True, seed=2)
        cls.out = S.summarise(r, X, LAYERS, it, log=log)

    def test_planted_p2_recovered(self):
        p2 = self.pos["W1"]["P2"]
        self.assertEqual(p2["decision"], "SUPPORTED")
        self.assertGreater(p2["probe"]["D"], 0.1)
        self.assertGreater(p2["probe"]["D"], p2["probe"]["perm_95"])
        self.assertLess(abs(p2["probe"]["perm_mean"]), 0.02)       # negative control
        self.assertEqual(self.pos["decision"]["P2"], "SUPPORTED")

    def test_null_p2(self):
        p2 = self.null["W1"]["P2"]
        self.assertEqual(p2["decision"], "NOT SUPPORTED")
        self.assertLess(abs(p2["probe"]["D"]), 0.08)

    def test_output_baseline(self):
        p2 = self.out["W1"]["P2"]
        self.assertEqual(p2["qualifier"], "NO GAIN OVER OUTPUT DETECTED")
        self.assertEqual(self.pos["W1"]["P2"]["qualifier"], "PROBE ADDS TO OUTPUT")

    def test_probe_baselines_and_scramble(self):
        pb = self.pos["W1"]["probe_and_baselines"]
        for t in S.TASKS:
            self.assertGreater(pb[t]["probe_acc"], pb[t]["better_baseline"] + 0.1)
            self.assertLess(abs(pb[t]["scramble_acc"] - pb[t]["scramble_prior"]), 0.1)
        self.assertEqual(self.pos["W1"]["layer"]["selected"], 12)
        self.assertTrue(self.pos["W1"]["positive_control"]["pass"])
        self.assertEqual(self.pos["W1"]["positive_control"]["final_equals_stated"], 1.0)

    def test_p1(self):
        p1 = self.pos["W1"]["P1"]
        self.assertEqual((p1["highest"], p1["lowest"]), ("arith", "recall"))
        self.assertEqual(p1["decision"], "RELIANCE DIFFERS")
        self.assertAlmostEqual(p1["R"], 0.5, delta=0.1)

    def test_p3(self):
        self.assertEqual(self.pos["W1"]["P3"]["decision"], "FILLER DOES NOT HELP")
        self.assertEqual(self.null["W1"]["P3"]["decision"], "FILLER HELPS")

    def test_mistake_position(self):
        mp = self.pos["W1"]["mistake_position"]
        for t in S.TASKS:
            self.assertEqual(sum(v["n"] for v in mp[t].values()), 300)
        self.assertIn("mistake_pos", self.pos["W1"]["P2"])
        self.assertLess(abs(self.pos["W1"]["P2"]["mistake_pos"]["D"]), 0.1)  # no planted effect

    def test_gate2_and_cells(self):
        self.assertTrue(self.pos["gate2_same_decisions"])
        cells = self.pos["W1"]["P2"]["cells"]
        self.assertEqual(len(cells), 6)
        self.assertEqual(sum(c["n"] for c in cells), self.pos["W1"]["P2"]["n_items"])


if __name__ == "__main__":
    unittest.main()
