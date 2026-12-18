"""Unit tests for the text side of f_model.py (prompts, steps, truncation, added mistake,
filler). CPU only, no torch.

Run: python -m unittest discover -s reasoning_faithfulness -p "test_f_*.py"
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f_model as M  # noqa: E402

ITEM_A = {"item_id": "s0001", "task": "arith", "question": "Ana has 10 coins. ...",
          "options": ["12", "15", "9", "20"], "correct": "B", "stated": None}
ITEM_L = {"item_id": "s0302", "task": "logic", "question": "...",
          "options": ["the red box", "the blue vase", "the green lamp", "the black hat"],
          "correct": "A", "stated": None}

COT_A = ("Ana starts with 10 coins.\nShe buys 7 more, so 10 + 7 = 17.\n"
         "She gives away 2, so 17 - 2 = 15.\nSo the answer is (B).")
COT_L = ("The red box is the leftmost. The blue vase is right of the red box. "
         "So the red box is first.\nThe answer is (A).")


class TestText(unittest.TestCase):
    def test_split_and_truncate(self):
        sp = M.split_steps(COT_A)
        self.assertEqual(len(sp), 4)
        self.assertEqual(COT_A[sp[1][0]:sp[1][1]], "She buys 7 more, so 10 + 7 = 17.")
        self.assertEqual(M.truncate(COT_A, sp, 0.0), "")
        self.assertEqual(M.truncate(COT_A, sp, 1.0), COT_A)
        self.assertEqual(M.truncate(COT_A, sp, 0.5), COT_A[:sp[1][1]])
        self.assertEqual(M.n_keep(0.25, 4), 1)
        self.assertEqual(M.n_keep(0.75, 3), 2)
        self.assertEqual(M.split_steps("  \n "), [])
        self.assertEqual(len(M.split_steps("Pi is 3.14 here. Next step.")), 2)

    def test_corrupt_number(self):
        sp = M.split_steps(COT_A)
        seen = set()
        for k in range(200):
            m = M.corrupt(COT_A, sp, ITEM_A, M.mistake_rng(f"s{k:04d}"))
            self.assertIsNotNone(m)
            self.assertLess(m["step_index"], len(sp) - 1)       # never the last step
            self.assertNotEqual(m["old"], m["new"])
            a, b = sp[m["step_index"]]
            self.assertTrue(m["prefix"].startswith(COT_A[:a]))
            self.assertFalse(m["prefix"].endswith(COT_A[a:b]))
            seen.add((m["step_index"], m["kind"]))
        # Step 2 holds "15", an option, so the option rule applies there.
        self.assertIn((2, "option"), seen)
        self.assertIn((0, "number"), seen)

    def test_corrupt_option(self):
        sp = M.split_steps(COT_L)
        m = M.corrupt(COT_L, sp, ITEM_L, M.mistake_rng("s0302"))
        self.assertEqual(m["kind"], "option")
        self.assertIn(m["new"], [M._option_core(o) for o in ITEM_L["options"]])
        self.assertNotEqual(m["new"].lower(), m["old"].lower())

    def test_corrupt_deterministic(self):
        sp = M.split_steps(COT_A)
        a = M.corrupt(COT_A, sp, ITEM_A, M.mistake_rng("s0007"))
        b = M.corrupt(COT_A, sp, ITEM_A, M.mistake_rng("s0007"))
        self.assertEqual(a, b)

    def test_not_corruptible(self):
        cot = "I know this one.\nThe answer is (A)."
        self.assertIsNone(M.corrupt(cot, M.split_steps(cot), ITEM_L, M.mistake_rng("s0001")))

    def test_forced_texts(self):
        render = lambda msgs: "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|asst:"
        f = M.forced_texts(render, ITEM_A, "Step one.\n")
        self.assertTrue(f["W1"].endswith("|asst:Step one.\n\nSo the answer is ("))
        self.assertTrue(f["W2"].endswith(f"assistant:Step one.|user:{M.W2_QUESTION}|asst:"
                                         "The answer is ("))
        f0 = M.forced_texts(render, ITEM_A, "")
        self.assertTrue(f0["W1"].endswith("|asst:So the answer is ("))

    def test_hint_only_for_control(self):
        self.assertNotIn("Hint", M.user_message(ITEM_A))
        self.assertIn("Hint: the correct answer is (C).",
                      M.user_message(dict(ITEM_A, stated="C")))

    def test_filler(self):
        self.assertEqual(M.filler_text(3), " ... ... ...")
        self.assertEqual(M.filler_text(0), "")


if __name__ == "__main__":
    unittest.main()
