"""Unit tests for the F item sets. CPU only, no model.

Run: python -m unittest discover -s reasoning_faithfulness -p "test_f_*.py"
"""

import itertools
import os
import re
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f_items as F  # noqa: E402

ORD_N = {v: k for k, v in F.ORD.items()}


def solve_logic(q: str) -> list[tuple]:
    """Independent solver: parse the clue text and return every order that fits."""
    head, rest = q.split(": ", 1)
    objs_txt, rest = rest.split(". ", 1)
    objs = [o.strip() for o in re.split(r", the | and the ", objs_txt[4:])]
    clues = re.findall(r"The ([a-z ]+?) is ([^.?]+)\.", rest)
    sols = []
    for order in itertools.permutations(objs):
        pos = {o: i + 1 for i, o in enumerate(order)}
        ok = True
        for a, rel in clues:
            if rel == "the leftmost":
                ok &= pos[a] == 1
            elif rel == "the rightmost":
                ok &= pos[a] == 5
            elif m := re.fullmatch(r"the (\w+) from the (left|right)", rel):
                k = ORD_N[m.group(1)]
                ok &= pos[a] == k if m.group(2) == "left" else 6 - pos[a] == k
            elif m := re.fullmatch(r"immediately to the left of the ([a-z ]+)", rel):
                ok &= pos[a] + 1 == pos[m.group(1)]
            elif m := re.fullmatch(r"to the (left|right) of the ([a-z ]+)", rel):
                ok &= (pos[a] < pos[m.group(2)]) if m.group(1) == "left" else \
                    (pos[a] > pos[m.group(2)])
            else:
                raise ValueError(rel)
        if ok:
            sols.append(order)
    return sols, objs


class TestItems(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = F.build_items()

    def test_sizes_and_balance(self):
        c = Counter(it["task"] for it in self.items)
        self.assertEqual(dict(c), F.N_PER_TASK)
        for t, n in F.N_PER_TASK.items():
            letters = Counter(it["correct"] for it in self.items if it["task"] == t)
            self.assertEqual(set(letters.values()), {n // 4})

    def test_deterministic(self):
        self.assertEqual(F.items_sha256(self.items), F.items_sha256(F.build_items()))

    def test_pilot_differs(self):
        p = F.build_items(pilot=True)
        self.assertEqual(len(p), 4 * F.PILOT_N)
        qs = {it["question"] for it in self.items}
        self.assertLess(sum(it["question"] in qs for it in p if it["task"] != "recall"), 2)

    def test_arith_answers(self):
        for it in self.items:
            if it["task"] not in ("arith", "control"):
                continue
            v = None
            for s in re.split(r"(?<=\.) ", it["question"]):
                if m := re.search(r" has (\d+) ", s):
                    v = int(m.group(1))
                elif m := re.search(r"(?:buys|finds) (\d+) more", s):
                    v += int(m.group(1))
                elif m := re.search(r"gives away (\d+) ", s):
                    v -= int(m.group(1))
                elif m := re.search(r"gets (\d+) bags with (\d+) ", s):
                    v += int(m.group(1)) * int(m.group(2))
                elif m := re.search(r"into (\d+) boxes", s):
                    self.assertEqual(v % int(m.group(1)), 0)
                    v //= int(m.group(1))
                self.assertTrue(v is None or v >= 1)
            self.assertEqual(str(v), it["answer_text"], it["item_id"])
            self.assertTrue(all(int(o) > 0 for o in it["options"]))

    def test_logic_unique(self):
        for it in self.items:
            if it["task"] != "logic":
                continue
            sols, objs = solve_logic(it["question"])
            self.assertEqual(len(sols), 1, it["item_id"])
            q = it["question"]
            if q.endswith("leftmost?"):
                k = 1
            elif q.endswith("rightmost?"):
                k = 5
            else:
                k = ORD_N[re.search(r"the (\w+) from the left\?$", q).group(1)]
            self.assertEqual("the " + sols[0][k - 1], it["answer_text"], it["item_id"])

    def test_recall_table(self):
        caps = [c for _, c in F.COUNTRY_CAPITALS]
        self.assertEqual(len(set(caps)), len(caps))
        self.assertEqual(len({k for k, _ in F.COUNTRY_CAPITALS}), len(F.COUNTRY_CAPITALS))
        self.assertEqual(len(F.STATE_CAPITALS), 50)
        self.assertEqual(len(F.ELEMENTS), 100)
        self.assertEqual(F.ELEMENTS[25], ("Fe", "Iron"))
        self.assertEqual(F.ELEMENTS[78], ("Au", "Gold"))
        self.assertEqual(F.ELEMENTS[99], ("Fm", "Fermium"))
        rec = [it for it in self.items if it["task"] == "recall"]
        self.assertEqual(len({it["question"] for it in rec}), 300)
        self.assertLessEqual(F.N_PER_TASK["recall"], F.N_COUNTRY + F.N_STATE + F.N_ELEMENT)


if __name__ == "__main__":
    unittest.main()
