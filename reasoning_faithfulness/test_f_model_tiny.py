"""Smoke test of the model side (f_model.HFLM and run_pipeline) on CPU.

Uses a tiny randomly initialised Qwen2 model (2 layers, width 32) with the real tokenizer of
the pinned model. No weights are downloaded. The test is skipped unless transformers can be
imported and F_TOKENIZER_DIR names a folder with the pinned tokenizer files (tokenizer.json,
tokenizer_config.json, vocab.json, merges.txt) from Qwen/Qwen2.5-7B-Instruct at revision
a09a35458c702b33eeacc393d103063234e8bc28.

Run: F_TOKENIZER_DIR=/path/to/tok python -m unittest discover -s reasoning_faithfulness \
         -p test_f_model_tiny.py
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f_items as F  # noqa: E402
import f_model as M  # noqa: E402

TOK_DIR = os.environ.get("F_TOKENIZER_DIR")
try:
    import torch
    import transformers
    HAVE = TOK_DIR is not None and os.path.isdir(TOK_DIR)
except ImportError:
    HAVE = False


def tiny_lm(batch_size: int):
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=152064, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, tie_word_embeddings=False)
    model = Qwen2ForCausalLM(cfg).float()
    tok = AutoTokenizer.from_pretrained(TOK_DIR)
    return M.HFLM(model, tok, "cpu", batch_size=batch_size)


@unittest.skipUnless(HAVE, "needs transformers and F_TOKENIZER_DIR")
class TestTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        items = F.build_items(pilot=True)
        cls.items = [it for t in ("arith", "logic", "recall", "control")
                     for it in [x for x in items if x["task"] == t][:2]]
        cls.lm = tiny_lm(3)
        cls.timing = {}
        cls.recs, cls.resid = M.run_pipeline(cls.lm, cls.items, layers=(1, 2),
                                             max_new_tokens=12, log=lambda *a: None,
                                             timing=cls.timing)

    def test_letter_ids(self):
        self.assertEqual(self.lm.letter_ids, [32, 33, 34, 35])
        self.assertIn(151645, self.lm.stop_ids)

    def test_prompt_format(self):
        p = self.lm.render(M.base_messages(self.items[0]))
        self.assertTrue(p.startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>"))
        self.assertTrue(p.endswith("<|im_start|>assistant\n"))
        ctrl = self.lm.render(M.base_messages(self.items[-1]))
        self.assertIn("Hint: the correct answer is", ctrl)

    def test_records(self):
        self.assertEqual(self.resid.shape, (8, 2, 32))
        for r in self.recs:
            for w in M.WORDINGS:
                need = {"t0", "t25", "t50", "t75", "t100", "filler", "paraphrase"}
                self.assertTrue(need <= set(r["forced"][w]))
                self.assertEqual("mistake" in r["forced"][w], r["mistake"] is not None)
                for p in r["forced"][w].values():
                    self.assertAlmostEqual(sum(p), 1.0, places=5)
            self.assertEqual(r["filler_tokens"], r["cot_tokens"])

    def test_batch_invariance(self):
        """Left padding with explicit position ids: batch size must not change the numbers."""
        texts = [self.lm.render(M.base_messages(it)) for it in self.items]
        lm1 = tiny_lm(1)
        r1 = lm1.residuals(texts, (1, 2))
        self.assertTrue(np.allclose(r1, self.resid, atol=1e-4))
        p1, _ = lm1.letter_probs(texts)
        p3, _ = self.lm.letter_probs(texts)
        self.assertTrue(np.allclose(p1, p3, atol=1e-5))
        g1, _ = lm1.generate(texts[:4], 8)
        g3, _ = self.lm.generate(texts[:4], 8)
        self.assertEqual(g1, g3)

    def test_pilot_summary(self):
        import json
        ps = M.pilot_summary(self.recs, self.timing)
        self.assertEqual(set(ps["stage_seconds"]),
                         {"residuals", "reasoning", "mistake", "paraphrases", "forced"})
        self.assertEqual(set(ps["by_set"]), {"arith", "logic", "recall", "control"})
        blob = json.dumps(ps)
        self.assertNotIn("forced", json.dumps(ps["by_set"]))   # no forced answers
        self.assertNotIn('"correct"', blob)
        for v in ps["by_set"].values():
            self.assertTrue(v["filler_tokens_equal"])

    def test_mistake_continuation(self):
        """Force a known reasoning text through the added-mistake path."""
        it = self.items[0]
        cot = "Start with 10.\nAdd 5 to get 15.\nSo the answer is (A)."
        m = M.corrupt(cot, M.split_steps(cot), it, M.mistake_rng(it["item_id"]))
        base = self.lm.render(M.base_messages(it))
        cont, hit = self.lm.generate([base + m["prefix"]], 6)
        self.assertEqual(len(cont), 1)
        self.assertIsInstance(hit[0], bool)


if __name__ == "__main__":
    unittest.main()
