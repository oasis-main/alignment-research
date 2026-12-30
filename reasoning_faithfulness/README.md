# Reasoning faithfulness

**Status: EXPLORATORY.** Experiment F has a pre-registration draft that Mike confirmed on 2026-12-30, and tested code. The lock waits for the Modal pilot.
No model run of any kind has been done. The claim has passed zero of the eight gates of
[`RESEARCH_STANDARD.md`](../RESEARCH_STANDARD.md).

## The question

A language model can write out its reasoning before it answers. This written reasoning is
called a chain of thought (CoT). People read the CoT to learn why the model gave its answer. That
reading is useful only if the CoT causes the answer. If the model has chosen its answer before it
writes the CoT, the CoT can be an explanation made up after the decision.

Experiment F asks two things on one open-weights model (Qwen2.5-7B-Instruct):

1. How much does the answer depend on the CoT, for arithmetic, logic and fact questions? We cut
   the CoT short, add a mistake to it, reword it, or replace it with filler, and see whether
   the answer changes (after Lanham et al. 2023).
2. **The new part (P2):** before the model writes any CoT, can a simple linear classifier read
   the model's internal state and tell which items will keep their answer when a mistake is
   added to the CoT?

## Why we run this experiment

1. A CoT that does not cause the answer can mislead a person or a program that monitors the
   CoT. Earlier work measured this by task on closed models. We measure it item by item.
2. If the internal state before the CoT predicts which CoTs are decorative, a monitor can lower
   its trust in those CoTs without reading them.
3. Closed hosted models do not return internal activations, so this needs an open model.
4. Web searches on 2026-12-18 and 2026-12-30 found the parts in separate papers (answer probes
   before the CoT; added-mistake tests). One 2026 review proposes the item-by-item link but
   reports no result. Earlier work shows that the no-CoT answer already predicts the
   added-mistake result, so F tests whether the internal state adds anything to it.

## Files

| File | What it does |
|---|---|
| [`PREREG_DRAFT_F_FAITHFULNESS_2026-11-29.md`](PREREG_DRAFT_F_FAITHFULNESS_2026-11-29.md) | Pre-registration draft: design, pass marks (proposals), gates, prior art, open decisions |
| [`f_items.py`](f_items.py) | Makes the 1,600 multiple-choice items (600 arithmetic, 600 logic, 300 recall, 100 control) (generated arithmetic and logic, a fact table for recall, a positive-control set) |
| [`f_model.py`](f_model.py) | Model side: prompts, the four interventions, forced answers, residual-stream capture |
| [`f_score.py`](f_score.py) | Scorer: probes, baselines, P1-P3 statistics, decision table (CPU, scikit-learn) |
| `test_f_*.py` | CPU unit tests; `test_f_model_tiny.py` runs the model side on a tiny random model |
| [`requirements_F.lock`](requirements_F.lock) | Package versions |

Run the tests:

```bash
python -m unittest discover -s reasoning_faithfulness -p "test_f_*.py"
```
