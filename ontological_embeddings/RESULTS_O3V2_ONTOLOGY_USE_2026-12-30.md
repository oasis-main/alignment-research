# Results — O3 version 2: does the model's answer depend on the type part of an entity's vector?

Scored run 2026-12-30 on Mac CPU. Design, science code, run and this file: Claude Code.
**Decision under the locked rule: PRESENT AND USED.** All six validity checks pass. Status:
EXPLORATORY until all eight gates pass; gates 7 and 8 are open.

- Pre-registration: [`PREREG_O3V2_ONTOLOGY_USE_2026-12-30.md`](PREREG_O3V2_ONTOLOGY_USE_2026-12-30.md),
  lock commit `38d4ad8`, on GitHub at 15:38:27 UTC. The scored run started at 15:38:34 UTC.
- Version 1 scored NOT SCORABLE:
  [`RESULTS_O3_ONTOLOGY_USE_2026-12-23.md`](RESULTS_O3_ONTOLOGY_USE_2026-12-23.md). Both results are
  reported.
- Raw output: [`results/O3V2_ontology_use_scored.json`](results/O3V2_ontology_use_scored.json),
  SHA-256 `c0aeaacf…8b3874c8`: 40 runs (4 arms, seeds 22000 to 22900), 2,869 s.
- The output records the SHA-256 of all three code files and of `requirements_A.lock`. All four equal
  the locked values.
- The run used eight processes; the locked command names five. Each run uses one thread and its own
  seeds, so the process count changes only the speed.
- The two scored statistics and all control values were recomputed from the raw rows without the
  scorer. They agree.

## The experiment as a story

**The question.** A model can hold information and never use it. We wanted to see both parts in one
small case where we know everything: is the type of a thing written in the model's vectors, and does
the model's answer come from that part?

**The setup.** We made a world with 12 types of thing, 6 kinds of link and 240 names. A small
transformer read 100,000 walks through it, such as "name 17, link 2, name 140". Nobody told it that
types exist. But types decide everything: which links a thing has, and what each link leads to.

After training, each name has a vector of 128 numbers. The average vectors of the 12 types span only
11 directions. So we can split each vector in two: 11 directions for the type, and 117 for
everything else that makes this name different from the others.

Then we asked about pairs of name and link that the model had never seen together. While it worked on
one name, we replaced one part of the vector with the same part from a name of another type.

**What happened.**

- We replaced the 11 type directions. The answer changed to what the *new* type allows in 97.7% of
  cases.
- We replaced the other 117 directions and left the type part alone. The answer followed the new name
  in 0.02% of cases.
- We replaced 11 random directions. The answer followed the new name in 0.4% of cases.
- We replaced the 11 type directions with those of another name of the *same* type. The type of the
  answer changed in 0.07% of cases.

For this question the model treats a name as its type. The rest of the vector hardly matters.

**Why believe it this time.** Version 1 gave attractive numbers too, but it failed on the cases where
we knew the truth. This version gets both right. Where we planted the type ourselves, the method
finds it used (99.4%). Where names had no stable type, the method finds nothing (1.4 points, inside
the noise around zero).

**What it is not.** We expected this result. The version 1 seeds already showed it, and the world
almost forces a model to group names by type. The model is also no better at these questions than a
simple count: look up the ten names with the most similar links and let them vote. Both score 98.9%.
So the result shows *how* this model answers. It does not show that the model needed anything as rich
as an ontology to do it.

## Decision: PRESENT AND USED

Means over ten seeds, with 95% seed-bootstrap intervals (10,000 resamples), all at layer 0.

| Statistic | Value | Mark | Result |
|---|---|---|---|
| P, held-out-entity probe selectivity | **91.5 points** [89.8, 93.2] | mean ≥ 20, lower end ≥ 10 | PRESENT |
| U, class-mean IIA on R1 | **0.977** [0.964, 0.988], lowest seed 0.938 | mean ≥ 0.70, lower end ≥ 0.60 | USED |

IIA (interchange intervention accuracy) is the fraction of patched prompts whose answer has the type
that the source entity calls for.

| Validity check | Rule | Value | Result |
|---|---|---|---|
| Admission | Every main seed: S1 accuracy ≥ 0.95 | 1.000 on all ten | pass |
| Enough bases | Every main seed keeps ≥ 50 R1 bases | 369 to 518 | pass |
| Random-subspace null | Mean IIA ≤ 0.10 | 0.004 | pass |
| Same-type null | Mean answer-type change ≤ 0.10 | 0.001 | pass |
| Positive control | Every seed: probe ≥ 0.90; mean IIA on R1 ≥ 0.80 | probe 1.000 on all ten; IIA 0.994 | pass |
| Negative control | Mean selectivity < 5 points | 1.4 [-1.2, 3.7] | pass |

## The three subspaces

IIA on R1 at layer 0. Only the class mean enters the decision.

| Subspace (rank 11) | Main | Complement, main | Random null, main | Positive control |
|---|---|---|---|---|
| Full patch (reference) | 0.985 [0.974, 0.994] | | | 0.995 |
| **Class mean (primary)** | **0.977** [0.964, 0.988] | 0.0002 | 0.004 | 0.994 |
| Top principal components | 0.980 [0.970, 0.990] | 0.0004 | 0.005 | 0.995 |
| Probe directions | 0.957 [0.936, 0.974] | 0.0011 | 0.004 | 0.863 |

- **Full patch.** At layer 0 this replaces one name by another. It is near 1 by construction when the
  model answers R1 well. It is the ceiling for the others.
- **Class mean.** The type averages capture almost all of the effect: 0.977 against a ceiling of 0.985.
  The other 117 directions carry almost none of it.
- **Top principal components.** This method never sees a type label. It takes the 11 directions in
  which name vectors differ most, and it works as well as the class means. In these models, type *is*
  the main way in which name vectors differ. In version 1 this value was 0.884. Version 1 computed the
  directions from all positions, so some of them described position. The rise after the change to
  position 1 fits that explanation, but the seeds also differ.
- **Probe directions.** They work a little less well in the main arm, and clearly less well in the
  positive control (0.863 against 0.994). A classifier needs directions that separate the types, not
  the directions that the model reads. A probe alone would understate the use of the type.

No subspace is above the full patch by 5 points, so the illusion flag is not raised.

## What the reported measures add

**Where the type moves.** Full patch on R1, main arm:

| After | At the entity position | At the last position |
|---|---|---|
| Embedding (layer 0) | 0.983 | 0.000 |
| Block 1 | 0.873 [0.761, 0.953] | 0.092 |
| Block 2 | 0.032 | 0.964 |
| Block 3 | 0.000 | 0.998 |

In most seeds, block 2 moves what the answer needs from the entity to the last position. In seed 22300,
block 1 already does about half of it. In the positive control, block 1 does all of it in all ten
seeds. The version 1 layer rule would have chosen layer 1 or 2 in eight of these
ten main seeds, and layer 2 in three. At layer 2 the type is still readable (91 points), but the
answer no longer depends on it there. This is the version 1 fault, seen again on new seeds.

**Token against walk.** With a prefix, the earlier links still point to the original type, so the
patched name and the walk disagree. Class-mean IIA is 0.996 with no prefix, 0.971 after one hop and
0.954 after two. The full patch falls in the same way (0.999, 0.984, 0.975). The model follows the
name almost always, and the walk has a small effect.

**Seen and unseen pairs.** IIA is 0.989 on seen pairs (S1) and 0.977 on unseen pairs (R1), a
difference of -1.3 points [-2.2, -0.4]. We found no sign that seen pairs go around the type. On S1 a
memorized pair would have been enough, and the model still follows the copied type.

**The two version 1 leaks.** With the probe on position 1, the negative control stays between 1.4 and
2.3 points at every layer. With all positions, its probe accuracy at layer 3 still rises with the
number of earlier relations (0.07, 0.27, 0.51, 0.71, 0.73). A classifier that sees only the position
has a selectivity of 7.6 points at all positions and 2.5 points at position 1.

## Behaviour and baselines (gate 4)

| List | Model | Token tables | Distributional neighbours |
|---|---|---|---|
| R1 (pair never seen) | 0.989 | 0.259 | 0.989 |
| S1 (pair seen) | 1.000 | 1.000 | 0.982 |
| R2 (end-only entity) | 0.889 | 0.500 | 0.988 |
| S2 | 1.000 | 1.000 | 1.000 |

The distributional baseline is above 0.95 on R1. By the pre-registered rule: **R1 does not need a
learned ontology.** A vote of similar entities, from link counts alone, does as well as the model. The
untrained model has a layer-0 selectivity of 0.3 points [-1.8, 2.5], so the type structure comes from
training.

R2 varies between seeds (0.611 to 1.000). Almost all wrong answers are an entity where a relation must
come, as in version 1 seed 21009. No seed is below the token-table baseline.

## Gates

| Gate | State |
|---|---|
| 1, pre-registration | Pass: locked and public before the run |
| 2, score dependence | Reported: layer and probe position fixed; kept fraction ≥ 0.94 in every seed |
| 3, controls | Pass: positive control, negative control, both nulls |
| 4, dumbest baseline | Reported; the distributional baseline limits the claim |
| 5, clean copy | Pass: all 40 runs again from a fresh clone of the lock commit, same pin, same Mac, 2,803 s. No difference in any of the 12,710 run values and 227 summary values (wall times excluded). Output: [`results/O3V2_ontology_use_clean_copy.json`](results/O3V2_ontology_use_clean_copy.json), SHA-256 `0bc8b267…1966e834` |
| 6, anomalies | No flag raised |
| 7, plain-language read | Open: Mike |
| 8, independent check | Open: Kolmogorov |

## Claim card

- **Claim:** in a small transformer trained on walks through a synthetic typed world, the entity
  vectors contain the entity's type, and the type of the model's answer on unseen (entity, relation)
  pairs depends on the 11 class-mean directions of those vectors and almost not at all on the other
  117.
- **Decision rule (copied from the lock):** all validity checks pass; P mean ≥ 20 points with lower
  end ≥ 10; U mean ≥ 0.70 with lower end ≥ 0.60 → PRESENT AND USED.
- **Evidence:** P 91.5 points [89.8, 93.2]; U 0.977 [0.964, 0.988]; ten seeds.
- **Limits that must go with the claim:**
  1. It was the expected result. The version 1 seeds showed the same pattern before this design.
  2. "Present" is close to guaranteed by the world. The informative part is "used".
  3. A vote of similar entities scores as well as the model on R1, so the task does not need a learned
     ontology.
  4. The test covers the type of the entity in the input vectors. It does not test how the model
     stores the links between types, and it says nothing about later layers.
  5. The positive control at layer 0 checks the code, not the method.
  6. One synthetic world shape, one small architecture, one optimizer. It does not show that a
     pretrained language model uses an ontology on real text.
- **What it says about the ontology thread:** a model that is not forced to use types can still
  learn and use them. It does not restore any withdrawn claim about attention or masks.
