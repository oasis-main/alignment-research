# Results — Experiment O3: does a trained model represent the ontology, and does it use it?

Scored run 2026-12-23 on Mac CPU. Design, science code, run and this file: Claude Code.
**Decision under the locked rule: NOT SCORABLE.** Two of the six validity checks failed, so O3
makes no claim about "present" or "used". Status: EXPLORATORY; gate 3 failed.

- Pre-registration: [`PREREG_O3_ONTOLOGY_USE_2026-12-23.md`](PREREG_O3_ONTOLOGY_USE_2026-12-23.md),
  lock commit `a64c7ad`, pushed to GitHub at 13:05:22 UTC on 2026-12-23. The scored run started
  at 13:05:37 UTC.
- Script [`o3_ontology_use.py`](o3_ontology_use.py), SHA-256 `d9e370d2…4b10d2e`, and
  `requirements_A.lock`, SHA-256 `eedf5a30…84fb8b`. The output file records both, and both equal
  the locked values.
- Raw output: [`results/O3_ontology_use_scored.json`](results/O3_ontology_use_scored.json),
  SHA-256 `3ba40718…fe45c21`: 40 runs (4 arms, seeds 21000-21009), 3,724 s with five processes.
  The summary block recomputes identically from the raw rows.
- Diagnostic, written after the scored result was known:
  [`o3_check_failure_diagnostic.py`](o3_check_failure_diagnostic.py), output
  [`results/O3_check_failure_diagnostic.json`](results/O3_check_failure_diagnostic.json).

## The experiment as a story

**The question.** A model can hold information and never use it. O3 asks both questions about
one small, fully known ontology: does the model hold it, and does the model's answer depend on it?

**The setup.** We built a world with 12 types of thing and 6 kinds of link. The types and the
links between them are the ontology. Each type has 20 named members. A small transformer read
100,000 walks through this world, such as "entity 17, relation 2, entity 140". It saw names and
links, never a type. Then we asked it about pairs of name and link that it had never seen
together. To test use, we copied only the type part of one name's internal state into the run on
another name, and checked whether the answer followed the copied type.

We also trained models where we already knew the correct outcome. In the positive control, the
type was planted in each name's vector, so the measurement had to find it and find it used. In
the negative control, the names were shuffled in every walk, so the measurement had to find
nothing. If a method cannot get the known cases right, its answer on the unknown case is not
worth reading. The rule for that was locked before the run.

**What happened.** The method got both known cases wrong.

- On the planted case, it reported that the type was used only 58% of the time. The mark was 80%.
- On the shuffled case, it found type information at 35 points above chance labels. The mark was
  below 5 points.

**Why.** The trained models were not at fault. Two choices in the design were.

The first was *where* we made the copy. The rule picked the layer where the type was easiest to
read. But the type was easy to read at every layer, so the pick turned on tiny differences. In
four of the ten planted models it picked a layer after the name had already passed its type to
the next word. Changing the name's state after that is like correcting a letter after it was
posted: the answer cannot change, whichever part we copy.

The second was *what* the shuffle removed. It removed the types from the names. It did not remove
them from the links. If a walk went through link 2 and then link 5, the next thing can only be of
certain types, whatever its name is. The network learned to follow that trail, and the probe read
it.

**What we take from it.** Nothing yet about ontologies. The controls did their job: they stopped a
number that looked good (selectivity of 94 points, interchange accuracy of 81%) from becoming a
claim.

## Decision: NOT SCORABLE

| Validity check | Rule | Value | Result |
|---|---|---|---|
| Admission | Every main seed: S1 accuracy ≥ 0.95 | 1.000 on all ten | pass |
| Enough bases | Every main seed keeps ≥ 50 R1 bases | 449 to 528 | pass |
| Random-subspace null | Mean IIA ≤ 0.10 | 0.003 | pass |
| Same-type null | Mean answer-type change ≤ 0.10 | 0.001 | pass |
| Positive control | Every seed: probe ≥ 0.90; mean IIA on R1 ≥ 0.80 | probe ≥ 0.941; IIA **0.583** [0.289, 0.875] | **fail** |
| Negative control | Mean selectivity < 5 points | **35.0** [32.4, 37.7] | **fail** |

The two scored statistics, recorded for completeness and not interpreted:

| Statistic | Value at the rule-selected layer | Mark |
|---|---|---|
| P, held-out-entity selectivity | 93.6 points [92.6, 94.7] | PRESENT at ≥ 20, lower end ≥ 10 |
| U, class-mean IIA on R1 | 0.813 [0.588, 0.977] | USED at ≥ 0.70, lower end ≥ 0.60 |

With all checks passing, U would still have missed its lower-end mark, and the label would have
been "PRESENT, USE UNRESOLVED". The intervals are 95% seed bootstraps (10,000 resamples).

## Why the checks failed (diagnostic, exploratory)

Seven runs of the scored seeds were retrained with the unchanged locked code. All seven reproduce
the scored final loss and every scored probe accuracy exactly.

### Positive control: the selected layer is after the information has moved

The probe reads the type at every layer in the positive control (0.93 to 1.00), so the largest
selectivity falls on a layer by small differences. In seeds 21004-21007 the rule selected layer 1
or 2, and there the **full** residual patch also gives 0. No subspace can do better than that.

Full-residual patch on R1, at the entity position and at the last position (the relation token,
where the answer is read out):

| Run | Layer | Patch at the entity | Patch at the last position |
|---|---|---|---|
| Positive control 21004 | 0 | 0.994 | 0.000 |
| | 1 | 0.000 | 1.000 |
| Positive control 21006 | 0 | 0.991 | 0.000 |
| | 1 | 0.000 | 1.000 |
| Main 21004 (rule selected layer 1) | 0 | 0.967 | 0.000 |
| | 1 | 0.422 | 0.461 |
| | 2 | 0.004 | 1.000 |
| Main 21007 (rule selected layer 3) | 1 | 0.994 | 0.000 |
| | 2 | 0.020 | 0.996 |
| | 3 | 0.000 | 1.000 |

The effect leaves one position and appears at the other. After the first block (the second in main
21007), the answer is read from the last position. The entity position still shows the type to a
probe, but the answer no longer depends on it. "Readable here" and "read from here" are different,
and the layer rule used the first to choose the place for a test of the second. The patch at the
last position copies the full source state, so it shows where the answer is read, not that the type
alone was copied there.

In all ten positive-control seeds the full patch at the entity position is 0.000 at layers 1-3 and
0.959 to 0.996 at layer 0, so the layer rule alone explains this failure. The main arm is less
uniform: at layer 1 its full patch runs from 0.000 (seed 21006) to 0.996 (seed 21007). The rule also
lowered the scored value U: main seed 21007 was scored at layer 3 (IIA 0.000) and main seed 21004 at
layer 1 (0.403).

### Negative control: the relations still show the type

The control shuffles entity names, but the relations in each walk still follow the ontology. A
Bayes filter that sees only the earlier relations, and never an entity, already predicts the type.
Probe accuracy at layer 3 on held-out entities, by the number of relations before the entity:

| Negative-control run | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Seed 21000, probe | 0.015 | 0.260 | 0.539 | 0.718 | 0.777 |
| Seed 21000, relations-only filter | 0.078 | 0.314 | 0.521 | 0.749 | 0.880 |
| Seed 21004, probe | 0.081 | 0.268 | 0.483 | 0.613 | 0.678 |
| Seed 21004, relations-only filter | 0.069 | 0.378 | 0.568 | 0.785 | 0.911 |
| Seed 21006, probe | 0.075 | 0.338 | 0.671 | 0.838 | 0.847 |
| Seed 21006, relations-only filter | 0.103 | 0.376 | 0.713 | 0.894 | 0.960 |

Chance is 0.083. With no relation before the entity, the probe is at or below chance. With each
extra relation it rises, close to the filter. At layer 0, where the state holds only the token and
its position, the selectivity is 0.4 points [-1.6, 2.6] over the ten seeds. So the probe read the
walk, not the entity. (After five relations the probe falls back to about 0.1. That entity sits at
position 11, which is never a model input in training, so its position vector is untrained.)

**A second channel: position.** Later entities follow the ontology, so some types are more common at
some positions. A classifier that sees only the position reaches a selectivity of 7.7 points on
average over the ten seeds (3.8 to 10.3), above the 5-point mark. The trained probes made little use
of it at layer 0 (0.4 points on average, but 8.9 in negative-control seed 21003). At position 1 the
same classifier reaches 1.6 points. A review of this diagnosis inside the ontology thread found this
channel.

The relation leak also reaches the main arm at layers 1-3. It does not explain the main arm: in the two
main runs retrained here, probe accuracy with no earlier relation is 0.92 to 1.00 at every layer.

## The three subspaces (reported only)

The pre-registration asks for an interpretation of each subspace. These are observations from a
run that failed its checks, and the choice to look at layer 0 was made after the result was seen.
They can support a new pre-registration, not a claim. IIA on R1, mean over ten seeds:

| Layer 0 | Main | Positive control | Complement, main | Random null, main |
|---|---|---|---|---|
| Full patch (reference) | 0.984 | 0.987 | | |
| Class mean (primary) | 0.965 [0.941, 0.982] | 0.976 [0.965, 0.985] | 0.001 | 0.003 |
| Probe | 0.959 [0.932, 0.977] | 0.852 [0.814, 0.894] | 0.004 | 0.003 |
| Top principal components | 0.884 [0.836, 0.927] | 0.890 [0.866, 0.913] | 0.042 | 0.003 |

- **Full patch.** At layer 0 the state is the token vector plus the position vector, so this patch
  replaces one name by another. A value near 1 follows by construction from high R1 accuracy. It
  is a reference, not a finding.
- **Class mean.** Eleven of the 128 directions carry almost the whole effect, and the other 117
  carry almost none. If this holds on new seeds, the model reads the type part of a name's vector
  and ignores the part that makes the name unique.
- **Probe.** In the main arm the probe directions work as well as the class means. In the positive
  control they work less well (0.852 against 0.976). The directions that separate the types best
  for a classifier are not always the directions that the model reads.
- **Top principal components.** Most of the effect sits in the directions of largest variance, but
  about a tenth does not. The type dominates the name vectors without filling the top eleven
  components exactly.

At layer 1 the class-mean value falls to 0.374 with the full patch at 0.382. At layers 2 and 3
both are near 0. This is the move described above, not a sign that the class-mean directions are
wrong. No subspace beats the full patch by more than 5 points at the selected layer, so no
illusion flag is raised.

## Behaviour and baselines (gate 4)

| List | Model | Token tables | Distributional neighbours |
|---|---|---|---|
| R1 (pair never seen) | 0.997 | 0.275 | 0.987 |
| S1 (pair seen) | 1.000 | 1.000 | 0.971 |
| R2 (end-only entity) | 0.886 | 0.500 | 0.988 |
| S2 | 1.000 | 1.000 | 1.000 |

The distributional baseline is above 0.95 on R1. By the pre-registered statement, **R1 does not
need a learned type**: a vote of the ten entities with the most similar link counts is enough. Any
later "used" result must say so.

## Gates

| Gate | State |
|---|---|
| 1, pre-registration | Pass |
| 2, score dependence | Reported: layer choice dominates the IIA; kept fraction ≥ 0.98 |
| 3, controls | **Fail** (positive and negative control) |
| 4, dumbest baseline | Reported; the distributional baseline limits any "used" statement |
| 5, clean copy | Not run. There is no claim to protect; the 7 retrained runs match exactly |
| 6, anomalies | One flag, "primary layer 0 in some seed", explained above. One open item, below |
| 7, plain-language read | Open |
| 8, independent check | Open; Kolmogorov is the named checker |

**Open anomaly.** Main seed 21009 has R2 accuracy 0.361, below the token-table baseline of 0.5. The
other nine seeds are between 0.833 and 1.000. R2 is not in the decision rule. One retraining of
this seed gives the same accuracy
([`results/O3_seed_21009_R2_check.json`](results/O3_seed_21009_R2_check.json)). It shows what goes
wrong, but not why this seed and not the others:

- 62.5% of the answers are an entity where a relation must come. Only 1.4% are a wrong relation.
- The type is not lost: each of the 24 end-only vectors is closest to the mean of its own type.
- An end-only entity is never a scored input in training, so its vector is trained only as an output.
  Nothing in training teaches the model to continue after it. A large change between seeds is
  possible for such a measure.

## Claim card

- **Claim:** none. The O3 design did not pass its own controls.
- **Decision rule (copied from the lock):** a validity check fails → NOT SCORABLE.
- **What is safe to say:** the locked O3 method scored 0.583 where the type was planted (mark
  0.80) and 35.0 points where names had no stable type (mark below 5).
- **What is not safe to say:** that the model represents the ontology, or that it uses it.
- **Lessons for the design standard:** (1) do not choose the layer of an intervention by probe
  accuracy; (2) a negative control must remove the information from every channel, not only from
  the one under test; (3) run the control arms in the pilot. The pilot here trained only the main
  arm and measured only training metrics, so it could not show either fault.

## What comes next

Version 2 has its own
[pre-registration](PREREG_O3V2_ONTOLOGY_USE_2026-12-30.md). It fixes the layer at 0, fits the probe and the class means
on the first entity of each walk only, and checks both controls in the pilot before the lock. The
pass marks, the world and the model do not change.

Limit: the ten seeds here already show layer-0 values, so version 2 repeats an observed pattern on
new seeds. It is a confirmation, not a surprising prediction.
