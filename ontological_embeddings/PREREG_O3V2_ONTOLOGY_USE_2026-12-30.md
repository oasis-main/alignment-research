# PRE-REGISTRATION — O3 version 2: does the model's answer depend on the type part of an entity's vector?

> **Status: PRE-REGISTERED 2026-12-30 (gate 1).** The claim is EXPLORATORY until all eight gates of
> [`RESEARCH_STANDARD.md`](../RESEARCH_STANDARD.md) pass. No scored run may start before this file is
> committed. The script refuses `--scored` unless this file contains the hash of every code file. A
> later change to a pass mark, the decision rule or a design value is a new pre-registration, and
> both get reported.
> Queue item: AR-012. Author of the design and the code: Claude Code.
> Mike asked for version 2 on 2026-12-30, after the version 1 result, and
> confirmed this design the same day, after the pilot.

## Why there is a version 2

[Version 1](PREREG_O3_ONTOLOGY_USE_2026-12-23.md) scored **NOT SCORABLE** on 2026-12-23
([result](RESULTS_O3_ONTOLOGY_USE_2026-12-23.md)). Its two controls failed, and a diagnostic traced
both failures to the design:

1. **Layer rule.** The scored layer was the layer with the best probe selectivity. The probe is
   near its ceiling at every layer, so small differences chose the layer. In four of ten
   positive-control runs it chose a layer after the entity had passed its type to the next token.
   A patch there cannot change the answer.
2. **Leak in the negative control.** The control shuffles entity names in each walk, but the
   relations still follow the ontology. At layers 1-3 the state at an entity position includes the
   earlier relations, and they show the type.

Two changes remove the faults.

- **The scored layer is fixed at layer 0**, the token vector plus the position vector. The patch
  acts before any block has read the state.
- **The probe and the class means use only the first entity of each walk (position 1).** Layer 0
  alone is not enough. Later entities follow the ontology, so some types are more common at some
  positions. On the version 1 seeds, a classifier that sees only the position reaches a selectivity
  of 7.7 points on average (3.8 to 10.3), which is above the 5-point mark of the negative control.
  At position 1 the types are close to uniform and no relation comes before, so neither the walk nor
  the position shows the type. The same classifier reaches 1.6 points there. The design review
  found this channel, and the author measured it again before the change.

## The experiment in plain words

The world, the model and the training are those of version 1. A small transformer reads walks
through a made-up world with 12 types of thing, 6 kinds of link and 240 named things. It never
sees a type. Each name has a vector of 128 numbers that the model learns.

We ask two questions about those vectors.

1. **Present.** Can a simple linear read-out find the type of a thing from its vector, for things
   that the read-out never saw?
2. **Used.** The type accounts for 11 of the 128 directions. If we copy only those 11 directions
   from one name to another, does the model's answer change to what the copied type allows? And if
   we copy the other 117 directions, does the answer stay the same?

The patch itself is applied at the position of the key entity in each prompt, as in version 1.

The second question has a real alternative. The model could tell names apart by the other 117
directions, or hold the type in a form that the 11 directions of the type averages miss.

## What changes from version 1, and what does not

| Item | Version 1 | Version 2 |
|---|---|---|
| Scored layer | Highest probe selectivity | **Layer 0, fixed** |
| Entities for the probe and the class means | Every entity position | **Position 1 only** |
| Scored seeds | 21000-21009 | **22000, 22100, ..., 22900** |
| Pilot seeds | 21900, 21901 | **23200, 23300** |
| Pilot arms | Main only, training metrics | **All four arms. Main: training metrics only. The other arms: every metric** |
| Lock condition | Admission on the pilot | **Admission and both controls on the pilot** |
| Reported only | As listed there | **Adds five measures, below** |
| World, model, training, prompt lists | | Same code |
| Probe method, subspace method, interchange, nulls | | Same code |
| Pass marks, validity marks, decision rule, bootstrap | | Same code, same values |

The seeds are 100 apart because each run derives other seeds from its own (run seed + 1 to + 9, and
+ 50 to + 53). In version 1 the derived seeds of neighbouring runs coincided. The coincidences linked
different parts of different runs, and no effect of them is known. The new spacing removes them.

## Statistics, pass marks and decision rule

Ten scored seeds, four arms, 40 runs. Each statistic is the mean over seeds with a 95% bootstrap
interval (10,000 seed resamples, percentile method, seed 12345). All values are at layer 0.

| # | Statistic | Pass mark |
|---|---|---|
| P | Held-out-entity probe selectivity (real type labels minus random labels) | PRESENT if mean ≥ 20 points and lower end ≥ 10 points |
| U | Interchange intervention accuracy (IIA) on R1, class-mean subspace (rank 11) | USED if mean ≥ 0.70 and lower end ≥ 0.60; NOT USED if mean ≤ 0.30 and upper end ≤ 0.40 |

| Validity check | Rule |
|---|---|
| Admission | Every main seed: S1 accuracy ≥ 0.95 |
| Enough bases | Every main seed keeps ≥ 50 R1 bases |
| Random-subspace null | Mean IIA ≤ 0.10 |
| Same-type null | Mean answer-type change ≤ 0.10 |
| Positive control | Every seed: probe accuracy ≥ 0.90; mean IIA on R1 ≥ 0.80 |
| Negative control | Mean selectivity < 5 points |

| Condition | Outcome |
|---|---|
| A validity check fails | **NOT SCORABLE** |
| P fails | **NOT SHOWN PRESENT** |
| P passes, U passes | **PRESENT AND USED** |
| P passes, U at or below the "not used" mark | **PRESENT, NOT USED** |
| P passes, U between the marks | **PRESENT, USE UNRESOLVED** |

**Reported only. None of these changes the label:**

- the probe subspace and the top-principal-component subspace, each with its own nulls, and all
  three subspaces at layers 1-3;
- the complement of each subspace;
- IIA on S1, and behaviour accuracy minus each baseline;
- **new:** the full patch at the entity position and at the last position, at every layer. This
  shows where the type information moves;
- **new:** probe accuracy by the number of earlier relations, at every layer, next to a filter that
  sees only the relations. This shows how much of a later-layer probe value comes from the walk;
- **new:** the selectivity of a classifier that sees only the position, at all positions and at
  position 1;
- **new:** class-mean IIA on R1 by prefix length (0, 1 or 2 hops). With a prefix, the earlier
  relations still point to the base type. The value shows how the model weighs the token against the
  walk;
- **new:** the kind of token that the model answers on R2 (allowed relation, other relation,
  entity, padding).

The result file interprets each subspace, as Mike asked on 2026-12-23.

## What we already know, and what is true by construction

- **The version 1 seeds show the pattern.** At layer 0, their class-mean IIA was 0.965 [0.941,
  0.982] and their selectivity was 93 points. The author saw these values before this design. The
  expected outcome is therefore PRESENT AND USED. Version 2 is a confirmation on new seeds with a
  fixed rule, not a surprising prediction, and the result file must say so.
- **"Present" is close to guaranteed by the world.** What follows an entity depends almost only on
  its type, so a model that fits the walks must give entities of one type similar vectors. The
  shared input and output vectors make this stronger. Probe accuracy at layer 0 was 1.000 on all ten
  version 1 seeds. The untrained arm shows that the structure is learned, not that it is a surprise.
- **The positive control at layer 0 checks the code, not the method.** Its entity vectors are a
  type vector plus 10% noise, so the class-mean patch almost equals the full patch by construction.
  A failure would mean a code defect.
- **The full patch at layer 0 is a change of name.** It is near 1 whenever R1 accuracy is near 1.
  It is a reference value, not evidence.
- **A correct R1 answer needs type information from somewhere.** The pair was never seen. What is
  open is whether that information sits in the 11 directions of the type averages, and whether the
  other 117 directions matter.
- **R1 does not need a learned ontology.** In version 1, a vote of the ten entities with the most
  similar link counts scored 0.987 on R1. If this baseline is ≥ 0.95 again, any "used" statement
  must include this limit.

## What version 2 cannot show

- It says nothing about later layers. Version 1 shows that the information leaves the entity
  position after the first or second block.
- A low U with a high full patch means "not in these 11 directions", not "the type is not used".
- It covers one synthetic world shape, one small architecture and one optimizer. It does not show
  that a pretrained language model uses an ontology on real text.

## Gates

| Gate | Check | Pass rule |
|---|---|---|
| 2, score dependence | IIA depends on the kept bases, the rank of the subspace, and the entities that define it. The layer is fixed | Reported; a kept fraction below 0.5 is an audit trigger |
| 3, controls | Positive control, negative control, random-subspace null, same-type null | The validity table |
| 4, dumbest baseline | Token tables; distributional neighbours; the untrained model's probe at layer 0 | Reported; the 0.95 rule above |
| 5, clean copy | All 40 runs again from a fresh checkout of the lock commit, same pin, Mac CPU | Every per-seed statistic within 0.5 points; the same label |
| 6, anomaly | Class-mean IIA more than 5 points above the full patch; R1 accuracy above S1 accuracy; kept fraction below 0.5; R2 accuracy below the token-table baseline in any main seed | Audit before interpretation |
| 7, plain-language read | Mike | |
| 8, independent check | Kolmogorov (does not edit the science code) | |

The R2 trigger is new. In version 1, main seed 21009 had R2 accuracy 0.361 against a baseline of
0.5. The cause is not known, and R2 does not enter the label.

## Pilot rule (written before the pilot)

Pilot seeds 23200 and 23300, all four arms, 8 runs. The pilot never computes a probe, R-list or
interchange value for the main arm. **All of these must hold, or this file is not locked:**

- main: S1 accuracy ≥ 0.95 on both seeds;
- positive control: probe accuracy ≥ 0.90 on both seeds, and mean class-mean IIA on R1 ≥ 0.80;
- negative control: mean selectivity < 5 points.

If a check fails, the author finds the cause and changes the design. A new pilot then uses new pilot
seeds.

A first pilot (seeds 23000 and 23100) started on 2026-12-30 with the design before the position
change. The author stopped it when the design review reported the position channel, and read no value
from it. Those seeds are retired.

## Pilot result

Run on 2026-12-30 on the pinned environment, eight processes in parallel, 621 s. Output:
[`results/O3V2_pilot.json`](results/O3V2_pilot.json), SHA-256 `3afacbffee99c212ee2ad1aa12ad48c14be07a88f642518701958296f69dac25`.
**Every pilot check holds.** The file holds no probe, R-list or interchange value for the main arm.

| Check | Mark | Seed 23200 | Seed 23300 |
|---|---|---|---|
| Main, S1 accuracy | ≥ 0.95 | 1.000 | 1.000 |
| Positive control, probe accuracy | ≥ 0.90 | 1.000 | 1.000 |
| Positive control, class-mean IIA on R1 | mean ≥ 0.80 | 0.998 | 0.992 |
| Negative control, selectivity (points) | mean < 5 | -2.5 | -0.3 |

Reported values that bear on the two version 1 faults:

- Negative control, all four layers: selectivity is between -3.6 and 1.7 points. In version 1 it rose
  to 35 points at the selected layer. The position 1 rule removes the leak at the later layers too.
- Position-only classifier: 6.5 and 7.1 points at all positions, 2.4 and 0.4 points at position 1.
- Positive control, full patch at the entity position: 0.99 at layer 0, and 0.000 at layers 1-3.
- Positive control, other subspaces at layer 0: top principal components 0.998 and 0.992, probe
  directions 0.896 and 0.842.

No design value changed after this pilot.

## Code and compute

- [`o3v2_ontology_use.py`](o3v2_ontology_use.py) imports the locked version 1 script
  [`o3_ontology_use.py`](o3_ontology_use.py) without a change, and two measures from
  [`o3_check_failure_diagnostic.py`](o3_check_failure_diagnostic.py). Tests:
  [`test_o3v2_ontology_use.py`](test_o3v2_ontology_use.py), 14 tests, and the 20 version 1 tests. All
  34 pass on 2026-12-30.
- SHA-256 values at the lock:

| File | SHA-256 |
|---|---|
| `o3v2_ontology_use.py` | `c8491f892721b53b4de0c8341e8393f5015254f2120fcab7cdfb38c603e87f05` |
| `o3_ontology_use.py` | `d9e370d2cf40c4986804619c76464990362697f3ae8cba14fe84ddace4b10d2e` |
| `o3_check_failure_diagnostic.py` | `0d19b48543a9e83a19c1fbfeabf263e785bff19508d6116b62ca2677b0a03424` |
| `../shortcut_reliance/requirements_A.lock` | `eedf5a30b75b7e89271db3dae94219c04ef489a495cbe1c0a9e14926da84fb8b` |

- Mac CPU, repo `.venv`, one thread per process. No GPU and no paid compute. Version 1 took 62
  minutes for 40 runs with five processes; version 2 adds a few short measures per run.
- Command after the lock:
  `OMP_NUM_THREADS=1 .venv/bin/python ontological_embeddings/o3v2_ontology_use.py --scored --workers 5`

## Prior art

The search of 2026-12-18 in the [version 1 file](PREREG_O3_ONTOLOGY_USE_2026-12-23.md) applies. The
question and the methods are the same.

## Lock checklist

- [x] Mike confirms this design (layer 0, position 1, and marks unchanged), 2026-12-30.
- [x] Code written and unit-tested.
- [x] Pilot run; every pilot check holds (2026-12-30).
- [x] Code hashes added; file renamed and committed before any scored run.
- [x] Seeds fixed and listed. No other experiment in the repository uses them.
- [x] Independent checker named: Kolmogorov.
