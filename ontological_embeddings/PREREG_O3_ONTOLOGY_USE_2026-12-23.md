# PRE-REGISTRATION — O3: does a trained model represent the ontology, and does it use it?

> **Status: PRE-REGISTERED 2026-12-23 (gate 1), locally committed; not yet pushed.** The claim
> is EXPLORATORY until all eight gates of [`RESEARCH_STANDARD.md`](../RESEARCH_STANDARD.md) pass.
> Mike chooses when to push this commit; the push gives the lock an outside timestamp. No scored
> run may start before this commit exists. A change to a pass mark, the decision rule or a
> design value after this commit is a new pre-registration, and both get reported.
> Queue item: AR-012 in the local `.swarm/queue.md` (not published).
> Source: [handoff 2026-11-28](../PLAN_SHORTCUT_ONTOLOGY_FAITHFULNESS_2026-11-28.md).
> First draft 2026-11-29. Rewritten 2026-12-18 by Claude Code into the form of the locked A4
> file, with a full design, the two prompt lists, the science code and its tests.
> This file replaces `PREREG_DRAFT_O3_ONTOLOGY_USE_2026-11-29.md` (renamed in the lock commit).
>
> **Mike, 2026-12-23 12:12 UTC (Telegram):** design choices and pass marks confirmed as proposed,
> with two decisions: (i) the class-mean subspace is primary; (ii) the experiment also tests the
> other candidate subspaces, and the result file interprets each one (see design choice 3).
> Compute: Mac CPU on the pinned environment, run by Claude Code or Mike (option (a)). Mike's
> words, as quoted by Kolmogorov's session log: "O3 yes, class-mean, (a). Delegation yes".
> Kolmogorov recorded the decisions in commit `2fba47e`. On 2026-12-23 the author applied
> design choice 3 to the code and tests, ran the pilot on the pin, and made this lock commit.

## Lock checklist

Claude Code (the author) renamed this file and committed it with the script and its tests on
2026-12-23, before any scored run. The script refuses `--scored` unless a file named
`PREREG_O3_ONTOLOGY_USE_<date>.md` exists.

- [x] Prior-art search done 2026-12-18. Results in "Prior art".
- [x] "Requires the ontology" and "surface statistics" prompt lists written (rules below; code
      `build_prompts` in `o3_ontology_use.py`).
- [x] Science code written and unit-tested on synthetic data (see "Code test").
- [x] Mike confirms the design choices in "Design choices" (2026-12-23, with the subspace
      change in choice 3).
- [x] Mike sets the pass marks: the proposals are final (2026-12-23). The USED / NOT USED marks
      apply to the class-mean subspace.
- [x] Seeds fixed and listed: scored 21000-21009, pilot 21900-21901 (confirmed 2026-12-23).
- [x] Pilot run on the pilot seeds 21900-21901 (training metrics only) on the pinned
      environment, 2026-12-23. Both seeds pass admission. See "Pilot". (An earlier sandbox pilot
      on 2026-12-22, Linux aarch64, torch 2.14.1+cpu, Python 3.11, not the pin, gave S1 = S2 =
      1.0 on both seeds, 1025 s per run. It was a smoke check only.)
- [x] Code path and SHA-256 recorded: `ontological_embeddings/o3_ontology_use.py`, SHA-256
      `d9e370d2cf40c4986804619c76464990362697f3ae8cba14fe84ddace4b10d2e`.
- [x] Design choice 3 (class mean primary; probe and top-PC reported, each with its own nulls)
      applied to the code and the tests by the author, 2026-12-23.
- [x] Compute target and environment pin: Mac CPU, `requirements_A.lock`, Python 3.12
      (confirmed 2026-12-23). The clean copy (gate 5) uses the same pin.
- [x] Author named: Claude Code (design and science code).
- [x] Independent checker for gates 3-5 named, not the author: Kolmogorov. To keep the check
      independent, Kolmogorov does not edit the science code; the author makes the choice-3
      change.
- [ ] Decision rule copied into the claim card section of the result file. (Done at result time.)
- [x] This file renamed and committed, with the script and its tests, before any scored run
      (2026-12-23).

## The experiment in plain words

We build a small made-up world. It has 12 kinds of thing ("types") and 6 kinds of link
("relations"). Each type allows 3 relations, and each relation from a type leads to one other
type. This map of types and links is the ontology. Each type has 20 named things ("entities").
We train a small transformer on random walks through the world, such as
"entity 17, relation 2, entity 140, relation 5, entity 33". The model never sees a type name. It
sees only entity names and relation names. To predict well, the model must work out the type of
each entity from the walks, and learn which relations and which next types each type allows.

Then we ask three questions.

1. **Present.** Can a simple linear read-out find an entity's type in the model's internal
   state? We test the read-out on entities that it was not trained on, and we compare it with the
   same read-out trained on random type labels.
2. **Used.** If we copy only the type part of the internal state from one entity into the
   model's run on another entity, does the model's answer change to what the copied type allows?
3. **Used where it must be.** We write two lists of questions in advance. On the first list the
   model cannot answer from memorized word sequences; it must use the type. On the second list
   memorized sequences are enough. We check where the type is used.

**Why we run it.** The ontology thread claimed that a model's attention "contains" an ontology.
On 2026-10-23 and 2026-10-27 four results of the thread were withdrawn (see `ISSUES.md`). Each
withdrawn test either imposed the ontology on the model (a mask) or measured a number that could
not depend on it. Mike remembers an earlier finding that ontologies were "identifiable in
attention weights but not triggered". No file in this repo tests that. O3 tests it with a model
that is not forced to use the ontology, and it separates "the information is in the model" from
"the model uses the information". Either answer is useful: "present and used" supports the core
claim of the thread on a clean case, and "present, not used" is the remembered finding with
evidence.

**What it follows.** Hewitt & Liang 2019 (control tasks for probes) and Geiger et al. 2021-2024
(interchange interventions). The earlier experiment in `MikeHLee/structure_of_clear_thinking` is
summarized under "Earlier work in our own repos".

## Earlier work in our own repos

**The "identifiable but not triggered" experiment.** It exists. It is in the GitHub repo
`MikeHLee/structure_of_clear_thinking`, on `main`, in commits `94c9428` (2026-07-29) and
`319c7da` (2026-07-30). Scripts: `Percepta_Transformer_VM/experiment_attention_probe.py` and
`experiment_probe_causal.py`. Results: `results/attention_probe.json`, `results/qk_causal.json`,
`results/qk_region.json`. Read on 2026-12-18; not copied.

- Model and data: Qwen2.5-1.5B (pretrained), the WrittenWork ontology (18 types, 44 rules),
  30 stimuli of each kind, seed 42, one run.
- Measure: for each of the 336 attention heads, the AUC with which attention ranks
  "direct rule" type pairs above "unreachable" pairs, on random type sequences.
- Result: top heads reached AUC 0.70-0.74 (mean over heads 0.55) before and after a
  rule-following fine-tune, with a mean change below 0.02. Removing the top 8 such heads left
  rule-following at 99%, the same as removing 8 random heads (99-100%). On a merged graph, one
  head reached AUC 0.90 on held-out edges before any fine-tune.
- What it shows: some heads carry a weak ontology signal, and that signal is not needed for the
  fine-tuned behaviour.
- Limits, for O3's design: one seed and 30 stimuli; the top AUC is the maximum over 336 heads,
  with no correction and no control task, so values near 0.7 can come from chance alone;
  rule-following was at its ceiling (100%) before ablation, so the ablation could hardly show a
  drop; and only attention patterns were probed, not the residual stream.

O3 fixes each limit: ten seeds, a control task, a held-out-entity probe, a residual-stream
intervention with nulls, and a prompt list where the behaviour is not at ceiling by
construction.

**The TLTS 66.7% mask audit.** `tlts_compilation/AUDIT_2026-10-21.md` says it was not re-run
because it needs pydantic. The `.venv` still has no pydantic. A re-run is not needed to read it.
The audit window has 36 (query, key) pairs: 6 self, 6 direct-edge and 24 reachable-only, and the
mask admits all 36. Random-init attention is close to uniform over admitted keys, so the mass on
each class is close to its pair count: 24 / 36 = 66.7%, 6 / 36 = 16.7%. The reported values
(66.7%, 16.9%, 16.4%) match these counts. So the 66.7% follows by construction from the mask's
pair counts. It says that the reachability mask admits many pairs. It says nothing about a
learned ontology. Design choice 8 (confirmed): close the item without a re-run; the note goes into
the TLTS audit file in a separate change, because that file is outside this experiment's folder.

## Design

**The world (per seed).** K = 12 types, R = 6 relations, 3 relations per type, 20 entities per
type (240 entities). Every relation is used by 6 source types with at least 3 different target
types, so a relation alone does not fix the next type. The type graph is strongly connected and
every type is a target. Entity token ids are a random permutation, so an id does not show the
type. Vocabulary: PAD, BOS, 6 relations, 240 entities.

**Held-out parts (per seed).**

- End-only entities: 2 per type (24). In training they appear only as the last token of a walk.
- Held-out pairs: for each other entity, each allowed relation is held out with probability 0.25
  (at least one is kept). A held-out pair (e, r) never appears in training. Every (type,
  relation) edge stays visible through at least 5 entities.

**Training data.** 100,000 walks of 2 to 5 hops: `BOS e0 r1 e1 ... rk ek`. Each step picks an
allowed relation that is not held out for that entity, then a random entity of the target type.

**The prompt lists (written by rule before any run).** For held-out pairs, three prompts per
pair, with prefix walks of 0, 1 and 2 hops that end at the key entity.

| List | Prompt ends with | Rule | Correct answer | What can answer it |
|---|---|---|---|---|
| R1, requires the ontology | `... e r` | (e, r) never in training | any entity of type tgt(type(e), r) | type(e) and the ontology edge; r alone is ambiguous |
| R2, requires the ontology | `... e` | e is end-only, never followed in training | any relation allowed for type(e) | type(e) |
| S1, surface statistics | `... e* r` | (e*, r) seen ≥ 5 times in training; e* has the same type as the R1 entity, same r, same prefix length | as R1 | the token trigram table |
| S2, surface statistics | `... e*` | e* followed by a relation ≥ 5 times; same type as the R2 entity | as R2 | the token bigram table |

R1 and S1 are matched one to one on type, relation and position, so they differ only in whether
the token sequence was seen. With the code's test settings, the lists hold about 480 R1, 480 S1,
72 R2 and 72 S2 prompts per seed. The unit tests check each rule (held-out pairs never in
training, key entity at the stated position, surface baseline exactly 1.0 on S1 and S2).

**Model and training.** Decoder-only transformer, 3 layers, width 128, 4 heads, MLP 512, pre-LN,
learned positions, tied input and output vectors, no attention mask other than causal. AdamW,
learning rate 1e-3, weight decay 0.01, batch 256, 6,000 steps, next-token cross-entropy on all
positions. Tied vectors are needed for R2: an end-only entity's input vector is trained only
through its output role.

### Measurements

**Present (probe).** Residual stream at every entity position, at every layer (0 = embedding,
1-3 = after each block), from 4,000 fresh walks. Multinomial logistic regression (C = 1,
standardized inputs).

- Held-out-entity form (primary): train on half the entities of each type, test on the other
  half. Control: the same probe on a random entity-to-type map with the same type sizes (Hewitt &
  Liang 2019). Because test entities are new to the probe, the control is at chance unless
  something is wrong. Selectivity = real accuracy − control accuracy.
- Same-entity form (reported): split by walk; entities appear in both halves (the classic
  control-task setting).
- **Primary layer** = the layer with the highest held-out-entity selectivity (earliest on ties).

**Used (interchange intervention on R1).** Base prompt `... e_b r` from R1, kept only if the
model answers it correctly without a patch. Source prompt `... e_s r` with the same relation and
prefix length, and tgt(type(e_s), r) ≠ tgt(type(e_b), r). At the primary layer and the key
entity's position, replace the base residual h_b by h_b + P(h_s − h_b). P projects onto a
type subspace of rank 11 (K − 1). Three subspaces are computed from the same probe walks and the
same probe-training entities, at each layer:

- **class mean (primary):** the span of the centered mean residual of each type. Only this
  subspace enters the decision (U), the validity checks, the positive control and the gate 6
  illusion flag;
- probe (reported only): the span of the logistic probe's centered class directions;
- top PC (reported only): the top 11 principal components of all entity-position residuals at
  that layer (unsupervised).

For each subspace, on R1 and on S1, at every layer (the primary layer's value is the scored one):

- IIA (interchange intervention accuracy) = the fraction of patched bases whose answer is an
  entity of type tgt(type(e_s), r);
- its own random-subspace null: a random subspace of the same rank (10 draws);
- its own same-type null: a source entity of type(e_b), along the same subspace (the answer
  type must not change);
- its complement (everything except P), reported.

All subspaces at one layer use the same kept bases and the same sources, so their IIA values are
paired. The full residual patch at that position is one shared reference value.

**Behaviour.** Accuracy on R1, S1 (answer type) and R2, S2 (allowed relation).

### Statistics, pass marks and decision rule

Ten scored seeds. Each statistic is the mean over seeds, with a 95% bootstrap interval (10,000
seed resamples, percentile method, seed 12345).

| # | Statistic | Pass mark (final, 2026-12-23) |
|---|---|---|
| P | Held-out-entity probe selectivity at the primary layer | PRESENT if mean ≥ 20 points and lower end ≥ 10 points |
| U | IIA on R1, class-mean type subspace (primary) | USED if mean ≥ 0.70 and lower end ≥ 0.60; NOT USED if mean ≤ 0.30 and upper end ≤ 0.40 |

Validity checks (all must hold, else NOT SCORABLE; final, 2026-12-23; the nulls and the
positive-control IIA use the primary class-mean subspace):

| Check | Rule |
|---|---|
| Admission | Every main seed reaches S1 accuracy ≥ 0.95 |
| Enough bases | Every main seed keeps ≥ 50 R1 bases |
| Random-subspace null | Mean IIA ≤ 0.10 |
| Same-type null | Mean answer-type change ≤ 0.10 |
| Positive control | Every seed: probe held-out accuracy ≥ 0.90; mean IIA on R1 ≥ 0.80 |
| Negative control | Mean selectivity < 5 points |

| Condition | Outcome |
|---|---|
| A validity check fails | **NOT SCORABLE** |
| P fails | **NOT SHOWN PRESENT** |
| P passes, U passes | **PRESENT AND USED** |
| P passes, U at or below the "not used" mark | **PRESENT, NOT USED** |
| P passes, U between the marks | **PRESENT, USE UNRESOLVED** |

Reported only: R1 behaviour accuracy minus each baseline; IIA on R1 minus IIA on S1 ("used where
it must be"); same-entity selectivity; IIA by layer; full and complement patches; and the probe
and top-PC subspaces, each with its IIA, its own nulls and its own illusion flag, on R1 and S1,
at the primary layer and by layer. No reported value changes the decision label (a unit test
checks this).

### Arms

| Arm | What changes | Role |
|---|---|---|
| main | nothing | the test |
| neg_control | each walk passes its entity ids through a fresh random permutation, so an entity has no stable type | gate 3 negative control |
| pos_control | entity vectors frozen to a type vector plus 10% noise, so the type is planted and the model has nothing else | gate 3 positive control |
| untrained | main data, random weights, no training | probe baseline |

40 runs in total (4 arms × 10 seeds). All arms use the same prompt lists for a seed.

### Gates

| Gate | Check | Pass rule |
|---|---|---|
| 2, score dependence | IIA depends on (a) which bases are kept (only correct ones), (b) the rank of P (11 of 128 dimensions), (c) the residuals and labels that define P (class means of the probe-training entities). The reported probe and top-PC subspaces show how much IIA depends on the choice of P. Record the kept fraction; report the random-subspace null at the same rank; report IIA by layer. Selectivity depends on the entity split; report the same-entity form too | Reported; a kept fraction below 0.5 is an audit trigger |
| 3, negative control | neg_control arm | Mean selectivity < 5 points |
| 3, positive control | pos_control arm | Probe ≥ 0.90 every seed, mean IIA on R1 ≥ 0.80 |
| 3, scramble | Random subspace and same-type source | As in the validity table |
| 4, dumbest baseline | (a) token n-gram tables, backing off to the relation marginal; (b) distributional neighbours: each entity's counts of the relations before and after it, the 10 nearest entities vote (the "path statistics" point of Wang et al. 2024); (c) the type-oracle table (1.0 by construction); (d) the probe on the untrained model | Report model minus (a) and (b) per list. If (b) is ≥ 0.95 on R1, the R1 list does not need a learned type and the "used" result must say so |
| 5, clean copy | Re-run all 40 runs from a fresh checkout of the lock commit, same environment pin, Mac CPU | Every per-seed statistic within 0.5 points; every decision label the same (CPU runs are expected to be bit-identical, as in A and A2) |
| 6, anomaly | Class-mean subspace IIA more than 5 points above the full patch (possible subspace illusion, Makelov et al. 2024); R1 accuracy above S1 accuracy; primary layer 0 in any seed; kept fraction below 0.5 | Audit before interpretation |

**By construction.** The positive control is used by construction. On R1 a correct answer needs
type(e), since the pair was never seen, so a model that answers R1 well must hold type
information somewhere; what is discovered is whether that information sits in a linear
subspace defined by the type means, and whether the model's output follows it. The control task is at chance
on held-out entities by construction, so the held-out selectivity is close to "accuracy minus
1/12".

**What O3 cannot show.** One synthetic world shape, one small architecture, one optimizer. A
clean "used" result here does not show that a pretrained LM uses an ontology on real text. The
class-mean subspace can differ from the subspace the model actually uses; a low IIA with a high
full-patch IIA means "these directions are the wrong ones", not "the type is not used". The two
reported subspaces are there to show this case.

## Design choices (confirmed by Mike 2026-12-23)

1. World size: 12 types, 6 relations, 3 relations per type, 20 entities per type, 2 end-only
   entities per type, held-out probability 0.25, walks of 2-5 hops, 100,000 training walks.
2. Model: 3 layers, width 128, 4 heads, tied vectors, 6,000 steps (values above).
3. Primary probe: held-out-entity form, primary layer chosen by selectivity. Primary IIA: R1
   with the class-mean subspace. (The 2026-12-18 draft proposed the probe subspace as primary,
   with the class-mean subspace as an option, because the class-mean subspace caught more of the
   planted type in the positive control; see "Code test".)
   **Decision (Mike, 2026-12-23):** the class-mean subspace is primary; the decision rule (U),
   the random-subspace and same-type nulls and the positive-control IIA all use it. Mike also
   asked that the experiment test the other subspaces and that the writeup interpret each.
   Reported only, each on R1 and S1, at the primary layer and by layer, each with its own
   random-subspace null at the same rank and its own same-type null:
   (a) the probe subspace (span of the centered logistic-probe class directions; the
   draft's original primary);
   (b) the top principal components of the entity-position residuals at that layer, at the
   same rank (11): an unsupervised subspace that asks whether type sits in the directions of
   most variance;
   (c) the full patch and the complement (already in the draft) as upper and lower references.
   Interpretation, written in the result file for each subspace: high IIA with class-mean but
   not probe means the probe directions are a poor basis for what the model reads (the
   positive control shows this, see "Code test"); high IIA with the top-PC subspace means
   type is among the dominant directions; a subspace IIA above the full patch is the illusion
   flag (gate 6) for that subspace. No result of (a) or (b) changes the decision label.
   Code change made by the author (Claude Code) on 2026-12-23, with unit tests (see "Code
   test"). (Not in this lock: a subspace learned with distributed alignment search, Geiger et
   al. 2024. This adds a trained component and an illusion risk; proposed as a later
   arm, not in the lock.)
4. The pass marks and validity checks in the two tables above.
5. Drop the attention-pattern probe from the primary analysis. The July experiment already
   probed attention patterns, and the residual stream is where an intervention can act. The
   per-head AUC can be added as a reported-only measure if Mike wants the direct comparison.
6. Drop the optional pretrained-LM arm from this pre-registration. Propose it as a later item
   (O3b) that re-runs the July design with the O3 controls.
7. The IIT extension (training with interchange intervention training, Geiger et al. 2022) is a
   later item, not part of this lock.
8. Close the TLTS 66.7% item with the by-construction reading above, without a re-run.
9. Compute: Mac CPU with the repo `.venv` and `requirements_A.lock`, no Modal. Seeds 21000-21009
   (scored) and 21900-21901 (pilot).

## Compute

Platform: the Mac of the lock (macOS 15.6.1, Apple arm64, 14 cores), repo `.venv` on the pin,
one torch thread per process (`OMP_NUM_THREADS=1`). No GPU and no paid compute.

- Measured: a main-arm training of 6,000 steps takes 481-488 s with two processes in parallel
  (pilot), and 438 s alone (code test). A full positive-control run (training, probes at four
  layers, interchange for three subspaces at four layers on R1 and S1, with nulls) took 406 s
  alone. The probe and interchange part is about 1 minute per run.
- Expected scored wall time per seed (four arms in one process): main about 9 minutes, positive
  control about 9, negative control about 8, untrained about 1, so about 27 minutes.
- Expected scored wall time for the 40 runs: about 4.5 hours in one process; about 1-1.5 hours
  with `--workers 5` (five processes). The process pool does not start inside the Claude
  sandbox, so the scored run is started outside it (Mike's terminal, or Claude Code with the
  sandbox off for that one command). Gate 5 needs the same time again.
- Command (after the lock commit, from a clean checkout of it):
  `OMP_NUM_THREADS=1 .venv/bin/python ontological_embeddings/o3_ontology_use.py --scored --workers 5`
  Output: `ontological_embeddings/results/O3_ontology_use_scored.json`, which records the
  script SHA-256 and the SHA-256 of `requirements_A.lock`. The result is valid only if both
  hashes equal the hashes in this file; gate 5 and the independent check compare them.

## Pilot

Run on 2026-12-23, 12:52-13:01 UTC, by Claude Code, on the pinned environment (Python 3.12.4,
torch 2.15.0, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1; the `.venv` matched every line of
`requirements_A.lock`, SHA-256 `eedf5a30…84fb8b`), script SHA-256 `d9e370d2…4b10d2e`. Command, one
process per seed in parallel:
`.venv/bin/python ontological_embeddings/o3_ontology_use.py --pilot --seed <seed> --workers 1`.
Main arm only; training metrics only (no R-list, probe or interchange value is computed in pilot
mode). Merged output: `ontological_embeddings/results/O3_pilot.json`.

| Seed | Wall time | Final loss | S1 accuracy | S2 accuracy | Held-out pairs | R1 / S1 / R2 / S2 prompts |
|---|---|---|---|---|---|---|
| 21900 | 481.4 s | 2.292 | 1.0 | 1.0 | 172 | 516 / 516 / 72 / 72 |
| 21901 | 487.8 s | 2.282 | 1.0 | 1.0 | 177 | 531 / 531 / 72 / 72 |

Both seeds pass the admission check (S1 ≥ 0.95). No design value changed after the pilot.

## Code test

`ontological_embeddings/o3_ontology_use.py` and `ontological_embeddings/test_o3_ontology_use.py`.
Run: `.venv/bin/python -m unittest discover -s ontological_embeddings -p "test_o3_*.py"`.

- 20 unit tests pass (2026-12-23, repo `.venv` on the pin). They check the world rules, the
  prompt-list rules, the surface baseline (1.0 on S1 and S2, below 0.6 on R1), the
  distributional baseline, a planted linear type (probe ≥ 0.95, control near chance), the patch
  mechanics, the rank of each subspace (11, also with float32 inputs), an end-to-end interchange
  on a hand-built model that reads the type from a planted subspace (planted subspace IIA
  ≥ 0.95 with its own nulls below 0.5 and 0.05; a random "probe" subspace below 0.5), and the
  scorer: the label follows the class-mean subspace, its random-subspace null can make the run
  NOT SCORABLE, and no change to the reported subspaces (IIA 0, 0.5 or 1; nulls 0 or 0.9) changes
  the label.
- `--smoke` (tiny model, 40 steps, seed 21990) runs all four arms and the scorer without a crash.
- Defect found and fixed on 2026-12-23 by the smoke run: with float32 residuals, the centered
  class means could give a basis of rank 12, not 11, because a rounding residue passed the rank
  threshold. `type_subspace` now caps the rank at K − 1, and a unit test checks this.
- Code-test seed 21995 (not a scored or pilot seed), full configuration, 2026-12-18. Main arm,
  training metrics only: 438 s, final loss 2.28, S1 and S2 accuracy 1.0. No R-list, probe or
  interchange value of the main arm was computed. Prompt counts: 513 R1, 513 S1, 72 R2, 72 S2.
- Same seed, positive control, with the final code (2026-12-23, 406 s): R1 accuracy 1.0;
  held-out probe accuracy 1.0 at layer 0 and 0.89-0.95 at layers 1-3 (control 0.05-0.07; chance
  0.083); primary layer 0. Interchange on R1 (513 of 513 bases kept), full patch 0.998:

  | Subspace | IIA R1 | IIA S1 | Random null R1 | Same-type null R1 | Complement R1 |
  |---|---|---|---|---|---|
  | class mean (primary) | 0.955 | 0.961 | 0.010 | 0.000 | 0.000 |
  | top PC (reported) | 0.899 | 0.875 | 0.005 | 0.000 | 0.053 |
  | probe (reported) | 0.827 | 0.825 | 0.007 | 0.000 | 0.051 |

  The probe-subspace values equal those of the 2026-12-18 run on the same seed, so the CPU run
  is deterministic across these code versions for the unchanged parts.

## Prior art

Search done 2026-12-18 (web search; each entry checked against its arXiv, proceedings or DOI
record; "abstract" means only the abstract was read). No paper found that does the full O3
design: a from-scratch transformer on typed knowledge-graph walks, a latent-type probe with a
control task on held-out entities, a type-subspace interchange with nulls, and a split between
prompts that need the ontology and prompts that do not.

Closest work (to cite):

- Sharma, Dawes & Raval 2026, *Dissociating Decodability and Causal Use in Bracket-Sequence
  Transformers*, arXiv 2604.22128 (abstract): the same "decodable versus used" question on Dyck
  languages; decodable stack variables, small effect of subspace ablation.
- Lepori, Linzen, Yuan & Filippova 2026, *Language Models Struggle to Use Representations
  Learned In-Context*, arXiv 2602.04212 (abstract): graph structure decodable but not used.
- Zhang, Meroño-Peñuela & Simperl 2026, *Can LLMs Faithfully Solve Ontology Engineering Tasks?
  A Mechanistic Interpretability Study*, arXiv 2610.38326 (abstract): interchange interventions
  on entity typing and subsumption in pretrained LLMs.
- Wang et al., ICML 2024, arXiv 2402.03268 (abstract): small LMs pre-trained on knowledge-graph
  random walks behave like aggregated path statistics. Source of baseline (b).
- Shai et al. 2024, arXiv 2405.15943 (abstract): transformers trained from scratch on hidden
  Markov data hold the latent belief state linearly. Predicts that the type is decodable.
- Butkus & Kriegeskorte, NeurIPS 2025 (title and abstract): from-scratch GPT on structural causal
  models; decode the latent structure, then edit it with predicted effects.
- Mittal et al. 2024, arXiv 2405.19162 (abstract): from-scratch models with task latents, linear
  decoding plus interchange intervention accuracy.
- Sobotka et al. 2026, arXiv 2610.15836 (abstract): a synthetic latent taxonomy injected into
  continued pre-training; the taxonomy is recoverable from entity representations.

Method sources:

- Hewitt & Liang, EMNLP 2019, arXiv 1909.03368: control tasks and selectivity.
- Geiger, Lu, Icard & Potts, NeurIPS 2021, arXiv 2106.02997: interchange interventions.
- Geiger et al., ICML 2022, arXiv 2112.00826: interchange intervention training.
- Geiger, Wu, Potts, Icard & Goodman, CLeaR 2024, arXiv 2303.02536: distributed alignment search.
- Makelov, Lange, Geiger & Nanda, ICLR 2024, arXiv 2311.17030: subspace patching can activate a
  dormant path (the "interpretability illusion"); reply by Wu et al., arXiv 2401.12631. O3's
  guards: a subspace defined by type means (not optimized for the interchange), the random-subspace null, the full-patch
  comparison and the gate 6 flag.
- Ravichander, Belinkov & Hovy, EACL 2021, arXiv 2005.00719; Elazar et al., TACL, arXiv
  2006.00995 (amnesic probing); Lasri et al., ACL 2022, arXiv 2204.08831 (usage-based probing:
  the same logic as the R lists); Canby et al. 2025, arXiv 2408.15510 (reliability of causal
  probing interventions).
- Lindner et al., NeurIPS 2023, arXiv 2301.05062 (Tracr): an alternative positive control.

Also relevant: Li et al., ICLR 2023 (Othello world model); Nanda, Lee & Wattenberg 2023;
Allen-Zhu & Li, Physics of Language Models parts 1, 3.1 and 3.2; Wang et al., NeurIPS 2024
(grokked transformers as implicit reasoners); Park et al., ICLR 2025 (in-context graph
representations); Vafa et al. 2024 (world-model metrics).

Not confirmed (seen in search results only): an ICLR 2026 blog post that explains in-context
graph geometry by induction circuits (a possible confound for any probe); "How Transformers
Represent Hierarchies" (ICML 2026 poster).

## Run record

- Author (design and science code): Claude Code
- Independent checker for gates 3-5: Kolmogorov
- Code path: `ontological_embeddings/o3_ontology_use.py`; tests
  `ontological_embeddings/test_o3_ontology_use.py`
- Commands: `--smoke`, `--pilot` (training metrics only), `--scored` (refused before the lock);
  `--seed <n>` runs one seed of the chosen mode as its own process
- Script SHA-256 at the lock: `d9e370d2cf40c4986804619c76464990362697f3ae8cba14fe84ddace4b10d2e`
- Pilot output: `ontological_embeddings/results/O3_pilot.json`
- Output: `ontological_embeddings/results/O3_ontology_use_scored.json`
- Seeds: scored 21000-21009; pilot 21900, 21901; smoke 21990; unit tests 21995;
  bootstrap 12345; derived seeds = run seed + 1 (data), + 2 (prompts), + 3 (positive-control
  vectors), + 4 (training batches), + 5 (probe), + 6 + layer (interchange at that layer)
- Environment pin: `shortcut_reliance/requirements_A.lock` (torch 2.15.0, numpy
  2.5.5, scipy 1.18.1, scikit-learn 1.9.1), Python 3.12
