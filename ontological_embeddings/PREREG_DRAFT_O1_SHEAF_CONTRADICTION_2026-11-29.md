# PRE-REGISTRATION DRAFT — O1: does a sheaf with learned restriction maps detect contradictions?

> **Status: DRAFT, NOT A PRE-REGISTRATION.** Gate 1 of
> [`RESEARCH_STANDARD.md`](../RESEARCH_STANDARD.md) is not passed. The claim is EXPLORATORY.
> Queue item: AR-014 in the local `.swarm/queue.md` (not published).
> Source: [handoff 2026-11-28](../PLAN_SHORTCUT_ONTOLOGY_FAITHFULNESS_2026-11-28.md).
> First draft 2026-11-29. Rewritten 2026-12-18 by Claude Code after a design check showed that
> the drafted data cannot test the method (see "Design check"). **One decision is open before the
> design can be fixed: the data source (see "Design choices", item 1).**

## Lock checklist

Claude Code (the author) renames this file to `PREREG_O1_SHEAF_CONTRADICTION_<date>.md` and
commits it with the script, on Mike's instruction, before any scored run. The script refuses
`--scored` until a file with that name exists.

- [x] Prior-art search done 2026-12-18. Results in "Prior art".
- [x] Design check of the drafted data done 2026-12-18 (see "Design check").
- [x] Sheaf code with learned restriction maps written and unit-tested on synthetic data.
- [ ] Mike chooses the data source (design choice 1).
- [ ] Mike confirms the other design choices and sets the pass marks.
- [ ] Seeds fixed and listed (proposal: scored 22000-22009, pilot 22900-22901).
- [ ] Code path and SHA-256 of `o1_sheaf_contradiction.py` recorded at the lock.
- [ ] Compute target and environment pin recorded (proposal: Mac CPU, `requirements_A.lock`).
- [ ] Author named: Claude Code. Independent checker for gates 3-5 named (proposal: Kolmogorov).
- [ ] Decision rule copied into the claim card section of the result file. (Done at result time.)

The old checklist item "held-out split of the 76 + 76 injections" is removed: the model is
trained on the base graph only and the AUC needs no threshold, so no injection is used for
fitting.

## The experiment in plain words

A knowledge graph is a list of facts such as "Paris, capital of, France". A sheaf gives each
thing a vector and gives each kind of link two small matrices (the "restriction maps"). A fact
fits well when the two matrices map the two vectors to nearly the same point. The misfit is the
fact's "energy". The idea is that a contradictory fact has a high energy, because no vectors can
make it fit with the rest of the graph.

We train the sheaf on a graph, then add two matched sets of new facts. Each harmless fact is a
true fact that the training graph does not state. Each conflicting fact has the same subject and
the same link, but a wrong object of the right kind. We check whether the energy ranks the
conflicting facts above the harmless ones, and whether it does so better than simple rules and
better than TransE.

**Why we run it.** On 2026-10-23 Kolmogorov showed that the thread's "H¹ conflict detector" had
no restriction maps. Its H¹ counted loops in the graph: 76 harmless edges raised it by 54 and 76
conflicts by 53, and the detector flagged 0 of 76 conflicts. `ISSUES.md` leaves one line open:
"a true cellular sheaf with restriction maps needs a new pre-registered test". O1 is that test.
Either result closes the line.

**What it follows.** Gebhart, Hansen & Schrater 2023 (knowledge sheaves). Their appendix shows
that TransE is the same sheaf with identity restriction maps. So the comparison with TransE asks
one exact question: do learned restriction maps add anything?

## Design check (2026-12-18): the drafted data cannot test the method

Script: `ontological_embeddings/checks/o1_lookup_baseline_check.py`; output
`o1_lookup_baseline_check.json`. Data: the first 500 Text2KG triples of `olog_training.jsonl`
(private `ai_research` repo, SHA-256 `b1e71875…b8a1`), the same base and generator as the
2026-10-23 control. No sheaf was trained.

| Dumb score | AUC, 76 conflicts vs 76 matched harmless edges |
|---|---|
| The generator's own rules looked up in the base (negation, reversal, same head and relation with another tail) | **0.993** |
| "The relation name occurs in the base graph" (inverted) | **0.816** |
| "The relation name starts with `not_`" | 0.684 |

Two causes:

1. The conflicts are made by three fixed text rules, so a lookup of those rules finds 75 of 76.
2. The matched harmless edges use new relation names (`benign_0` … `benign_75`). A
   relation-aware model has no restriction map for a new name, and the name alone gives the
   label away. The control was right for the old H¹, which ignored relation names. It is not
   right for a method that uses them.

Also, the 500 triples have 798 nodes in 307 separate pieces (1.25 edges per node), so a learned
embedding has almost nothing to learn from. The proposed pass mark (AUC 0.80) is already beaten
by the relation-name feature. Gate 4 says that such a dataset cannot test the method.

## Design (proposal)

**The test, on any graph.** Take a set of held-out true facts (h, r, t) whose relation r is
functional (each head has one tail). For each:

- harmless edge: (h, r, t) itself;
- conflicting edge: (h, r, t′), with t′ ≠ t drawn from the entities that occur as tails of r
  in the base graph (so t′ has the right kind);
- type-violation edge (positive control): (h, r, x), with x never a tail of r in the base.

All three share head and relation, and none is in the base graph. A lookup of the base finds
nothing for either the harmless or the conflicting edge (AUC 0.5 by construction; a unit test
checks this). A conflict is detectable only if the model has inferred the true tail.

**Two data options (design choice 1).**

- **A. Synthetic rule graph** (code done). 8 types × 100 entities; 8 functional and 6
  many-to-many typed relations; 4 composed functional relations r3 = r2 after r1. 25% of the
  composed facts are held out (implied by a path, not stated). About 2,300 base facts and 110
  test pairs per seed. Clean and controlled, but the rule baseline is perfect by construction:
  on a code-test seed (22995) the length-2 rule baseline scored AUC 1.0 on the conflict family.
  So option A can show "detects", but it cannot show "beyond baselines".
- **B. FB15k-237** (adapter not written yet). Held-out true facts = test triples of near-functional
  relations (mean tails per head ≤ 1.1 in training). Real, noisy, and the rule baseline is not
  perfect. Kind-matching is by tail usage, which is coarser than true types. Already used in the
  repo's 2026-10-27 MRR re-check, so the loader exists.
- **Recommendation: B for the scored claim, A as a code check and a second positive control.**

**The sheaf.** Each entity has a vector x in R^32. Each relation r has two 32 × 32 restriction
maps F_h[r], F_t[r] and a translation b[r]. Edge energy E = ‖F_h[r] x_h + b[r] − F_t[r] x_t‖².
The total over all edges is the sheaf Laplacian quadratic form (plus the translation terms).
Training: margin ranking (margin 1) against 8 corrupted heads or tails per fact, full batch,
Adam, learning rate 0.01, 400 epochs, entity vectors kept in the unit ball, an L2 penalty 1e-3
that pulls the maps toward the identity. TransE is the same code with F_h = F_t = I, same
dimension and training. All parameters are frozen before the injected edges are scored.

**Metric.** AUC of energy, conflicting versus harmless (conflict is the positive class), per
seed. Ten seeds; mean and 95% bootstrap interval over seeds (10,000 resamples, seed 12345).

### Pass marks and decision rule (proposal)

| # | Statistic | Pass mark |
|---|---|---|
| D | Sheaf AUC | DETECTS if mean ≥ 0.80 and lower end ≥ 0.75 |
| M | Sheaf AUC minus the best baseline AUC (TransE, lookup, tail degree, rule baseline), per seed | BEYOND BASELINES if mean ≥ 0.05 and lower end > 0 |
| C | Positive control: sheaf AUC on type violations | must be ≥ 0.90, else NOT SCORABLE |

| Condition | Outcome |
|---|---|
| C fails | **NOT SCORABLE** |
| D passes, M passes | **DETECTS, BEYOND BASELINES** |
| D passes, M fails | **DETECTS, NOT BEYOND BASELINES** |
| D fails | **DOES NOT DETECT** |

**Falsifier.** Harmless edges get energies as high as conflicting edges (AUC near 0.5), as the
old H¹ did on 2026-10-23.

### Gates

| Gate | Check | Pass rule |
|---|---|---|
| 2, score dependence | The energy depends on x_h, x_t, the maps and b[r]. Write it out per family. Check that the AUC is not driven by tail frequency: report AUC within tail-degree bins and the tail-degree baseline | Reported; a tail-degree AUC above 0.65 is an audit trigger |
| 3, negative control | Shuffle the entity vectors after training (random permutation) and re-score | AUC within 0.45-0.55 |
| 3, positive control | Type-violation family | C above |
| 3, scramble | Replace each learned map by the identity (that is TransE with the sheaf's vectors), and separately shuffle the maps across relations | Report the AUC change; learned maps matter only if the AUC drops |
| 4, dumbest baseline | Lookup; tail degree; length-2 rules with AMIE-style confidence; TransE | Report sheaf minus each; M uses the best |
| 5, clean copy | Re-run from a fresh checkout of the lock commit, Mac CPU, same pin | Every per-seed AUC within 0.005; same decision |
| 6, anomaly | Sheaf AUC above 0.99; TransE above the sheaf by more than 0.05; a seed with fewer than 50 test pairs | Audit before interpretation |

**By construction.** TransE is a special case of the sheaf, so a sheaf that is trained well
cannot be much worse than TransE on training fit, but it can be worse on held-out facts
(over-fitting). On option A the rule baseline is perfect by construction.

**What O1 cannot show.** Energy measures how plausible a single new fact is. It is not a proof
of logical contradiction, and the test covers only one kind of contradiction (a second value for
a functional relation). A pass does not rescue the withdrawn H¹ numbers, which stay withdrawn.

## Design choices (proposed; Mike to confirm)

1. **Data source: B (FB15k-237) for the scored claim, A (synthetic) as a code check.** Or A
   alone, accepting that "beyond baselines" cannot pass. Or close the `ISSUES.md` line without
   a run, with the design check above as the reason.
2. Retire the 2026-10-23 matched control for relation-aware methods (keep it as the record of
   the old H¹ result).
3. Sheaf with translation (affine), stalk and edge dimension 32, training as above. TransE with
   the same dimension and training as the main baseline. (The handoff's "TransE residual" is
   this.)
4. Primary scoring with frozen parameters. A second score, the energy increase after re-fitting
   the vectors with the new edge (harmonic extension), is possible but not in this lock.
5. Pass marks and gates as above. Ten seeds.
6. Compute: Mac CPU. A synthetic run took 30 s per seed on one CPU thread (code test
   2026-12-18). FB15k-237 will be larger; estimate after the adapter is written.

## Code test

`ontological_embeddings/o1_sheaf_contradiction.py` and
`ontological_embeddings/test_o1_sheaf_contradiction.py`.
Run: `.venv/bin/python -m unittest discover -s ontological_embeddings -p "test_o1_*.py"`.

- 10 unit tests pass (2026-12-18): composition holds in the generated graph; held-out facts are
  not in the base; injections are matched; the lookup baseline is at 0.5 by construction; the
  rule miner finds the planted rules; the sheaf with identity maps equals TransE exactly; total
  energy equals the sum of edge energies; the AUC function; and a planted positive control (both
  models rank type violations above true facts with AUC > 0.8).
- Code-test seed 22995, full option-A configuration: 30 s on one CPU thread; 2,289 base facts,
  111 test pairs. Baselines on the conflict family: lookup 0.50, tail degree 0.47, rules 1.00.
  Positive control: sheaf 0.977, TransE 0.962. The sheaf and TransE AUCs on the conflict family
  were computed by the run but not read, so that the data choice is not influenced by them.

## Prior art

Search done 2026-12-18 (web search; each entry checked against its arXiv, proceedings or DOI
record). No paper found that scores contradictory triples by sheaf Laplacian energy and compares
it with TransE or with node degree.

- Gebhart, Hansen & Schrater, AISTATS 2023, PMLR 206:9094-9116, arXiv 2110.03789 (sections 5
  and the appendix read): knowledge sheaves. Experiments are complex-query answering on
  NELL-995 and FB15k-237; no error detection. The appendix gives TransX as the sheaf score with
  identity maps, so TransE is a special case.
- Cobb & Gebhart 2023, arXiv 2309.03773 (abstract): sheaf feature propagation on knowledge
  graphs; no contradiction detection.
- Volk 2026, arXiv 2606.04227 (abstract): incremental sheaf cohomology, with knowledge-graph
  consistency as a stated use; no learned embedding and no baseline.
- Hansen & Ghrist 2019, J. Applied and Computational Topology 3(4):315-358, arXiv 1808.01513;
  Hansen & Gebhart 2020, arXiv 2012.06333; Bodnar et al., NeurIPS 2022, arXiv 2202.04579;
  Robinson 2020, arXiv 1805.08927 (consistency radius).
- Knowledge-graph error detection: Xie et al., AAAI 2018, arXiv 1705.03202 (CKRL); Jia et al.,
  WWW 2019, arXiv 1809.09414; Zhang et al., CIKM 2022, arXiv 2211.10030 (CAGED; the standard
  Precision@K protocol, with TransE as a baseline); Liu et al., AAAI 2024, arXiv 2312.12108
  (embedding detectors fail on errors that look like correct facts, which is what the
  type-matched conflicts are); Yao & Barbosa, WWW 2021, arXiv 2102.02307 (type errors).
- Huntsman, Robinson & Huntsman 2024, arXiv 2401.16713; Zadrozny & Garbayo 2018, arXiv
  1801.09036: sheaf models of inconsistency in text, not knowledge-graph embeddings.

Not confirmed: ReasonKGE (Jain et al., ISWC 2021), which uses ontology-axiom inconsistency with
embeddings; worth reading before the lock.

## Run record

- Author (design and science code): Claude Code
- Independent checker for gates 3-5: (proposal) Kolmogorov
- Code path: `ontological_embeddings/o1_sheaf_contradiction.py`; design check
  `ontological_embeddings/checks/o1_lookup_baseline_check.py`
- Seeds (proposal): scored 22000-22009; pilot 22900, 22901; smoke 22990; unit tests 22995;
  bootstrap 12345
- Environment pin (proposal): `shortcut_reliance/requirements_A.lock`, Python 3.12
