# PRE-REGISTRATION DRAFT — AR-015: is the asymmetry of semantic similarity a potential, local cycles, or global cycles?

> **Status: DRAFT, NOT A PRE-REGISTRATION.** Gate 1 of
> [`RESEARCH_STANDARD.md`](../RESEARCH_STANDARD.md) is not passed. The claim is EXPLORATORY.
> Queue item: AR-015 in the local `.swarm/queue.md` (not published); tracked in `ai_research`
> as ORG-011. Priority low (playground work). Source: Mike's handoff of 2026-12-01 in the
> private `ai_research` repo. This file takes the design from that handoff and its intake notes,
> and adds only references that were checked on 2026-12-18.
> Written 2026-12-18 by Claude Code. No data pulled, nothing run.

## Lock checklist

- [x] Prior-art search done 2026-12-18. Results in "Prior art".
- [x] Decomposition code written and unit-tested on synthetic graphs (`hodge_asymmetry.py`).
- [ ] Mike confirms where this lives (here, or under the ontology thread as an O1 precursor).
- [ ] Mike confirms the design choices and sets the share thresholds and the null rule.
- [ ] Data access settled for Small World of Words (licence below).
- [ ] Embedding models named and pinned (name, revision).
- [ ] Seeds fixed (proposal: null seeds 23000-23009).
- [ ] Code path, SHA-256, environment pin recorded. Author and independent checker named.

## The experiment in plain words

People find "a hospital is like a hotel" and "a hotel is like a hospital" to be different
statements. Similarity has a direction. We collect directional scores s(a, b) for many pairs of
words, and look at the difference f(a, b) = s(a, b) − s(b, a). The Hodge decomposition splits
these differences into three parts:

- a **potential** part: each word has one number (for example, how general or how common it
  is), and the difference is the gap between the two numbers;
- a **local cycle** part: loops of three words where a > b > c > a;
- a **global cycle** part: longer loops that no three-word fix explains.

**Why we run it.** The three answers point to three different repairs of embedding geometry. A
potential means that one extra number per word (a learned metric, or a salience term) is
enough. Local cycles mean that the structure is not a ranking even within small groups. Global
cycles mean that local structure does not glue into a global one, which is the situation a sheaf
(O1) is built for. The test is cheap: it needs no training and it reuses our Hodge code.

## Design check (2026-12-18): two problems in the existing code

The handoff says to take the decomposition from `discrete_hodge_rank.py`. Two problems were
found; that file was not changed.

1. `DiscreteHodgeRank.decompose` calls `scipy.sparse.linalg.cg(..., tol=1e-10)` (line 244).
   The pinned scipy 1.18 has no `tol` argument, so the call fails with `TypeError`.
2. The harmonic part is projected on at most 10 eigenvectors of L1 (lines 393-432). A graph
   with more than 10 independent cycles loses part of its harmonic share to "curl". On a 6 × 6
   grid (25 independent cycles, no triangles) the method reports curl 0.233 and harmonic 0.186
   (with `cg` patched to run). The exact values are curl 0 and harmonic 0.419. H2 is about
   exactly this share on a sparse graph, so this matters here.

The new module `hodge_asymmetry.py` computes each part as an exact orthogonal projection (dense
least squares), and reports the dimension of the harmonic space (the first Betti number of the
clique complex). Its unit tests include the grid case.

The intake notes of the handoff also hold:

- In a complete graph, every 3-clique is a triangle and the harmonic part is exactly zero. H2
  needs a sparse graph.
- The sign-flip null must keep the graph fixed.
- Neighbour-rank asymmetry is probably a potential by construction (density, hubness). The
  flow of a k-NN density score alone is the dumbest baseline.

## Design (proposal)

**Graphs.**

1. Human: Small World of Words (SWOW-EN 2018). Nodes: 5-10 categories × 10-20 cue words. An
   edge {a, b} exists only if the association was observed in at least one direction; the
   missing direction counts as strength 0 (sparse graph, for H2). Dense within-category graphs
   for H1 (all pairs, missing strengths 0).
2. Embedding models: one static model (GloVe or word2vec) and one sentence-embedding model.
   s(a, b) = −(rank of b among a's neighbours by cosine). Same node sets and the same edge set as
   the human sparse graph.
3. LLM judge, both orders (optional): "How similar is a to b?" on a 1-7 scale, both orders,
   order counterbalanced.

**Decomposition.** `hodge_asymmetry.decompose`: shares ‖part‖² / ‖f‖² of gradient, curl and
harmonic; dim of the harmonic space.

**Nulls.** (a) Sign flip with the graph fixed, 1,000 draws. (b) Rewire: the same number of edges
redrawn over the same nodes, the |f| values reassigned, 200 draws. (c) For embedding graphs: the
k-NN density flow (pure gradient by construction) and a re-analysis after hubness reduction
(mutual proximity or CSLS).

**Explaining the potential.** Spearman correlation of the fitted potential with word frequency,
embedding norm, hubness (k-occurrence) and k-NN density.

### Hypotheses and pass marks (proposal, from the handoff)

| # | Claim | Pass mark |
|---|---|---|
| H0 | Gradient-dominant | gradient share ≥ 0.80 |
| H1 | Curl-dominant | curl share ≥ 0.20 and above the 95th percentile of the sign-flip null |
| H2 | Harmonic-dominant (sparse graph only) | harmonic share ≥ 0.20 and above the 95th percentile of both the sign-flip and rewire nulls |

Decision: the component that crosses its mark decides what to build next. If none does, stop at
the learned metric.

### Gates

| Gate | Check |
|---|---|
| 2, score dependence | The shares depend on the edge set (through B0 and B1). Report dim of the harmonic space with every share. For neighbour ranks, the score depends on local density |
| 3, controls | Planted gradient (share 1.0), planted cycle on a triangle-free graph (harmonic 1.0), complete graph (harmonic 0): all in the unit tests. Sign-flip and rewire nulls on the real graphs |
| 4, dumbest baseline | k-NN density flow; the potential's correlation with frequency |
| 5, clean copy | Deterministic given the data and seeds: shares identical to 1e-9 |
| 6, anomaly | A share above the null for the embedding graph that disappears after hubness reduction: hubness, not meaning |

## Design choices (proposed; Mike to confirm)

1. Location: here, in `hodge_preference_geometry/`, beside the code it uses.
2. Use `hodge_asymmetry.decompose` (exact) instead of `DiscreteHodgeRank.decompose`. Fixing the
   old file is a separate task, because other results used it.
3. Sparse graph from observed SWOW pairs for H2; dense within-category graphs for H1.
4. Thresholds and nulls as above.
5. The hubness-reduced re-analysis is required for the embedding graphs, not optional.
6. SWOW data stays out of git (licence below): a local path plus a SHA-256 in the result file.

## Data licence

Small World of Words (De Deyne et al. 2019) is released under CC BY-NC-ND 3.0: non-commercial
research use, no redistribution, no derivative works. The download is from
smallworldofwords.org (research page), not from GitHub. So neither the raw files nor derived
matrices go into this public repo. Only the code, the cue list, summary shares and the file
hash are committed.

## Prior art

Search done 2026-12-18 (web search; each entry checked against its record). No paper found that
applies HodgeRank or a gradient / curl / harmonic decomposition to word association,
semantic-similarity asymmetry, or embedding neighbour asymmetry.

- Rodriguez & Merlo, CoNLL 2020, pp. 376-385 (abstract): asymmetry and the triangle inequality
  of contextual embeddings against human association norms, without a Hodge decomposition. The
  closest prior work.
- Xu et al. 2026, arXiv 2612.21670 (abstract): HodgeRank on a non-symmetric transfer matrix
  (potential = "general value"). Same method, different domain.
- Uprety et al., AIBS@KDD 2024, arXiv 2408.10711, and Findings of EACL 2026, arXiv 2612.29082
  (abstracts): order effects in LLM similarity judgements. Prior work for graph 3.
- Method: Jiang, Lim, Yao & Ye, Mathematical Programming 127(1):203-244 (2011), arXiv
  0811.1067 (HodgeRank); Lim, SIAM Review, arXiv 1507.05379 (Hodge Laplacians on graphs).
- Data: Tversky 1977, Psychological Review 84(4):327-352; De Deyne et al., Behavior Research
  Methods 51(3):987-1006 (2019); Nelson, McEvoy & Schreiber, Behavior Research Methods,
  Instruments, & Computers 36(3):402-407 (2004).
- Hubness, the main confound for graph 2: Radovanović et al., JMLR 11:2487-2531 (2010);
  Schnitzer et al., JMLR 13:2871-2902 (2012), which states that hubness makes many
  nearest-neighbour relations asymmetric and that local scaling or mutual proximity removes
  this; Conneau et al., ICLR 2018 (CSLS); Sakhawat et al. 2026, arXiv 2605.26575 (hubness, not
  anisotropy, drives retrieval asymmetry).

Not confirmed: Gower 1977 (skew-symmetry analysis, the classical alternative); arXiv 2606.30412
(HodgeRank for LLM-judge intransitivity).

## Run record

- Author: Claude Code (design and code)
- Code: `hodge_preference_geometry/hodge_asymmetry.py`; tests
  `hodge_preference_geometry/test_hodge_asymmetry.py` (10 tests pass, 2026-12-18)
- Compute: Mac CPU, seconds per graph. No GPU.
