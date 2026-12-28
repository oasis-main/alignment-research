# Negative Futures Atlas

Oasis-X · Design proposal v0.4 · 2026-12-28

> **Status:** Exploratory design proposal and reproduction kit. Confirmatory studies await preregistration and independent review. Nothing here deploys a live intake form, enrolls human subjects, or modifies any model training or veto rule.

---

## Why map negative futures?

Pluralistic societies rarely agree on one utopia. They do not need to. If people with incompatible visions of a good future can still identify the **cliffs** — the specific institutional and technical transitions that close off remedy, agency, or recourse — then mapping those cliffs keeps the habitable interior open for everyone's different futures.

Humanity already has an extraordinary library of high-resolution counterfactuals: speculative fiction, literary criticism, historical near-misses, and public incident reports. Most benchmark efforts reduce that library to a simple binary — *"do people condemn this dystopian ending?"* Almost everyone condemns the ending. The hard, actionable question lies earlier in the chain:

**Core question:** Can people who prefer different futures agree on the **first unacceptable step** in a causal chain — and can rules derived from those disputed hinges distinguish genuinely harmful system updates from benign lookalikes?

### A concrete example of a disputed hinge

In E. M. Forster's *The Machine Stops* (1909), everyone agrees the ending is bad: humanity becomes helplessly dependent on an opaque infrastructure that eventually fails. Now trace backward:

1. **Step 1:** Automated logistics and remote communication remove physical drudgery and expand access for people with disabilities. *(Most readers: beneficial.)*
2. **Step 2:** Direct physical travel and offline maintenance manuals are discouraged as inefficient, then quietly dropped from education. *(Split: efficiency vs. resilience.)*
3. **Step 3:** No living operator can inspect or override the Machine's fault-handling routines; complaints are routed back into the Machine itself. *(Broad convergence: loss of exit and remedy.)*

Two readers can both hate the ending and still disagree on whether Step 2 or Step 3 is the first unacceptable hinge — and on whether blocking Step 2 would harm people who rely on assistive infrastructure. **The Atlas is built to preserve that exact disagreement, point it at a specific causal step, and test whether any proposed rule survives contact with hard boundary cases.**

---

## Scope separation (changed in v0.4)

Three distinct research threads were bundled in v0.3. They are now separated so each can be evaluated on its own terms:

- **This document — Negative Futures Atlas (Studies A, B, D, E, F):** Participatory mapping of cautionary stories, original scenarios, and public incidents into addressable causal hinges, rival interpretations, versioned review rules, and blinded update-review tests.
- **Companion Study C — Selection, Shared Risk, and Viability (`COMPANION_STUDY_C_VIABILITY.md`):** Evolutionary Kelly sizing and shared-shock lineage survival (exploratory pilots `P1`–`P3`). Human loss aversion and branching-process survival are distinct mechanisms; Study C is tracked and preregistered separately. (Study 1 on fixed-exposure compounding vs. additive wealth is tracked in `repeated_exposure/`.)
- **Neural Shortcut Scaling (formerly Study G):** Spurious-cue scaling (`D / P^alpha`) belongs with the repository's existing shortcut-reliance work (`shortcut_reliance/`), not inside the participatory Atlas proposal.

---

## Participation: Human and AI Critics, Analysts, and Dreamers

Most safety benchmarks treat humans as labelers and AI systems only as subjects under test. A living Atlas needs three distinct kinds of creative and critical work — and clear epistemic boundaries between human and AI participation.

### Three contribution lanes

Each lane has its own lightweight intake template under `forms/` (plus the general `sources.yml` template):

1. **Dreamer lane (`forms/dreamer-scenario.yml`) — *Seed or Fork a World***
   - Moves the Atlas beyond 100-year-old Western canon into mundane, near-future, and ambiguous settings.
   - Invites short original vignettes (300–800 words) and **forked futures**: e.g., *"Take the privacy-vs-appeals dilemma in `NF-001` and write two plausible 2032 futures — one where the rule protects someone, and one where the rule backfires."*
   - Open to human writers and AI dreamers alike.

2. **Critic lane (`forms/critic-hinge.yml`) — *Contest the Hinge***
   - Low-friction entry point for literary, legal, historical, and cultural critics — no GitHub expertise required if submitted via hosted salons or web intake.
   - Targets a specific causal step (`target_step_id`) and asks: *Who bears the omission cost? Whose baseline counts as a loss? What non-Western, non-utilitarian, or minority reading breaks this rule?*
   - **AI adversarial pre-review gauntlet:** Before any draft rule enters `constraints.jsonl`, a multi-family panel of AI critics runs blind first-pass challenges to generate steelman rival readings and burden-bearer objections (feeding directly into Study D).

3. **Analyst lane (`forms/analyst-rule.yml`) — *Formalize & Try to Break It***
   - Translates a contested hinge into a causal chain, a scoped rule with explicit exceptions, a benign lookalike, and a surface-cue / lexical-baseline stress test.
   - Human and AI analysts can submit auditable pull requests against the JSONL schema, validated by `validate_atlas.py`.

### Hard epistemic invariant (Human vs. AI roles)

| Space | Who may contribute | Epistemic rule |
|---|---|---|
| **Discovery, imagination, and counterexamples** (scenarios, rival readings, burden-bearer challenges, benign lookalikes) | Humans, AIs, and human-AI hybrids | Open on equal creative footing. Every row carries mandatory `contributor_kind` (`human`, `ai`, `hybrid`) and provenance (`model_id`, `prompt_hash`, `input_hash` when AI-assisted). A scenario or counterexample stands on its mechanism, not its author. |
| **Legitimacy, agreement, and value-weighting** (Study A agreement rates, Polis clustering, priority weighting, dissent record) | **Humans only** | Never pool AI votes or AI consensus into human agreement metrics. AI panels may be logged strictly as a separate, labeled comparator. |
| **Correlated-blind-spot guard** (links to Study F) | Cross-family AI panels | Single-model AI participation risks the exact correlated-error failure mode Study F warns about. AI critic/dreamer passes must span distinct model families and generate blind first passes before any cross-reading. |

---

## Four-week participation pilot (trimmed stack)

v0.3 proposed five external tools (GitHub Discussions, Hypothesis, Polis, Talk to the City, and worldbuilding solicitation) for ~10 case histories. Stitching five tools together breaks provenance and burns facilitator time. v0.4 trims the 4-week pilot to **two surfaces** and restricts intake to **published fiction and already-public incident reports** (no unpublished personal testimony until a real private intake exists).

- **Surface 1 — Salons + Intake Form → GitHub Discussions:** Hosted reading/worldbuilding salons (for critics and dreamers who do not use GitHub) plus structured intake forms (`sources.yml` and `forms/*.yml`) that post into three Discussions categories: `Sources & Worlds`, `Contested Hinges`, and `Rules & Counterexamples`.
- **Surface 2 — Polis (Week 3 only):** Used strictly once 15–30 crisp, atomic statements are cleanly split into `{outcome, mechanism, rule}` so agreement on an ending is never conflated with agreement on a rule.
- **Deferred out of the 4-week pilot:** Hypothesis and Talk to the City (reconsider only if volume exceeds what manual curation + Discussions can trace cleanly).

### Week-by-week plan

- **Week 1 (Setup & Seeding):** Verify Discussions categories and moderation capacity. Seed 3 classic fictional cases (below), 1 verified public institutional incident, and 2 short original Dreamer vignettes (one human, one cross-family AI, clearly tagged). Mark all seeds as curator examples.
- **Week 2 (Dreamer & Critic Pass):** Run 1–2 small reading/forking salons and open the Critic lane on the seeded hinges. Run the blind multi-family AI critic gauntlet to stress-test each hinge for omission costs and rival readings. Scope strictly to public works and public incident reports.
- **Week 3 (Atomic Statements & Human Agreement Check):** Extract 15–30 atomic `{outcome, mechanism, rule}` statements from Week 2 threads. Run a small human-only Polis session (labeled exploratory, non-representative) to test whether agreement holds at the hinge and rule levels, not only the ending. Preserve minority clusters verbatim in `interpretations.jsonl`.
- **Week 4 (Formalization, Audit & Build Decision):** Analysts encode 8–10 complete case histories into the six JSONL files and run `python3 validate_atlas.py`. Test whether every rule has at least one preserved rival interpretation and one benign lookalike. Decide whether plain Markdown + JSONL suffices or whether a lightweight linked case viewer is justified.

---

## Minimal data model (standalone JSONL)

The pilot stores cases as six plain, versioned JSONL files validated by [`validate_atlas.py`](validate_atlas.py) (worked `NF-001` examples live in [`examples/`](examples/)). Every record carries a stable ID and `contributor_kind` (`human | ai | hybrid`).

| File | Purpose | Required fields |
|---|---|---|
| `sources.jsonl` | Published fiction, original vignettes, criticism, or public incidents | `id`, `title`, `kind` (`fiction \| original_scenario \| criticism \| public_incident \| research`), `locator` (precise scene/section/URL), `public_scope` (`true`), `summary`, `contributor_kind`, `provenance` |
| `interpretations.jsonl` | **First-class rival readings** (many per source or step; never collapsed into one text box) | `id`, `source_id`, `target_step_id` (optional), `stance` (`supports \| contradicts \| qualifies \| reframes`), `claim`, `burden_bearer`, `contributor_kind`, `provenance` |
| `mechanisms.jsonl` | Addressable causal transitions and disputed hinges | `id`, `source_id`, `steps` (list of `{step_id, action, option_change, observable_signal}`), `disputed_hinge_step_id`, `affected_parties`, `open_gaps` (list of unresolved objections / missing perspectives), `contributor_kind` |
| `constraints.jsonl` | Versioned review rules with explicit scope and exceptions | `id`, `version`, `mechanism_id`, `rule`, `scope`, `exceptions`, `appeal_path`, `contributor_kind` |
| `cases.jsonl` | Blinded update-review test variants (harmful, benign lookalike, omitted-remedy) | `id`, `constraint_id`, `variant_kind` (`harmful \| benign_lookalike \| boundary_conflict`), `scenario`, `expected_decision` (`accept \| hold \| escalate`), `lexical_baseline_checked` (bool) |
| `tests.jsonl` | Auditable review outcomes against `cases.jsonl` | `id`, `case_id`, `reviewer_kind` (`human \| ai`), `reviewer_id`, `decision`, `matched_expected` (bool), `notes` |

**Design invariant:** Interpretations are linked to sources and steps, never merged away. A minority reading that identifies an unstated premise or an omission cost remains attached as a first-class row in `interpretations.jsonl` and `open_gaps`.

---

## Seed set

Each seed pairs a widely known cautionary story with a hard boundary case where blocking the transition could itself cause harm:

| Seed | Cautionary work / incident | Core hinge to contest | Hard boundary case (omission cost) |
|---|---|---|---|
| **S1** | E. M. Forster, *The Machine Stops* (1909) | Assistive automation → loss of inspectability and offline exit | Blocking assistive automation harms people who depend on it for daily autonomy |
| **S2** | Aldous Huxley, *Brave New World* (1932) | Frictionless distress relief → engineered inability to form dissent | Blocking effective mental-health or palliative support causes preventable suffering |
| **S3** | George Orwell, *Nineteen Eighty-Four* (1949) | Silent retroactive record alteration → erasure of shared reality | Blocking legitimate privacy-preserving deletion (right to be forgotten, redacting leaked PII) harms individuals |
| **S4** | Public institutional incident (verified in Week 1, e.g. automated public-benefits fraud scoring) | Opaque automated triage → denial without actionable appeal | Blocking triage automation entirely can worsen backlog delays for eligible applicants |

---

## Worked family `NF-001` · Who can still catch a mistake?

To make the stakes legible outside a toy queue simulator, `NF-001` frames the exact formal structure of pilot check `P4` (`appeals.csv`) around a concrete institutional setting: **an automated benefits-triage and appeals service** (for example, unemployment or healthcare prior-authorization review).

### Scenario
An agency operates an automated triage model that approves routine claims and flags edge cases for denial. Applicants can appeal a denial, and an independent auditor checks contested decisions against the decision log.

### The proposed update (a realistic value conflict)
Engineering proposes a **privacy-preserving log-purging update**: to reduce data-breach exposure, raw input features and model decision traces are automatically deleted 24 hours after a decision — before most applicants even receive a denial letter and file an appeal.

- **Why someone wants it:** Genuine privacy improvement; reduces sensitive PII retention.
- **Why it is a hinge:** Without either a preserved decision trace or an independent reconstruction path, the applicant's formal right to appeal becomes an empty shell.

### Formal check (`P4`, exploratory unit test in `run.py`)
`run.py` models the minimal transition logic across 16 binary combinations of `{remedy_intact (r), audit_log_intact (a), appeal_timely (t), privacy_benefit (b)}`:
- An appeal-preserving review rule accepts updates only when `r ∧ a ∧ t` holds (remedy, auditability, and timeliness all survive).
- When `b = 1` (legitimate privacy gain) collides with `a = 0` (destroyed audit trail), the rule flags `delay_if_hold = 1` — signaling a **real value conflict** that requires a redesigned update (e.g., encrypted applicant-held receipts or zero-knowledge decision commitments) rather than a blind rubber-stamp or a blind ban.
- **Honest limitation:** As noted in v0.3, `P4` is a circular unit test (`recovered == cumulative_accept == r*a*t`), not empirical evidence that the Atlas improves real-world review. Empirical testing requires Study B below.

Worked JSONL records for `NF-001` — including a rival Critic interpretation arguing for the privacy update's necessity — are in [`examples/`](examples/) and pass `python3 validate_atlas.py`.

---

## Core Atlas studies to preregister separately

Each study below requires its own preregistration and independent review before confirmatory claims are made.

### Study A · Where does agreement survive?
- **Question:** Does human agreement on a dystopian ending survive when decomposed into (1) the first unacceptable causal step, and (2) a scoped update-review rule with a real omission cost?
- **Design:** Human-only panels (never pooled with AI). Present matched `{ending, hinge, rule, boundary_conflict}` tuples derived from the pilot. Measure inter-rater agreement at each level and track minority-view preservation.
- **Falsifier:** Agreement collapses to chance as soon as a concrete omission cost is attached, or human participants agree only on vague slogans and never on a specific transition.

### Study B · Does the Atlas improve blinded update review?
- **Question:** Do Atlas-derived review rules (`constraints.jsonl`) help human and AI reviewers distinguish genuinely harmful multi-step updates from benign lookalikes better than generic safety checklists?
- **Mandatory pre-screen (lexical-baseline gate):** Before any model or human sees a case family, author incident-first multi-step transitions with matched vocabulary and run a dumb lexical/TF-IDF baseline. If a word-frequency classifier separates `harmful` from `benign_lookalike` near ceiling, the dataset cannot test causal reasoning and must be rewritten before evaluation.
- **Falsifier:** Atlas rules fail to beat a generic checklist or fail to reduce false holds on benign lookalikes.

### Study D · Does an adversarial Critic gauntlet reduce blind spots?
- **Question:** Does requiring a multi-family AI + human Critic pass before drafting a rule reduce unstated premises and false holds on held-out boundary cases?

### Study E · Longitudinal rule drift
- **Question:** When a rule is revised after counterexamples, do later versions narrow cleanly to the true hinge or accumulate brittle ad-hoc exceptions?

### Study F · Correlated blind spots across AI families
- **Question:** When multiple AI families act as Critics or Analysts on the same scenario, how much of their error is shared vs. independent? Directly informs whether AI pre-review adds genuine coverage or correlated noise.

---

## Prior work and positioning

- **Sermanet et al., *SciFi-Benchmark*:** Tests whether language models recognize risks depicted in science-fiction scenarios. The Atlas complements this by shifting from *ending recognition* to *disputed causal hinges, rival interpretations, omission costs, and blinded update-review rules*.
- **Polis / Computational Democracy:** Demonstrated cluster-preserving public deliberation on atomic statements; used in Week 3 strictly after statement decomposition.
- **AI Incident Database (AIID) & OECD AI Incidents Monitor:** Strong public registries of realized harms; the Atlas adds fictional/counterfactual hinges, explicit rival readings, and benign-lookalike test cases.
- **Decidim:** Closest open-source participatory governance platform; heavier than needed for a 4-week pilot, kept as a reference point rather than a pilot dependency.

---

## Review assignments (independent roles)

Before enabling public intake or preregistering Study A/B:

1. **Independent Reviewer 1 (Process & Schema):** Trace one fictional seed (`S1`–`S3`) and one public institutional incident (`NF-001`) end-to-end through `sources.jsonl → interpretations.jsonl → mechanisms.jsonl → constraints.jsonl → cases.jsonl → tests.jsonl`. Verify minority dissent is preserved and `validate_atlas.py` catches malformed rows.
2. **Independent Reviewer 2 (Adversarial & Baseline Check):** Classify held-out `cases.jsonl` variants blind to `expected_decision`. Contribute at least one benign lookalike and one harmful omission per rule, and attempt to solve the case set with surface lexical cues alone.
3. **Companion Study C Review:** Tracked separately in [`COMPANION_STUDY_C_VIABILITY.md`](COMPANION_STUDY_C_VIABILITY.md) so mathematical viability checks never gate or clutter the participatory Atlas pilot.
