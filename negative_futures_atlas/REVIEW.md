# AR-026 · Negative Futures Atlas v0.4 · Review Scope

Can people who prefer different futures agree on the first unacceptable step in a causal chain? Can rules derived from those disputed hinges distinguish genuinely harmful updates from benign lookalikes?

## Independent review tracks

1. **Atlas schema & participation review (`negative-futures-atlas.md`):**
   - Trace one fictional seed (`S1`–`S3`) and one institutional case (`NF-001`) through `sources.jsonl → mechanisms.jsonl → interpretations.jsonl → constraints.jsonl → cases.jsonl → tests.jsonl`.
   - Confirm minority dissent and omission costs remain preserved as first-class `interpretations.jsonl` rows.
   - Verify `python3 validate_atlas.py examples` passes and catches malformed records.
   - Check the human-vs-AI epistemic boundary (open discovery/counterexamples with `contributor_kind` provenance; human-only legitimacy/agreement studies).
2. **Companion Study C review (`COMPANION_STUDY_C_VIABILITY.md`):**
   - Independently check `P2` (20% vs. 40% exposure, `N = 10` founders, `T = 50` generations, independent vs. shared shocks), specifying the lineage survival unit and separating the post hoc `P3` mixture sweep from the original `PLAN.md`.
   - Keep `expected/` reference tables unchanged.

The pilot provides exploratory evidence only. This review excludes public deployment, human-subjects recruitment, and changes to any model training or veto rule. Confirmatory studies require separate preregistration and independent review.
