# Negative Futures Atlas v0.4 · Proposal & Exploratory Kit

- **Atlas proposal:** [`negative-futures-atlas.md`](negative-futures-atlas.md) — participatory mapping of cautionary fiction, original scenarios, and public incidents into addressable causal hinges, rival interpretations, versioned review rules, and blinded update-review tests.
- **Companion Study C (split out in v0.4):** [`COMPANION_STUDY_C_VIABILITY.md`](COMPANION_STUDY_C_VIABILITY.md) — evolutionary selection, shared-shock lineage survival (`P1`–`P3`), and analytical Kelly benchmark.
- **Review scope:** [`REVIEW.md`](REVIEW.md).
- **Intake form templates (not deployed):** [`sources.yml`](sources.yml) and [`forms/`](forms/) (`dreamer-scenario.yml`, `critic-hinge.yml`, `analyst-rule.yml`).
- **Standalone JSONL schema validator & worked `NF-001` examples:** [`validate_atlas.py`](validate_atlas.py) and [`examples/`](examples/).

## Validate the Atlas JSONL examples (stdlib only)

```bash
python3 validate_atlas.py examples
```

## Reproduce the exploratory numerical pilot (`P1`–`P4`)

`PLAN.md` is the original local pilot plan (the `A` label there refers to the appeals control `P4`, not human Study A). The mixture follow-up (`P3`) is post hoc. Tested with Python 3.12.16 and NumPy 2.3.5 in a clean directory:

```bash
python -m pip install -r requirements.txt
python run.py
python followup.py
python verify.py
```

These write new CSVs in the working directory and compare them against the untouched reference files in `expected/`:

- `growth.csv` — means across histories and error relative to population Kelly (`P1`).
- `survival.csv` — 672 cells; empty blocks indicate deterministic calculation; `exact_T10_shared` is a separate full enumeration (`P2`).
- `summary.csv` — highest sampled exposure and paired contrast per curve (`P2`).
- `mixture.csv` — post hoc shared-generation probability sweep (`P3`).
- `appeals.csv` — minimal transition logic control (`P4`); `delay_if_hold` flags a value conflict only.

No live forms, human-subjects enrollment, or third-party datasets are included.
