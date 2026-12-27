# Negative Futures Atlas v0.3 · Exploratory reproduction kit

Read negative-futures-atlas.md for design, results, limitations and references. No live forms or deployment. PLAN.md is the original local pilot plan. The A label there refers to the appeals control P4, not the human study A. The two updates are assumptions about final state. The mixture follow-up is post hoc.

Use Python 3.12.16 and NumPy 2.3.5 in a clean directory. From the extracted folder run

    python -m pip install -r requirements.txt
    python run.py
    python followup.py
    python verify.py

These write new CSVs in the working directory. The reference files in expected/ remain unchanged. Exact bytes matched on the author machine. For different math libraries inspect tiny floating point differences before attributing a failure. Reproduce independently from PLAN.md for the strongest check.

- growth.csv contains means across histories and error relative to population Kelly.
- survival.csv contains 672 cells. Blocks and standard errors apply to environmental sampling. Empty blocks indicate deterministic calculation. The exact_T10_shared column is a separate full enumeration.
- summary.csv reduces each exposure curve to its highest sampled point and paired contrast. No confidence adjustment for choosing the maximum.
- mixture.csv uses the shared-generation probability and fresh random numbers, common across settings. Paired SE measures simulation noise only.
- appeals.csv uses 1 for true. delay_if_hold flags a potential conflict only.
- sources.yml is a proposed GitHub Discussions form. It has been parsed locally but never deployed. Verify the Sources category slug first.
- local-history.bundle contains the initial local plan and pilot implementation before import refactoring. Inspect with git bundle list-heads local-history.bundle or clone to a fresh directory. This is local provenance, not an independent timestamp or an upstream branch.

No third-party datasets or responses are included.
