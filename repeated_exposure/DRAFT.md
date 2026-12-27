# AR-026 · Repeated exposure and the price of a loss

Design for review. No registration or scored run yet. This proposal tests a mathematical model. It cannot establish a psychological preference.

## Derivation

Each independent round multiplies wealth by 1+g with probability p or 1−l otherwise. Here g>0 and 0<l<1. Cash pays zero. By the strong law, log wealth relative to cash divided by rounds converges almost surely to

    r = p log(1+g) + (1−p) log(1−l).

The zero-growth gain is (1−l)^(-(1−p)/p)−1. At even odds the required gain divided by loss is 1/(1−l). A 20% loss requires a 25% gain at break-even. The ratio approaches one for small stakes. There is no kink at zero. For fixed dollar losses, larger initial reserves reduce the fractional loss.

With a freely chosen fraction f in [0,1], substitute g=fa and l=fb, with a>0 and 0<b<1. Differentiating gives r'(f)=[pa−(1−p)b−fab]/[(1+fa)(1−fb)]. Strict concavity gives the Kelly fraction clipped to [0,1]. An attractive small bet can still destroy typical wealth at full exposure. Optimizing exposure and accepting a fixed exposure are separate decisions.

Repetition concentrates realized growth. It does not change expected log growth per round. For even odds, winning K of T rounds gives terminal wealth above cash exactly when K/T exceeds −log(1−l)/(log(1+g)−log(1−l)). At finite T the probability changes in steps. No monotonicity claim.

## Proposed decision for Mike

Claim — At 1,001 rounds the sign of typical performance separates the compounding model from a fixed-increment control in all three intermediate conditions.

Design — Independent fair coin. Initial capital 100. Loss amounts 12, 25, 40. Pair each L with gains L+1 and 2L. Compound the corresponding percentages each round. For the control add fixed amounts to an unrestricted balance. The control permits debt and has no stopping rule. Count ties as failures. Score the exact probability of finishing above 100. Report 1 and 101 rounds for context only.

Pass only if all three L+1 pairs give probability below 1/2 with compounding and above 1/2 with addition at 1,001 rounds. Both models must exceed 1/2 for all three 2L pairs. Otherwise report failure and audit. Report every probability and paired difference. No exclusions. The expected-increment baseline predicts positive drift in every cell. Compare its classification errors with those of log growth on the compound cells. Order permutations leave terminal wealth unchanged. Removing compounding should remove the reversal.

The design selects cases analytically. A pass verifies the implementation and finite-horizon predictions only. The test cannot validate the model against real agents. No sampling, seeds, paid compute, or participant data. The earlier Atlas pilots and reviewer findings remain exploratory.

## Execution after approval

1. The author records the interpreter version, hashes and approved text. Commit the plan and check.py before scoring. Preserve a dated registration record. Record any change as a new version.
2. Run python3 check.py --score from a clean copy. Keep exact fractions. The independent checker enumerates win counts using a separate recurrence. Require exact agreement. Report control errors and audit all mismatches.
3. The author and checker send one decision summary. Escalate unresolved differences and changes to the claim or criteria. Mike or his designated reader checks the explanation. Mike decides publication separately.

## Next question

For an actual selection test, give fixed-exposure agents identical shock histories. Select on terminal resources without log utility. Estimate the finite-horizon distribution of selected exposure. Compare with the Kelly fraction, the arithmetic optimum and a survival objective. Vary the shock dependence and resource floor separately. Register fresh conditions before testing. Do not reuse the observed pilot reversal as a new prediction.
