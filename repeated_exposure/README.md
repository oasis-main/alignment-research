# Study 1 · When a favorable gamble shrinks typical wealth

A fair coin pays 26% on heads and costs 25% on tails. Expected wealth rises by 0.5% each round at full exposure. Yet one win and one loss leave only 94.5% of the starting balance. After 1,001 independent rounds, the probability of finishing ahead is about **0.0251%**.

## What Kelly adds

Suppose the agent risks fraction f of its current wealth each round and holds the rest in cash. For a gain a and loss b on the stake, the [Kelly criterion](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x) maximizes long-run logarithmic growth. With equal odds the objective is

    r(f) = [log(1 + fa) + log(1 − fb)] / 2.

The maximum on [0,1] occurs at (a − b)/(2ab), clipped to that interval. In this example the maximum occurs at **1/13 of wealth**, about 7.69%. Growth is positive for exposures strictly between zero and 2/13. Full exposure exceeds that range.

This calculation illustrates stake sizing. The registered test compared fixed outcomes. It did not test whether agents learn Kelly sizing, whether people dislike losses, or whether Kelly maximizes survival.

## Registered comparison

Start at 100. Apply gains and losses as percentages of current wealth or as fixed units. The fixed-unit control permits debt. Count only final balances strictly above 100. Both calculations sum exact binomial probabilities. The table shows rounded probabilities after 1,001 rounds.

| Gain | Loss | Compound | Fixed units |
|---:|---:|---:|---:|
| 13 | 12 | 0.243426 | 0.896946 |
| 26 | 25 | 0.000250716 | 0.736342 |
| 41 | 40 | 2.57415 × 10⁻¹⁰ | 0.647751 |
| 24 | 12 | >0.999999 | >0.999999 |
| 50 | 25 | >0.999999 | >0.999999 |
| 80 | 40 | 0.986558 | >0.999999 |

**Pass.** Each of the first three pairs falls below half with compounding and above half with fixed units. Both models exceed half for every doubled-gain control. The sign of expected gain misclassified three of six compound outcomes. The sign of log growth classified all six correctly. We selected the cases analytically. This comparison checks the arithmetic in those cases and gives no general finite-horizon guarantee.

## Record and reproduction

Kolmogorov recorded the [original plan](DRAFT.md) and [code](check.py) in private commit 7b75f2ecd74617db65590cba2f74fa93233b2b9f on 2026-12-27 at 04:46:25 UTC. The draft wording predates that local registration. The execution commit 36bcdea followed at 04:48:04 UTC. The local record provides no independent public timestamp.

Yes Man implemented [a separate recurrence](recurrence.py) from the plan. He saw rounded headline results before saving his calculations. The review was not blind. All 36 exact fractions agree across the [original output](score.txt) and [review record](exact_fractions.txt).

The original run used Python 3.11.2. We also verified the results with Python 3.12.4. Run these commands here with assertions enabled. No third-party packages are required.

    shasum -a 256 -c SHA256SUMS
    python3 check.py
    python3 verify.py

The verification script reruns both calculations. It reports loss, gain, rounds, compound probability, fixed-unit probability and their difference for all 18 pairs. The 1-round and 101-round comparisons provide context only.
