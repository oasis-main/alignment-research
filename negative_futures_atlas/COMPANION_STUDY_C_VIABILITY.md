# Companion Study C · Selection, Shared Risk, and Viability

Oasis-X · Companion exploratory note · Split from Negative Futures Atlas v0.3 · 2026-12-28

> **Scope note:** This document separates the evolutionary selection and branching-process viability pilot (P1–P3 and Companion Study C) from the participatory Negative Futures Atlas proposal ([`negative-futures-atlas.md`](negative-futures-atlas.md)). The connection between human loss aversion and shared-shock lineage survival is a motivation for separate inquiry, not a shared causal claim. Study 1 on fixed-exposure compounding vs. additive wealth is tracked separately in `repeated_exposure/`.

---

## Core conjecture

Repeated play under multiplicative dynamics may select an effective loss-to-gain ratio that protects viability even with symmetric stakes or positive expected payoffs. Reproductive structure and shock dependence may determine that ratio, with Kelly growth appearing as a limiting case.

Separate three quantities before fitting anything:

1. **Behavioral coefficient λ** — weights losses relative to gains around a specified reference point; estimated from choices across a menu of stakes and probabilities.
2. **Effective asymmetry R** — compares the magnitudes of a matched loss and gain under a given growth model; may arise with smooth utility and no behavioral kink.
3. **Viability boundary** — marks exposures compatible with a chosen survival probability, horizon, and resource floor; may be a region with many viable policies.

---

## Exploratory pilot results (26 December 2026)

Exploratory, locally run, reproduced via `run.py`, `followup.py`, and `verify.py` against the reference tables in `expected/`. No public preregistration occurred. The local protocol (`PLAN.md`) preceded the core run (`P1`, `P2`); the mixture sweep (`P3`) was post hoc after inspecting the reversal.

### P1 · Selection among fixed exposures

With 60% wins and even stakes, 101 strategies (`f = 0.00, 0.01, ..., 1.00`) began with equal mass under 20,000 common histories (reusing prefixes across horizons). Ranking terminal mass required no explicit utility function.

| Rounds | Mean winning exposure | Mean absolute error from 20% | Winners within 5 pp |
|---:|---:|---:|---:|
| 10 | 24.79% | 19.31 pp | 25.49% |
| 50 | 20.43% | 10.54 pp | 33.10% |
| 500 | 20.07% | 3.45 pp | 78.69% |

At fair odds (`p = 0.5`), the mean winner fell from 12.45% to 1.80% over the same horizons (theoretical optimum 0%). Short histories still select widely varying policies. This is a numerical check of the compounding identity; the hindsight winner is not available in advance.

### P2 · Shared risk reverses the survival ranking

Starting with `N = 10` founders, what is the probability of at least one descendant after `T = 50` generations? Win probability is `p = 0.6`. Each parent has mean offspring `1 + f` on a win and `1 − f` on a loss under Poisson or burst (half-zero unbiased rounded double) reproduction. Under independent outcomes each parent draws its own win; under shared outcomes one win or loss applies to the entire generation.

| Offspring | Outcomes | Survival at 20% | Survival at 40% | Difference (20% − 40%) | Best sampled exposure |
|---|---|---:|---:|---:|---:|
| Poisson | Independent | 58.27% | 75.22% | −16.94 pp | 100% |
| Poisson | Shared | 44.45% | 31.37% | +13.09 pp | 20% |
| Burst | Independent | 51.18% | 65.88% | −14.70 pp | 100% |
| Burst | Shared | 39.56% | 28.49% | +11.07 pp | 15% |

- Differences use unrounded probabilities. Independent results use deterministic probability generating-function recursion; shared results average conditional probabilities over 20,000 environmental histories (4 blocks of 5,000).
- Approximate 95% Monte Carlo intervals for the shared differences: `+12.93 to +13.24 pp` (Poisson) and `+10.92 to +11.21 pp` (Burst). These reflect simulation error only.
- **Survival unit:** the lineage as a whole (at least one surviving descendant across the `N = 10` founders at generation `T`). Changing the unit of survival is part of the hypothesis, not an implementation detail.
- **Mechanism:** diversification across descendants. Holding exposure fixed, changing shock dependence leaves each parent's marginal distribution and expected lineage size unchanged, while reversing which exposure maximizes lineage survival. At fair odds (`p = 0.5`), zero exposure maximized survival in all four `N = 10, T = 50` cells.

**Analytical check.** Write `G` for a random environment's offspring probability generating function. Under independent outcomes the one-founder extinction probability iterates `E[G]`. Under shared outcomes the future conditional extinction probability `Q` is random. Independence between successive environments and convexity of `G` give `E[G(Q)] >= E[G(E[Q])]`. Induction using monotonicity and convexity of `Q^N` implies shared-shock extinction is at least independent-shock extinction at fixed exposure. This explains the direction of the dependence penalty, not the ranking reversal between exposures.

### P3 · Mixture sweep (post hoc)

On each generation independently choose a common outcome with probability `ρ`, otherwise independent outcomes per parent (`ρ` is the pairwise correlation of binary win indicators, not of realized offspring). Fresh seed, 20,000 histories per setting:

| Shared-generation probability `ρ` | Poisson (20% − 40%) | Burst (20% − 40%) |
|---:|---:|---:|
| 0.4 | −2.10 pp | −1.98 pp |
| 0.5 | +1.09 pp | +0.73 pp |

Both observed crossings fall between `0.4` and `0.5` on this grid. Treat this interval as a candidate for preregistered replication, not a universal threshold.

---

## Analytical benchmark and counterexample

For wealth `W` compounding by `1 + bf` with probability `p` and `1 − f` otherwise (`b > 0`, `f in [0, 1]`):

```text
g(f)  = p ln(1 + bf) + (1 − p) ln(1 − f)
g'(f) = pb/(1 + bf) − (1 − p)/(1 − f)
f*    = max(0, p − (1 − p)/b)
```

For `b = 1, p = 0.6`:

| Exposure | Expected change | Mean log change | Matched loss/gain magnitude `R(f)` |
|---:|---:|---:|---:|
| 10% | +2% | +0.01504 | 1.105 |
| 20% | +4% | +0.02014 | 1.224 |
| 40% | +8% | −0.00245 | 1.518 |

Here `R(f) = −ln(1 − f)/ln(1 + f)`. Positive log growth requires `p/(1 − p) > R(f)`. A constant linear loss multiplier `λ` maximizes `f[pb − λ(1 − p)]` and therefore selects an endpoint (`0` or `1`) or is indifferent; a constant `λ` alone cannot generally recover interior Kelly sizing.

---

## Candidate confirmatory queue (to preregister separately)

| ID | Conjecture and proposed test | What would weaken it |
|---|---|---|
| C1 | **Shared-shock reversal.** Independent individual-level simulation of actual offspring for `f = 0.20` and `0.40` in the four P2 cells with new seeds; verify signs and agreement with recursion. | Independent implementation fails to recover either sign after accounting for sampling and censoring. |
| C2 | **Effective diversification.** Cross `N in {1, 10, 100}` with `T in {10, 50, 100}` and persistent vs. independent environments. Compare held-out boundaries using raw `ρ` vs. `N / [1 + (N − 1)ρ]`. | Effective-count reduction fails on new scales or adds no prediction beyond horizon and raw correlation. |
| C3 | **Emergent loss asymmetry.** Fit choices of fixed-policy and adaptive agents on matched lotteries (with/without floor and outside option). Compare held-out log loss for smooth utility, constant kink `λ`, and state-dependent survival policies. | Smooth models tie or beat the kink model, or no single coefficient transfers across stakes. |

---

## Prior work

- [Kelly (1956), *A New Interpretation of Information Rate*](https://ryansbrill.com/pdf/fave_papers/Kelly1956.pdf)
- [Meder et al. (2021), *Ergodicity-breaking reveals time optimal decision making in humans*](https://ergodicityeconomics.com/assets/papers/pdfs/MederETAL2021.pdf)
- [McDermott, Fowler & Smirnov (2008), *On the Evolutionary Origin of Prospect Theory Preferences*](https://www.journals.uchicago.edu/doi/10.1017/S0022381608080341)
- [Brennan & Lo, *The Origin of Behavior*](https://web.mit.edu/alo/OldFiles/www/Papers/evolbehav6.pdf) and [Zhang, Brennan & Lo (2014), *The Origin of Risk Aversion*](https://pubmed.ncbi.nlm.nih.gov/25453072/)
- [*Adaptive Bet-Hedging Revisited* (2020)](https://arxiv.org/abs/2003.06793)

## Reproduction

Run in a clean directory with `requirements.txt`:

```bash
python run.py
python followup.py
python verify.py
```

Reference CSVs live in `expected/` and are kept unchanged.
