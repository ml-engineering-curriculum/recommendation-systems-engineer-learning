# exercise-05: CUPED Variance Reduction and Interleaving

**Estimated effort:** 3 hours

## Objective

Implement the two accelerating techniques of chapter 06: (a) CUPED variance reduction (Deng-Xu-Kohavi-Walker WSDM 2013), applied to a simulated or real A/B log, measuring the empirical variance reduction `(1 − ρ²)` and the resulting MDE improvement; and (b) Team-Draft Interleaving (Radlinski-Kurup-Joachims CIKM 2008), applied to two candidate rankers, measuring the preference signal strength per user and the effective-sample-size advantage over an A/B.

Finish with a head-to-head comparison: how much faster does an interleaving experiment reach a confident decision than a CUPED-adjusted A/B at the same sample size?

## Prerequisites

- Chapter 06 of this module (CUPED and Interleaving).
- Exercise 01 (metric slate; reuse bootstrap CI) + Exercise 04 (power computation).
- Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`.

## Problem statement

### Part 1 — simulate an A/B log with a pre-period

Generate a realistic simulated A/B log. Specifically:

- `n = 50 000` users total; 25 000 per arm.
- Each user has a latent "baseline activity rate" `λ_u ∼ Gamma(k=2, θ=5)` (so `λ` has mean 10, std ~7).
- **Pre-period:** 2 weeks. Each user's pre-period session count is `X_u ∼ Poisson(λ_u · 14)`.
- **In-experiment:** 2 weeks. Each user's in-experiment session count `Y_u ∼ Poisson(λ_u · 14 · (1 + treatment_effect(u)))`.
- Treatment effect: `+5 %` for treatment arm, `0 %` for control.

Save the log as `log.csv` with columns `user_id, arm, X_u, Y_u, lambda_u`.

Confirm empirical properties:

- Arm means on `Y_u` differ by ~5 %.
- `Corr(X_u, Y_u)` is very high (both are Poisson driven by the same `λ_u`).
- The two-sample t-test p-value on `Y_u` reflects the expected statistical signal at `n = 25 000` per arm.

### Part 2 — apply CUPED

Implement the chapter-06 CUPED adjustment:

1. Fit `θ = Cov(Y, X) / Var(X)` on the **pooled** (both-arm) data.
2. Compute `Y^CUPED_u = Y_u − θ · (X_u − mean(X))`.
3. Run the same two-sample t-test on `Y^CUPED`.
4. Report:
   - `ρ = Corr(X, Y)` (empirical).
   - Theoretical variance reduction `1 − ρ²`.
   - Empirical variance ratio `Var(Y^CUPED) / Var(Y)` — should match `1 − ρ²` within noise.
   - MDE before / after CUPED at the same `n`.
   - Point-estimate and CI on the treatment effect before / after CUPED.

Verify: the point estimate should be unchanged (CUPED is unbiased), the CI should be tighter after CUPED.

### Part 3 — CUPED edge cases

Rerun Part 2 under two conditions:

1. **No pre-period correlation.** Replace `X_u` with uniform random noise. Confirm CUPED does nothing (variance reduction ≈ 0).
2. **Pre-period correlates with treatment effect.** Make the treatment effect scale with `λ_u` (users with higher `λ_u` get a bigger treatment effect). Confirm CUPED still produces an unbiased ATE — the point estimate matches the truth — but the variance reduction is different.

Document the findings. These are the two sanity checks for any CUPED deployment.

### Part 4 — Team-Draft Interleaving

Implement `interleave_team_draft(list_A, list_B, max_depth=10) -> (merged_list, credit_map)` where:

- `list_A = [a_1, a_2, ...]`, `list_B = [b_1, b_2, ...]` are two ranked candidate lists.
- `max_depth` is the length of the merged list.
- Algorithm:
  1. Randomly pick which ranker "goes first" this draft.
  2. Alternate: the current ranker picks its top-remaining-unpicked item; add to `merged`; record which ranker picked.
  3. Switch.
  4. Repeat until `merged` has `max_depth` items.
- Return the merged list and a dict `{item_id: 'A' | 'B'}` mapping each merged item to its credit.

Test on simple inputs:
- `A = [1,2,3,4,5]`, `B = [6,7,8,9,10]` → merged alternates; credits alternate.
- `A = [1,2,3,4,5]`, `B = [1,2,6,7,8]` → when items overlap, the "first-picker" rule determines who gets credit. Verify your implementation handles this correctly.

### Part 5 — simulate an interleaving experiment

Simulate a scenario:

- 10 000 users.
- For each user, generate a ranked list of 20 items each from ranker A (the current production) and ranker B (a candidate that is slightly better).
- Ground-truth user preferences (from a simulated user model): each item has a latent utility; the user clicks an item with probability proportional to `exp(utility / T)` in top-10.
- Simulate the interleaved result: each user sees the merged `top-10` list produced by team-draft; simulate their clicks; attribute each click to A or B via the credit map.

Compute:

- Per-user `Δ_u = credits_A(u) − credits_B(u)`.
- `P(prefer B) = (fraction with Δ_u < 0) + 0.5 · (fraction with Δ_u = 0)`.
- Paired-bootstrap 95 % CI on `P(prefer B)`.
- Binomial sign test p-value.

For comparison: simulate the same 10 000 users but as an A/B (5 000 see pure A, 5 000 see pure B); compute click rate per user, and run a two-sample t-test. Report the required sample size each design would need to detect the simulated true preference at 80 % power.

### Part 6 — the head-to-head

Produce a plot: for a range of sample sizes `n ∈ {500, 1 000, 2 000, 5 000, 10 000}`, run both designs and compute the empirical power to detect the simulated preference. Overlay:

- A/B (raw).
- A/B + CUPED.
- Interleaving.

Expected result: interleaving reaches 80 % power at ~10 – 100× smaller `n` than A/B. CUPED alone gives a modest `~2×` improvement.

### Part 7 — deliverables

Place all files under `lessons/mod-110-evaluation-and-online-experimentation/exercises/exercise-05/your-work/`:

1. `simulate.py` — Part 1's log generator.
2. `cuped.py` — Part 2's CUPED adjustment and edge-case harness.
3. `interleave.py` — Part 4's Team-Draft implementation with tests.
4. `interleave_sim.py` — Part 5's interleaving simulation.
5. `comparison.ipynb` or `comparison.py` — Part 6's head-to-head plot.
6. `results.md` — 1 page: measured variance reduction, measured interleaving effective-sample advantage, the plot, 3 – 5 sentences of analysis.

## Starter guidance

- **CUPED's θ must be fitted on pooled data.** A common bug: fit `θ` on control only. This introduces bias. The arm label should not enter the `θ` fit.
- **Centring X.** Subtract the grand mean, not the per-arm means. Grand-mean centring preserves unbiasedness; per-arm centring would zero out the arm difference.
- **Interleaving independence.** Each user's interleaved result must be independent; don't share merged lists across users with the same `(A, B)` pair unless the pair is also independent.
- **Attribution for items not clicked.** Only clicked items contribute to the credit count. Items the user ignored contribute nothing. This matches the standard Team-Draft protocol.
- **Attribution for overlapping lists.** When `list_A[1] == list_B[1]`, the first picker drafts it; the other ranker's pick moves to its position-2 item. Credit goes to the picker. This produces slight attribution noise that averages out at scale.
- **Interleaving reads a within-user signal.** The variance reduction is because *every user contributes a paired Δ*. A/B has no such pairing; each user contributes one side. That's the geometric source of the 10×+ advantage.
- **Power for binomial preference.** The null is `P(prefer B) = 0.5`. A sign test with `n` users and true `p` requires roughly `n ≈ 2 / (2p − 1)²` for 80 % power at 0.05 significance (approximation). `p = 0.52` → `n ≈ 1 250`; `p = 0.55` → `n ≈ 200`. Interleaving routinely reaches these in a few thousand users.

## Acceptance criteria

- Part 1's log has `Corr(X, Y) > 0.5`.
- Part 2's CUPED reduces `Var(Y)` by `~(1 − ρ²)`, matching theory within 5 % relative. Point estimate unchanged; CI tightens. MDE improves.
- Part 3's edge cases match expectations: no-correlation → no reduction; correlated treatment effect → still unbiased.
- Part 4's Team-Draft implementation produces alternating credits on disjoint lists and handles overlap correctly.
- Part 5's interleaving produces a `P(prefer B)` significantly different from 0.5 at the simulated true preference.
- Part 6's plot shows interleaving reaching 80 % power at substantially smaller `n` than A/B.
- `results.md` reports the numbers and the comparison plot.

## Stretch goals

- Implement CUPED-ML: replace the univariate OLS `θ` with a trained ML predictor `f(X_1, X_2, ...)` using multiple pre-period features. Report the additional variance reduction.
- Implement Balanced Interleaving or Probabilistic Interleaving in addition to Team-Draft; compare their credit-attribution properties.
- Add a scenario where interleaving and A/B disagree on the direction: interleaving says B wins; A/B (on a downstream metric like retention) says A wins. This is the "leading indicator" caveat from chapter 06; constructing it requires a user model where the ranker's within-session preference diverges from the long-run engagement effect.
- Build CUPED-per-slice: compute the per-slice `θ` and report the per-slice CUPED-adjusted deltas. Verify unbiasedness survives.
- Investigate "double-dipping" risk: if CUPED is fitted on data that overlaps with the experiment's randomised arms post-hoc, does bias creep in? Simulate and show the effect.
- Compose with exercise 04's SRM detector: a CUPED-adjusted analysis on an SRM-contaminated experiment preserves the bias. Show that the SRM diagnostic must pass before CUPED is trusted.
- Compose with exercise 03's Dacrema check: interleaving is one of the "matched-baselines" techniques; use interleaving to compare two Dacrema-replicated models and see whether it reproduces the full-catalogue NDCG ranking.
