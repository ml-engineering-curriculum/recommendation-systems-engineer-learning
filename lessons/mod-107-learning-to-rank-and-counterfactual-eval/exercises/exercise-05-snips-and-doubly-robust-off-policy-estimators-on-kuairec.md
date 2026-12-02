# exercise-05: SNIPS and Doubly Robust Off-Policy Estimators on KuaiRec

**Estimated effort:** 2 hours

## Objective

Validate SNIPS and DR off-policy estimators against oracle policy value on **KuaiRec** (Gao et al. CIKM 2022). The output is a comparison table showing the empirical error of each estimator across several logging-policy / target-policy pairs, and a short analysis defending which estimator you would use in the chapter-10 launch gate.

This is the exercise where chapter 09's validation protocol becomes concrete. Because KuaiRec's small matrix is fully-observed, you can compute `V_oracle(π̂)` directly and then grade estimators against it — the thing you can't do on any other public recsys dataset.

## Prerequisites

- Chapters 08 (OPE estimators) and 09 (KuaiRec validation protocol) of this module.
- Exercises 03 and 04 (propensity estimation + IPS-LTR training recipes).
- Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `obp` (Open Bandit Pipeline, which ships reference IPS / SNIPS / DR implementations for sanity-checking).
- The KuaiRec dataset downloaded from https://kuairec.com/ (free, released under an academic license). Specifically the **small matrix** files (`small_matrix.csv`, user and item features).

## Problem statement

Build a validation harness on KuaiRec's small matrix (≥ 99 % density on ~1 411 users × 3 327 items) and compare three off-policy estimators — IPS, SNIPS, DR — against the oracle, across several logging-policy / target-policy pairs. Report MSE of each estimator, bootstrap 95 % CI, and effective sample size (ESS).

## Requirements

### Part A — load the fully-observed matrix

1. Download KuaiRec and load the small matrix into a DataFrame of `(user_id, video_id, watch_ratio, timestamp, ...)` rows.
2. Pivot to a dense `|U| × |I|` matrix of **watch-ratios** (fraction of the video the user watched, in `[0, 2+]`). Use **click = watch_ratio >= 2** as the binary reward if you prefer a cleaner reward signal; both are reasonable.
3. Verify density ≥ 99 % — some cells will be missing; impute with zero (chapter 09 notes the matrix is "near-fully-observed", not fully).
4. Report the final matrix shape, density, and reward-value distribution.

### Part B — define candidate policies

Build at least four policies over items (each is a `|U| × K` matrix giving each user's top-K items):

1. **Oracle policy** `π*` — for each user, pick the K items with the largest watch-ratio in the matrix. This is the upper-bound policy; `V(π*)` is the best achievable.
2. **Random policy** `π_rand` — pick K items uniformly at random per user. The lower-bound policy.
3. **Popularity policy** `π_pop` — pick the K most-watched items overall (same list for every user). A reasonable floor.
4. **Candidate policy** `π̂` — train a simple matrix-factorisation model (d=32, Adam, 20 epochs) on a biased subsample of the matrix; take top-K per user. This is the "candidate we want to evaluate".

Use `K = 10` as the slate size.

### Part C — simulate a logging policy and compute oracle values

For each policy `π` in `{π_rand, π_pop, π̂, π*}`:

1. Compute the **oracle policy value** directly:
   ```
   V_oracle(π) = (1/|U|) Σ_u (1/K) Σ_{i ∈ π(u)} reward[u, i]
   ```
   This is possible because the matrix is fully-observed.

2. Simulate a **logging policy** `π₀` — pick a stochastic policy that assigns known probabilities to each item per user. Two choices to try:
   - **Softmax of a weak ranker's scores:** `π₀(i | u) = softmax(score₀[u, i] / T)` with a weak ranker (e.g., random MF with d=4) and temperature `T = 1.0`. This is a realistic noisy production policy.
   - **ε-greedy on `π̂`:** `π₀(i | u) = (1 − ε) · 1{i = top1_π̂(u)} + ε / |I|`. With `ε = 0.1` this introduces explicit exploration propensities.

3. For each logging-policy variant, sample one `(u, a, r)` tuple per user by drawing `a ~ π₀(· | u)` and reading `r = reward[u, a]` from the fully-observed matrix. Record `(u, a, r, π₀(a | u))` as the simulated log.

### Part D — estimator implementations

Implement three estimators:

1. **IPS:**
   ```
   V̂_IPS(π̂) = (1/N) Σ_i (π̂(aᵢ | uᵢ) / π₀(aᵢ | uᵢ)) · rᵢ
   ```

2. **SNIPS:** (self-normalised)
   ```
   V̂_SNIPS(π̂) = (Σ_i (π̂/π₀) · rᵢ) / (Σ_i π̂/π₀)
   ```

3. **DR:** train a reward model `r̂(u, a)` on a held-out slice of the simulated log (any simple regressor is fine — LightGBM on `(user_features, item_features)` or MF). Then:
   ```
   V̂_DR(π̂) = (1/N) Σ_i [E_{a ~ π̂(·|uᵢ)}[r̂(uᵢ, a)]
                           + (π̂(aᵢ|uᵢ)/π₀(aᵢ|uᵢ)) · (rᵢ − r̂(uᵢ, aᵢ))]
   ```

Each estimator's input is the simulated log; each estimator's output is a scalar estimate of `V(π̂)` to compare against `V_oracle(π̂)`.

### Part E — validation table

For each `(π̂, π₀)` pair (so at least 4 target policies × 2 logging variants = 8 combinations):

| target policy | logging policy | V_oracle | V̂_IPS | V̂_SNIPS | V̂_DR | ESS/N | IPS err | SNIPS err | DR err |

Compute bootstrap 95 % CIs for each estimator by resampling users with replacement (1000 bootstrap samples). Add CI columns to the table.

### Part F — analysis

In `results.md`, write 4 – 8 sentences naming:

- Which estimator had the lowest MSE overall.
- The regime where each estimator failed (e.g., random logging policy → low ESS → IPS blew up).
- The ESS threshold below which no estimator is trustworthy on your data.
- Which estimator you would use in the chapter-10 launch gate, and why.
- Any disagreement between SNIPS and DR on specific target policies; hypothesise which is right (hint: closer to oracle wins).

### Part G — deliverables

Place all files under `lessons/mod-107-learning-to-rank-and-counterfactual-eval/exercises/exercise-05/your-work/`:

1. `data.py` — KuaiRec loader + dense matrix construction.
2. `policies.py` — the four candidate policies + logging-policy simulators.
3. `estimators.py` — IPS, SNIPS, DR implementations + bootstrap CI.
4. `experiment.py` — the main validation loop; produces the table.
5. `results.md` — the validation table + your analysis.

## Starter guidance

- **Sanity-check against Open Bandit Pipeline.** `obp.ope.InverseProbabilityWeighting` and friends give you a reference implementation; your from-scratch IPS / SNIPS / DR should agree within rounding on a toy input.
- **Oracle policy value first.** Compute `V_oracle(π*), V_oracle(π_rand), V_oracle(π_pop)` and verify they are monotone in the expected direction. If not, your reward lookup is buggy.
- **Watch the reward support.** If `reward[u, a]` can be negative or > 1, the OPE estimator variance blows up. Clip rewards to `[0, 1]` before running estimators.
- **ESS is the single most useful diagnostic.** A target policy very different from the logging policy will have `ESS / N < 0.1` and no estimator is trustworthy. Report it on every row.

## Acceptance criteria

- All five deliverables present under your working directory.
- SNIPS has lower MSE than IPS on at least 5 of the 8 `(π̂, π₀)` combinations.
- DR beats SNIPS on at least 3 of the 8 combinations (chapter 09's expectation).
- For the "very different" target-policy case (`π* under logging π_rand`), ESS is reported as < 0.1 and the estimators' CIs are wider than for similar `(π̂, π₀)` pairs.
- The analysis in `results.md` names at least one logging policy where IPS fails but SNIPS or DR succeeds.
- Your launch-gate recommendation is explicit (one named estimator with one sentence of justification).

## Stretch goals

- Add **SWITCH-DR** (Wang, Agarwal, Dudík, ICML 2017) or **SNDR** as a fourth estimator. Evaluate whether its additional variance reduction is worth the complexity.
- Add **slate-level IPS (PseudoInverse)** for a `K = 10` ranked slate rather than a single-item recommendation. Does slate-aware OPE change the ordering of estimator trustworthiness?
- Deliberately **corrupt the propensities** — multiply each `π₀(a | u)` by a random factor in `[0.5, 2.0]` per user — and re-run. Chapter 09 claims propensity errors hurt more than reward-model errors; verify empirically.
- Replicate on a **subset of OBD** (Open Bandit Dataset, real ZOZOTOWN propensities) and compare whether your observed estimator ranking transfers.
- Build the launch-gate check skeleton from chapter 10: given this validation report, implement `is_gate_passing(candidate_log) -> bool` with thresholds grounded in your observed estimator errors. The output feeds directly into exercise-equivalents in later modules.
