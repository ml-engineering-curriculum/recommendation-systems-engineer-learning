# exercise-04: IPS-LTR and Recommendations-as-Treatments

**Estimated effort:** 3 hours

## Objective

Plug the propensity estimates from exercise 03 into training and ship an **IPS-LTR** model. Compare three training recipes on the same simulated click log: (1) naive pointwise on clicks (the "do nothing" control), (2) naive LambdaMART on clicks, and (3) IPS-weighted LambdaMART per chapter 07. Grade the three recipes against the oracle "trained on ground-truth editorial relevance" model — the one in exercise 01 — to see which recipe recovers the oracle's ranking quality best.

In parallel, on a small matrix-factorisation side-problem, reproduce the **Recommendations-as-Treatments** result (Schnabel et al. ICML 2016): MNAR-biased training → IPS-corrected training → MCAR-test-slice evaluation.

## Prerequisites

- Chapter 07 of this module (IPS-LTR + Recommendations-as-Treatments).
- Exercise 01 of this module (LightGBM `lambdarank` oracle baseline).
- Exercise 03 of this module (propensity estimates `θ̂_k`).
- Python 3.10+, `lightgbm >= 4.0`, `numpy`, `pandas`, `scipy`.
- The simulated click log from exercise 03 (with known ground-truth `θ_k^*`, estimated `θ̂_k^RandPair` and `θ̂_k^EM`, and editorial grades retained for oracle grading).

## Problem statement

### Part 1 — LTR recipe comparison

Using the simulated log from exercise 03 (clicks generated under a known PBM), train three LightGBM models:

1. **Pointwise CTR classifier.** `objective="binary"`, `label = click`. No groups, no propensity weighting. The "do nothing" baseline.
2. **Naive LambdaMART on clicks.** `objective="lambdarank"`, `label = click` (treated as graded 0/1), with proper `group` vectors but no propensity weighting. The "I know LTR but ignore position bias" baseline.
3. **IPS-weighted LambdaMART.** `objective="lambdarank"`, `label = click`, `group = group`, `weight = clicked * 1/θ̂_k^RandPair` (clip at `τ = 0.01` so max weight is 100). The chapter-07 recipe.

Grade all three against the **oracle** — LightGBM `lambdarank` trained on the editorial grades directly (exercise 01's model). The grading metric is **NDCG@10 computed on editorial grades** on a held-out test slice.

Report:

- NDCG@10 of each of the three models.
- Gap to oracle (`NDCG@10(oracle) − NDCG@10(model)`).
- Per-position contribution to the gap: for each position `k`, compute the "mis-ranked-ness" of the model vs. oracle at that position; expect IPS-weighted to have a smaller gap especially at the tail.

### Part 2 — IPS weight diagnostics

For the IPS-weighted model, verify the chapter-07 sanity checks:

- `weight.sum() / n_clicked` should be O(K) where K is the number of unique positions. Compute it.
- Max importance weight after clipping should equal `1 / τ` for at least some rows. Confirm.
- Plot the distribution of weights.
- Re-run the IPS model with `θ̂_k^EM` in place of `θ̂_k^RandPair`; compare final NDCG@10. Which propensity estimate makes a better training signal?

### Part 3 — Recommendations-as-Treatments MF side-problem

On the **Coat Shopping** dataset (Schnabel et al. ICML 2016, 290 users × 300 items with explicit MCAR training + MNAR observation pair), or on a synthetic MNAR version of MovieLens:

1. Train a baseline matrix-factorisation model (any PyTorch / scikit implementation; d=32 embedding) on the MNAR training ratings. Evaluate MSE on the MCAR test slice.
2. Estimate exposure propensities `P(O_{u,i} = 1)` — the probability that user `u` chose to rate item `i`. For Coat the paper gives you these as logistic regression on user and item features; for synthetic data, set them yourself.
3. Train an **IPS-corrected MF** model: same architecture, loss weighted by `1 / P(O_{u,i} = 1)`. Evaluate MSE on the MCAR test slice.
4. Train a **SNIPS-corrected MF** (self-normalised IPS): divide the IPS sum by the sum of the IPS weights per epoch. Evaluate MSE on the MCAR test slice.

Report the three MSE numbers. Expect IPS and SNIPS to beat the naive baseline on the MCAR test slice, replicating the Schnabel et al. result at small scale.

### Part 4 — deliverables

Place all files under `lessons/mod-107-learning-to-rank-and-counterfactual-eval/exercises/exercise-04/your-work/`:

1. `train_ltr_recipes.py` — the three LightGBM training recipes.
2. `grade.py` — NDCG@10 computed on editorial grades for the held-out slice + per-position gap.
3. `mf_rec_as_treat.py` — the Recommendations-as-Treatments side-problem.
4. `results.md` — tables for Part 1, Part 2, Part 3; 3 – 5 sentences of analysis.

## Starter guidance

- **The `weight` column in LightGBM is per-row.** Rows with `clicked = 0` should get `weight = 0` (as chapter 07 said); don't accidentally weight them by `1/θ_k`, which would scale the implicit negatives.
- **Clip generously the first time.** Start with `τ = 0.1` (so max weight ≤ 10) and only tighten if NDCG improves. Aggressive clipping is biased; conservative clipping is fine.
- **The oracle comparison is harsh.** The IPS-weighted model will not match the oracle exactly — the clicks are noisy relative to editorial grades — but it should close ~50 – 80 % of the gap that the naive LambdaMART leaves open. Name your observed gap closure explicitly.
- **MF SGD can be unstable with IPS weights.** Use a smaller learning rate (e.g., 1e-3 → 1e-4) and more epochs; the loss landscape is noisier when weights vary across samples.

## Acceptance criteria

- All four deliverables present under your working directory.
- The Part 1 ordering is **oracle > IPS-LambdaMART > naive LambdaMART > pointwise CTR** on NDCG@10. If IPS-LambdaMART doesn't beat naive LambdaMART by a statistically meaningful margin (bootstrap 95 % CI on per-query NDCG delta), debug — the IPS correction is not landing.
- Part 2 confirms `weight.sum() / n_clicked` is O(K); the weight distribution is visualised; the EM-propensity vs. RandPair-propensity comparison is reported.
- Part 3 shows IPS and SNIPS MF beat the naive MF on MCAR MSE. Expected gap: 2 – 10 % MSE improvement.
- `results.md` names at least two of: (a) the IPS NDCG lift over naive LambdaMART, (b) the per-position gap narrowing, (c) RandPair vs. EM propensity-choice effect on IPS, (d) the Recommendations-as-Treatments MF result.

## Stretch goals

- Try **SNIPS-weighted LambdaMART** instead of vanilla IPS — difficult because LightGBM's loss doesn't directly support the ratio form, but you can approximate with per-batch re-normalisation of `weight`. Measure the variance reduction.
- Try **trust-bias-corrected IPS** (Agarwal et al. SIGIR 2019). You need `ε⁺_k, ε⁻_k` on top of `θ_k`; simulate with a non-zero `ε⁻_k` ground truth and verify the three-parameter IPS recovers quality the pure-PBM IPS loses.
- Sweep the clipping threshold `τ ∈ {0.001, 0.01, 0.1, 1.0}` and report the bias-variance trade-off curve (NDCG on oracle vs. bootstrap variance of per-query NDCG).
- Replay the Part 1 experiment with the **Open Bandit Dataset** (Saito et al. NeurIPS 2021) which ships with real logged propensities. Does the IPS-weighted recipe still help? This is a more realistic validation.
- Investigate the **feedback-loop effect**: train IPS-LambdaMART, generate new logs using it as `π₁`, re-estimate propensities from the new logs, re-train. Does the model drift? Does propensity drift? This is a mini-version of the mod-111 continuous-training story.
