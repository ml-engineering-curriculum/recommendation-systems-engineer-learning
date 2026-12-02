# exercise-02: Krichene-Rendle Sampled Metrics Replication

**Estimated effort:** 2 hours

## Objective

Replicate the Krichene & Rendle *On Sampled Metrics for Item Recommendation* (KDD 2020 Best Paper) core finding: that sampled evaluation (positive + N random negatives) does not preserve model rankings compared to full-catalogue evaluation. Produce a table showing that at least one pairwise model comparison *flips sign* between the two protocols on the same dataset. Then implement the paper's bias-corrected estimator and show it moves the sampled estimate closer to full-catalogue parity.

This exercise builds the engineer's hands-on intuition for why the mod-110 slate (exercise 01) defaults to full-catalogue evaluation, and gives the engineer a referee-grade bias-correction implementation to apply to legacy sampled-eval numbers inherited from older systems or papers.

## Prerequisites

- Chapter 02 of this module (Sampled Metrics and the Krichene-Rendle Critique).
- Exercise 01 of this module (the metric-slate module — reuse `hr_at_k` and `ndcg_at_k`).
- Python 3.10+, `numpy`, `scipy`, `pandas`.
- MovieLens-1M (small enough that full-catalogue eval is tractable: 6 K users × 3.7 K items; `~6000 × 3700 = ~22M` scoring operations per model).
- 3 – 5 models to compare: at minimum **random**, **popularity**, **BPR** (or equivalent MF). Add **ItemKNN** and a **two-tower** retrieval model if you want a stronger spread.

## Problem statement

### Part 1 — full-catalogue evaluation baseline

Train (or load pre-trained) your 3 – 5 models on MovieLens-1M with leave-one-last-out split per user. For each test user `u` with held-out positive `i*`:

1. Score ALL items in the catalogue under model `M`: `s_M(u, i)` for every `i ∈ I`.
2. Rank items by score. Compute the **rank** `r_full(u, i*)` of the positive within the full catalogue (1-indexed).
3. Compute full-catalogue HR@10 and NDCG@10 as functions of `r_full`:
   - `HR@10 = I[r_full ≤ 10]`
   - `NDCG@10 = 1 / log2(r_full + 1)` if `r_full ≤ 10` else 0

Average over users. Report full-catalogue HR@10 and NDCG@10 per model as a table.

### Part 2 — sampled evaluation at N=100

For each test user `u` with positive `i*`:

1. Sample 99 negatives uniformly at random from `I \ Observed(u)` (items not consumed by user `u`).
2. Combine positive + 99 negatives into a candidate set of 100.
3. Rank this candidate set by model score.
4. Compute HR@10 and NDCG@10 within this 100-item list.

Average over users. Report sampled HR@10 and sampled NDCG@10 per model. Repeat the sampling 10 times with different random seeds and report mean ± std to capture sampling variance.

### Part 3 — the ranking-flip demonstration

Produce a comparison table of the form:

```
                full-HR@10   sampled-HR@10 (mean ± std over 10 seeds)
random          0.003        0.102 ± 0.004
popularity      0.085        0.521 ± 0.010
BPR             0.151        0.660 ± 0.012
ItemKNN         0.167        0.642 ± 0.013
TwoTower        0.173        0.680 ± 0.014
```

For each pair of models, check:

- Does the sampled ranking agree with the full ranking? (Same model wins under both?)
- If it disagrees, is the disagreement significant (the full-HR delta is outside the sampled-HR CI)?

**Expected finding:** at least one pair of adjacent-in-score models will have their ranking flipped or indistinguishable in sampled evaluation but clearly separated under full evaluation. ItemKNN and BPR are common candidates for this; so are two closely-tuned baselines.

### Part 4 — implement and apply the bias correction

Implement the two corrections from chapter 02 / the paper:

1. **Bernoulli correction** (naive). Given sampled rank `r_sampled ∈ {1, ..., n}`, estimate `r̂_full = ((r_sampled − 1) / (n − 1)) * (|I| − 1) + 1`. Compute HR@10 and NDCG@10 on `r̂_full`.
2. **Unbiased estimator** (Krichene & Rendle Eq. (10) for HR@K). For each sampled observation `(u, r_sampled)`, the paper gives a formula for `P̂(r_full = r | r_sampled, n, |I|)` assuming uniform sampling without replacement. The corrected HR@K is `Σ_r (M(r) · P̂(r_full = r | ...))`. For HR@K where `M(r) = I[r ≤ K]`, the sum simplifies to a closed-form hypergeometric expression. Implement this.

Add a `sampled_hr_corrected` and `sampled_ndcg_corrected` column to the Part 3 table.

**Expected finding:** the corrected sampled metric is numerically closer to the full-catalogue metric than the naive sampled metric, but still not exactly equal. Report the residual error.

### Part 5 — write-up

In `results.md`:

- Reproduce the sort order of models under full-catalogue vs. sampled HR@10 (as a table).
- Name any pair of models whose ranking flipped or became ambiguous.
- Report the residual error of the corrected estimator on each model.
- Write 4 – 6 sentences explaining the practical consequence: if you were advising a team reading a paper that reports sampled HR@10, what would your guidance be?

### Part 6 — deliverables

Place all files under `lessons/mod-110-evaluation-and-online-experimentation/exercises/exercise-02/your-work/`:

1. `eval_full.py` — full-catalogue scorer and HR/NDCG computation.
2. `eval_sampled.py` — sampled scorer (with the 10-seed replication) and naive sampled HR/NDCG.
3. `corrections.py` — Bernoulli and Krichene-Rendle unbiased corrections.
4. `replicate.ipynb` or `replicate.py` — runs the full experiment end-to-end.
5. `results.md` — the write-up with the comparison table and conclusions.

## Starter guidance

- **Keep MovieLens-1M small.** With 6 K users and 3.7 K items, full-catalogue eval is ~22 M scoring ops; a vectorised NumPy / Torch implementation does this in seconds for MF and linear models. Avoid Python loops.
- **Train-set observed items.** The sampled-eval negative sampling should exclude items the user has *already consumed in training*; otherwise the "negatives" include positives the model correctly rates highly and the sampled metric is further biased. Exclude `train_observed(u) ∪ {i*}` from the negative pool.
- **The paper's Equation (10).** Rendle & Krichene's Section 4.3 gives the unbiased HR@K formula as a conditional probability over sample composition. The clean way to implement: for each `(u, r_sampled)`, iterate `r_full = 1 ... |I|`, compute the hypergeometric probability that `r_sampled − 1` of the `|I| − r_full` lower-scored items were drawn into the sample of `n − 1`, multiply by `I[r_full ≤ K]`, sum. For K=10 this is O(|I| · K) per user; for K=10 and |I| = 3700 it's trivial.
- **Random and popularity as sanity checks.** Full-catalogue HR@10 for the random baseline should be `10 / |I| ≈ 0.0027` (match within noise); popularity should be meaningfully higher. If your random isn't matching this, the eval is wrong.
- **Expect BIG gaps.** Full HR@10 for a tuned MF on MovieLens-1M is around 0.15; sampled HR@10 with N=100 is around 0.65. Don't let the sampled number look suspicious — it is a fingerprint of the protocol, not a bug.

## Acceptance criteria

- All 3 – 5 models are evaluated under both protocols with results reported in a single table.
- At least one pair of models in your comparison table has a sampled-vs-full ranking ambiguity (full says A > B with CI excluding zero; sampled says A ≈ B or B > A with the gap inside the std over seeds). If no flip occurs, add a model (or use ItemKNN with different k values as "two tunings of the same model") to produce one.
- Bernoulli correction and Krichene-Rendle unbiased correction are implemented and the corrected numbers are reported.
- The corrected metric is numerically closer to full-catalogue than the raw sampled metric. Name the residual error.
- `results.md` contains the comparison table, the flip identification, and the practical-guidance paragraph.

## Stretch goals

- Replicate on a second dataset (Amazon-Books subset, Yelp, Pinterest) and show the finding is dataset-general.
- Sweep N ∈ {10, 100, 1000, |I|} and plot HR@10 vs. N, with the full-catalogue line as a horizontal asymptote. The curve is informative about what sample size would be needed for the sampled metric to approximate full.
- Try popularity-weighted negative sampling (instead of uniform) and show the bias is *worse*: sampled HR@10 now reflects a mixture of model quality and popularity fit.
- Compute Pearson / Spearman correlation between full and sampled HR@10 across a large bank of models (e.g., 20 variants of MF with different hyperparameters). Compare to the paper's reported `0.3 – 0.5` correlation.
- Build a leaderboard renderer that flags sampled metrics with a warning banner ("⚠ Sampled HR@10 — see Krichene-Rendle KDD 2020") so your team's internal benchmark pages can't accidentally mix them with full metrics.
- Investigate the ordering impact on NDCG@10 specifically (not just HR@10). NDCG@10 is more sensitive to the rank of the positive within the top-K; the flip may be more or less common.
