# exercise-01: Offline Metric Slate Authoring with Wilson CIs

**Estimated effort:** 2 hours

## Objective

Author the team's offline-metric slate as a working artefact: a Python module that computes the canonical slate of recsys metrics (HR@K, Recall@K, NDCG@K, MRR, logloss) with attached confidence intervals (Wilson for rates, paired-bootstrap for ranking / calibration) and slice-level tables (user-tier, item-tier, temporal). The slate is the piece every later exercise in this module and in mod-107's launch gate will depend on.

By the end of the exercise, you should have a reusable `metric_slate.py` that, given two models' per-user prediction output, produces the full slice-level comparison table with CIs that a launch proposal would attach.

## Prerequisites

- Chapter 01 of this module (The Offline Metric Slate).
- Python 3.10+, `numpy`, `scipy`, `pandas`.
- MovieLens-1M or Amazon-Books-small dataset (the exact choice doesn't matter for this exercise; something you can leave-one-last-out split locally).
- Two trained recommender models to compare. Any of: popularity baseline, BPR (from `implicit` or a scratch implementation), ItemKNN. The point is to have two ranked lists per user, not to train state-of-the-art models.

## Problem statement

### Part 1 — the metric computations

Implement the following in `metric_slate.py`. Every function must take `topk_indices: np.ndarray [n_users, K]` (model's top-K item indices per user) and `ground_truth: np.ndarray [n_users]` (held-out positive item index per user) in the simplest leave-one-out case, and return a float.

1. `hr_at_k(topk_indices, ground_truth) -> float` — fraction of users whose positive is in the top-K.
2. `ndcg_at_k(topk_indices, ground_truth, K) -> float` — standard NDCG@K with binary relevance. The positive gets gain `2^1 − 1 = 1` at its position; non-positives contribute 0. IDCG for a single positive is 1.
3. `mrr(ranked_indices, ground_truth) -> float` — pass the full ranked list per user (not top-K) and return mean of `1 / rank` where `rank` is 1-indexed position of the positive; 0 if not in list.
4. `recall_at_k(topk_indices, ground_truth_set_per_user, K) -> float` — generalise HR@K to multiple relevant items per user. For MovieLens leave-one-out this reduces to HR@K; include the multi-positive version for later use.
5. `logloss(probs, labels) -> float` — standard binary cross-entropy. Clip probs to `[1e-7, 1 − 1e-7]`.

Validate each against a textbook example (K=3 list, 1 positive at various positions) in `tests/`.

### Part 2 — Wilson and bootstrap CIs

Add:

1. `wilson_ci(k, n, confidence=0.95) -> (lo, hi)` — Wilson score interval for `k` successes in `n` trials. Use the formula from chapter 01 (do NOT use the normal approximation).
2. `paired_bootstrap_ci(metric_per_user_A, metric_per_user_B, confidence=0.95, B=1000) -> (delta_mean, lo, hi)` — resamples the user dimension with replacement B times, computes mean per-user `A − B` on each sample, returns the mean and 2.5-th / 97.5-th percentiles. Must preserve pairing (resample the same user indices for A and B).

Unit-test the Wilson CI against known reference values (e.g., `wilson_ci(50, 100)` should match published tables within 3 decimal places; `wilson_ci(0, 100)` should give lo = 0, hi ≈ 0.037).

### Part 3 — slice-level comparison table

Write `compare_models(df_users, model_A_topk, model_B_topk, ground_truth, slices) -> pd.DataFrame` that:

- Takes a per-user DataFrame with columns including `user_id`, `user_tier` (one of `new / light / medium / heavy`), `item_tier` for the ground-truth item (`head / torso / tail`), and `exposure_date` (used to compute temporal slices).
- For each slice (overall + each user_tier + each item_tier + first-7-days / last-7-days), computes the top-line metric (NDCG@10) for model A and model B with the paired-bootstrap CI on the delta.
- Returns a DataFrame with columns `slice, n, metric_A, metric_B, delta_rel_pct, ci_lo, ci_hi, significant` where `significant` is `|ci_lo|, |ci_hi|` both excluding 0.

The output should look like the table in chapter 01's "Slicing" section.

### Part 4 — seed variance

Both models should be trained with at least 3 seeds. Extend the slate to:

- Accept a list of `(topk_indices, name)` per model, where the list represents different seeds.
- Report mean ± std of NDCG@10 and HR@10 across seeds.
- Flag when the seed-to-seed std is comparable to or larger than the observed A-vs-B delta ("the comparison is seed-noise-limited").

### Part 5 — deliverables

Place all files under `lessons/mod-110-evaluation-and-online-experimentation/exercises/exercise-01/your-work/`:

1. `metric_slate.py` — Parts 1 – 4 implementations.
2. `tests/test_metrics.py` — unit tests for each function.
3. `demo.ipynb` or `demo.py` — end-to-end: load dataset, train two baselines (popularity + ItemKNN or two different ItemKNN variants) with ≥ 3 seeds each, produce the full slice-level comparison table.
4. `metrics.md` — the slate document itself: a prose write-up (1 page) naming the metrics the slate reports, the CI methods, the slice dimensions, the seed discipline, how launches cite it. This is the document a team would commit to its model repo.

## Starter guidance

- **Wilson CI corner cases.** `n = 0` is undefined; `k = 0` and `k = n` are legitimate and should return valid non-degenerate intervals. Test these.
- **Bootstrap seed.** Fix a seed inside `paired_bootstrap_ci` so re-runs are deterministic. Document the seed in the function signature.
- **NDCG multiple-positive generalisation.** The simple single-positive version is fine for leave-one-out; if you implement the graded version for completeness, compute IDCG as the DCG of the sorted-by-grade-descending list of true-grades. For binary relevance with K positives the IDCG@K is `sum_{k=1..min(K, n_pos)} 1/log2(k+1)`.
- **Slice definitions.** User-tier thresholds depend on the dataset's activity distribution. Pick thresholds that produce roughly equal-size tiers on your data (quantiles of pre-period actions), not arbitrary round numbers.
- **Temporal slice.** If the dataset doesn't have a natural time dimension, synthesize one: split the test set into "first half of users" and "second half" ordered by `user_id` as a proxy. The point is to practise the slice discipline; the specific split can be approximate.
- **Pairing in bootstrap.** The sample indices must be the same for A and B in each bootstrap iteration. This is the whole point of "paired" bootstrap — it eliminates between-user variance in the delta.

## Acceptance criteria

- `metric_slate.py` implements all 7 functions (HR@K, NDCG@K, MRR, Recall@K, logloss, Wilson CI, paired-bootstrap CI).
- Unit tests pass. Each metric function has at least 2 fixed-input test cases (one easy, one edge).
- Wilson CI reproduces published reference values for `k=0,n=100`, `k=50,n=100`, `k=100,n=100` within 3 decimal places.
- The slice-level comparison table runs on the chosen dataset and produces at minimum 9 rows (overall + 4 user tiers + 3 item tiers + at least 1 temporal slice).
- At least 3 seeds per model; mean ± std reported.
- `metrics.md` is a 1-page prose document that could be committed to a model repo as the team's slate standard.

## Stretch goals

- Add graded-relevance NDCG (not just binary) and verify it on a dataset with ratings.
- Add ERR@K (Expected Reciprocal Rank, Chapelle et al. CIKM 2009) as an alternative to NDCG; compare the two rankings on a GBDT ranker vs. a two-tower ranker.
- Add a calibration plot (predicted CTR deciles vs. observed CTR) as a supplement to logloss. Compute the Expected Calibration Error (ECE) and the slope of the fitted calibration curve.
- Implement a Clopper-Pearson exact interval and compare its width to Wilson across a range of `(k, n)` values.
- Integrate with `scipy.stats.bootstrap` as an alternative implementation and verify that a hand-rolled paired bootstrap agrees.
- Produce a static HTML report from the slice table that a launch proposal could attach directly (jinja2 template + the DataFrame).
- Add a "min-detectable-effect" column to the slice table: given the slice's `n` and the model's observed per-user std, what effect size would this slice be powered to detect at 80 % power? This foreshadows chapter 05's MDE discipline.
