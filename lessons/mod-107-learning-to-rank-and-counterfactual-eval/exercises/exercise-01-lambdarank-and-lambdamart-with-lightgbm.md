# exercise-01: LambdaRank and LambdaMART with LightGBM

**Estimated effort:** 2 hours

## Objective

Reproduce the LambdaMART baseline from chapters 02 – 03 on a public LTR benchmark. The output is a working training pipeline, a trained LightGBM `lambdarank` model, and an evaluation report comparing **NDCG@5 / @10 / @20** and **MRR** against a pointwise BCE baseline, a RankNet-style `lambdarank_pair` baseline, and an XGBoost `rank:ndcg` comparator.

The emphasis is on the *engineering discipline* that makes LTR actually work — correct `group` vectors, honest NDCG computation, hyperparameter interactions — not on beating any particular leaderboard. This exercise is the **baseline** that exercises 02 (TF-Ranking neural) and 04 (IPS-LTR) ablate against.

## Prerequisites

- Chapters 02 and 03 of this module (LambdaRank / LambdaMART derivation; LightGBM and XGBoost LTR APIs).
- mod-102 of this track for the GBM / logistic-regression baselines the pointwise BCE comparator uses.
- Python 3.10+, `lightgbm >= 4.0`, `xgboost >= 2.0`, `pandas`, `numpy`. CPU-only is fine — LambdaMART trains in minutes on MSLR-WEB10K.
- One of the standard public LTR benchmarks: **MSLR-WEB10K** (recommended; ~10 000 queries, 136 features, ~5 GB uncompressed), **MSLR-WEB30K** (larger; needs more memory), or the **Yahoo! Learning to Rank Challenge Set 1** (if you have access).

## Problem statement

Train a LightGBM `lambdarank` model on MSLR-WEB10K's fold 1, and build an evaluation harness that reports NDCG@{5, 10, 20} and MRR on the held-out test split. Then run three ablations on the same data:

1. **Pointwise BCE comparator** — LightGBM `binary` objective trained on `label > 0` as the positive class. Evaluates whether the LTR objective actually helps vs. "just train a classifier and sort by score".
2. **RankNet-style pairwise comparator** — XGBoost `rank:pairwise`. Evaluates whether NDCG-aware weighting (LambdaRank) actually helps over plain pairwise logistic.
3. **XGBoost `rank:ndcg` comparator** — the second production LTR library. Evaluates library-to-library consistency.

Report all metrics in a single table and name the observed deltas.

## Requirements

### Part A — data preparation

1. Download MSLR-WEB10K (free from the Microsoft Research LTR Datasets page). Use fold 1 — `train.txt`, `vali.txt`, `test.txt` — in the standard LETOR text format (`<label> qid:<qid> 1:<f1> 2:<f2> ...`).
2. Load into numpy arrays `(X, y, qid)` for each split. Use `sklearn.datasets.load_svmlight_file(..., query_id=True)` or a hand-rolled parser; verify `qid` is monotone increasing and `len(X) == len(y) == len(qid)`.
3. Convert `qid` into a `group` vector: `group[i] = count of rows with the i-th unique qid, in order`. Confirm `sum(group) == len(X)`.
4. Report `|queries_train|`, `|queries_test|`, average candidates per query, max candidates per query, label-value distribution (should be integers in `{0, 1, 2, 3, 4}`).

### Part B — LightGBM `lambdarank` baseline

1. Train with the hyperparameters from chapter 03 as the starting point: `num_leaves=127, learning_rate=0.05, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=5, lambdarank_truncation_level=20`.
2. Use early stopping on the validation NDCG@10 with a 100-round patience.
3. Log the validation NDCG@{5, 10, 20} per 50 rounds; plot the learning curve.
4. Report the chosen `num_boost_round` (where the curve plateaued).

### Part C — your own NDCG computation

Do not trust LightGBM's reported NDCG for the final evaluation. Implement NDCG@K yourself (chapter 03 has the exact formula — `gain = 2^grade − 1`, `discount = 1 / log₂(1 + rank)`, IDCG is the ideal DCG for that query, final metric is DCG / IDCG averaged across queries).

Unit-test your implementation on toy inputs:
- A perfect ranking (predictions match true relevance) → NDCG@K == 1.0.
- A reversed ranking → NDCG@K < 1.0 and monotonically increasing in K.
- An all-zero-grade query → NDCG@K undefined; mask it out of the average or return 0.

### Part D — ablations

Reuse the same splits and the same NDCG implementation to evaluate:

1. **Pointwise BCE** — LightGBM `objective=binary`, with `label=(grade > 0).astype(int)`. Train with the same tree / regularisation hyperparameters. Produce scores, sort by score per query, compute NDCG.
2. **XGBoost `rank:pairwise`** — RankNet-style; no metric weighting. Use `eta=0.05, max_depth=8, min_child_weight=50` as rough equivalents to the LightGBM settings.
3. **XGBoost `rank:ndcg`** — LambdaMART in XGBoost.

For each model, also report the training wall-clock on your hardware.

### Part E — deliverables

Place all files under `lessons/mod-107-learning-to-rank-and-counterfactual-eval/exercises/exercise-01/your-work/`:

1. `data.py` — MSLR loader + `group`-vector construction.
2. `metrics.py` — NDCG@K and MRR implementations + unit tests.
3. `train_lgb.py` — LightGBM `lambdarank` training.
4. `train_ablations.py` — pointwise BCE + XGBoost comparators.
5. `results.md` — comparison table + 2 – 3 sentences on what you observed.

The `results.md` table must have at least these rows:

| model | library | objective | NDCG@5 | NDCG@10 | NDCG@20 | MRR | train time |

## Starter guidance

- **Smoke-test the `group` vector before training anything.** Shuffle the `group` vector randomly, train for 10 rounds, and verify validation NDCG@10 collapses by 2× or more. If it doesn't, LightGBM isn't using the groups.
- **Start small, scale up.** First train on a 1000-query subset for 10 rounds to shake out bugs; then scale to the full 10 000 queries.
- **Watch for the `label_gain` surprise.** LightGBM's default `label_gain` matches NDCG's `2^grade − 1`; if you change grade encoding (e.g., scale to `[0, 1]`), you also need to update `label_gain` or the gradient re-weighting will be wrong.
- **Compute NDCG on `(qid, score, grade)` rows**, not on the LightGBM metric. The library's NDCG and yours should agree on toy inputs; on real data small discrepancies (< 1 %) are normal.

## Acceptance criteria

- All five deliverables present under your working directory.
- Your NDCG implementation passes the three unit tests in Part C.
- LightGBM `lambdarank` achieves **NDCG@10 ≥ 0.44** on MSLR-WEB10K fold 1 test split (approximate published-baseline range from chapter 03).
- The ablation table shows **LambdaMART > RankNet pairwise > pointwise BCE** on NDCG@10, as expected from chapter 02's analysis. If pointwise BCE beats LambdaMART, debug — this is typically a `group`-vector bug or an NDCG-computation bug.
- `results.md` names at least two of: (a) the LambdaMART-vs-pointwise NDCG delta, (b) the LambdaMART-vs-pairwise delta, (c) the LightGBM-vs-XGBoost library consistency, (d) the training wall-clock profile.

## Stretch goals

- Sweep `num_leaves ∈ {31, 63, 127, 255}` × `min_data_in_leaf ∈ {10, 50, 200}`; report the NDCG@10 surface. Chapter 03 named these as two of the five hyperparameters that matter — confirm empirically.
- Add a **feature-importance analysis** (LightGBM's split / gain-based importance). Report the top-10 features; they should be dominated by click-through-rate features and body-match features for web-search LTR.
- Reproduce on **MSLR-WEB30K** (the larger sibling) and report whether the NDCG numbers improve with scale.
- Add the **LightGBM `rank_xendcg`** objective (Bruch, Han, Bendersky, Najork, 2020) as a fourth ablation; it is the cross-entropy variant mentioned in chapter 03.
- Serialise the trained LightGBM model, load it in a fresh Python process, and measure per-row predict latency. Compare to the XGBoost model's latency.
