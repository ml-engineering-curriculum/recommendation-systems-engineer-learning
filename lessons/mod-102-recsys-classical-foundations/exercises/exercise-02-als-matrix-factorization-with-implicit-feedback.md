# exercise-02: ALS Matrix Factorization With Implicit Feedback

**Estimated effort:** 2 hours

## Objective

Train implicit-feedback ALS on the MovieLens-25M, Amazon Reviews 2023 (*Books* or *Grocery* subset), and Yelp datasets, and compare the quality of the resulting embedding-based retrieval against the item-KNN baseline from exercise 01 on the **same train / test split**. You should come away with a tuned ALS model on each dataset, an honest per-dataset comparison table, and operational intuition for how the Hu-Koren-Volinsky knobs behave.

## Prerequisites

- Chapters 02 and 03 of this module.
- Exercise 01 completed (the KNN baseline table is reused here).
- `implicit` installed (`pip install implicit`). Spark MLlib ALS is an optional alternative path (see stretch goals).
- Datasets:
  - MovieLens-25M (as in exercise 01).
  - Amazon Reviews 2023 (Hou et al., 2024) — pick one category, cite the exact HuggingFace dataset snapshot or the official download URL. Confirm the SHA-256 of the raw files.
  - Yelp Open Dataset — download from <https://www.yelp.com/dataset>. Cite the version date.

## Steps

1. **Reuse the split from exercise 01.** For MovieLens, the time-based 80/20 user-wise split carries over. For Amazon Reviews 2023 and Yelp, define the equivalent: for each user, hold out the last 20 % of interactions by timestamp. Freeze the split files.
2. **Shape the implicit-feedback matrix.** For each dataset, define what counts as a positive interaction and what the confidence count is.
   - MovieLens-25M: any rating ≥ 1 is a positive; `count = rating`.
   - Amazon Reviews 2023: a review is a positive; `count = 1` (or use `verified_purchase` as an uplift).
   - Yelp: a review is a positive; `count = 1`.
   Document the choice and its rationale in your README.
3. **Train ALS with `implicit`.** Use `implicit.als.AlternatingLeastSquares`. Fit with default confidence-transform (built-in). Try `factors ∈ {32, 64, 128, 256}`, `regularization ∈ {0.01, 0.05, 0.1}`, `alpha ∈ {1, 10, 40, 100}`, `iterations=15`. Grid-search or run a small Optuna study for ~50 trials.
4. **Evaluate on the same metrics as exercise 01.** Recall@10, NDCG@10, MAP@10, MRR. **Full-catalog evaluation** — do not sample negatives (see chapter 08). Full-catalog Recall over the Amazon catalog is expensive; `model.recommend` scored in batches is the practical approach.
5. **Produce the per-dataset comparison table.** Columns per dataset: Recall@10, NDCG@10, MAP@10, MRR, training time, model size. Rows: TopPop (sanity), item-KNN best from exercise 01, ALS best, and the five highest-scoring ALS hyperparameter configs ranked by Recall@10.
6. **Instrument the knobs.** Produce two learning-rate-style plots:
   - Training loss vs ALS iteration for each dataset.
   - Validation NDCG@10 vs `factors ∈ {32, 64, 128, 256, 512}` at the best `(alpha, regularization)` per dataset. Identify the overfitting elbow.
7. **Write the one-page interpretation.** Where did ALS beat item-KNN? Where didn't it? What happened to `alpha` as dataset density changed? What happened to the regularisation at larger `factors`? Does your result match chapter 03's claim that implicit ALS is a strong baseline?

## Starter guidance

- `implicit.als.AlternatingLeastSquares(use_gpu=True)` is dramatically faster on Amazon-scale data; pass the right `cuvs` / `pylibraft` dependencies.
- Spark `regParam` and `implicit` `regularization` are **not** the same scale (chapter 03). If you choose to run Spark ALS as a cross-check, grid each library's regulariser in its own space.
- Memory: at `factors=256` and `|U| + |I| = 10^8`, the dense factor matrices are ~100 GB. You will not reach this on MovieLens; you may on Amazon depending on category. Fall back to a smaller category or `factors=128`.
- Keep the **exact ordering** of your train / test split files identical to exercise 01 for MovieLens. The point is to produce a directly comparable number.

## Acceptance criteria

- Reproducible training script that reads the saved splits, trains ALS on each dataset, and writes the comparison table.
- Three per-dataset result tables (one each for MovieLens-25M, Amazon Reviews 2023, Yelp) with the rows listed in step 5, saved as CSV and pretty-printed in the README.
- At least one hyperparameter plot per dataset.
- Full-catalog evaluation; **no sampled negatives**.
- Pinned dependency versions.
- A README paragraph that explains the differences in winning hyperparameters across datasets in terms of dataset density and signal-to-noise.

## Stretch goals

- Repeat the exercise with Spark MLlib ALS on a locally running Spark cluster or Databricks Community Edition. Report whether the Spark and `implicit` numbers agree within the noise band after independent hyperparameter tuning in each framework — this is a real reproducibility check.
- Add logistic MF (`implicit.lmf.LogisticMatrixFactorization`) to the table. Discuss which objective fits which dataset.
- Serve the trained user and item factors through FAISS (install `faiss-cpu` or `faiss-gpu`) and measure the top-10 retrieval latency per request. This is the bridge to mod-104.
- Produce per-user *coverage* metrics: what fraction of the catalog is ever recommended? ALS vs item-KNN here is a telling comparison on the long tail.
