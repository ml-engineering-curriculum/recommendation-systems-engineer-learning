# exercise-01: Two-Tower Retrieval with TFRS and Sampled Softmax

**Estimated effort:** 3 hours

## Objective

Train the baseline two-tower retrieval model from chapter 02, end-to-end, on an open dataset. The output is a working training pipeline, a trained user tower + item tower, a materialised item-embedding table, and recall@K on a held-out set. The exercise is the *baseline* — subsequent exercises (02 on negatives, 03 on ANN sweep, 04 on hybrid) extend this.

The emphasis is on getting the *recipe* right — L2 normalisation, temperature, sampling-bias correction via `candidate_sampling_probability`, `remove_accidental_hits` — not on beating a benchmark.

## Prerequisites

- Chapter 02 (two-tower + sampled softmax) and chapter 03 (negatives) of this module.
- Chapter 06 of mod-102 (neural CF / reproducibility critique) for the "don't skip the baseline" discipline.
- Python 3.10+, TensorFlow 2.x and TensorFlow Recommenders (TFRS) *or* PyTorch 2.x. The chapter uses TFRS as the canonical reference; a PyTorch implementation that reproduces the same math is acceptable.
- One of: MovieLens-25M, Amazon Reviews 2023 (one category: Books, Movies_and_TV, or Electronics), or another public interaction dataset with timestamps and ≥1 M interactions. MovieLens-25M is recommended for its tractability.
- ≥ 8 GB RAM; a single modern CPU is enough (GPU is a small time-save).

## Problem statement

Build a two-tower neural retrieval model trained with in-batch sampled softmax plus the Yi et al. 2019 sampling-bias correction, materialise item embeddings, and evaluate recall@10 and recall@100 on a held-out temporal split.

The exercise deliberately does *not* include mixed negatives, hard negatives, or ANN serving — those are exercises 02 and 03. This exercise is the baseline that the ablations extend.

## Requirements

### Part A — data and splits

1. Load the chosen dataset. Keep (`user_id`, `item_id`, `timestamp`) triples at minimum; `rating` optional.
2. Apply an implicit-feedback filter: keep interactions with rating ≥ 4 (if explicit) or every interaction (if implicit). Deduplicate.
3. Chronological split: 80 % train, 10 % val, 10 % test, split *per user* by timestamp. No user bleed across splits.
4. Compute and persist two small tables:
   - `item_vocab.csv`: `item_id` → integer index, with item count per split.
   - `item_frequency.csv`: `item_id` → count-based probability `p_j` used by the Yi et al. correction. This is the training-set popularity proxy.

### Part B — tower implementation

In your framework of choice:

1. **UserTower.** Inputs: `user_id` (embedded), one or two categorical / sequential features (e.g., genre preferences, last-N interactions). MLP with 2 hidden layers, final projection to `d = 32 or 64`. L2-normalise the output.
2. **ItemTower.** Inputs: `item_id` (embedded), `category` or `genre`. Same depth and output dim as the user tower. L2-normalise the output.
3. **Scoring.** Dot product of the two L2-normalised vectors, divided by a trainable or fixed temperature `τ` (default `0.1`).

### Part C — training with the correction

1. Build a `tf.data` / PyTorch `DataLoader` pipeline that yields batches of `(user_features, positive_item_features, positive_item_id)` with batch size `≥ 1024`.
2. Compute the in-batch `B × B` score matrix.
3. Attach the per-column `log p_j` correction (Yi et al. 2019) by looking up each positive item's frequency from `item_frequency.csv`. For TFRS, pass this as `candidate_sampling_probability`.
4. Apply `remove_accidental_hits` logic — mask any in-batch column whose item ID equals the positive on another row (TFRS does this automatically with the flag; PyTorch implementations set the corresponding logit to `−∞`).
5. Loss: softmax cross-entropy with the diagonal as labels.
6. Train for enough epochs that validation recall@100 plateaus. Log loss and validation recall@K each epoch.

### Part D — materialisation and evaluation

1. After training, run the item tower over the full item vocabulary and persist a `(item_id, embedding)` Parquet file.
2. Run the user tower over the test-split users (pick the latest-in-training user state).
3. For each test user, compute the top-100 items by dot product against the materialised item embeddings. **Use exact search here, not ANN**; the ANN sweep is exercise 03.
4. Compute and report:
   - `recall@10`, `recall@50`, `recall@100` (fraction of held-out positives in the top-K).
   - Catalog coverage at K=100 (fraction of items that appear in any user's top-100).
   - Mean retrieval latency (exact dot-product, per user).

### Part E — deliverables

1. Training script (`train.py`), tower definitions (`model.py`), data pipeline (`data.py`), evaluation (`eval.py`).
2. Checkpoints for the trained towers.
3. `item_embeddings.parquet` for the catalog.
4. A `results.md` reporting the recall numbers, coverage, and training notes (loss curves, time per epoch, hyperparameters pinned).
5. A `README.md` describing how to reproduce — `python train.py --dataset movielens-25m --d 64 --epochs 10` style.

## Starter guidance

- **Reproduce the chapter-02 TFRS skeleton first.** Make sure the trivial model with `candidate_sampling_probability` passed through runs before adding any feature engineering.
- **L2-normalise both towers** and pick `τ ∈ [0.05, 0.2]`. A common bug is unnormalised outputs; the loss will still decrease but the embedding space won't be useful.
- **Measure recall@K with exact search.** A common early mistake is to use TFRS's `FactorizedTopK` (ANN-backed) for evaluation, which hides ANN-introduced recall loss in the numbers. Exact dot-product on the materialised item table is the clean evaluation baseline.
- **Pin a seed.** The seed affects which items end up in which batch and therefore the stochastic negatives. Reproducibility at this stage saves hours in exercises 02 and 03.
- **Don't try to beat the literature.** The paper numbers are on proprietary data; your recall@100 on MovieLens-25M with this baseline will be in the vicinity of established public baselines (see TFRS example notebooks). The point is the recipe, not the magnitude.

## Acceptance criteria

- All four deliverables shipped under the exercise directory.
- `recall@10`, `recall@50`, `recall@100` reported and sanity-checked (`recall@K` is monotonically increasing in K).
- Yi et al. correction verifiably in effect: the training log includes a per-step `mean(log q_y)` value, and the loss is computed on corrected logits. A control run *without* the correction is run and the two are compared — the corrected run should not catastrophically down-weight popular items in the top-K.
- Catalog coverage at K=100 is reported. Expect modest coverage on the baseline (many popular items in many top-Ks).
- L2 normalisation and temperature are explicit, documented, and in the code — not implicit.
- `item_embeddings.parquet` matches the model's output within float tolerance when re-run — i.e., deterministic materialisation.

## Stretch goals

- Replace MLP with a shallow transformer (one encoder layer) as the user encoder over the last-N interactions.
- Add a `category` feature via its own embedding on both sides and measure the recall uplift.
- Export the towers to ONNX and verify numeric parity with the training checkpoint.
- Produce a per-user `K=10` output from the test split and compare qualitatively against an item-KNN baseline from mod-102; the two should overlap but differ in predictable ways.
- Implement a sanity test that recovers the Covington et al. 2016 architecture — three-layer feed-forward on user features — and verify it trains to a sensible recall.
