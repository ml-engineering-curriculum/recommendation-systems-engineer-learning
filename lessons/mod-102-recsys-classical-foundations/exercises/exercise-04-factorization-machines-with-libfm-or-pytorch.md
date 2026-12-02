# exercise-04: Factorization Machines with libFM or PyTorch

**Estimated effort:** 2 hours

## Objective

Train a Factorization Machine on a **tabular** MovieLens-25M feature set (user ID + item ID + context features: genre multi-hot, year bucket, hour-of-day bucket, user activity bucket) and compare it against the ID-only BPR-MF model from exercise 03 and the item-KNN baseline from exercise 01. Along the way, implement the degree-2 FM pairwise interaction in PyTorch end-to-end so you understand the algebraic identity in chapter 05, and cross-check against a reference implementation (libFM or `pytorch-fm`).

The learning goal is to feel that FM is **exactly MF plus side features**, and that the side features matter mostly through the **feature-interaction** term — not merely by adding linear weights.

## Prerequisites

- Chapter 05 of this module.
- Exercises 01, 02, 03 completed (baselines table).
- PyTorch installed.
- One of: libFM (<https://github.com/srendle/libfm>), xLearn, or `pytorch-fm` (<https://github.com/rixwew/pytorch-fm>) for the cross-check.

## Steps

1. **Build the tabular feature table.** Join `ratings.csv`, `movies.csv`, and (optionally) `tags.csv` from MovieLens-25M. For each interaction row, produce:
   - `user_id` (one-hot — but represented as a feature index, not a dense vector).
   - `item_id` (one-hot).
   - `genre_*` (multi-hot — a movie has one or more of ~20 genres).
   - `year_bucket` (decade bucket: `[1950–1959], [1960–1969], …`).
   - `hour_of_day` (0–23 from the `timestamp`).
   - `user_activity_bucket` (how many ratings the user has in the training set, log-bucketed).
   Save the (feature_indices, feature_values) sparse representation.
2. **Implement a degree-2 FM in PyTorch** following chapter 05's one-screen reference. Confirm the pairwise interaction is computed via the Rendle linear-time identity, not the O(n²) double loop.
3. **Train with two losses.**
   - Logistic (binary CE) on (interacted = 1, uniform negative = 0).
   - BPR pairwise (reuse your scorer-agnostic loss from exercise 03 if you wrote it that way).
   Pick factors=64, lr=0.01, 30 epochs, batch_size=1024. Use the same MovieLens split from exercises 01–03.
4. **Cross-check with a reference implementation.** Pick one of libFM, xLearn, or `pytorch-fm`, feed it the same feature table, and record its Recall@10 / NDCG@10 / MAP@10 on the same held-out set.
5. **Ablate the side features.** Train three variants of the PyTorch FM:
   - **ID-only.** Only `user_id` and `item_id`. This should reproduce BPR-MF / logistic MF from exercise 03.
   - **ID + linear side features (no interaction).** Set the FM's `v` for side features to zero but keep `w`. Measures the pure linear contribution.
   - **Full FM (ID + side features + interactions).** The headline configuration.
   Compare Recall@10 / NDCG@10 across the three and attribute the lift.
6. **Add to the baselines table from exercises 01–03.** Rows added: FM-logistic, FM-BPR, FM-id-only, FM-id-plus-linear, reference-implementation-FM.
7. **Write the one-page interpretation.** How much of the lift over BPR-MF came from linear side features vs the pairwise interaction? Does this match chapter 05's claim that the interaction term carries the benefit? Where did the reference implementation agree / disagree with your PyTorch version? If they disagree by more than 1–2 % absolute NDCG, what explains the gap?

## Starter guidance

- Feature hashing is optional for MovieLens-25M (the one-hot feature space fits in memory); use real indices to keep the exercise interpretable.
- For logistic loss with negative sampling, draw 1 negative per positive; this lands the FM in the same regime as the BPR-MF baseline.
- libFM expects LIBSVM-format text input. `pytorch-fm` accepts tensors directly; it is the faster path if you want to minimise tooling friction.
- Multi-hot features (genre) should be encoded with equal normalised values summing to 1 per row (or raw counts); try both and record which normalisation worked better.
- Keep the field grouping documented in the README — Field-aware FM (xLearn) uses it, and you want it available for the stretch goals.

## Acceptance criteria

- Reproducible training script with pinned dependencies.
- Five FM rows added to the module comparison table (three ablations + two loss variants + one reference-implementation cross-check).
- An ablation table for step 5 clearly separating ID-only, ID+linear, full-FM.
- README paragraph attributing the lift to linear side features vs the pairwise interaction, with numbers.
- Full-catalog evaluation; no sampled negatives.

## Stretch goals

- Train a Field-aware FM in xLearn on the same feature set. Compare quality lift and parameter count. Does the per-field embedding pay for itself here?
- Extend to a shallow DeepFM: FM block + 3-layer MLP sharing the same feature embeddings (`pytorch-fm` has a ready implementation). Compare against your PyTorch FM. Is the deep head worth it on MovieLens? (Prediction: barely — see chapter 06's reproducibility critique.)
- Train on Amazon Reviews 2023 (one category) with brand / category / price-bucket side features. The feature palette is richer; expect the FM to pull further ahead of BPR-MF here.
- Cold-start test: set aside a slice of items whose only training representation is the content features (no `item_id` has ever appeared). Measure Recall@10 against these cold items. This is the exercise 06 bridge.
