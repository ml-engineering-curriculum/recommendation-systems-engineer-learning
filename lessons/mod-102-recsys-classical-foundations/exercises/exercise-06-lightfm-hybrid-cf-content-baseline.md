# exercise-06: LightFM Hybrid CF + Content Baseline

**Estimated effort:** 2 hours

## Objective

Train a hybrid CF + content LightFM model on MovieLens-25M (plus one of Amazon Reviews 2023 or Yelp if time permits), with two evaluation protocols: (a) warm in-matrix held-out, same as the earlier exercises, and (b) **cold-item** held-out — items whose interactions have been removed entirely from the training set so only their content features remain. The learning goal is to feel, numerically, when the content features matter and when they do not.

## Prerequisites

- Chapter 07 of this module.
- Exercises 01–03 completed (baselines table).
- `lightfm` installed (`pip install lightfm`).
- MovieLens-25M (as in exercise 01); optionally Amazon Reviews 2023 / Yelp from exercise 02.

## Steps

1. **Prepare the feature table.** For MovieLens-25M:
   - User features: `user_activity_bucket` (log-bucketed interaction count), optional `avg_rating_bucket`.
   - Item features: `genre_*` (multi-hot across ~20 genres), `year_bucket`.
   Use `lightfm.data.Dataset` to assemble `user_features` and `item_features` sparse matrices. Include the identity one-hot in both.
2. **Reuse the warm split from exercises 01 / 02** for the in-matrix evaluation. For the cold-item split: pick the 10 % of items with the most recent `first-interaction timestamp` as the cold set. Remove **all** interactions on cold items from the training set. Users who interacted with any cold item during the held-out window become the cold-item evaluation audience.
3. **Train four model variants with LightFM, all with the WARP loss:**
   - **CF-only.** `item_features = user_features = None` (identity one-hot). Should approximate BPR / WARP-MF from exercise 03.
   - **Content-only.** Pass `item_features` with the **identity column removed**. Pure content retrieval.
   - **Hybrid.** Full user + item features including the identity. The paper's recommendation.
   - **Hybrid (normalize=False).** Same but with `Dataset.build_item_features(..., normalize=False)`. Measures the normalisation discussion in chapter 07.
4. **Evaluate on both protocols.**
   - Warm in-matrix: Recall@10, NDCG@10, MAP@10 against the exercise-02 split. Full-catalog.
   - Cold-item: Recall@10, NDCG@10, MAP@10 restricted to the cold item set for users in the cold-item audience. Candidate pool is cold items only.
5. **Build the comparison table.** Rows: CF-only, content-only, hybrid, hybrid-no-normalize, popularity baseline, item-KNN best from exercise 01, BPR-MF best from exercise 03. Columns: warm Recall@10, warm NDCG@10, cold-item Recall@10, cold-item NDCG@10, training time.
6. **Write the one-page interpretation.** Where did the hybrid beat pure CF on warm items? Did it? Where did it beat pure content on cold items? Did `normalize=False` help or hurt? What happened to popularity — is the "content-features-only popularity" baseline (chapter 07) competitive on cold items?
7. **Record cold-item coverage.** What fraction of cold items appear in at least one user's top-10 under the hybrid vs under content-only vs under CF-only? This is the number that matters for the fairness / exposure discussion in mod-112.

## Starter guidance

- Use `lightfm.evaluation.precision_at_k`, `recall_at_k`, and `auc_score` for warm. For cold, you will need to write a candidate-restricted top-k loop — `model.predict(user_ids, item_ids, item_features=cold_item_features, user_features=user_features)` returns raw scores you can rank.
- For the cold-item split: the key invariant is that **no interaction involving a cold item** is in the training interactions matrix. Double-check this with a set-intersection assertion before training.
- WARP's default `max_sampled` (10) is typically fine; raise it to 30 for heavy datasets.
- Content-only is almost never a practical production model; it is here as a floor baseline so you can quantify the hybrid's lift over it.
- Reproducibility: seed `np.random` and LightFM's `random_state`.

## Acceptance criteria

- Reproducible training script with pinned dependencies.
- Two comparison tables: warm in-matrix and cold-item held-out.
- A cold-item coverage number per model (fraction of cold items ever recommended in anyone's top-10).
- Full-catalog evaluation; no sampled negatives.
- README paragraph covering: does the hybrid beat pure CF on warm items? Does it beat pure content on cold? What is the cold-item coverage cost of being purely CF? Why does `normalize=False` win (or not)?

## Stretch goals

- Repeat on Amazon Reviews 2023 (one category) with brand / category / price-bucket features. Content signal is stronger here; expect the hybrid lift to grow.
- Serve the trained user and item embeddings via FAISS with a filter mask that forces a quota of cold items in the top-k. This is the "cold-start retrieval tower" from chapter 07's cascade discussion.
- Add a Field-aware FM baseline (xLearn) on the same content features and compare against LightFM. Both encode per-feature embeddings; the shape of the result tells you where the "hybrid" story depends on model class.
- Extend the cold-item evaluation to **cold users** (users whose only training representation is their user-side features). This exposes a second kind of cold-start the module does not teach — useful setup for mod-103's feature-store discussion.
