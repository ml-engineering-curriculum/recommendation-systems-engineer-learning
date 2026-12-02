# exercise-04: Feast Feature Store End-to-End with Point-in-Time Correctness

**Estimated effort:** 3 hours

## Objective

Build a Feast feature store on top of the outputs of exercises 02 and 03, exercise its three core APIs (apply, materialise, historical retrieval, online retrieval), and prove — with a golden-fixture test — that `get_historical_features` is **point-in-time correct** in the ASOF sense from chapter 06. The exercise is the canonical open-reference implementation of chapter 05; it is the one most managed-feature-store comparators (Tecton, SageMaker FS, Vertex AI FS, Databricks FS) map onto.

## Prerequisites

- Chapter 05 (Feast + managed comparators), chapter 06 (point-in-time correctness).
- Exercise 02 outputs (batch feature tables) and exercise 03 outputs (streaming feature records). You can run this exercise on *only* the exercise-02 outputs if you want to skip streaming for a first pass.
- `feast>=0.40` installed locally. A Redis instance (the exercise-03 compose stack, or a standalone `docker run redis`). SQLite is acceptable for the offline store on the local workstation; use the exercise-02 Parquet directly via the `file` source.

## Problem statement

Create a Feast repo that registers entities for `user` and `item`, feature views for the batch and streaming features produced in exercises 02 and 03, and one `FeatureService` corresponding to a hypothetical `ranker_v1`. Materialise into a Redis online store. Assemble a training set with `get_historical_features` against a labels frame and prove ASOF correctness with a golden fixture. Query the online store with `get_online_features` for a batch of 100 candidates and verify the latency and the shape.

## Requirements

### Part A — the Feast repo

Create a directory `feature_repo/` with:

1. `feature_store.yaml` pointing at:
   - Offline provider: `file` over the exercise-02 Parquet paths.
   - Online provider: Redis.
   - Registry: `registry.db` (SQLite).

2. `definitions.py` registering:
   - `user` entity with `join_keys=["user_id"]`.
   - `item` entity with `join_keys=["item_id"]`.
   - `FeatureView` `user_daily_features` pointing at `data/features/user_daily/`, with `timestamp_field="as_of"` and the smoothed CTR + dwell features from exercise 02. Set `ttl` from the exercise-01 hierarchy.
   - `FeatureView` `item_daily_features` analogously.
   - `FeatureView` `item_5min_ctr` pointing at the Iceberg / Parquet landed topic from exercise 03 (if you did exercise 03). This is a streaming feature view registered against its offline log.
   - `FeatureView` `user_last_10_clicks` similarly.
   - `FeatureService` `ranker_v1` bundling all of the above, tagged with `model=fine_rank version=1`.

### Part B — apply and materialise

```bash
feast apply
feast materialize-incremental $(date +%F)
```

Both commands must complete cleanly. The online store (Redis) should carry one row per entity after materialisation.

### Part C — ASOF correctness test

Author a test `tests/test_pit_correctness.py`:

1. Construct a tiny labels dataframe with five rows, with `user_id` and `event_timestamp` chosen to land at three distinct positions relative to known `as_of` partitions: strictly before, strictly between two partitions, and strictly after the last partition but still within `ttl`.

2. Call `store.get_historical_features(entity_df=labels, features=ranker_v1).to_df()`.

3. Assert — row by row — that the returned feature values match hand-computed expectations from the Parquet rows that satisfy `as_of ≤ event_timestamp AND as_of > event_timestamp - ttl`.

4. Add a deliberately-adversarial row where the latest `as_of` is **after** the `event_timestamp`; assert that this row's feature values are from the preceding partition, not the newest one.

This is the test that proves you have not fallen into the chapter-06 "naive left-join" trap.

### Part D — online retrieval test

Author `tests/test_online_retrieval.py`:

1. Call `store.get_online_features(features=ranker_v1, entity_rows=[{"user_id": u, "item_id": i} for i in candidate_item_ids])` with 100 candidate items and one user.

2. Assert the response shape: one value per feature per entity row; null handling for missing entities is documented.

3. Time the call across N repeats and print p50 / p99 latency. This is your local lower bound on the serving-time number chapter 05 cares about; it is not production-representative, but it tells you if the batch-shape is correct.

4. Assert that for one user and one item the returned online value matches the value in Redis directly (a transparent read-through sanity check).

### Part E — training-set assembly

Produce one real training-set shard: use exercise-02's event log to build a labels frame (positives = rating ≥ 4, negatives = rating ≤ 3 or sampled items with no interaction), run `get_historical_features`, and write the resulting frame to `data/training_sets/v1/` partitioned by day. The shard must be readable by a downstream training job (schema-only validation; no training in this exercise).

### Part F — deliverables

- `feature_repo/feature_store.yaml`, `feature_repo/definitions.py`.
- `tests/test_pit_correctness.py`, `tests/test_online_retrieval.py`.
- Script `assemble_training_set.py`.
- `README.md` with: the steps to run (apply, materialise, test, assemble), the ASOF semantics in one paragraph, and the known limitations (e.g., Feast ASOF assumes append-only sources — note this).

## Starter guidance

- **Use `FileSource` over the exercise-02 Parquet paths** for the batch feature views. This is the easiest shape and matches what Feast is designed to do.
- **The `ttl` on each feature view must match the exercise-01 hierarchy**. If the hierarchy says `u_ctr_30d` has a 24h freshness SLA, set `ttl=timedelta(hours=48)` (serving tolerates a short window past SLA before falling back).
- **Do not over-engineer the labels frame.** Five rows is enough for the PIT correctness test; the training-set assembly is a shape check, not a model train.
- **Pin feast's version** in `requirements.txt`. The `get_historical_features` API has shifted across major releases; locking the version prevents mysterious ASOF semantics drift during grading.
- **Feast's ASOF is per-feature-view, not per-training-set.** Each feature view's `ttl` governs its own freshness bound. Set them deliberately per the hierarchy.

## Acceptance criteria

- `feast apply` succeeds and the registry shows the two (or four, with streaming) feature views and one feature service.
- `feast materialize-incremental <date>` populates Redis; `redis-cli keys '*'` shows entries.
- Both tests pass. The PIT correctness test includes the adversarial row and verifies the correct partition is chosen.
- `get_online_features` returns 100 entity rows × registered features in a single call; p99 printed from the timing block is reported in the README.
- Training-set shard is on disk and readable; its schema matches the `FeatureService` definition.
- The README names at least one known limitation of the open-source implementation — e.g., the Feast assumption that sources are append-only, or the limitations of `materialize-incremental` under source backfills.

## Stretch goals

- Swap `FileSource` for an Iceberg or Delta source (via the Feast Spark / Snowflake / Bytewax / contrib offline provider that matches your lake). Rerun the tests.
- Add a streaming push: feed one of the exercise-03 feature records directly via `store.push("user_last_10_clicks", df, to=PushMode.ONLINE_AND_OFFLINE)` and verify the entry appears in both Redis and the offline log.
- Register a second `FeatureService` `ranker_v2` that drops one feature and adds another, and show that `get_historical_features(features=ranker_v2)` returns a different schema. This exercises chapter 07's feature-version-aware training-set discipline.
- Write a one-page "Feast → Tecton" migration note: for each object you defined, how it maps to Tecton's equivalent. Do the same for SageMaker FS.
- Enable Feast's authz model (if supported in your version) and attach an owner tag to each feature view; verify the registry carries it.
