# Point-in-Time Correctness and Training-Set Assembly

## Motivation

The most expensive bug in applied recsys is **label leakage through time-travel joins**. A training set that joins today's features onto labels that happened yesterday looks healthy in offline eval — and collapses in online A/B because the model learned from feature values it would never see at serve time. Point-in-time correctness is the discipline that prevents this.

A level-40 engineer treats PIT correctness as an invariant: for every label row at time `t`, the feature values joined onto that row must be the values the online store **would have returned** had the ranker asked `get_online_features` at time `t`. Not the values today, not yesterday's values; the values *as of* `t`.

This chapter names the failure modes, builds the ASOF join from first principles, and connects it to Feast's `get_historical_features` and the parity audit in chapter 07.

## The failure mode: naive left-join by key

The wrong way to assemble a training set:

```sql
SELECT l.user_id, l.item_id, l.event_ts, l.clicked,
       u.u_ctr_30d, u.u_dwell_ms_30d
FROM labels l
LEFT JOIN user_daily_features u
  ON u.user_id = l.user_id;
```

This joins **the latest** user-daily row onto every label row. If the labels span 60 days of history and the feature table has the latest row per user, every historical label is joined onto features from the end of the window. For a label row on day 1, the model learns from day-60 CTR — a leak of 59 days of future information, including the user's clicks on the exact items being labelled.

The symptom in offline eval is a surprisingly good AUC / NDCG that does not reproduce online. This is **training-serving skew of type "temporal leak"**, and it is the single most common path to a regressing A/B.

## The ASOF semantics

The right shape is the ASOF join:

> *For each label row `(entity, label_ts)`, find the single feature row with the same entity and the **largest `as_of` ≤ `label_ts`**, subject to an optional recency bound.*

In SQL:

```sql
SELECT l.*, u.*
FROM labels l
LEFT JOIN LATERAL (
    SELECT u.u_ctr_30d, u.u_dwell_ms_30d, u.as_of
    FROM user_daily_features u
    WHERE u.user_id = l.user_id
      AND u.as_of <= l.event_ts
      AND u.as_of  > l.event_ts - INTERVAL '2 days'   -- freshness bound
    ORDER BY u.as_of DESC
    LIMIT 1
) u ON TRUE;
```

Three invariants this encodes:

- **Temporal ordering.** `as_of ≤ event_ts`. A feature row with `as_of > event_ts` is strictly forbidden.
- **Freshness bound.** `as_of > event_ts - freshness_ttl`. A feature row older than the online store would have returned is also forbidden. This matches the online store's effective TTL — the serving path would never have returned that old a value, so training must not either.
- **Latest wins.** `ORDER BY as_of DESC LIMIT 1`. Among valid rows, the one closest to `event_ts` is chosen.

Modern analytic engines support ASOF natively — Snowflake, BigQuery, DuckDB, and Spark SQL (in 3.5+) all ship an `ASOF JOIN` syntax. For engines that do not, the lateral-subquery shape above is portable.

### Diagram

```
label row:          event_ts = 2026-11-15 14:00
feature table:
  user_42  as_of = 2026-11-13 00:00   <-- valid (≤ event_ts, within 2d window)
  user_42  as_of = 2026-11-14 00:00   <-- valid, LATEST
  user_42  as_of = 2026-11-15 00:00   <-- valid (≤ event_ts), newer than 14; wins
  user_42  as_of = 2026-11-16 00:00   <-- INVALID (> event_ts)
  user_42  as_of = 2026-11-10 00:00   <-- INVALID (older than 2d bound)
```

The match is `2026-11-15 00:00`. A naive `LEFT JOIN … ORDER BY` without the `≤ event_ts` predicate would incorrectly match `2026-11-16`.

## Feast `get_historical_features` — what it does

Feast's `get_historical_features` is the ASOF join wrapped up. The caller provides an **entity dataframe** with one row per label and a `event_timestamp` column; Feast performs the ASOF join against each referenced feature view.

```python
labels_df = pd.DataFrame({
    "user_id": [...],
    "item_id": [...],
    "event_timestamp": [...],         # the label time
    "clicked": [...],
})

training_df = store.get_historical_features(
    entity_df=labels_df,
    features=ranker_v42,              # the feature service bundle
).to_df()
```

Under the hood, for each feature view:

1. Read the partition(s) of the data source covering the label time range.
2. For each entity, take rows with `as_of ≤ event_timestamp` within the view's `ttl`.
3. Pick the largest `as_of`.
4. Join onto the labels dataframe.

The result is the point-in-time-correct training frame. The caller does not write a single SQL `ASOF`.

### Caveats with Feast ASOF

- **Monotonic materialisation.** Feast assumes the source table is append-only — rows with the same `(entity, as_of)` are not retroactively edited. If the batch pipeline rewrites history (a backfill correcting yesterday's bug), the historical retrieval returns the *corrected* values, not the values the online store saw on that day. For true training-set reproducibility, the batch pipeline must write new `as_of` rows for backfills rather than overwrite.
- **TTL semantics.** Feast's feature-view `ttl` governs both online retrieval staleness and historical-join freshness. These must match the chapter-01 freshness SLA.
- **Streaming features.** For features pushed from Flink (chapter 04, Pattern A), the offline log receives individual records with their own event timestamps. Feast treats these the same as batch — the record's `event_timestamp` is the `as_of`. The join finds the latest such record per entity ≤ label time.

## The three sources of leakage, each with a defence

### 1. Temporal leakage (future values join onto past labels)

**Defence:** ASOF with `as_of ≤ event_ts`. Covered above.

### 2. Label leakage through the feature itself

Some features are derived *from the same event* they predict. A "user clicked on this item in the last 60 seconds" feature, used for a click-prediction label, is 100% leakage — the feature is the label. Even a "user clicked on this item in the last 24 hours" is leaky if the model is trained to predict clicks tomorrow.

**Defence:** every feature definition declares a *refractory period* — the minimum gap between `as_of` and the labels that may use it. For a click-rate feature predicting clicks, the refractory period is at least the window size. A 7-day CTR must have `as_of ≤ event_ts − 7d`.

Not every store models this explicitly (Feast does not). The level-40 engineer writes it into the feature-version document and checks it during the parity audit.

### 3. Entity identity leakage

If `user_id`s are re-encoded after training (chapter 02 names this as a schema-stability invariant) the ASOF join still lines up by key but the key means something different at training vs serving. The result is silent misalignment at serve time.

**Defence:** the event-schema contract fixes join-key encoding. The parity audit in chapter 07 samples served requests and verifies the user id in the served feature snapshot matches the user id the model saw at training time.

## Backfills, re-materialisation, and reproducibility

Three operational scenarios test the PIT discipline:

### Scenario A: backfilling a new feature

A new feature definition is added. The batch pipeline produces historical `as_of` rows going back N days. The training job re-reads the historical feature store with the new feature included and retrains. The ASOF join does the right thing *only if* the historical `as_of` rows are populated at the correct per-day cadence — one row per day per user, with the correct smoothing applied as of that day's state.

The failure mode here is a "frozen state" backfill — where every historical row is populated with today's state. The model then learns a feature that is correlated with time but constant in historical rank order, and offline metrics look fine until online.

### Scenario B: correcting a batch-pipeline bug

Yesterday's feature partition was wrong. The fix re-computes it and overwrites `as_of = yesterday` rows. Any training set assembled today will now see the corrected values; any training set assembled *before* the fix saw the buggy values. The model trained before the fix is in production with a buggy feature path.

**Resolution:** the recsys team's policy on corrections is one of two:

- **Overwrite + re-promote.** Overwrite yesterday's partition, then retrain + revalidate + re-promote the model.
- **Append + re-promote.** Write a new row with a corrected value and a `correction_version` bump; retrain reads the corrected row via feature-version selection.

Most teams pick overwrite + re-promote. The audit requirement is that the correction is logged (chapter 07) so the lineage can trace the before/after state.

### Scenario C: training-set reproducibility

For an offline evaluation to be reproducible, it must be re-runnable six months later with the same result. This requires:

- **Feature-definition version pinned.** Every feature view has a version; the training job pins which version of which feature service it read.
- **Source-partition-range pinned.** The labels span and the feature partitions read are logged.
- **Vocabulary / encoding artefacts pinned.** The NVTabular `Categorify` vocab produced at training time is persisted and referenced.
- **Code SHA pinned.** The git SHA of the training pipeline is in the training run's metadata.

Together these constitute the **training-run manifest** that mod-111 continuous-training treats as the atomic unit of a model release.

## Unit-testing an ASOF join

A level-40 engineer writes golden-fixture tests for every ASOF join. The fixture is a synthetic entity and feature history with hand-computed expected matches.

```python
labels = pd.DataFrame({
    "user_id": [1, 1, 1],
    "event_ts": ["2026-11-15 10:00", "2026-11-15 14:00", "2026-11-20 09:00"],
    "label": [0, 1, 1],
})

features = pd.DataFrame({
    "user_id": [1, 1, 1],
    "as_of":   ["2026-11-14 00:00", "2026-11-15 00:00", "2026-11-18 00:00"],
    "u_ctr_30d": [0.11, 0.12, 0.14],
})

expected_ctrs = [0.12, 0.12, 0.14]    # ASOF with 2-day TTL
```

The expected matches are deliberately **slightly adversarial** — the first label is at 10:00 but the valid feature has `as_of = 2026-11-15 00:00`, so the match is `0.12`, not `0.11`. This is the exact pattern naive implementations get wrong.

## Summary

- A training set is **point-in-time correct** when, for every label at `event_ts`, the feature values joined onto it are the values the online store would have returned at `event_ts`. ASOF is the SQL / API shape.
- The three invariants are: `as_of ≤ event_ts`, `as_of > event_ts − ttl`, and `max(as_of)` wins. Feast's `get_historical_features` wraps this up; portable SQL uses lateral subqueries with `AS OF` syntax where available.
- Three leakage modes to defend against: temporal (future → past), label-feature overlap (refractory period), and entity-identity drift (schema-stability invariants from chapter 02).
- Backfills are either overwrite + re-promote or append + re-promote; whichever is chosen must be logged so the parity audit can trace it (chapter 07).
- Reproducibility hinges on a training-run manifest: feature-view version, source-partition range, vocab artefacts, and code SHA.
- Exercise 04 builds the ASOF join end-to-end in Feast with a golden-fixture test harness; chapter 07's parity audit layers on top.
