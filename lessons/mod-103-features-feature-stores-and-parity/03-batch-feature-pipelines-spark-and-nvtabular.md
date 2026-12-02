# Batch Feature Pipelines on Spark and NVTabular

## Motivation

Chapter 01 named three freshness classes. The *slowly-changing* class — hourly, nightly, or weekly aggregates — is the workhorse of production recsys feature pipelines. Nearly every "user X-day CTR", "item 7-day play rate", and "creator 30-day engagement" feature that shows up in a ranker is a batch feature. These pipelines are measured in hundreds of billions of events per day at consumer scale and must land into *both* the offline store (for training-set assembly in chapter 06) and the online store (for ranker serving).

Two tools dominate this layer:

- **Apache Spark** — the general-purpose distributed compute engine. It is where the recsys team writes joins, windowed aggregates, and feature derivations that read the landed event partitions from chapter 02 and emit feature tables to the lake.
- **NVIDIA NVTabular / Merlin** — a GPU-accelerated preprocessing library purpose-built for recsys tabular features (categorical encoding, bucketing, normalisation, embedding-column lookup prep). NVTabular 23.08 and later ship under the NVIDIA Merlin umbrella, which includes Merlin Models and the HugeCTR training backend.

The two do different jobs. Spark owns the *event-log → feature-table* join and aggregate stage. NVTabular owns the *feature-table → training-set-ready encoding* stage. In most production pipelines they are **composed**, not substituted.

This chapter walks the batch feature pipeline end-to-end, names the lake-table format decision (Iceberg vs Delta vs Hudi), and shows the concrete code shape for the common recsys aggregates.

## The batch pipeline, end-to-end

```
Kafka  →  landed partitions (Parquet on Iceberg/Delta/Hudi)
                     │
                     ▼
         Spark job:  join events + current entity dimensions
                     │
                     ▼
         Spark job:  windowed aggregates (7d / 30d / 90d CTR, dwell, play-rate)
                     │
                     ▼
         Feature table (Parquet) — partitioned by event_date, keyed by entity_id
                     │
            ┌────────┴─────────┐
            ▼                  ▼
         Feast offline     NVTabular encoding
         materialisation   → training-set-ready Parquet
            │                  │
            ▼                  ▼
         Online store      Training job (mod-105)
         (Redis / Dynamo /  reads encoded shards
         Bigtable)          (TorchRec / HugeCTR)
```

Every arrow in this diagram is a named interface. The feature table is the shared contract — same schema into both the online store and the training set. **If this invariant breaks, every parity audit in chapter 07 fails.**

## Lake-table format: Iceberg vs Delta vs Hudi

The landed event partitions and the derived feature tables both live on an open-table format over object storage. All three formats implement ACID transactions, schema evolution, time-travel, and partition evolution:

- **Apache Iceberg** (Ryan Blue et al., originally Netflix). *Iceberg: A Modern Table Format for Big Data*. Hidden partitioning, scalable metadata, strong Spark / Trino / Flink interoperability. Preferred where multiple compute engines read the same tables. See the Apache Iceberg spec.
- **Delta Lake** (Armbrust et al., VLDB 2020). Databricks-origin; strong Spark optimiser integration; `OPTIMIZE` with Z-ORDER clustering is the differentiator for feature-table read patterns.
- **Apache Hudi** (Uber-origin). *Hudi: Streaming Data Lake Platform.* Record-level upserts via `COPY_ON_WRITE` / `MERGE_ON_READ`; strong for CDC and incremental-materialisation workloads.

Pick one and stick with it. The feature-platform contract (chapter 09) names which — the data-engineering team runs the table maintenance (compaction, snapshot expiry, Z-order / clustering); the recsys team writes queries that read the published partitioning scheme.

## Spark: writing the feature job

### The event-log read

```python
from pyspark.sql import SparkSession, functions as F, Window as W

spark = (SparkSession.builder.appName("recsys_batch_features")
         .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
         .getOrCreate())

# Read the landed, deduplicated event log for a single day.
events = (spark.table("lake.recsys.events")
          .where(F.col("event_date") == F.lit("2026-12-01"))
          .where(F.col("surface") == F.lit("home_feed"))
          .where(~F.col("late")))                       # drop the backfill-only partition for hot features
```

Filter pushdown is enforced by the Iceberg / Delta / Hudi partition scheme: `event_date` is the partitioning column; `surface` is a bucketing / clustering column that cuts the scan by an order of magnitude on a per-surface query.

### Windowed aggregates for slowly-changing user features

User-side CTR and dwell aggregates over 7-day / 30-day / 90-day windows. This is the most common shape in recsys batch:

```python
def user_window_aggs(events, window_days: int, as_of: str):
    w_start = F.date_sub(F.lit(as_of), window_days)
    win = events.where(F.col("event_date").between(w_start, F.lit(as_of)))

    agg = (win.groupBy("user_id").agg(
        F.countDistinct("item_id").alias(f"u_distinct_items_{window_days}d"),
        F.sum(F.when(F.col("event_type") == "click", 1.0).otherwise(0.0))
            .alias(f"u_clicks_{window_days}d"),
        F.sum(F.when(F.col("event_type") == "impression", 1.0).otherwise(0.0))
            .alias(f"u_impressions_{window_days}d"),
        F.sum(F.when(F.col("event_type") == "dwell",
                     F.col("payload.dwell_ms")).otherwise(0.0))
            .alias(f"u_dwell_ms_{window_days}d"),
    ))

    # Laplace-smooth CTR to avoid zero-denominator and extreme-prior cases.
    k = F.lit(10.0)         # pseudo-impressions
    p = F.lit(0.05)         # prior CTR
    agg = agg.withColumn(
        f"u_ctr_{window_days}d",
        (F.col(f"u_clicks_{window_days}d") + k * p)
        / (F.col(f"u_impressions_{window_days}d") + k),
    )
    return agg.withColumn("as_of", F.lit(as_of))
```

Three things to notice:

- **Smoothing.** A user with 1 impression and 1 click is not a 100%-CTR user. Laplace / Jeffrey smoothing with a prior (the global CTR) is the standard fix. The prior — `k` and `p` — is a named hyperparameter in the feature definition. Changing it later requires a feature-version bump (chapter 07).
- **`as_of`.** Every feature row carries the aggregation-window end date. This is the key to point-in-time correctness in chapter 06 — a training row for date `t` reads features with `as_of < t` only.
- **Windowed re-reads.** Naive daily windows re-aggregate the full history every day. For large windows the standard optimisation is **incremental aggregation**: maintain running counters per entity and update them with the latest day's delta. Both Hudi (with `MERGE_ON_READ`) and Delta (with `MERGE INTO`) support this; the exercise explores the trade-off.

### Item-side aggregates with cold-item protection

Item aggregates have an extra complication — fresh items have near-zero interactions and a smoothed CTR that is dominated by the prior. This is fine for ranking (the fresh item is treated like the prior until it has data) but it means the smoothing hyperparameters are much more visible than for users.

```python
item_aggs = (events.where(F.col("event_date").between(
                F.date_sub(F.lit(as_of), 30), F.lit(as_of)))
             .groupBy("item_id").agg(
                 F.sum(F.when(F.col("event_type") == "click", 1).otherwise(0)).alias("i_clicks_30d"),
                 F.sum(F.when(F.col("event_type") == "impression", 1).otherwise(0)).alias("i_imp_30d"),
                 F.min("event_ts_ms").alias("i_first_seen_ts_ms"),
             )
             .withColumn("i_ctr_30d",
                         (F.col("i_clicks_30d") + 100 * 0.05) / (F.col("i_imp_30d") + 100))
             .withColumn("as_of", F.lit(as_of)))
```

A larger pseudo-impression count (100 vs. 10 for users) is standard for items because the tail is heavier.

### Partitioning the feature table for serving

The feature table is read two ways:

- **Training (chapter 06):** joined against a labels table on `(entity_id, as_of)`. Needs to scan historical `as_of` values for backfills.
- **Materialisation to the online store (chapter 05):** reads only the latest `as_of` partition.

Partitioning by `as_of` and clustering / Z-ordering by `entity_id` satisfies both. Explicitly:

```python
(user_feats
 .write.format("iceberg").mode("overwrite")
 .partitionBy("as_of")
 .sortBy("user_id")
 .saveAsTable("lake.recsys.features.user_daily"))
```

## NVTabular: from feature table to training-set-ready shards

Spark writes columnar feature tables. A TorchRec / HugeCTR / Keras-recommenders training job needs those columns *encoded* — categorical IDs hashed or vocabulary-mapped, continuous features bucketised / normalised, embedding columns prepared for the training backend's sharded embedding table. That is NVTabular's job.

NVTabular's workflow pattern is a DAG of ops over Parquet shards, executed on GPU with RAPIDS cuDF under the hood.

```python
import nvtabular as nvt
from nvtabular import ops

user_feats = ["u_ctr_7d", "u_ctr_30d", "u_dwell_ms_30d", "u_distinct_items_30d"]
cat_feats  = ["user_id", "item_id", "creator_id", "surface", "device"]

# Categoricals: hash to a fixed bucket count for one-shot encoding (parity-stable).
cat_pipe = cat_feats >> ops.Categorify(
    freq_threshold=5,                   # bucket any category seen < 5 times to OOV
    out_path="artifacts/categorify",    # vocab persisted and versioned
    max_size={"user_id": 10_000_000,
              "item_id": 20_000_000,
              "creator_id": 5_000_000},
)

# Continuous features: log1p then standard-scale.
cont_pipe = user_feats >> ops.LogOp() >> ops.Normalize()

label = ["clicked"]

workflow = nvt.Workflow(cat_pipe + cont_pipe + label)
workflow.fit(nvt.Dataset("lake/recsys/features/training_set/*.parquet", engine="parquet"))

workflow.transform(nvt.Dataset(
    "lake/recsys/features/training_set/*.parquet", engine="parquet"
)).to_parquet(
    "lake/recsys/features/encoded/",
    out_files_per_proc=8,
    shuffle=nvt.io.Shuffle.PER_PARTITION,
)
```

Three non-obvious points:

- **`Categorify` persists the vocabulary.** The written vocab artefact is the *single source of truth* for categorical encoding. Serving time (chapter 07) must read the same vocab or hash with the same salt; otherwise user 42 at training time becomes a different bucket at serving time and every parity check fails. The vocab's path, hash, and version go into the feature-version record.
- **`freq_threshold` and `max_size`** cap the embedding table size, which is almost always the training cluster's memory bottleneck. The trade-off — bucket collisions vs. table size — is the same trade-off Monolith (Liu et al., 2022) describes under its collision-free embedding design and is the main lever for mod-105's training-pipeline engineer peer.
- **Why NVTabular, not pandas or Spark?** NVTabular's `Categorify` + `Normalize` + sharded Parquet write is the only path in the open-source ecosystem that *both* produces TorchRec-compatible shards and runs on GPU with the throughput needed for consumer-scale corpora. Merlin's benchmark notes vs. CPU preprocessing are the primary reference (NVIDIA Merlin docs).

The output — Parquet shards with encoded columns and a persisted vocab — is what TorchRec in mod-105 ingests.

## Scheduling and the batch cadence

Batch feature jobs run on Airflow, Dagster, Flyte, or a managed equivalent (Databricks Workflows, AWS Step Functions). The recsys team authors the DAGs; the data-engineering team owns the scheduler. Four considerations:

- **Daily cadence by default.** Most slowly-changing features are nightly; the window is `[event_date - N, event_date - 1]` for an SLA of "the new partition lands by 03:00 UTC".
- **Hourly cadence for lift-sensitive features.** Trending-score, surface-level popularity, and newly-live item engagement often need hourly refresh. The cost is on the data-engineering team to maintain hourly partitions efficiently.
- **Backfill-friendliness.** Every feature job must be replay-safe. Running the DAG for `event_date = 2026-11-15` today must produce the same output it produced on that date (modulo data-engineering dedup). Non-deterministic features (random imputation, ungated `Date.now()` reads) are a bug.
- **Pipeline SLO alerting.** DAG failure, late landing, or empty-output partitions page the recsys team (not the data-engineering team) because the ranker is the one that degrades. The data-engineering team is paged only when the *source event log* is off-SLA.

## Testing the batch pipeline

Three test layers that exercise 02 formalises:

1. **Unit tests on aggregates.** Golden fixtures — synthetic event streams with known click / impression counts — asserting that `u_ctr_7d` is the smoothed ratio to one decimal of precision. `pyspark.testing.utils.assertDataFrameEqual` (Spark 3.5+) or Chispa on older Spark.
2. **Cross-validation against a known baseline.** Re-compute one feature with a second, independent pipeline (SQL on the lake, or pandas on a sample) and compare. Divergence above a named tolerance fails the test.
3. **Parity assertion.** The same feature definition encoded by NVTabular is read at training time and *served from the online store* at serving time. An offline-only parity test (chapter 07) joins the two and asserts bounded divergence.

## Summary

- The batch feature pipeline reads landed event partitions, joins on entity dimensions, windowed-aggregates, writes a feature table partitioned by `as_of`, and hands the table to NVTabular for training-ready encoding and to the feature-store materialiser for online serving.
- Lake format (Iceberg / Delta / Hudi) is named in the feature-platform contract; one is picked per org and the recsys team writes to that spec.
- Spark owns joins, windowed aggregates, and smoothing. The code shape — smoothing hyperparameters as named priors; `as_of` on every row; partition by `as_of`, cluster by entity id — is the canonical one.
- NVTabular owns categorical encoding, continuous normalisation, and sharded Parquet output. The persisted `Categorify` vocabulary is the single source of truth for categorical encoding and must be reused at serving time.
- Batch cadence is daily by default; lift-sensitive features move to hourly. All feature jobs are replay-safe and backfill-safe.
- Exercise 02 is where you build this end-to-end on an open dataset, with smoothing, partitioning, NVTabular encoding, and a unit-test harness.
