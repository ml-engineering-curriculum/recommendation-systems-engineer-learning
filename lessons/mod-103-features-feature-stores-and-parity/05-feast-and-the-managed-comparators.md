# The Feature Store — Feast and the Managed Comparators

## Motivation

Chapters 03 and 04 produced feature tables (batch) and feature streams (streaming). The ranker needs those features at two moments: *training time* (as columns in a joined training set) and *serve time* (as a batched lookup by entity id at p99 < single-digit ms). A **feature store** is the piece of infrastructure that unifies these two reads over the same definitions, versions, and vocabularies.

The level-40 engineer's job is **not** to build the feature store — that falls to `ai-infra-ml-platform` (peer, level 30; chapter 09). The job is to **operate** the store: define features, materialise them, consume them at training, query them at serving, and own the audit (chapter 07). Feast is the canonical open reference every level-40 engineer should know end-to-end; the managed comparators — Tecton, Uber Michelangelo Palette, AWS SageMaker Feature Store, Google Vertex AI Feature Store, Databricks Feature Store — are variants of the same mental model.

## The feature-store abstraction

Every feature store exposes four core objects:

- **Entity.** A primary key for a class of things — `user_id`, `item_id`, `creator_id`. Each feature view belongs to one or more entities.
- **Feature view.** A named, versioned group of features that share an entity, a source, and a freshness class. Example: `user_engagement_30d` reading `lake.recsys.features.user_daily` with features `{u_ctr_30d, u_dwell_ms_30d}`.
- **Data source.** The physical table or stream the feature view reads from — Parquet on Iceberg, a Kafka topic, a BigQuery table, a Redshift table.
- **Feature service.** A named bundle of feature views the model reads at serving time. One service per model version.

At training time the store answers: *for each row `(entity, as_of)` in my labels table, give me the feature values `as_of` would have seen*. This is **point-in-time correctness** (chapter 06).

At serving time the store answers: *for each entity id in this request, give me the latest feature values*. This is **online retrieval** against the online store.

## Feast as the canonical reference

Feast (originally from Gojek + Google; now a Linux Foundation AI & Data project) is the reference implementation this module uses. It is architecturally a **thin orchestration layer**: it does not compute features, store them, or train models. It owns definitions, materialisation plans, and the APIs that join them. The offline store is any supported SQL / lakehouse (BigQuery, Snowflake, Redshift, DuckDB, Spark/Iceberg/Delta via the appropriate offline provider); the online store is any supported KV (Redis, DynamoDB, Bigtable, Firestore, Postgres, SQLite for dev).

### Defining features

```python
from datetime import timedelta
from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

user = Entity(name="user", join_keys=["user_id"])

user_daily_source = FileSource(
    name="user_daily_source",
    path="s3://lake/recsys/features/user_daily/",
    timestamp_field="as_of",
    created_timestamp_column="materialise_ts",
)

user_engagement_30d = FeatureView(
    name="user_engagement_30d",
    entities=[user],
    schema=[
        Field(name="u_ctr_30d",      dtype=Float32),
        Field(name="u_dwell_ms_30d", dtype=Int64),
    ],
    source=user_daily_source,
    ttl=timedelta(days=2),         # online cache lives for 2 days past as_of
    online=True,
    tags={
        "owner": "recsys-ranking",
        "freshness_class": "slowly_changing",
        "sla_hours": "24",
    },
)
```

Three details to notice:

- **`timestamp_field="as_of"`.** This is what makes the feature view point-in-time-correct (chapter 06). Every row carries the moment at which the value became valid.
- **`ttl`** is the *online* read-staleness bound. A row materialised with `as_of = T` is served online until `T + ttl`. Set it to the freshness SLA from chapter 01; shorter makes cold reads more common but prevents stale serves on partition failure.
- **`tags`** carry metadata the parity audit, lineage view, and governance pack read. Owner, freshness class, and SLA are the minimum.

### Applying and materialising

```bash
feast apply                              # register definitions
feast materialize-incremental 2026-12-02  # pull new partitions into online store
```

Materialisation is the mechanism that moves rows from the offline source into the online store up to the specified end date. `materialize-incremental` is idempotent and resumable; it is the typical daily cadence.

### Reading at training time

```python
from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo")
training_df = store.get_historical_features(
    entity_df=labels_df,                # columns: user_id, event_timestamp, label
    features=[
        "user_engagement_30d:u_ctr_30d",
        "user_engagement_30d:u_dwell_ms_30d",
        "item_engagement_30d:i_ctr_30d",
    ],
).to_df()
```

`get_historical_features` performs the point-in-time-correct ASOF join — for each row in `entity_df`, it finds the latest feature row whose `as_of ≤ event_timestamp`. Chapter 06 covers this in detail.

### Reading at serving time

```python
from feast import FeatureStore
store = FeatureStore(repo_path="feature_repo")

online_features = store.get_online_features(
    features=[
        "user_engagement_30d:u_ctr_30d",
        "item_engagement_30d:i_ctr_30d",
    ],
    entity_rows=[
        {"user_id": u, "item_id": i} for i in candidate_item_ids
    ],
).to_dict()
```

Online retrieval is a batched multi-get against the online store. For a fine-rank that scores 100 candidates, this is one call with 100 entity rows.

### Streaming sources

Feast's streaming support (via the `push` API or integration with Flink / Spark Structured Streaming) lets a Flink job directly write feature records:

```python
store.push("user_last_10_clicks", df, to=PushMode.ONLINE_AND_OFFLINE)
```

`PushMode.ONLINE_AND_OFFLINE` is the Pattern-A dual-write from chapter 04 — the record lands in the online store (for serving) and in the offline log (for point-in-time training). This is the parity-safe shape.

## The managed comparators

Four production-scale managed stores every level-40 engineer should be literate in. The *mental model* — entities, feature views, point-in-time joins, online serving — is the same across all of them; what differs is operational surface, integration depth, and cost model.

### Tecton

Commercial descendant of Uber Michelangelo's feature platform (same founding team). Opinionated end-to-end: feature definitions as Python, declarative streaming aggregates compiled to Spark / Flink, managed materialisation, batched online serving. Marketed as the "feature platform for real-time ML." Reference: Tecton technical docs; Chip Huyen's *Designing Machine Learning Systems* (O'Reilly 2022) chapter 6 covers the platform shape.

Trade-off: strongest integration if you adopt Tecton's declarative language; weaker if you need to mix in arbitrary Spark / Flink jobs.

### Uber Michelangelo Palette

Uber's internal feature store, documented in a series of public engineering posts (2017 "Michelangelo: Uber's Machine Learning Platform"; 2022 "Michelangelo Palette: A Feature Engineering Platform at Uber"; 2023 updates on real-time features). The reference for *how a real consumer-scale company runs a feature store*. Not open source.

Takeaway: the shape every open-source and managed store converges on — point-in-time joins, declarative transforms, dual online/offline — originated here (and at parallel teams at LinkedIn, Pinterest, Meta).

### AWS SageMaker Feature Store

Managed on AWS. Online store on DynamoDB; offline store on S3 as Parquet. Record ingestion via the SageMaker SDK; point-in-time join via Athena / Spark against the offline Parquet. Cheap to start, limited declarative transform support; you compose it with Glue / EMR / Managed Flink for the compute. Reference: SageMaker Feature Store developer guide.

### Google Vertex AI Feature Store

Managed on GCP. Second-generation (BigQuery-native) Vertex AI Feature Store exposes BigQuery tables directly as feature views, serves online via managed endpoints. First-generation (Featurestore API) is deprecated for new projects. Reference: Vertex AI Feature Store docs.

### Databricks Feature Store (now Unity Catalog Feature Engineering)

Managed on Databricks. Feature tables are Delta tables in Unity Catalog; point-in-time joins are Spark SQL AS OF joins; online serving via Databricks Online Tables. Tightest integration if the rest of your stack is on Databricks.

### What varies, what does not

| Capability | Feast | Tecton | SageMaker | Vertex AI | Databricks |
|---|---|---|---|---|---|
| Point-in-time ASOF join | yes | yes | yes (via Athena/Spark) | yes (BigQuery) | yes (Spark) |
| Declarative streaming transforms | partial (push API) | yes | no (bring your own) | no | no |
| Online store | pluggable | managed | DynamoDB | managed | Online Tables |
| Offline store | pluggable | Delta / Snowflake / BQ | S3 Parquet | BigQuery | Delta |
| Lineage + registry | partial | yes | via SageMaker Studio | via Vertex Metadata | via Unity Catalog |
| Open source | yes | no | no | no | no |

The managed stores win on *operational* surface — SLAs, scaling, lineage UI, access control. Feast wins on *openness* and portability. Every level-40 engineer should be able to prototype on Feast and translate to the managed store their org runs.

## Which store to pick

The choice is rarely the recsys team's alone — it is a platform-level decision made with `ai-infra-ml-platform`. A level-40 engineer frames the trade-off:

- **Scale of state and QPS.** A consumer feed at tens of millions of DAU needs online KV QPS and latency that pushes managed stores hard. Monolith (Liu et al., 2022), TikTok's in-house store, and ByteDance's internal Uber-style platforms exist because off-the-shelf stores did not meet the bar.
- **Cost model.** Managed stores are priced on storage + QPS. Feast on self-hosted Redis + S3 is cheap at prototype scale and expensive in ops at production scale.
- **Portability.** If multi-cloud or vendor-exit is a constraint, Feast's pluggable offline / online providers are the only portable option.
- **Integration with the training stack.** TorchRec expects Parquet shards from an NVTabular workflow (chapter 03). Any store whose offline path is Parquet on an open-table format drops in; stores whose offline path is a proprietary binary format do not.

Exercise 04 asks you to build a Feast repo end-to-end on a public dataset to internalise the open reference.

## Feature services and model-feature contracts

A **feature service** is the bundle of feature views one model version reads. It is the serving-time contract between the model and the store:

```python
from feast import FeatureService

ranker_v42 = FeatureService(
    name="ranker_v42",
    features=[
        user_engagement_30d,
        item_engagement_30d,
        user_last_10_clicks,
        item_content_embedding_v3,
    ],
    tags={"model": "fine_rank", "version": "42"},
)
```

The serving code does not name individual features; it names the feature service. When a new model ships, a new feature service is registered. This is the *feature-version-aware* training set discipline chapter 07 enforces: training reads `ranker_v42`'s features via `get_historical_features(features=ranker_v42)`; serving reads the same service. Divergence is impossible by construction.

## What the store owner publishes

Every feature-store deployment exposes a stable interface the recsys team writes code against. The chapter-09 contract pins:

- **Definitions API.** Python / YAML schema the recsys team authors.
- **Materialisation API.** CLI / airflow operator for daily / hourly materialisation.
- **Historical retrieval API.** For training-set assembly.
- **Online retrieval API.** For serving. Latency SLO and batch-shape contract.
- **Registry.** Versioned feature definitions, feature views, feature services. Lineage from feature to source.
- **Monitoring.** Materialisation lag, online read latency, feature value distributions, freshness SLOs.

## Summary

- A feature store unifies training-time and serving-time reads over the same definitions, versions, and vocabularies. Entities, feature views, data sources, and feature services are the four core objects.
- **Feast** is the canonical open reference every level-40 engineer should know end-to-end: Python definitions, pluggable offline/online providers, incremental materialisation, point-in-time historical retrieval, batched online retrieval, streaming push.
- **Tecton** (commercial Michelangelo descendant), **Uber Michelangelo Palette**, **SageMaker Feature Store**, **Vertex AI Feature Store**, and **Databricks Feature Store** are the managed comparators. The mental model is the same; what differs is operational surface and cost.
- **Feature services** bundle feature views per model version — training and serving read the same service, which is how feature-version-aware training sets (chapter 07) are enforced by construction.
- The platform-level choice between Feast and a managed store is made with `ai-infra-ml-platform`, framed by scale, cost, portability, and integration-with-training constraints.
- Exercise 04 builds a Feast repo end-to-end with point-in-time retrieval and online serving.
