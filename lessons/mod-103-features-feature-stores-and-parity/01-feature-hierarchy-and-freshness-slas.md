# The Recsys Feature Hierarchy and Freshness SLAs

## Motivation

Every ranker in the cascade from mod-101 — retrieval, coarse rank, fine rank, rerank — is a function `f(features) → score`. The *features* are the contract between the world and the model. If they are late, stale, or silently different between training and serving, the model is a lie.

A level-40 Recommendation Systems Engineer does not treat features as a bag of columns. The job is to:

1. **Classify** every feature along two axes — *entity* (user / item / context / interaction) and *freshness class* (static / slowly-changing / real-time) — and attach a **freshness SLA** to each class.
2. **Name the owner** of each feature and the cost of failure when the SLA is missed.
3. **Reason about the latency budget** at serve time: a 20-ms fine-rank p99 budget caps how many online feature lookups and derivations are feasible per request.

This chapter builds the vocabulary. Chapters 02–04 build the pipelines that honour the SLAs. Chapters 05–07 build the feature store and the parity audit that proves they are honoured.

## The entity axis: user, item, context, interaction

Every recsys feature attaches to one of four entities. The entity determines **where the feature lives in the store**, **what key it is looked up by**, and **what freshness pattern it has**.

### User features

- **Keyed by:** `user_id` (or a device / household id on surfaces where the user is not logged in).
- **Examples.** Account age. Country / locale. Historical CTR on the surface. 30-day genre / category preference vector. Current-session dwell-time EMA. Last-seen-item embedding.
- **Cardinality.** Up to the active-user count. Pinterest's *PinSage* paper reports ~2 B pins and hundreds of millions of monthly active users (Ying et al., KDD 2018). Meta's DLRM paper reports tens of trillions of parameters dominated by user- and item-side embedding tables (Naumov et al., 2019; Mudigere et al., *Software-Hardware Co-design for Fast and Scalable Training of Deep Learning Recommendation Models*, ISCA 2022).
- **Cold-start.** A brand-new user has few features; rankers fall back to context + popularity. mod-112 picks up cold-start exposure.

### Item features

- **Keyed by:** `item_id`.
- **Examples.** Creator / seller / author id. Content embedding (NLP title / description / transcript embedding; CV thumbnail / frame embedding). Taxonomy / tag / category. Age since publication. 7-day CTR, play-rate, add-to-cart rate. Price (e-commerce). Duration (media).
- **Cardinality.** Catalog-sized. YouTube catalogs are hundreds of millions of videos (Covington et al., RecSys 2016). Pinterest's 2 B pins and Spotify's tens of millions of tracks sit in the same order.
- **Content features are peer-owned.** Text and image embeddings arrive from `nlp-engineer` (L30) and `computer-vision-engineer` (L40) under the content-feature contract from mod-101 chapter 04.

### Context features

- **Keyed by:** the request. These features are *computed at request time* from the request itself.
- **Examples.** Surface (home feed vs. search vs. related-items). Device (iOS / Android / web). Time of day. Day of week. Locale. Query (for search). Referrer. Session id. Request id (used for the closed-loop parity audit in chapter 07).
- **Cardinality.** Small, low-dimensional. Context features never need a store — they are in the request payload.
- **Freshness.** By definition zero-latency.

### Interaction (user × item) features

- **Keyed by:** `(user_id, item_id)` or by a short user action-sequence.
- **Examples.** Has-the-user-seen-this-item? How many times? Has the user interacted with this creator before? Last-N clicked items for the user (the sequence that sequential-recsys models in mod-106 consume). Co-occurrence counts on the user's recent sessions.
- **Cardinality problem.** $O(|U| \times |I|)$ is unmaterialisable. Interaction features are almost always *computed on the fly* from sequence features (the user's history) and item identity — not stored per `(u, i)` pair. This is the design pattern that sequential and session-based recsys (mod-106) formalise.

Every production ranker has features from each of the four entities. The feature-hierarchy document (exercise 01) is the authoritative list.

## The freshness axis: static, slowly-changing, real-time

Freshness is the second axis every feature lives on. It determines **which pipeline computes the feature** and **which store serves it**.

### Static features

- **Definition.** Features that do not change over the lifetime of the entity, or change only via an explicit edit (user changes their language; creator renames their channel).
- **Examples.** Account creation date. Creator id. Item publication date. Item category (where the taxonomy is authoritative). Durable demographic signals where captured and policy-permitted.
- **Freshness SLA.** None — the feature is either correct or wrong. A static feature whose value is never updated after entity creation is sometimes called a *literal* feature (Feast terminology: a `request_source` for context or a normal entity attribute).
- **Pipeline.** Written once at entity creation; re-materialised only when the schema or encoding changes.
- **Parity risk.** Low on value, high on encoding — a vocabulary / hash drift between training and serving silently remaps categories. This is the core training-serving-skew failure mode chapter 07 audits.

### Slowly-changing features

- **Definition.** Features that update on a batch cadence — hourly, nightly, weekly.
- **Examples.** 30-day CTR. 7-day play-rate. User's historical dwell on the surface. User's long-term taste vector derived from a nightly embedding retrain. Item's trending-score computed nightly.
- **Freshness SLA.** Named in hours to days. For a nightly batch, the SLA is typically *the new partition lands before the training window closes and before the online store is reloaded*, with a published lag p95 and p99.
- **Pipeline.** Batch Spark + NVTabular (chapter 03). Materialised to the offline store (data lake, Parquet, Delta / Iceberg / Hudi) and to the online store (Redis / DynamoDB / Bigtable / Cassandra).
- **Parity risk.** Medium. Batch pipelines are easy to reason about but silently drift if the online store is reloaded on a different cadence from the offline table.

### Real-time features

- **Definition.** Features that update on a second-to-minute cadence from the streaming event log.
- **Examples.** In-session view count. Last-N clicked items (the sequence feature). Session-time-since-first-click. Real-time abuse flags. Rolling 5-min CTR on a new item. Real-time inventory signals on e-commerce.
- **Freshness SLA.** Named in *seconds* for safety-critical signals (abuse, out-of-stock), *tens of seconds* for ranking-impactful session features, *minutes* for warm-cache signals. The SLA has two components — *ingestion lag* (event emitted → feature store updated) and *read staleness* (feature-store value age at the moment the ranker reads it).
- **Pipeline.** Kafka + Flink (chapter 04), materialising directly to the online store. Parallel materialisation to the offline log for training-set assembly (chapter 06).
- **Parity risk.** High. The same logical feature is now computed by *two different pipelines* (streaming for serving, batch for training) unless the architecture backfills from the streaming output into the offline log. Lambda-architecture pitfalls apply (Marz & Warren, *Big Data*, 2015; Kreps, *Questioning the Lambda Architecture*, O'Reilly 2014).

### The static / slowly-changing / real-time table

| Class | Update cadence | Pipeline | Example feature | Online SLA (ingest→read) | Offline SLA (partition landing) |
|---|---|---|---|---|---|
| Static | Once per entity | Materialisation job | `user_country`, `item_publication_date` | n/a | Backfill passes correctness check |
| Slowly-changing | Hourly → nightly | Spark + NVTabular → batch materialise | `user_30d_ctr`, `item_7d_play_rate` | Online store reloaded within freshness window | Partition lands before training cutoff |
| Real-time | Seconds → minutes | Kafka → Flink → online store | `in_session_view_count`, `user_last_10_clicks` | p99 ingestion lag, read-staleness-at-score | Streaming output mirrored to offline log |

Fill this table in for your surface before you touch any pipeline code. This is the single most leveraged artefact of this module.

## The latency budget at serve time

Freshness classes interact with the *serving-time* latency budget. The fine-rank stage in a consumer surface typically has a p99 latency budget in the tens of milliseconds — Covington et al. report sub-tens-of-ms serving for YouTube (RecSys 2016); Pinterest reports comparable PinSage serving (Ying et al., KDD 2018). The budget divides approximately as:

- **Retrieval** (candidate generation): hundreds of candidates fetched via ANN or token-based retrieval.
- **Coarse rank**: hundreds down to tens in a single model call.
- **Fine rank**: tens down to the user-visible count. This is where most features are read.

Each feature a fine-rank model reads costs an online store lookup (batched per request) or an in-request derivation. The budget forces three engineering decisions you will write down in the feature-hierarchy document:

1. **Pre-materialise or compute live?** A feature derived from the user's last-10 clicked items can be *stored* (precomputed, keyed by user) or *derived live* from a stored sequence. Pre-materialisation reduces serving latency; live derivation keeps the store smaller and the training pipeline simpler. The choice depends on serving-cost vs. offline-cost trade-off.
2. **Batched lookup shape.** Most online stores (Redis, DynamoDB, Bigtable) support multi-get. A ranker that scores 100 candidates with 20 item features should issue *one* 100×20 batched lookup, not 2000 serialised ones. The feature-store client's batch shape is part of the serving contract with `ai-infra-ml-platform` (chapter 09).
3. **Read-staleness tolerance per feature.** A feature with a 60-second freshness SLA can be served from a 30-second cache; a feature with a 2-second freshness SLA cannot. Cache TTLs are per-feature, not per-store.

## Freshness SLAs as a contract, not a wish

A freshness SLA on a feature is a **contract** with the ranker owner, not an aspirational number. It names:

- **The numeric SLA.** `p99 ingestion_lag < 5s` or `offline partition lands at 03:00 UTC`.
- **The measurement path.** How lag is measured end-to-end. A watermark on the event, a comparison of `serve_time` to `feature_materialise_time`, or a synthetic probe (chapter 07).
- **The alert threshold and owner.** The dashboard / alert that pages when the SLA breaks, and whether the page goes to `ai-data-engineer`, `ai-infra-ml-platform`, or the recsys team.
- **The downstream consequence.** When the SLA breaks, does the ranker (a) fall back to a default, (b) use a cached stale value with a staleness flag, or (c) drop the feature and re-score without it? The behaviour at degraded freshness is *ranker-defined*, not store-defined.

Exercise 01 forces you to author one feature-hierarchy document — with entities, freshness classes, numeric SLAs, owners, and degraded-behaviour fallbacks — for one real surface.

## Where this module sits in the cascade

The cascade from mod-101 chapter 02 is:

```
events → feature store → retrieval → coarse rank → fine rank → rerank → policy
                             ↑               ↑           ↑         ↑
                            user, item,    item,      user, item, calibration,
                            context        context     context,    exposure,
                                                       interaction diversity
                            features       features     features
```

This module is the **features** box and the arrows into it. Every downstream module consumes what is defined here:

- mod-104 retrieval reads user- and item-tower features from the online store.
- mod-105 fine-rank reads the richest feature set — dozens to hundreds per candidate.
- mod-106 sequential models read interaction / sequence features.
- mod-107 learning-to-rank trains on point-in-time-correct joins of this store (chapter 06).
- mod-110 online eval logs `request_id` → features-served → outcome for closed-loop audit (chapter 07).
- mod-111 continuous training reloads the online store from the latest offline materialisation.

## Summary

- Every recsys feature has an *entity* (user / item / context / interaction) and a *freshness class* (static / slowly-changing / real-time). Classify explicitly.
- Each class has a pipeline — static via one-shot materialisation, slowly-changing via Spark + NVTabular, real-time via Kafka + Flink. Chapters 03 and 04 build the batch and streaming paths.
- Every feature carries a numeric **freshness SLA** with a measurement path, an alert owner, and a *ranker-defined degraded-behaviour fallback*. An SLA without a fallback is a wish, not a contract.
- Serving-time latency budgets cap how many features a ranker can read per request. Pre-materialisation, batched lookup shape, and per-feature cache TTLs are the three design knobs.
- Exercise 01 locks in the feature-hierarchy document for one surface you own or research. This document is the single most leveraged artefact in the module.
