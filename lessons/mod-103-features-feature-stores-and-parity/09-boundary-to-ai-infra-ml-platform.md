# The Boundary to `ai-infra-ml-platform` — Who Owns the Feature Store

## Motivation

Chapters 03–07 described the feature-store surface a level-40 Recommendation Systems Engineer *operates*: definitions, materialisation, historical retrieval, online serving, audit, lineage. A reader who finished those chapters could reasonably ask: *who runs the store itself?* The ingestion workers, the online KV cluster, the metadata catalog, the lineage service, the SDKs, the authz model, the platform-wide SLAs?

Not the recsys team. Those live with the **ML platform team** — in our ladder, `ai-infra-ml-platform` (peer, level 30). This chapter names the boundary: what the platform team builds and runs as a *self-service product*, what the recsys team authors and owns on top of that product, and how the two layers negotiate when the product's defaults do not fit the recsys use case.

This is the chapter-04-of-mod-101 pattern applied to one specific peer. The *level* is 30 — the platform peer is one level below the recsys-at-40 role. That is by design: an ML platform at a serious company is run by a dedicated team whose job is to make *every* ML team productive, not just recsys. The recsys team is their largest and often most demanding customer, which is why the contract matters.

## The two-layer product

```
   ┌──────────────────────────────────────────────────────┐
   │   recsys-ranking team (this role, level 40)          │
   │   ──────────────────────────────────────────────     │
   │   - feature definitions (Python / YAML)              │
   │   - feature datasheets                               │
   │   - batch pipeline code (Spark + NVTabular)          │
   │   - streaming pipeline code (Flink / Kafka)          │
   │   - audit jobs (closed-loop parity)                  │
   │   - ranker consumer (serving-time reads)             │
   └──────────────────────────────────────────────────────┘
                              ▲  (writes against the product's API)
                              │
   ┌──────────────────────────┴───────────────────────────┐
   │   ai-infra-ml-platform team (peer, level 30)         │
   │   ──────────────────────────────────────────────     │
   │   - feature-store service (Feast deployment or Tecton │
   │     or in-house equivalent)                          │
   │   - online KV cluster (Redis / Dynamo / Bigtable /    │
   │     Cassandra), capacity, scaling, SRE                │
   │   - offline lake platform (Iceberg / Delta / Hudi;    │
   │     table maintenance, compaction)                   │
   │   - streaming platform (Flink cluster, Kafka cluster  │
   │     with Confluent / MSK / self-managed)             │
   │   - metadata registry + lineage service              │
   │   - SDKs for definition, materialisation, retrieval   │
   │   - authz, quota, cost reporting                     │
   │   - platform-wide SLOs                                │
   └──────────────────────────────────────────────────────┘
```

The platform team owns everything *under* the SDK line. The recsys team owns everything *above*. The contract is the SDK + the published SLOs + the escalation procedure.

## What the platform team commits to

### 1. A definition API with versioning

- Python / YAML DSL for entities, feature views, data sources, feature services.
- Semver per feature view.
- Registry writes are gated by code review in the feature-store repo the platform team owns.
- Backwards-compatible evolution: new fields additive, deletions deprecated.

### 2. A materialisation API

- Daily incremental and backfill modes.
- Checkpointing and resume on failure.
- Observable lag between source landing and online-store availability.
- Cost reporting per feature view (storage bytes, lookups per hour, materialisation compute).

### 3. A historical-retrieval API

- Point-in-time correct ASOF join (chapter 06).
- TTL-aware; respects per-feature-view staleness bounds.
- Pushdown into the lake format where possible (Iceberg / Delta / Hudi).
- Batched (one call joins N features across M entities).

### 4. An online-retrieval API

- Batched multi-get for M entity rows × N features.
- p99 latency SLO (e.g., < 5 ms for M×N ≤ 2000, named per surface).
- Freshness SLO — the online value lags the materialised value by less than a published bound.
- Per-request retries, circuit breakers, fallback to default values (published semantics).

### 5. A streaming push / sink API

- Chapter 04 Pattern-A support: a Flink / Kafka Streams job can push a feature record that lands online *and* in the offline log atomically.
- Exactly-once or at-least-once semantics documented per store.

### 6. A metadata registry and lineage service

- Searchable catalog of all feature views, services, and models.
- Lineage from feature → source table → source event; feature → consuming model.
- Owner + datasheet link on every feature view (chapter 08).

### 7. Platform SLOs

A representative set (exact numbers negotiated per surface):

| SLO | Typical value |
|---|---|
| Online read p99 | < 5 ms for 100-candidate batched read of ≤ 20 features |
| Online read availability | 99.95% |
| Offline retrieval correctness | 100% ASOF semantic correctness verified by golden-fixture tests |
| Materialisation lag p99 | < 2 h past source partition landing |
| Registry availability | 99.9% |
| Streaming push end-to-end lag p99 | < 10 s for the Pattern-A path |

## What the recsys team owns on top

The reciprocal commitments. Chapters 01–08 are the detail; this is the one-pager form:

- **Feature definitions** that conform to the platform's schema and versioning rules.
- **Pipelines** (Spark, NVTabular, Flink) that respect the platform's compute-quota and sink contracts.
- **Datasheets** per feature (chapter 08).
- **Owner alias** per feature view on-call for mismatches and SLA breaches.
- **Audit jobs** (chapter 07) that the recsys team runs against the platform's historical and online APIs.
- **Capacity forecasts** — the recsys team tells the platform team ahead of time when a new feature will add X Q to the online store or Y GB-day to the offline lake.
- **Backwards-compatible evolution** of feature definitions within feature-service versions (new model → new feature service).

## The negotiation surface — where boundaries get argued

The clean two-layer diagram is aspirational. In practice there are three recurring arguments:

### 1. Custom transforms that do not fit the DSL

The platform team's DSL expresses most feature computations — counts, windowed aggregates, bucketisations. It rarely expresses *everything*. Examples that push the DSL:

- **Model-derived features.** A content embedding is the output of an upstream NLP / CV model (chapter 04 of mod-101 — content-feature contract). Treating that model's inference as a transform inside the feature store is often forced to be either (a) a separate feature-view keyed on item id with the embedding pre-computed, or (b) a request-time derivation. The platform team supports pattern (a); pattern (b) often lands in the serving tier instead.
- **Interaction features.** A "last-k clicked items" sequence (chapter 04) lives as a stateful streaming job. Expressing the state via the DSL is awkward in Feast; Tecton's declarative streaming aggregates do it; many in-house stores (Michelangelo) also do.
- **Scoped-query features.** A feature like "has the user purchased from this seller before" is user × seller and is often computed in the ranking service's own cache layer rather than as a store feature.

The negotiation: *where does the ad-hoc transform live?* If the platform supports it in DSL, there. If not, in a recsys-owned derivation layer that still writes to the store so parity audit has something to compare against.

### 2. Freshness SLAs the default product does not meet

The platform offers published online-freshness SLAs. Some recsys surfaces need tighter numbers — abuse-signal paths needing single-digit-second freshness, for example. The negotiation:

- A per-feature-view freshness override, negotiated with capacity commitments.
- A dedicated streaming path (chapter 04) that bypasses the batch materialiser and writes directly to the online store with its own SLO.
- Explicit cost — tighter SLAs are more expensive, and the recsys team budgets for them.

### 3. Backfill budget

Backfilling a new feature six months into the past is expensive (chapter 06, scenario A). The platform team owns the compute quota; the recsys team owns the business justification. The negotiation is a joint RFC that names the data cost, the serving uplift expected, and the backfill runtime.

## When the product is not Feast

Most orgs *do not* run Feast in production. They run a managed comparator (Tecton, SageMaker FS, Vertex AI FS, Databricks FS) or an in-house platform descended from Michelangelo / Palette / LinkedIn's Feathr / Meta's Delos. The contract shape is the same; the terms are different. A level-40 engineer who has internalised the Feast reference can translate. Feast is the canonical reference *because* its API is minimal and open; the mental model it imparts maps onto every variant.

## The escalation ladder

- **SDK bug in the retrieval API.** P1 on the platform team.
- **Online-store outage.** P1 on the platform team's on-call.
- **Materialisation lag over SLO.** P1 or P2 depending on magnitude; the platform team decides.
- **Recsys feature pipeline bug (Spark job emitting wrong values).** P1 on the recsys team.
- **Recsys feature-definition change breaking a downstream consumer.** P1 on the recsys team if the semver rules were violated.
- **Parity audit red for sustained period.** Joint investigation; root cause determines ownership.
- **Capacity exhaustion the recsys team did not forecast.** P1 on the recsys team until forecast is updated; the platform team mitigates at best effort.

## The quarterly review

A level-40 engineer schedules a quarterly review with the platform team's counterpart that covers:

- SLO attainment (both sides).
- Features deprecated vs added.
- Open RFCs — custom transforms, SLA overrides, backfill budgets.
- Capacity trajectory for the next quarter.
- Audit coverage improvements.

The review is the forcing function that keeps both teams honest and keeps the contract current.

## Where this fits in the broader peer map

mod-101 chapter 04 named eight peers. The feature platform is the one this module depends on most densely. The other peers show up through this one:

- `ai-data-engineer` (chapter 02) feeds the lake tables the platform's offline store reads.
- `training-pipeline-engineer` reads the platform's historical retrieval for training sets.
- `ai-infra-performance` serves the models that consume the platform's online retrieval; latency on the serving path includes feature-store read latency.
- `nlp-engineer` + `computer-vision-engineer` ship embedding features that the platform ingests on the recsys team's behalf.
- `ai-infra-mlops` wires the feature-service version into the model-release pipeline.
- `ai-risk-engineer` + `ai-privacy-engineer` consume the datasheets + lineage the platform exposes.

The feature platform is the hub; the recsys team is the spoke.

## Summary

- The feature store is a **product owned by `ai-infra-ml-platform` (level 30)**; the recsys team is the consumer-and-producer that *operates* on top of it.
- The platform commits to seven product-surface deliverables: definition API, materialisation API, historical retrieval API, online retrieval API, streaming push API, metadata + lineage service, and platform-wide SLOs.
- The recsys team commits to definitions, pipelines, datasheets, audit jobs, owner aliases, capacity forecasts, and backwards-compatible evolution.
- Three negotiation surfaces: custom transforms (where does the ad-hoc computation live?), freshness overrides (dedicated streaming paths at extra cost), and backfill budgets (joint RFCs).
- The contract shape is the same regardless of whether the product is Feast, Tecton, SageMaker FS, Vertex AI FS, Databricks FS, or an in-house platform.
- A quarterly joint review with the platform counterpart is the forcing function.
- This boundary chapter closes mod-103. The track continues with mod-104 candidate generation, which is the first consumer of the feature store you just learned to operate.
