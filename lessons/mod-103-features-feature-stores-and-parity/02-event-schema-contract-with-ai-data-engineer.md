# The Event-Schema Contract with `ai-data-engineer`

## Motivation

Every feature downstream of the event log — slowly-changing and real-time — is a function of impressions, clicks, dwell, completes, saves, purchases, abuse reports, and the request-time metadata that joins them. The event log is the *source* that the batch pipeline (chapter 03) and streaming pipeline (chapter 04) share. If the log is wrong, late, mis-schemaed, or lossy, the entire feature store is wrong.

The event log is **not owned by the recsys team**. It is owned by `ai-data-engineer` (peer, level 25 in our ladder). The recsys team is the consumer. What a level-40 Recommendation Systems Engineer owns is the **contract** — the written specification of schema, invariants, SLOs, versioning, and escalation that lets the recsys stack write code against the log without surprises at 2 a.m.

This chapter walks the contract end-to-end. It extends chapter 04 of mod-101 — which introduced the eight peer contracts at summary altitude — into the specific shape needed for the recsys event log.

## The event-log abstraction

The log is an **append-only, partitioned, versioned, schematised stream of events**. One event = one *action in the world*, serialised with a schema and a timestamp.

Three physical realisations are common. The contract is agnostic to which one the data-engineering team runs; it depends on the published guarantees:

- **Kafka topics** (one topic per event type, or per-source multiplexed topics with a type discriminator), landed to object storage via Kafka Connect / S3 Sink / Flink → Iceberg.
- **Kinesis / Pub/Sub streams** with the same landing path.
- **Change-data-capture (CDC) streams** off operational DBs (Debezium → Kafka → Flink), used for item-metadata updates and account-level mutations rather than user-behaviour events.

The schema registry is the authoritative source of truth. The two canonical choices are:

- **Confluent Schema Registry** with Avro or Protobuf (Confluent Platform docs on Schema Registry; Apicurio for the open-source route).
- **A Google-style proto repo** with `buf` for schema linting and breaking-change detection.

The contract names *which registry*, *which encoding* (Avro / Protobuf / JSON-Schema), and *which subject-naming convention*.

## The per-event schema

Every recsys event — regardless of type — must carry at least this payload.

```proto
message RecsysEvent {
  // --- identity ---
  string event_id = 1;         // ULID; the idempotency key
  string event_type = 2;       // "impression" | "click" | "dwell" | "complete" | "purchase" | ...
  string schema_version = 3;   // semantic version of this event schema

  // --- subject ---
  string user_id = 10;         // or a device_id / household_id for logged-out users
  string item_id = 11;         // the item the event is about
  string creator_id = 12;      // optional; populated when known
  string session_id = 13;      // session identifier

  // --- request correlation ---
  string request_id = 20;      // joins back to the served ranker response
  string surface = 21;         // "home_feed" | "search" | "related" | ...
  string experiment_bucket = 22; // the A/B assignment at serve time

  // --- time ---
  int64 event_ts_ms = 30;      // the action's wall-clock time, in UTC epoch ms
  int64 ingest_ts_ms = 31;     // when the log system ingested it
  int64 watermark_ts_ms = 32;  // the stream watermark at ingest, for late-event accounting

  // --- payload ---
  bytes payload = 40;          // event-type-specific; typed in the sub-schema
  bool late = 50;              // true if ingested after the configured late-event window
}
```

The pieces that matter to recsys and are often missing from naive event models:

- **`event_id` as an idempotency key.** The log is at-least-once. Every consumer deduplicates on `event_id`. The contract names the ULID / UUIDv7 encoding and the collision probability.
- **`request_id` correlating back to the served response.** This is the *closed-loop audit* enabler from chapter 07: the features served at `request_id` are joined to the outcome at `request_id`, so training uses the features-as-served rather than features-as-recomputed-at-train-time.
- **`event_ts_ms` and `ingest_ts_ms`.** Watermarking, lateness, and point-in-time correctness (chapter 06) all depend on these two. Using only one is a common failure mode.
- **`experiment_bucket`.** Downstream training and eval must be restrictable to specific A/B arms. mod-110 operationalises online eval against these buckets.

## Event-type taxonomy for recsys

A level-40 engineer names the full set of event types up front. A representative taxonomy for a consumer feed / marketplace surface:

- **`impression`** — item appeared on screen in a given slot. Payload includes `slot_index`, `visible_ms` (or a `visible_fraction`). The *exposure signal* for calibration and fairness.
- **`click`** — user clicked the item. Payload: `click_position`, `click_type` (tap / long-press / thumbnail). The canonical positive label for CTR training.
- **`dwell`** — user stayed on item page / played content for some duration. Payload: `dwell_ms`. The positive label for retention-oriented models.
- **`complete`** — user watched to end / read to end / completed the purchase flow. Payload: `complete_fraction`. The retention label for media.
- **`save` / `like` / `share`** — explicit engagement. Payload per type.
- **`purchase`** / **`add_to_cart`** / **`remove_from_cart`** (e-commerce). Payload: `price`, `currency`, `quantity`.
- **`skip` / `dismiss` / `not_interested`** — explicit negatives. Payload: `reason_code` where available.
- **`report` / `block`** — abuse signals. Payload: `report_category`. Feeds the safety stage of reranking (mod-112).

Each event type gets its own sub-schema versioned independently. New event types are additive.

## Invariants the contract must hold

A recsys team must be able to write code that *assumes* each of the following. If any invariant can be violated, it must be named with a numeric probability and a measurement.

### 1. Backwards-compatible schema evolution

- New fields are additive and optional.
- Field types are never changed in place. A `string` that becomes an `int` is a new field with a new name and a deprecation window on the old one.
- Field deletions go through a deprecation period (named in weeks) with the deprecated field tagged.
- `buf breaking` (or the registry-native compatibility check — Avro's `BACKWARD_TRANSITIVE` mode, Confluent docs) runs in CI for every schema PR.

### 2. Bounded lateness

Late events arrive. The contract names two parameters:

- The **late-event horizon** — e.g. "99% of events arrive within 5 minutes of event_ts; 99.9% within 1 hour."
- The **max accepted lateness** — events older than the horizon are either (a) dropped and counted on a visible metric, or (b) delivered with `late=true` and routed to a separate topic for backfill-only consumption. The streaming pipeline (chapter 04) must handle both cases explicitly; the batch pipeline (chapter 03) reads from the landed partitions after the horizon has passed.

Watermark semantics are the Flink / Beam standard — see Apache Flink's event-time docs and the Dataflow paper (Akidau et al., VLDB 2015).

### 3. At-least-once delivery with idempotency

- Dedup on `event_id`. The dedup window is named — typically 24 h to 7 days.
- Within the dedup window, duplicates are suppressed.
- Outside the window, the probability of a long-delayed duplicate is small enough that the contract treats it as zero (named metric).

### 4. Per-user causal consistency

- Events for user `u` arrive in the order in which they were served to `u`.
- This is achieved by partitioning the stream by `user_id` (Kafka partitioning by key) and running single-threaded consumers per partition at the consumer side.
- Cross-user ordering is *not* guaranteed. The contract names this explicitly to prevent downstream consumers from assuming it.

### 5. Join-key stability

- `user_id`, `item_id`, `request_id`, `session_id` are opaque strings with a defined encoding (ULID / hashed-id / platform-native).
- The encoding never changes without a backfill.
- A silent re-encoding (e.g., switching from `base62` to `uuid4`) breaks every historical join and is one of the most common sources of silent training-serving skew.

### 6. PII and consent flags

- Any event containing PII is tagged in the schema (a field annotation or a separate schema namespace).
- A consent flag (`consent.ads=false`, `consent.personalisation=false`) is propagated from the request so downstream pipelines can filter.
- Data-subject deletion requests propagate — events are either tombstoned or the user id is pseudonymised according to the contract. See mod-112 for the governance evidence shape.

## SLOs the contract commits to

Numeric SLOs with measurement paths. These are what the data-engineering team is on-call for; the recsys team monitors the same metrics as a shadow.

| SLO | Typical value | Measurement |
|---|---|---|
| End-to-end freshness (serve → feature-store availability) | p99 < 60 s on hot path; p99 < 30 min for the landed batch partition | Synthetic probe event every N seconds; compare `event_ts_ms` to `feature_store_write_ts_ms` |
| Dedup correctness | < 1 duplicate per 10⁶ events escapes the dedup window | Hash-count of `event_id` on a sliding window |
| Schema-change notice | ≥ 2 weeks for breaking changes; ≥ 24 h for additive changes | Schema registry PR audit + release notes |
| Loss rate | < 1 event lost per 10⁶ emitted (after at-least-once retries) | Producer-side emit count vs. landed count on a trusted reference partition |
| Late-event rate | p95 and p99 of (ingest_ts − event_ts) | Streaming job metric; exported to Prometheus |

The exact numbers vary by surface. The SLO *values* are negotiated; the SLO *measurements* are not optional.

## Versioning and deprecation

The contract names:

- **Schema version per event type.** Semver; breaking changes bump the major.
- **Deprecation window.** The old version coexists with the new for at least N weeks. The producer emits both during the overlap; consumers migrate before the old one is removed.
- **Rollout procedure.** Dark-launched to a small percentage of traffic, then ramped, with a dashboard tracking producer and consumer migration.
- **Breaking change ritual.** An RFC PR is cc'd to every consumer team; consumer sign-off is required before the window starts.

## Escalation

- **Schema-violation break.** If a consumer breaks because the producer violated the contract (missing required field, wrong type, rename without deprecation) — P1 on the data-engineering team.
- **Consumer break under a conformant producer.** If the producer followed the contract and the consumer still breaks — P1 on the recsys team.
- **Freshness-SLO miss.** P1 if sustained; P2 if a transient spike.
- **Loss-rate miss.** P1 regardless of magnitude; the audit extracts from mod-112 depend on loss-rate bounds.

## Where this contract lives

A good event-schema contract is **three artefacts**:

1. **The proto / Avro schemas themselves**, versioned in a shared schema repo.
2. **A written RFC** describing the invariants, SLOs, versioning procedure, and escalation — pinned in a shared docs tree. Template from mod-101 chapter 04.
3. **The monitoring dashboards** that implement the SLOs, owned jointly and reviewed quarterly.

Exercise 01 of mod-101 — the handoff-contract authoring exercise — is a general template. For mod-103, the contract above is the specific instantiation this module expects. Exercise 02 of this module exercises the consumer side of the contract (reading landed partitions into Spark + NVTabular).

## A sample contract header

```markdown
# Contract: recsys-ranking ↔ ai-data-engineer — Interaction Event Stream

## Scope
- All user-visible events on surfaces X, Y, Z that feed the ranker and reranker.
- Out of scope: server-side telemetry, operational logs, billing events.

## Interface
- Kafka topics `recsys.events.{impression,click,dwell,complete,save,purchase,skip,report}`.
- Protobuf schemas in `schema-repo/recsys/events/*.proto`.
- Confluent Schema Registry subject naming `TopicNameStrategy`.

## Invariants
- Append-only, at-least-once, dedup window 7 days on `event_id`.
- Per-`user_id` ordered within a partition.
- All events carry `request_id` correlating to the serving-time feature snapshot.

## SLOs
- Freshness p99 < 60 s (hot) / < 30 min (batch partition landing).
- Schema change notice ≥ 2 weeks for breaking, 24 h for additive.
- Loss rate < 1 per 10⁶; dedup escape < 1 per 10⁶; both measured on synthetic probes.

## Versioning + deprecation
- Semver per event type.
- Dual-emit for the deprecation window (minimum 4 weeks).
- Breaking changes require consumer sign-off via RFC PR.

## Escalation
- Producer-side break → P1 to ai-data-engineer.
- Consumer-side break under conformant producer → P1 to recsys.
- Freshness miss sustained ≥ 10 min → P1.

## Review cadence
- Quarterly.
```

## Summary

- The event log is the source of every slowly-changing and real-time feature. It is **owned by `ai-data-engineer`**; the recsys team owns the **contract**.
- Every event carries `event_id` (idempotency), `request_id` (closed-loop audit), `event_ts_ms` + `ingest_ts_ms` (watermarking), and an `experiment_bucket`.
- The contract names a typed event taxonomy — impression, click, dwell, complete, save, purchase, skip, report, block — with per-type sub-schemas versioned independently.
- Six invariants: backwards-compatible evolution, bounded lateness, at-least-once + dedup, per-user causal consistency, join-key stability, PII / consent propagation.
- Numeric SLOs on freshness, dedup, schema-change notice, loss, and late-event rate — each with a measurement path and an on-call owner.
- A good contract lives as three artefacts: schemas in a repo, an RFC doc, and jointly-owned monitoring dashboards. Quarterly review is the backstop.
