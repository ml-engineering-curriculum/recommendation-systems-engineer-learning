# Online/Offline Parity and the Closed-Loop Audit

## Motivation

A ranker that scores a candidate list online, then trains on logged outcomes offline, implicitly assumes: *the feature value the model trained on for `(user_u, item_i)` at time `t` equals the feature value the model served at `(user_u, item_i)` at time `t`.* That equality is **online/offline parity**, and it is almost never true by default.

Parity fails for a dozen reasons chapters 02–06 have hinted at: late events, backfills, encoding drift, divergent smoothing constants, dual-write races, timestamp semantics, cache TTL mismatches, feature-version misalignment. A level-40 Recommendation Systems Engineer owns the **audit** that makes parity *observable*, so the ranker degradation it causes is caught in minutes rather than quarters.

This chapter builds the closed-loop audit and the three concrete parity-defence disciplines: reproducible feature definitions, feature-version-aware training sets, and training-serving skew detection. It then connects to feature lineage and ownership — the organisational layer without which the technical audit has no one to escalate to.

Kreps's *Questioning the Lambda Architecture* (O'Reilly 2014), the TensorFlow Data Validation / TFX guide (Caveness et al., SysML 2020), and Great Expectations' data-quality discipline are the standard engineering references. The *Rules of Machine Learning* (Zinkevich, 2017) is the canonical short-form on training-serving skew.

## The three things that have to agree

For the parity invariant `value_online(u, i, t) == value_offline(u, i, t)` to hold, three subsystems must agree on three things each:

### 1. Reproducible feature definitions

The *code* that computes a feature must be the *same* code at training and serving time. "Same" means:

- **Same source.** Both read from the event-schema-contract (chapter 02)-conformant log. Training reads landed partitions; serving reads the streaming output of those same events. If they read different sources, divergence is a design flaw.
- **Same transforms.** The smoothing constants, window sizes, bucket boundaries, categorical vocabularies, hash salts, and type coercions are identical. The *location* of these — in Feast definitions, in a feature-version registry, in a shared library — matters less than the invariant.
- **Same version.** When a feature definition changes, *both* paths change together. A nightly batch pipeline that picks up the new definition before the serving tier does is a divergence window; the feature-version contract names how long such a window is permitted (usually: zero).

The simplest way to enforce "same code": the feature definition is one function, called from both the batch pipeline and the streaming pipeline. In practice different runtimes (Spark / Flink / serving) can force divergence. Three mitigation shapes:

- **Single-language compilation.** Both paths compile the feature from a common IR — Tecton's declarative language, Feast's streaming transforms, or an internal compiler from a shared Python definition to both Spark and Flink.
- **Shared library + tests.** Both paths import the same Python / Java library and golden-fixture tests assert agreement to a tight tolerance.
- **One path serves both.** The streaming output is the sole source; the batch pipeline reads the streaming log rather than re-derives (chapter 04 Pattern A).

### 2. Feature-version-aware training sets

Features are versioned. Models are versioned. Training sets must pin the feature version they were assembled under; serving must bind to the same version.

The contract shape:

- Each feature view has a semver.
- A model's **feature service** (chapter 05) names feature-view versions explicitly.
- A trained model artefact carries, in its metadata, the feature-service version it was trained against.
- The serving tier reads from that exact feature-service version — not "the current one".

When the feature definition is updated:

- A new feature-view version is released.
- A new feature service is defined.
- A new model is trained against it.
- The new model is shadow-tested and promoted together with the new feature service.

A model trained on `feature_service_v42` and served against `feature_service_v43` is a parity break by construction. The release pipeline (mod-111) enforces this binding.

### 3. Training-serving skew detection

The parity audit *measures* divergence. Three audit shapes, from cheapest to richest:

- **Distribution audit.** Compare the distribution of each feature at training vs serving, on sampled traffic. Kolmogorov-Smirnov for continuous, chi-square for categorical. Alert on p-value < threshold. This catches gross drift — a feature's distribution changing shape — but misses per-row divergence.
- **Served-vs-recomputed audit.** For a sample of served requests, re-compute the feature offline from the event log and compare per-row to the value the online store returned. This catches silent drift that distributions hide. The per-row error rate and the error magnitude are the alertable metrics.
- **Closed-loop audit.** For every served request, *log the exact feature values served*, with the request id. At training time, compare the logged-served value to the training-set value for the same request. Any divergence is a bug. This is the gold standard.

The closed-loop audit is the shape chapter 02 anticipated with `request_id` on every event, and is the audit that the rest of this chapter formalises.

## The closed-loop audit, in detail

The closed-loop audit is a dedicated feature-logging pipeline that sits alongside the primary serving path. Its contract is simple: *every feature value served, with the request id and the entity id, is written to a durable log that the training pipeline reads.*

### The feature-served log

```
Serving tier (ranker)
   ├── reads feature service `ranker_v42` for this request
   ├── computes scores on the candidate list
   ├── emits scored response to the client
   └── asynchronously logs:
        {
          request_id,
          user_id,
          served_ts_ms,
          feature_service_version: "ranker_v42",
          features: {
             "user_engagement_30d:u_ctr_30d":   0.047,
             "user_engagement_30d:u_dwell_ms_30d": 182113,
             "item_engagement_30d:i_ctr_30d":   0.112,   # for each scored candidate
             ...
          },
          candidates: [item_id_1, item_id_2, ...]
        }
```

This log lives in Kafka → Iceberg (or the equivalent in your stack) with the same guarantees chapter 02 names for the event log. It is produced by the ranker, consumed by the training pipeline and the audit job.

### The audit join

The audit job runs daily (or hourly on fast-moving surfaces):

```sql
WITH served AS (
  SELECT request_id, user_id, item_id, feature_name, served_value
  FROM features_served
  WHERE served_ts_ms BETWEEN :window_start AND :window_end
),
recomputed AS (
  -- The ASOF historical retrieval from chapter 06.
  SELECT request_id, user_id, item_id, feature_name, recomputed_value
  FROM get_historical_features(labels_from_served, ranker_v42)
)
SELECT s.feature_name,
       count_if(s.served_value <> r.recomputed_value) AS mismatch_rows,
       count(*)                                        AS total_rows,
       approx_percentile(abs(s.served_value - r.recomputed_value), 0.99) AS p99_abs_diff
FROM served s
JOIN recomputed r USING (request_id, user_id, item_id, feature_name)
GROUP BY s.feature_name;
```

The output is per-feature:

- **Mismatch rate.** Fraction of requests where the served value differs from the recomputed value. Good features sit at 0 or near-0 (modulo stored-float serialisation rounding). Anything above a named threshold (typically 0.1% for continuous; 0% for categorical) is a bug.
- **Magnitude percentiles.** p50 / p99 of `|served - recomputed|`. Captures the severity of divergence when it occurs.
- **Trending.** Mismatch rate over time. Spikes correlate with upstream changes.

The *downstream* consequence is a weekly report sent to feature owners (see lineage below) with features over threshold flagged; the *immediate* consequence is a page when a feature's mismatch rate crosses a hard alert threshold.

### Why logging the served value matters for training

The audit is one benefit. The other, bigger benefit: when the training set reads the **served** feature values (not recomputed ones), the trained model is calibrated to the exact feature distribution it sees at serve time. This is Pinterest's and LinkedIn's canonical practice (documented across their engineering blogs) and is the "train on what you serve" discipline that mod-107 operationalises for learning-to-rank (Joachims et al., *Unbiased Learning-to-Rank with Biased Feedback*, WSDM 2017).

Training on served features eliminates the entire class of parity bugs **by construction** — the training set *is* what was served. The recomputation audit then only guards against serving-tier bugs in the logging pipeline itself.

## Feature lineage and ownership

An audit is useful only if a page goes to someone who can fix it. Feature lineage is the graph:

```
source table / Kafka topic  →  feature view  →  feature service  →  model
                                      ↓
                                  owner team, SLA, datasheet
```

Every feature view carries:

- **Owner.** A team alias (e.g., `recsys-ranking`, `creator-platform`, `nlp-embeddings`). The owner is the on-call for mismatches and SLO violations on this feature.
- **Source SLA.** Chapter 02's freshness and loss-rate SLOs.
- **Datasheet pointer.** Chapter 08's Gebru-datasheet for the feature.
- **Downstream consumers.** Models using the feature. Deprecating a feature requires consumer sign-off.

Feast tags carry this on the feature view; managed stores surface it in the catalog UI (Databricks Unity Catalog, SageMaker Studio feature-catalog). The technical capability is table-stakes; the organisational discipline — every feature has a team name next to it — is the thing that makes the audit actionable.

## Training-serving skew: the taxonomy

Skew (Zinkevich, 2017) comes in flavours. Each has a defence:

| Skew source | Example | Defence |
|---|---|---|
| Different pipelines | Batch recomputes vs. streaming | Pattern A (chapter 04): streaming is the sole source |
| Different libraries | Numpy vs. C++ implementation of same transform | Shared library + golden-fixture tests |
| Timestamp interpretation | `ingest_ts` vs. `event_ts` | Chapter 02 contract: always use `event_ts` for ASOF |
| Encoding drift | Vocab hash / salt mismatch | Chapter 03 vocab artefact pinned in training-run manifest |
| Backfill overwrite | History rewritten | Chapter 06: overwrite + re-promote with lineage logging |
| TTL mismatch | Online cache stale beyond training TTL | Chapter 05: feature view `ttl` single source of truth |
| Version mismatch | Model trained on v42, served on v43 | Chapter 05: feature service pinned in model metadata |
| Logging bug | Served feature not logged | Closed-loop audit flags mismatch |

The taxonomy is finite; every defence has a chapter number. The audit is the net that catches residual cases.

## When parity fails — the incident playbook

A sustained mismatch on a production feature is a P1. The playbook:

1. **Freeze.** Pin the model to the last-known-parity version, if the alternate exists. If not, ship the feature on with a `degraded_parity` flag so downstream models (and the governance pack in mod-112) record the state.
2. **Bisect.** Compare mismatch-rate time-series against deploy / config / schema changes to isolate the trigger.
3. **Root-cause.** One of the skew-source rows above. Name it.
4. **Resolve + re-promote.** Fix the source; retrain; validate the audit mismatch has returned to baseline.
5. **Post-mortem.** The fix is paired with an audit-coverage improvement — a test or a monitor that would catch the same class of bug earlier.

A sustained parity failure that was not caught by a monitor is the one you add a monitor for. The audit coverage grows asymmetrically; it never shrinks.

## Summary

- Online/offline parity is the invariant `value_online(u, i, t) == value_offline(u, i, t)`. It almost never holds by default. The audit makes divergence **observable** so it is fixed in minutes, not quarters.
- Three disciplines defend parity: reproducible feature definitions (same code or compile-to-both), feature-version-aware training sets (feature service pinned in model metadata), training-serving skew detection (the audit).
- The **closed-loop audit** logs every feature value served with `request_id` and compares at training time to the ASOF-recomputed value. Mismatch rate and magnitude are the per-feature alertable metrics.
- **Training on served features** eliminates an entire class of parity bugs by construction. Pinterest / LinkedIn are the reference practice; mod-107 operationalises it for LTR.
- **Lineage and ownership** make the audit actionable — each feature has a team, an SLA, a datasheet, and a list of downstream consumers. Feast tags and managed-store catalogs surface this.
- The taxonomy of skew is finite — each flavour has a chapter-numbered defence. The audit is the net under the floor.
- Exercise 05 builds a closed-loop audit end-to-end on the stack from exercises 01–04.
