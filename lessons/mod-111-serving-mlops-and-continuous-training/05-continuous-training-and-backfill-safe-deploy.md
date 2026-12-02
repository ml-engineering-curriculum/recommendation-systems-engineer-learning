# Continuous Training and the Backfill-Safe Deploy Contract

## Motivation

A recsys ranker is trained on data that *the ranker itself generates*. Last week's recommendations shape this week's clicks; this week's clicks become next week's training labels. If the training cadence is slow — weekly retrains on monthly data — the model is drifting away from the live distribution between every release. If the cadence is too fast — per-minute online updates with no governance — a single bad batch of logging data can corrupt the model in ways that take hours to roll back.

This chapter is about the contract between training and serving that keeps the model fresh without letting drift, bad features, or bad embeddings destabilise production. The reference shape is ByteDance Monolith (Liu et al. 2022): a production online-learning recsys that updates sparse embeddings continuously from a Kafka-fed training worker while dense weights update on a slower cadence.

The learning objective is explicit about four things the level-40 engineer owns:

- **Incremental training cadence.** Daily, hourly, or continuous — and the discipline that comes with each.
- **Snapshot discipline.** Every live model is a snapshot; snapshots are the units of rollback.
- **Feature-drift monitoring.** The ranker's input distribution is observed; the alert fires before the ranker's output quality degrades.
- **Embedding-rotation / reset discipline.** Rows go stale; a non-zero fraction of embedding rows must be rotated / reset on a cadence.

Then the *backfill-safe deploy* — the discipline that lets a new model see a complete feature history without corrupting it.

## Why the ranker needs continuous retraining

Three distributional shifts compound:

### Catalog shift

New items are created every day. For short-video, news, e-commerce, the daily catalog turnover is 1–10 %. An item's embedding exists only after it appears in training data; a model retrained weekly cannot score items created in the last six days. This is the mod-104 chapter 05 freshness problem viewed from the ranker side.

### User shift

New users sign up. Returning users develop new interests. A user embedding trained a month ago may look nothing like the user today — "cold" users are easy to notice, but *drifted* users are harder. Monolith's shape addresses this directly: the user embedding updates continuously from the user's own stream of clicks.

### Model-of-the-world shift

The surface itself changes. Business changes (a new promotion mechanic, a new ad slot, a new content vertical) mean the training distribution's covariates are different from last month's. The ranker that was optimal under the old distribution is biased under the new one.

A recsys that does not retrain at all for weeks shows this as a slow decline in click-through rate, dwell time, and downstream revenue — small enough to miss on any single day, persistent enough to show in the 30-day roll-up.

## Training cadence options

| Cadence | Who runs it | What it buys | What it costs |
|---|---|---|---|
| **Weekly / nightly batch** | A Spark + GPU batch job; airflow / Dagster / Prefect schedule | Simple; standard MLOps tooling applies | Stale during the day; new items / users unseen until next run |
| **Hourly batch** | Same tooling, more frequent | Captures intra-day drift; new items retrievable within an hour | 24× the training compute if naive; 2–5× with warm-start (chapter 02) |
| **Streaming / continuous online** | A Kafka-fed training worker that updates sparse tables in near-real-time; dense weights updated on a slower cadence | Captures per-user-session drift; Monolith shape | Complex; parity hazards; harder rollback |

Three questions decide the cadence:

- **How quickly does the catalog turn over?** Fast-moving (short-video, news) → hourly or faster. Slow-moving (long-form streaming, e-commerce with months-long product lifecycle) → nightly is often enough.
- **How quickly does the user population drift?** Session-based surfaces (e.g., e-commerce browsing a product category this hour) benefit from near-real-time; long-horizon surfaces (travel, insurance) do not.
- **How much drift can serving tolerate?** The chapter-06 release gate's quality signal determines the floor; a model retrained weekly that holds quality is sufficient.

The default recommendation for a level-40 program: **nightly warm-start retrain for dense + sparse, with a streaming sparse-update tier when the catalog / user turnover justifies it.** The streaming tier is Monolith's shape.

## ByteDance Monolith's online-learning reference

Monolith (Liu et al. 2022, RecSys workshop) is a public description of TikTok / Douyin's production recsys architecture. Four structural ideas worth naming:

### Collision-free embedding tables via Cuckoo HashMap

Monolith argues that fixed-size hashed embedding tables (hash each ID into a fixed row count) introduce silent collisions that cap quality; their embedding tables grow as the ID space grows, using a collision-free hashmap (Cuckoo) that sits behind the embedding layer. The engineering trade: unbounded memory growth, rotation discipline required.

### Continuous (online) training of sparse tables

The training worker consumes a Kafka stream of user-interaction events; each event's `(user_id, item_id, label)` triggers a gradient update to those IDs' rows. The update is streamed to the serving-side tables (via the HPS pattern of chapter 02) on a minute-to-sub-minute cadence.

### Dense weights update on a slower schedule

The MLP's dense weights are *not* streamed; they are retrained in batch (hourly or daily) and swapped in during a release window. Continuous dense updates were found to be less valuable than continuous sparse updates and introduced more stability risk.

### Feature freshness with event-time correctness

Training events are annotated with user-impression time and label-observation time. Feature values used in training are those that were available *at impression time*, not the current feature state — preventing training-serving skew from newer features leaking in. This is mod-103 chapter 03's point-in-time correctness discipline, applied to streaming.

### What to take from Monolith as a reference shape

The reader does not need to reproduce Monolith. The takeaway is the *split*:

- **Sparse embeddings** can update at streaming cadence if the ID hashing is stable and feature event-time correctness holds.
- **Dense weights** update at a slower, governed cadence — scheduled retrains, canaries, rollback-ready.
- **The two cadences are explicit** in the design, not accidental.

Even a team that stays with nightly batch retrains benefits from naming the split: "if we were to move sparse updates to streaming, here is what we would verify first."

## Snapshot discipline

Every live model is a snapshot. A snapshot is the minimal artefact a fresh serving replica needs to boot and serve:

- Dense weights (the MLP + heads).
- Sparse tables (chapter 02; HPS format).
- The feature-store bindings — which feature-version each input is drawn from (mod-103 chapter 02).
- The ANN index version in use (mod-104 chapter 05; mod-111 chapter 03).
- The model-artefact metadata (framework, opset, input shapes, output shapes).
- A measured recall / AUC / per-task loss from a validation set at snapshot time.

Three disciplines:

- **Immutable snapshots.** A snapshot once published is never mutated. A new training iteration produces a *new* snapshot, versioned by training-end timestamp or a monotonic counter.
- **Snapshot manifest.** A JSON (or protobuf) that names every input dependency of the snapshot. The manifest is what the chapter-06 release gate validates against.
- **Snapshot retention.** The last *K* snapshots are kept warm in object storage for rollback. "Warm" means "a fresh serving replica can boot from the snapshot in minutes, not hours." K is sized by the longest expected rollback window (typically 24–72 h of snapshots, which at hourly cadence is 24–72 entries).

A snapshot without a manifest is not a snapshot; it is a liability — the engineer who rolls back to it inherits an undocumented set of feature dependencies.

## Feature-drift monitoring

A model's input distribution is observable; its degradation is the earliest signal that a retrain is needed (or that a feature pipeline is broken). Four classes of drift signal:

### Univariate distribution drift

For each feature, compare today's distribution to a baseline (last week, same-weekday). Metrics: Jensen-Shannon divergence, Population Stability Index (PSI), KL divergence. Alert when a feature's drift exceeds a per-feature threshold.

- A feature that drifts uniformly across the population is probably a real signal (a trend).
- A feature that drifts discretely at a specific hour is probably a pipeline incident.

### Multivariate drift

Pairs / small groups of features can drift jointly while each is univariate-stable. Detection methods: train a classifier to distinguish today's data from baseline; the classifier's AUC is a drift score (0.5 = indistinguishable, 1.0 = perfectly separable). Costlier than univariate; run at a lower cadence.

### Label drift

The distribution of labels (click rate, play rate, dwell) is a direct signal. A sudden shift in global click rate is nearly always a logging or pipeline incident; a slow shift is user behaviour (seasonality, competitor launches). Label drift that is not explained by a known event should block a production retrain until investigated.

### Feature-availability drift

Features that go missing at a higher rate than yesterday (`null` rate, timeout rate from the feature store) are the second-most-common pipeline incident class after label-logging regressions. A ranker that silently uses "default imputation" when a feature is missing will still produce predictions — just worse ones. Alert on null-rate exceedance before alerting on quality.

A production feature-drift monitoring stack reports these four metrics on every feature every day; the alerts fire into the same on-call rotation as the surface SLO; the manifest-of-record is the stack-standard's drift SLOs.

## Embedding rotation and reset discipline

Embedding tables grow. Without governance they grow without bound. Three disciplines keep them healthy.

### Rotation of stale rows

A row that has not been read or updated in N days is a candidate for *eviction*. In HPS the eviction is automatic (LFU-with-size); in a training table the row is dropped on the next retrain (or on a scheduled rotation job). The threshold N is typically 30–90 days; shorter for high-churn surfaces.

### Reset of corrupted / spam / abuse rows

Not every embedding should be kept. Rows associated with banned users, blocked items, spam accounts — those embeddings may encode the abuse pattern itself if the abuse interacted with the surface. The reset discipline is a scheduled job that zeroes (or re-initialises) a known-bad set of rows; feeds from the trust-and-safety pipeline, operates on a separate cadence from the normal retrain.

### Hash-collision rotation

For hashed (fixed-row) tables, collisions accumulate. Monolith's argument is that collisions silently cap quality; the counter is a scheduled rebuild with a wider hash space or a move to the collision-free structure. Non-Monolith shops run collision-rebuilds on a quarterly cadence as part of model refresh.

The rotation discipline is often the single highest-leverage *quality* investment a serving team makes — the ranker that scored "good" last quarter is scoring "mediocre" this quarter because 10 % of its rows are orphaned or collided, not because the model architecture is wrong.

## The backfill-safe deploy contract

A model's training data has a *history*. When a new model is deployed, its training data must reach back far enough to capture:

- The user's complete interaction history on this surface (or a windowed slice).
- The current state of the feature store's schema and types.
- Enough label data to credit the new model's learning signal fairly.

The backfill-safe deploy contract is the discipline that keeps this coherent.

### What backfill means

Backfill is the retrospective re-computation of a feature over historical data when the feature's definition changes. mod-103 chapter 08 defines the surface. From the serving / release side, backfill has two implications:

**Implication 1 — new features must be backfilled before a model that uses them is deployed.**

If a new feature `avg_session_length_7d` is added, and the model trains on the last 90 days, the feature must be backfilled for the past 90 days *before* the model is trained. Deploying a model trained on a backfilled feature while the serving feature store still serves `null` for recent requests is a parity bug that will produce wrong predictions for every request.

**Implication 2 — a model deploy must not invalidate historical training data.**

If a feature's semantics change (bucket boundaries change, a hash scheme is updated), the historical training data is no longer compatible with the new feature's values. Either the feature is backfilled consistently (old history now uses new semantics — expensive but correct) or the training window is shortened to the point after the change (cheap but reduces data). "Silent inconsistency" is the worst option and the most common bug class.

### The contract

The *backfill-safe deploy* contract is explicit about three steps:

1. **Feature-change declaration.** Every feature change is announced with a declared backfill scope — which history is being rewritten and when it completes.
2. **Model-training feature-pin.** The model's training job pins each feature to a specific schema version. The training job's manifest records the pinned versions; the serving snapshot's manifest inherits them.
3. **Serving-side feature parity check.** The serving-side feature fetch on a canary request compares the served feature values against the training expectation; mismatches fire an alert before the canary is promoted. This is the mod-103 chapter 06 parity test, applied at deploy time.

A backfill-safe deploy is one where all three steps have been executed and verified. A deploy that skips any step is unsafe and will corrupt quality silently.

## Putting it together — the continuous-training loop

A level-40 program's continuous-training loop:

```
         ┌─────────────────────────────────────────────────┐
         ▼                                                 │
  log events ──► stream to Kafka ──► streaming trainer ──► updated sparse tables
                                                           │
                                                           ▼
                                                   HPS (chapter 02)
                                                           │
                                                           ▼
                                                      serving fleet

  hourly / daily:
  logged data ──► training window selection ──► feature backfill check ──► warm-start retrain ──► snapshot
                                                                                                   │
                                                                                                   ▼
                                                                                   release gate (chapter 06)
                                                                                                   │
                                                                                                   ▼
                                                                                             serving flip
```

The streaming path keeps sparse tables fresh. The batch path refreshes dense weights and validates against the gate. The two paths converge in the serving fleet; both are visible in the snapshot manifest.

## Incident shapes the contract catches

Three real-shape incidents the contract is written to prevent:

- **"The pipeline silently dropped feature X for three hours."** Feature-availability drift catches it before downstream quality degrades.
- **"The new model was trained with features that the serving tier doesn't serve."** Backfill-safe deploy's feature-parity check catches it at the canary gate.
- **"The retrain used last week's bad labels (logging had a bug)."** Label drift catches it at training time; training refuses to promote the snapshot until cleared.

All three are routine incidents in untyped, unvalidated continuous-training stacks; all three are prevented by the discipline named above.

## What to NOT do

- **Do not treat continuous training as "the pipeline runs itself."** It requires on-call, drift SLOs, rotation jobs, and backfill discipline — more operational surface than batch, not less.
- **Do not deploy a new feature without a backfill plan.** The parity bug is silent and expensive.
- **Do not merge "update to the embedding schema" and "update to the ranker architecture" into one deploy.** Separate the changes so the quality attribution is clean.
- **Do not skip snapshot retention.** A rollback that can only go back one version is a rollback that can only reach as far as the most recent (possibly bad) release.
- **Do not emit drift alerts without explanations.** An alert that fires on seasonality every Monday desensitises the on-call. Explainable drift (seasonality model, known-event suppression) is a prerequisite for actionability.
- **Do not assume Monolith's shape fits every surface.** Streaming sparse updates are high-value when the catalog and user turnover justify them. For a slow-moving surface, nightly batch is enough.

## Summary

- Continuous training is the discipline that keeps a ranker current against catalog, user, and world shift.
- Cadence spans nightly batch → hourly batch → streaming online. Choose by catalog turnover, user drift, and tolerated quality decay.
- **Monolith** is the public reference for the streaming sparse / batch dense split — a useful shape even when a team stays with batch.
- **Snapshots** are the unit of rollback — immutable, manifest-ed, retained for the rollback window.
- **Feature drift** is monitored on four axes — univariate, multivariate, label, availability — with alerts into the on-call.
- **Embedding rotation / reset** keeps the sparse tables healthy against stale rows, abuse rows, and hash collisions.
- **The backfill-safe deploy contract** is three steps: declare feature changes, pin them in training, verify at serving — enforced at the canary gate.

Chapter 06 picks up the release pipeline: the registry, the staged rollout, the shadow deploy, the canary, and the automated rollback that wraps every snapshot flip.
