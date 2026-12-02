# Release Gates, Canary, Shadow Deploy, and Rollback

## Motivation

Chapter 05 produced a snapshot — dense weights, sparse tables, feature-pin manifest, backfill-safe inputs, drift-clean label data. Chapter 03 produced a new ANN index. Chapter 04 produced a compiled serving artefact. Chapter 06 is about the pipeline that turns these artefacts into live production traffic *without* taking the surface down when the artefact is wrong.

The surface is the chapter-01 budget plus the chapter-05 continuous-training quality signal. The release pipeline is the discipline that lets a new model propose a new operating point for the surface, measures the proposal against gates, and either promotes or rolls back automatically.

Four things the level-40 engineer owns here:

- A **model + feature registry** (MLflow or Weights & Biases or a custom equivalent) that holds every candidate snapshot, its lineage, and its training metadata.
- A **staged rollout** (shadow → canary → ramp → full) where every stage has a gate the artefact must pass.
- A **backfill-aware canary** that lets the new model see complete feature history, not just the last hour's.
- An **automated rollback** triggered on SLO or quality-metric breach — recovery is seconds to minutes, not the on-call engineer's attention.

## The release pipeline, end-to-end

```
new training run
      │
      ▼
produce candidate snapshot ───► registry (MLflow / W&B)
      │
      ▼
offline validation gate ───► reject or continue
      │
      ▼
shadow deploy
      │   (production traffic, candidate scores logged, not served)
      ▼
shadow gate ───► reject or continue
      │
      ▼
canary deploy (e.g. 1 % of traffic)
      │
      ▼
canary gate ───► rollback or ramp
      │
      ▼
ramp (5 %, 25 %, 50 %, 100 %)
      │   each step has the same gate
      ▼
full promotion

at every stage, SLO breach ──► automated rollback
```

Each gate has three outcomes: pass (continue), hold (require human attention), roll back (restore the prior snapshot). Pass-through is automated; hold is a page.

## The model + feature registry

The registry is the system of record for **every** candidate snapshot. It holds:

- **The artefacts.** Dense model binary (ONNX, `.so`, SavedModel, `.pt`). Sparse table URIs (HPS format, chapter 02). ANN index URI (chapter 03). Feature-pin manifest (chapter 05).
- **The lineage.** Which training run produced it. Which code commit. Which data window. Which feature versions.
- **The metrics.** Offline validation scores. Shadow-deploy scores. Canary-stage scores. Online A/B results (fed back from mod-110).
- **The status.** Candidate / shadow / canary / live / rolled-back / retired.

### MLflow — the open-source default

MLflow's model registry is the common open-source choice. Its primitives:

- `MlflowClient.register_model()` creates a *registered model* with a name.
- Each training run's `log_model()` emits a *model version* with its artefacts and tags.
- Stage transitions (`Staging`, `Production`, `Archived`) are explicit, auditable, and permission-controlled.
- The tracking server holds metrics and parameters; the artefact store holds the binaries.

### Weights & Biases — the hosted alternative

W&B's artefact system is the hosted equivalent. Its model registry links a training run to a promoted artefact; its *reports* feature is the organisational durability layer (write-up the release, link the artefact, link the eval).

### What the registry must enforce

Three disciplines, independent of tooling:

- **Every production-serving artefact is in the registry.** A model that was promoted via `scp` and not registered is a silent footgun — it has no lineage, no rollback peer, no quality history.
- **Promotion is a *recorded event*, not an in-place file edit.** Even manual rollbacks go through the registry so the next on-call knows the state of the world.
- **The registry is part of the serving fleet's trust boundary.** The serving replica refuses to load an artefact whose registry status is not `Live` or `Canary`. This prevents the "I SSH'd into one pod and started a different version" failure mode.

## The offline validation gate

The first gate. Operates on the candidate snapshot before any production traffic is involved.

- **Loss / AUC / NDCG on a held-out validation set.** The validation set is the same window used by the previous snapshot — the floor is "at least as good as the current live model."
- **Calibration check.** Predicted probabilities should match empirical rates on the validation set; a model with miscalibrated scores will break downstream reranker / allocator logic.
- **Fairness slice checks.** Validate on per-group slices (mod-112's responsibility; this gate consumes its signals).
- **Artefact integrity.** The ONNX / SavedModel / `.so` loads; the sparse tables parse; the HPS config matches the dense model's expected inputs.
- **Shape / schema compatibility with the serving fleet.** The input tensors declared in the model config match what the feature-fetch tier produces.

The validation-gate is cheap and should be the earliest rejection point. Everything downstream is more expensive.

## Shadow deploy

Shadow is where the candidate runs on **real production traffic** but does **not** serve its predictions. Instead:

- Every production request is also sent to the shadow model.
- The shadow's predictions are logged (not surfaced).
- The shadow's latency is measured.

### What shadow catches that offline validation misses

- **Serving-time distributional mismatch.** The offline validation set is static; shadow sees the live distribution including the latest users, the latest items, and any live bugs in the feature pipeline.
- **Serving-tier integration bugs.** A feature that is `null` at serving but was `nonnull` in training surfaces as a prediction gap between shadow and live.
- **Latency at real batch sizes.** Shadow pays the real batching window; latency numbers from offline are suspect without this measurement.
- **Memory / GPU utilisation under real traffic.** A model whose offline latency looks fine but whose shadow P99 breaks the budget is a model that cannot promote.

### Shadow metrics

- **Prediction agreement.** For each request, compare shadow's top-K to live's top-K (e.g., Jaccard, Kendall tau). A shadow that agrees 99 % is suspect (why deploy it?); a shadow that agrees 20 % is suspect (why does it diverge so much?). The desirable band depends on the kind of change — a backbone rewrite moves agreement considerably, a learning-rate tweak should not.
- **Shadow prediction distribution.** The distribution of shadow's scores vs live's — mean, variance, tail. Large divergence requires investigation.
- **Shadow P99 latency.** Compared against the chapter-01 budget for the ranker line.
- **Shadow memory / GPU footprint.** Compared against the serving replica's capacity.

A shadow that fails any of these is held, not promoted. Shadow duration: typically hours to a day, long enough to see the full diurnal traffic distribution.

## Canary deploy — serving a small fraction of real traffic

Canary is the first stage where the candidate's predictions actually *reach users*. A small, bounded fraction of traffic — 1 %, sometimes 0.1 % for ads-sensitive surfaces — is routed to the candidate; the rest continues on the live model.

### Canary SLO gates

- **Latency.** Canary P99 must be within the chapter-01 budget. A canary that blows the latency budget is rolled back immediately.
- **Error rate.** 5xx / timeout rate must not exceed baseline.
- **Business metrics** (the primary quality signal). Mod-110 defines these — click-through rate, dwell, play-completion, conversion. The canary SLO is "do not regress on the primary metric by more than X %."
- **Guardrails.** Mod-110 defines the guardrail metrics — bounce rate, complaint rate, reports, downstream revenue. A canary that improves the primary metric but regresses a guardrail is rolled back.

### Canary durations and statistical floor

Canary needs enough traffic volume to see a signal above noise. On a high-QPS surface, an hour is often enough; on a low-QPS surface, a day or more. The duration is set by a **minimum-detectable-effect** calculation on the primary metric — mod-110 chapter on experiment sizing.

Anti-pattern: declaring a canary "passed" after 10 minutes on a surface whose primary metric has a 95 % confidence interval of ±5 % at that volume. A false pass propagates a bad model to 100 % before the real signal arrives.

### Routing by user or by request

Two canary routing schemes:

- **User-sticky routing.** A user hashed into the canary bucket stays there for the canary's duration. Clean for A/B semantics; mod-110 default.
- **Request-sampled routing.** Each request is independently routed with probability `canary_fraction`. Simpler; appropriate for latency-only canaries (where the metric is request-level, not user-level).

For quality canaries, user-sticky. For pure latency / integration canaries, request-sampled.

## Backfill-aware canary

The canary sees *the live feature distribution*. If the model was trained with a backfilled feature and the serving feature tier hasn't finished backfilling yet, the canary sees a different feature distribution than training did — a silent parity bug.

The backfill-aware canary gate enforces:

- **Feature-version pin.** Every feature the model consumes is pinned to a feature-store version. The canary refuses to promote if the serving feature tier has not completed the backfill to that version.
- **Backfill-coverage check.** On a sample of canary requests, assert that every pinned feature returns a nonnull, non-default value. Alert on the null rate being different from training expectation.
- **Backfill-window check.** Some features have lag (e.g., a 7-day-trailing feature needs 7 days of backfill); a canary launched on day 2 of a 7-day backfill is a doomed canary.

This is the chapter-05 backfill-safe deploy contract's enforcement layer at release time.

## Ramp — graduated promotion

After the canary passes, the candidate ramps: 5 % → 25 % → 50 % → 100 % (or finer gradations on high-stakes surfaces). Each ramp step is a canary with a larger fraction and a shorter duration. The gates at each step are the same as the canary gate.

### Why ramp

- **Diffuse concentration risk.** A bad model deployed to 100 % at once harms every user. A bad model deployed to 5 % harms 5 % of users for the ramp duration.
- **Catch slow-burn regressions.** Some metrics degrade only at scale (e.g., a change that moves user-perceived latency slightly worse becomes detectable only with enough users to see the diurnal variance).
- **Give capacity time to adjust.** A model whose memory footprint is larger needs time for the serving fleet to autoscale new replicas; a step-function to 100 % trips the autoscaler.

Ramps that skip stages (0 % → 100 %) are release events, not rollouts, and should be treated as such — explicit approval, war-room on-call.

## Automated rollback

The gate's negative-outcome arm. A rollback must be:

- **Automatic on SLO breach.** No on-call-engineer-in-the-loop for the common cases (latency breach, error-rate breach, autoscaler-saturation breach). The on-call is paged *during* the rollback; the rollback does not wait for them to open the laptop.
- **Fast.** Minutes, not hours. The flip is a registry status change + a service-discovery update. The old snapshot is warm (chapter 05 snapshot retention).
- **Complete.** The serving tier flips, the ANN index flips, the HPS tables flip. A partial rollback — ranker rolled back but the ANN index stays on the new version — is a correctness hazard (chapter 02 warm-start principle).
- **Audited.** Every rollback writes to the registry: which snapshot was rolled back, which was restored, which gate fired, which metric breached.

### Rollback triggers

Minimum set:

- **Latency P99 breach** for N consecutive minutes.
- **Error rate breach** for M consecutive minutes.
- **Primary metric regression** exceeding a stop-loss threshold (sized by mod-110's minimum-detectable-effect).
- **Guardrail breach** on bounce / complaint / fairness metrics.
- **Capacity saturation** — the autoscaler cannot provision enough replicas to serve traffic.

The thresholds are negotiated with product owners; the triggers are mechanical.

### The rollback drill

A rollback that is never tested is a rollback that will fail when needed. Every quarter (or on a cadence proportional to release frequency), the team runs a **rollback drill**: deploy a known-bad canary, let the gate catch it, measure the rollback time, inspect the audit log, tune the thresholds. The drill is a scheduled operation, not a response to a real incident.

## The quality-signal flywheel

The release pipeline *produces* quality signals that feed back into the registry:

- Canary and ramp stages are mini-A/B tests whose results update the registered model's metrics.
- Mod-110's long-running experiments update the "online eval" field on the registered model.
- Guardrail breaches and incidents are attributed back to the snapshot and version in the registry.

This flywheel is how a program learns: patterns in which snapshots trigger rollbacks guide the training pipeline's next change. The registry is where the program's institutional memory lives.

## A worked release sequence

A typical nightly-retrain release of a small iteration (new feature added, feature backfilled):

- 02:00 — training job starts on the previous day's data; warm-starts from prior snapshot.
- 05:30 — training completes; offline validation runs.
- 06:00 — offline gate passes; snapshot registered as `Candidate` in MLflow.
- 06:15 — shadow deploy starts; shadow serves no user traffic.
- 06:15–12:00 — shadow runs through morning traffic; agreement metrics, latency, memory all within band.
- 12:00 — shadow gate passes; snapshot registered as `Staging`.
- 12:05 — canary at 1 % user-sticky starts.
- 12:05–16:00 — canary runs; primary metric within noise, no latency breach.
- 16:00 — canary gate passes; ramp to 5 %.
- 17:00 — ramp to 25 %.
- 18:00 — ramp to 50 %.
- 19:00 — ramp to 100 %; snapshot registered as `Live`; prior snapshot registered as `Retired` but retained.

For a high-risk change (new model architecture, new feature family, new embedding schema), the durations stretch and sometimes an additional *holdback* stage runs (a fraction of users held out for the long-horizon evaluation).

## What to NOT do

- **Do not promote without a shadow stage.** Shadow is the cheapest way to catch serving-time integration bugs; skipping it is fiscal irresponsibility.
- **Do not canary without a backfill-coverage check.** Silent parity bugs look like metric noise.
- **Do not set a canary duration shorter than the minimum-detectable-effect calculation.** You will promote noise.
- **Do not route canary traffic by request when the metric is user-level.** User-sticky routing is required for user-level metrics.
- **Do not skip the rollback drill.** Untested rollbacks fail when they are needed.
- **Do not let the registry be the artefact-dump that no one reads.** A registry with no promotion / retirement discipline is a liability.
- **Do not change multiple surfaces in one release.** Isolate the canary to the change under test — co-mingled releases confound attribution.

## Summary

- The release pipeline is the discipline that lets candidate snapshots become live traffic without taking the surface down.
- **Registry** (MLflow / W&B) is the system of record: artefacts, lineage, metrics, status.
- **Offline validation** is the first gate — loss / AUC / calibration / artefact integrity / schema.
- **Shadow deploy** runs the candidate against live traffic without serving; catches serving-time bugs offline cannot.
- **Canary** serves a small fraction of users with latency / error / primary-metric / guardrail gates.
- **Backfill-aware canary** enforces chapter-05's feature-pin and backfill-coverage.
- **Ramp** diffuses risk; each step is a canary at a larger fraction.
- **Automated rollback** fires on SLO or metric breach in minutes; untested rollbacks fail.
- Release outcomes update the registry's quality signals; the flywheel is the program's institutional memory.

Chapter 07 moves to benchmarking: MLPerf DLRM as the cross-vendor comparator for training and inference performance.
