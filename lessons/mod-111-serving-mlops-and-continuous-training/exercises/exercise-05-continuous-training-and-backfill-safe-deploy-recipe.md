# exercise-05: Continuous Training and Backfill-Safe Deploy Recipe

**Estimated effort:** 4 hours

## Objective

Author — and partially implement — the **continuous-training + release-pipeline recipe** for a hypothetical recsys surface. The deliverable is a *design document* plus a *working mock pipeline* that executes the chapter-05 and chapter-06 disciplines end-to-end on a reduced scale: nightly warm-start training, snapshot registry, feature-drift monitor, backfill-aware canary, automated rollback on SLO breach.

The exercise synthesises the second half of the module. It is where chapter 05 (continuous training) and chapter 06 (release gates) become concrete code + runbook rather than prose.

## Prerequisites

- Chapters 05 and 06.
- Chapter 01 (budget framing) and chapter 02 (warm-start mechanics) at least conceptually.
- A Python environment with MLflow (or Weights & Biases) installed.
- A small retraining workload — either exercise-02's ranker extended with incremental training, or a scikit-learn + LightGBM stand-in that is easier to iterate on.
- Docker + docker-compose (or a local Kubernetes cluster) for the mock serving tier.

## Problem statement

You own the release pipeline for a ranker on a surface whose SLO is P99 ≤ 50 ms (chapter 01) with a primary quality metric of click-through-rate-at-5 (CTR@5). The ranker retrains nightly, uses a warm-start from the previous snapshot, consumes features from a feature store that occasionally undergoes schema changes, and serves via a model registry + canary rollout stack.

Design, document, and implement a **mock end-to-end pipeline** that executes one full cycle: produce a candidate snapshot, register it, pass it through gates, canary-deploy it, and roll it back on an injected failure.

## Requirements

### Part A — the design document `CT_RECIPE.md` (2–5 pages)

Produce the design document a level-40 engineer hands to the on-call team. It must have:

1. **Training cadence.** Which pieces retrain nightly, which retrain hourly (if any), which stream. Reference Monolith's split (chapter 05) if applicable.
2. **Snapshot manifest schema.** The JSON / protobuf shape of a snapshot — dense weights URI, sparse tables URI, ANN index URI, feature-pin manifest, offline eval metrics, lineage pointer to training run.
3. **Feature-drift monitoring.** Which metrics (univariate, multivariate, label, availability), which thresholds, which alerting pipeline, which runbook on each alert class.
4. **Embedding-rotation policy.** When rows are rotated (staleness), when rows are reset (abuse), when the entire table is rebuilt (hash-collision bloat).
5. **Release stages.** The chapter-06 stages — candidate → shadow → canary → ramp → live — with explicit duration, traffic fraction, and gate conditions for each.
6. **Backfill-safe deploy contract.** The three-step contract (feature-change declaration, model training feature-pin, canary parity check) with the specific failure modes it prevents.
7. **Automated rollback.** The triggers, the thresholds, the rollback mechanism (registry status flip + service-discovery update), the audit log, and the rollback-drill cadence.
8. **Ownership map.** Who is paged for each alert class; who approves a hold-not-rollback decision; who runs the rollback drill.

### Part B — the mock pipeline implementation

Build a working mock end-to-end pipeline. Scale down freely — the point is the *mechanics*, not the compute.

1. **A training step.** A script that takes "yesterday's" (synthetic) data, warm-starts from the previous snapshot, trains, and writes a new snapshot to object storage (or local filesystem).
2. **A registry.** An MLflow server (docker-compose'd locally), with your training script calling `mlflow.log_model` to register the new snapshot with lineage + metrics.
3. **An offline validation gate.** A check that the new snapshot clears a threshold on a held-out eval set. If it does not, the gate blocks promotion.
4. **A mock serving tier.** Two Triton instances (or two FastAPI stand-ins): one serving the current `Live` model, one serving the `Candidate`.
5. **A traffic router.** A simple client that sends N requests per second, routes a fraction to the candidate, logs which routing decision was taken and the "label" (synthetic).
6. **A canary monitor.** A metric emitter + gate that reads the canary's latency + "CTR" and compares to the live model. On SLO or metric breach, the gate flips the registry status back to `Retired` for the candidate and routes 100 % to the live model.
7. **A rollback audit log.** Every state transition writes an audit record — which snapshot, which gate, which metric, which actor.

### Part C — the backfill-safety test

1. Simulate a feature-schema change: feature `foo` migrates from `int8` → `int16`. The training job pins to the new schema; the serving feature store has not yet backfilled.
2. Deploy the new snapshot as a canary. Your backfill-aware canary gate should **detect the parity break** (serving feature `foo` returns `null` or the old range) and **block promotion**.
3. Backfill the serving feature store. Re-run the canary. The gate should now pass.

### Part D — the rollback drill

1. Introduce an "injected bad model" — a snapshot whose eval metrics *pass* the offline gate but whose serving-side predictions degrade CTR by 10 % (easiest: scale the model's output by 0.5; the raw probabilities are fine for offline but the ranking is broken).
2. Deploy to canary. Your pipeline should automatically roll back within X minutes of canary start.
3. Measure the rollback wall-clock: time from canary-start to live-100 %-on-prior-snapshot.
4. Inspect the audit log for the rollback event.

### Part E — the write-up addendum to `CT_RECIPE.md`

Append to the design document:

- The Part B mock-pipeline's architecture diagram.
- The Part C test result — which parity break was caught, how.
- The Part D rollback drill result — wall-clock time, audit log entry.
- The **gaps** — what your mock does not cover that a real production system would (horizontal scaling, real feature-store, real HPS, real quota enforcement, cross-region traffic routing).

## Starter guidance

- Keep the "model" simple. A logistic-regression-plus-embedding or a 2-layer MLP is enough. Training must fit in minutes so the pipeline cycles fast.
- The "feature store" can be a single Parquet file; the "backfill" can be a column-rename script. The point is demonstrating the *gate*, not building a real feature store.
- MLflow's `transition_model_version_stage` is the `Candidate → Live → Retired` primitive.
- Use `docker-compose` to orchestrate: MLflow server, two serving containers, the client. Everything else can run on the host.
- For the automated rollback, a Python script that polls Prometheus metrics (or your own SQLite-logged metrics) and calls MLflow's state-transition API is sufficient.
- Keep the training-data and features *synthetic* — the quality of the model is not the objective; the mechanics of the pipeline are.

## Acceptance criteria

- Part A's `CT_RECIPE.md` is a defensible document — a reviewer could sign off on the design as if it were a real surface.
- Part B's mock pipeline runs end-to-end on a single-node docker-compose cluster via `make pipeline`.
- Part C's parity-break detection is demonstrated with a test — the canary gate blocks promotion when the serving feature store is stale.
- Part D's rollback drill measures a wall-clock rollback time and shows an audit log entry naming the triggering metric.
- The mock registry's state transitions are auditable via MLflow's UI.
- The addendum names the gaps between the mock and a real production system.

## Stretch goals

- **Streaming sparse updates.** Add a Kafka container; a training worker that consumes the stream and updates an HPS-adjacent key-value store; a serving-side hot-reload of the updated embeddings. This is Monolith-shape in miniature.
- **Prometheus + Grafana wiring.** Scrape metrics from the serving containers; show a dashboard with CTR, latency, gate state, and rollback events.
- **Multi-feature-drift.** Add PSI and KL divergence calculations on a per-feature basis; demonstrate an alert firing for an injected drift.
- **Shadow stage.** Add a dedicated shadow stage before canary — the candidate receives requests but its predictions are logged, not served. Measure prediction-agreement between candidate and live.
- **Feature registry.** Instead of MLflow for models only, add Feast (or a custom lightweight service) as the feature registry; pin features by version in the snapshot manifest; demonstrate the pin's effect at canary time.
- **Multi-region.** Simulate two regions with staggered rollouts. The second region waits for the first region's canary to pass; demonstrate that a rollback in region A pauses region B's deploy.
- **Policy as code.** Encode the gate conditions in OPA / Rego or a Python policy file; demonstrate changing a gate threshold requires a PR review.
