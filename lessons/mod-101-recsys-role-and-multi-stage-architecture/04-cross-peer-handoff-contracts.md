# Cross-Peer Hand-off Contracts

## Motivation

A level-40 Recommendation Systems Engineer does not build the pipelines, the training cluster, the MLOps release, the serving kernels, the content features, or the governance evidence. Those live with peers. What you build is the **set of contracts** that lets your stack depend on those peers without surprises at 2 a.m.

A contract is not a wiki page. It is the minimum set of guarantees that lets you *write code against* a peer's output and *be woken up* when they break the agreement. For each peer below, this chapter specifies:

- **What you receive** and in what format.
- **What invariants** must hold for your stack to be correct.
- **What SLOs** the peer commits to and how they are monitored.
- **What the escalation path** is when the contract is violated.

Exercise 03 asks you to author one such contract end-to-end for a real peer at a real company.

## Why the contract has to be written down

Three reasons recur:

1. **Online/offline parity.** A feature computed on streaming data at serve time, and on batch data at train time, has a non-trivial chance of silently diverging. The contract names the parity invariant and the test that enforces it.
2. **Cadence mismatch.** Your pipeline may retrain nightly; the peer may ship upstream pipeline changes weekly. Without a versioning contract, a schema change lands in prod without your training set catching up.
3. **Ownership at 2 a.m.** When an incident lands, the first question is *whose contract broke*. If the contract is not written down, the answer is "whoever is on call" — which is the wrong incentive.

Every contract below lives in a repo your peer and you both own — typically the schema repo, the feature-store repo, or an RFC-style doc in a shared knowledge base.

## The eight peers you contract with

### 1. `ai-data-engineer` — event-schema contract

- **Receive.** Append-only event stream (impressions, clicks, dwell, completes, saves, purchases, abuse reports, etc.) with a versioned schema per event type. Each event carries a user id, item id, context fields, a serve-time timestamp, and a request id that correlates to the serving-time feature snapshot.
- **Invariants.**
  - Schema evolution is backwards-compatible (new optional fields only; types do not change in place; deletions go through a deprecation period).
  - Late-arriving events are either (a) delivered within a bounded window with a `late=true` flag, or (b) dropped and counted in a visible metric.
  - Dedup is at-least-once with an idempotency key; the contract names the key.
  - The stream is causally consistent *per user* (events for user `u` arrive in the order they were served to `u`).
- **SLOs.** Freshness p99 (end-to-end lag from serve to feature-store availability), schema-change notice (days before a change ships), dedup-error rate (fraction of duplicated events that leak through).
- **Escalation.** Any schema-change PR cc's both teams; broken parity on a feature derived from the event log is a P1 for the data-engineering team if the schema violated the contract and a P1 for the recsys team otherwise.
- **Depth.** mod-103.

### 2. `training-pipeline-engineer` — TorchRec cluster contract

- **Receive.** A distributed-training environment capable of running TorchRec with model-parallel embedding tables sharded across hosts. Scheduler, quota, job monitoring, failure-recovery, and artifact-storage integration are peer-owned.
- **Invariants.**
  - A run that succeeds in the cluster produces a deterministically-reproducible artifact given a fixed data slice and seed (within hardware-float tolerance).
  - Embedding-table sharding is addressable — a recsys engineer can say "shard this feature's table across N GPUs" without touching platform code.
  - Checkpoint + resume works across host failure.
  - Resource quota is published and observable.
- **SLOs.** Cluster availability, job-start latency (queue to first batch), mean time between infrastructure-caused failures, checkpoint-write p99.
- **Escalation.** A training-pipeline-caused run failure is on the peer; a code-caused failure is on recsys.
- **Depth.** mod-105 (TorchRec interface), mod-111 (release pipeline integration).

### 3. `ai-infra-performance` — serving-kernel contract

- **Receive.** Optimised kernels for embedding-table lookups, fused embedding+MLP operators, and TensorRT / ONNX / Triton plugin builds for the fine-rank + reranking stages.
- **Invariants.**
  - Kernel output matches the reference PyTorch output within a published numerical-tolerance bound.
  - A kernel upgrade is versioned; the previous version is kept available for shadow / rollback.
  - Kernel-side metrics (p50 / p99 latency, GPU util, memory) are exposed on the serving dashboard.
- **SLOs.** Serving p99 (10–50 ms range on consumer surfaces; surface-specific), correctness-regression rate (fraction of kernel upgrades that fail shadow numerics check).
- **Escalation.** Any p99 regression tied to a kernel upgrade rolls back the kernel, not the model.
- **Depth.** mod-111.

### 4. `ai-infra-mlops` — release-pipeline contract

- **Receive.** A pipeline that promotes a trained artifact from `training-complete` → `offline-eval-passed` → `shadow` → `canary` → `prod`, with rollback automation at each stage.
- **Invariants.**
  - A model cannot skip a stage; the pipeline enforces gates.
  - Each gate has a published metric and threshold; failure is a hard block.
  - Rollback is single-command and tested on every release.
  - The model registry (MLflow / W&B / internal) carries lineage: training data slice, feature-store version, code SHA, offline-eval results, canary-eval results.
- **SLOs.** Rollback latency (time to revert from a decision), promotion-failure rate, release cadence (releases per team per week).
- **Escalation.** Any pipeline-caused incident (gate bypass, failed rollback) is on the peer.
- **Depth.** mod-111.

### 5. `nlp-engineer` + `computer-vision-engineer` — content-feature contract

- **Receive.** Content-side embeddings and extracted attributes — text embeddings on titles / descriptions / transcripts / reviews, image or video embeddings on thumbnails or frames, taxonomy / tag / entity attributes. Both peers are level-30 (NLP) and level-40 (CV) in our ladder; the contract shape is the same.
- **Invariants.**
  - Each embedding has a versioned model id; ranker features are labelled with that id.
  - Embedding-model upgrades do not silently rename or re-dimension features; the contract names a migration procedure (parallel serve, feature-store backfill, side-by-side offline eval, then cutover).
  - The upstream model's offline-eval results on a common, versioned benchmark are shared so the recsys team can predict ranker impact.
- **SLOs.** Backfill latency (days from upstream model release to feature-store availability), embedding-drift monitor (distribution shift vs the previous version), content-coverage (fraction of items with a fresh embedding).
- **Escalation.** A silent re-dimensioning or taxonomy rename is a contract violation and a P1 for the peer.
- **Depth.** mod-103 (feature-store integration), mod-105 (as a ranker feature).

### 6. `fine-tuning-engineer` — LLM-side post-training contract

- **Receive.** Fine-tuned LLMs or embedding models (SFT / PEFT / LoRA / RLHF / DPO) used in generative recsys (mod-109) or as a feature source for the ranker.
- **Invariants.**
  - The post-trained model ships with a model card (Mitchell et al. 2019) documenting training data, intended use, and known failure modes.
  - Deterministic inference mode available for offline eval.
  - A versioned API with a published deprecation window.
- **SLOs.** Inference latency on the serving surface, model-card completeness, time from post-training request to shipped artifact.
- **Escalation.** A post-training change that regresses a ranker feature's offline eval is a joint P2.
- **Depth.** mod-109.

### 7. `ai-risk-engineer` + `ai-privacy-engineer` — governance-evidence contract

- **Receive.** The red-team program and the risk / privacy evidence requirements that the stack must emit to satisfy regulatory, policy, and legal obligations (EU DSA Art. 27 / 38, EU AI Act Annex III, NYC LL 144, COPPA, GDPR Art. 22, CCPA, FCRA where applicable).
- **Invariants.**
  - The recsys stack logs the evidence needed for each applicable regulation — recommender-system transparency parameters (DSA Art. 27), systemic-risk documentation (DSA Art. 38), impact-assessment artefacts (EU AI Act Annex III if in scope), bias audit results (NYC LL 144 if in scope), age-gating + parental-consent plumbing (COPPA if in scope).
  - Data-subject requests (access, deletion, rectification, portability) propagate through the feature store and model lineage.
  - Evidence is reproducible — a given slice can be re-computed on demand from logged data.
- **SLOs.** Evidence latency (time to produce an audit extract), request-to-fulfilment latency for data-subject requests, red-team-finding resolution time.
- **Escalation.** An audit gap is a P1 that pauses releases on the affected surface.
- **Depth.** mod-112.

### 8. Honourable mention — `ai-infra-ml-platform` (feature-platform owner)

Not every org has this as a distinct role from `ai-data-engineer`; where it exists, the contract is the **feature-store contract** — feature definitions, point-in-time correctness, online/offline parity, freshness SLO, backfill tooling, lineage, deprecation procedure. Depth in mod-103.

## Anatomy of a good contract document

A contract document, regardless of peer, fits the following template:

```
# Contract: <this role> ↔ <peer role> — <artifact name>

## Scope
- What is in and out of scope for this contract.

## Interface
- Schema / API / artifact format with versioning rules.

## Invariants
- The must-holds the consumer writes code against.

## SLOs and monitoring
- Numeric SLOs; the dashboards / alerts that enforce them.

## Versioning + deprecation
- How changes are proposed, announced, and rolled out.
- Minimum notice period for breaking changes.

## Escalation
- On-call ownership per failure mode.
- P1 / P2 / P3 criteria.

## Review cadence
- When the contract itself is revisited (typically quarterly).
```

A contract in this shape, pinned in a repo both teams own and reviewed quarterly, is the single most leveraged artefact a level-40 Recommendation Systems Engineer produces.

## Summary

- A hand-off contract is the minimum guarantee set that lets you write code against a peer's output without surprises.
- Each of the eight peers in the recsys supply chain gets a written contract: event schema (`ai-data-engineer`), training cluster (`training-pipeline-engineer`), serving kernels (`ai-infra-performance`), release pipeline (`ai-infra-mlops`), content features (`nlp-engineer` + `computer-vision-engineer`), LLM-side post-training (`fine-tuning-engineer`), governance evidence (`ai-risk-engineer` + `ai-privacy-engineer`), and the feature platform (`ai-infra-ml-platform` where it exists).
- A good contract names scope, interface, invariants, SLOs, versioning / deprecation, escalation, and a review cadence.
- Exercise 03 walks you through authoring one.
