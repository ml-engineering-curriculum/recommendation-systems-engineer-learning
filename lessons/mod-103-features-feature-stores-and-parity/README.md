# mod-103-features-feature-stores-and-parity: Feature Engineering, Feature Stores, and Online/Offline Parity at Recsys Scale

**Estimated effort:** 14 hours

This module is where a level-40 Recommendation Systems Engineer learns to build and operate the layer that every downstream module reads from. From the event-log → feature-store path, through batch Spark + NVTabular and streaming Kafka + Flink pipelines, into Feast and its managed comparators, through point-in-time-correct training-set assembly, up to the closed-loop online/offline parity audit — this module names the discipline that makes rankers numerically reliable.

Chapter 09 closes the module by naming the organisational boundary — the feature store is a *product* owned by `ai-infra-ml-platform` (peer, level 30), and the recsys team is both its biggest consumer and one of its two producers. Chapter 02 names the upstream boundary — the event-schema contract this role negotiates with `ai-data-engineer` (peer, level 25).

## Learning objectives

- Design the user / item / context feature hierarchy for a production recsys and reason about static vs. slowly-changing vs. real-time features and their freshness SLAs.
- Build batch feature pipelines on Spark + NVTabular and streaming feature pipelines on Kafka + Flink for the recsys event-log → feature-store path, and author the event-schema contract this role negotiates with `ai-data-engineer-learning` (peer, level 25).
- Operate a feature store — Feast (open-source) as the canonical reference, Tecton / Uber Michelangelo / SageMaker Feature Store / Vertex AI Feature Store as the managed comparators — with point-in-time-correct offline materialisation and low-latency online serving.
- Engineer online/offline parity — reproducible feature definitions, feature-version-aware training sets, training-serving skew detection, feature lineage + ownership, and the closed-loop audit (log-features-served → compare to training-set features).
- Author the feature datasheet (Gebru et al.) for each top-N feature and wire it into the recsys model cards (operationalised in the responsible-recsys module).
- Cite the boundary to `ai-infra-ml-platform-learning` (peer, level 30) — this role authors the recsys-side contract; that peer engineers the feature store as a self-service product.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Recsys Feature Hierarchy and Freshness SLAs](01-feature-hierarchy-and-freshness-slas.md) | Entity (user / item / context / interaction) × freshness class (static / slowly-changing / real-time). Numeric SLAs, degraded-behaviour fallbacks, serving-time latency budget. |
| 02 | [The Event-Schema Contract with `ai-data-engineer`](02-event-schema-contract-with-ai-data-engineer.md) | Event taxonomy, idempotency keys, request-id correlation, watermarking and lateness, invariants, SLOs, versioning, and escalation. |
| 03 | [Batch Feature Pipelines on Spark and NVTabular](03-batch-feature-pipelines-spark-and-nvtabular.md) | Lake table formats (Iceberg / Delta / Hudi), Spark windowed aggregates with smoothing, `as_of` discipline, NVTabular workflow for TorchRec-ready encoding. |
| 04 | [Streaming Feature Pipelines on Kafka and Flink](04-streaming-feature-pipelines-kafka-and-flink.md) | Event-time semantics, keyed state, RocksDB + checkpoints, session windows, Pattern-A dual-write, online-store sinks. |
| 05 | [The Feature Store — Feast and the Managed Comparators](05-feast-and-the-managed-comparators.md) | Entities, feature views, data sources, feature services. Feast end-to-end; Tecton, Michelangelo Palette, SageMaker FS, Vertex AI FS, Databricks FS as comparators. |
| 06 | [Point-in-Time Correctness and Training-Set Assembly](06-point-in-time-correctness-and-training-set-assembly.md) | ASOF semantics, the three leakage modes, backfill policies, training-run manifest, Feast `get_historical_features`. |
| 07 | [Online/Offline Parity and the Closed-Loop Audit](07-online-offline-parity-and-the-closed-loop-audit.md) | Reproducible definitions, feature-version-aware training sets, the served-features log, the audit join, skew taxonomy, incident playbook. |
| 08 | [Feature Datasheets and Recsys Model Cards](08-feature-datasheets-and-recsys-model-cards.md) | Gebru-style feature datasheet template, worked example, wiring to Mitchell model cards, governance interface. |
| 09 | [The Boundary to `ai-infra-ml-platform`](09-boundary-to-ai-infra-ml-platform.md) | Two-layer product model, platform deliverables, recsys reciprocal commitments, negotiation surfaces, escalation ladder. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Feature Hierarchy Authoring for One Surface](exercises/exercise-01-feature-hierarchy-authoring-for-one-surface.md) | 2 h |
| 02 | [Batch Features with Spark and NVTabular](exercises/exercise-02-batch-features-with-spark-and-nvtabular.md) | 2 h |
| 03 | [Streaming Features with Kafka and Flink](exercises/exercise-03-streaming-features-with-kafka-and-flink.md) | 3 h |
| 04 | [Feast Feature Store End-to-End with Point-in-Time Correctness](exercises/exercise-04-feast-feature-store-end-to-end-with-point-in-time-correctness.md) | 3 h |
| 05 | [Online/Offline Parity Audit Tooling](exercises/exercise-05-online-offline-parity-audit-tooling.md) | 2 h |

Exercises 01 → 05 chain: the hierarchy file from 01 drives the feature set built in 02 (batch) and 03 (streaming), both ingested by 04 (Feast + PIT), and audited by 05 (parity). Each exercise pins the invariants the next depends on.

## Structure

- `01-…md` … `09-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — level-40 role framing, the multi-stage cascade, and the eight peer contracts (chapter 04 of mod-101 is the parent of chapters 02 and 09 of this module).
- **mod-102** of this track — classical foundations. Content-feature derivations in chapters 03 and 05 build on the latent-factor and factorization-machine vocabulary.
- **`ai-data-engineer-learning` (peer, level 25)** — event-schema and lake-table engineering fundamentals. This module consumes the peer's output; chapter 02 is the written contract that makes the dependency safe.
- **`ai-infra-ml-platform-learning` (peer, level 30)** — the feature store is a product that peer runs. Chapter 09 is the written boundary.

## What comes next

- **mod-104 — Candidate generation and ANN retrieval.** First consumer of the feature store you built here. User- and item-tower features originate from this module's hierarchy.
- **mod-105 — Deep ranking models and multi-task.** Reads the richest feature slice; the NVTabular encoding from chapter 03 is what TorchRec ingests.
- **mod-106 — Sequential and session recsys.** The sequence features from chapter 04 (and the session-window features in exercise 03's stretch goal) are its raw material.
- **mod-107 — Learning to rank and counterfactual evaluation.** Trains on point-in-time-correct joins (chapter 06) and on served features (chapter 07).
- **mod-110 — Evaluation and online experimentation.** Operationalises the request-id correlation (chapter 02) and the audit logging (chapter 07) for A/B infra.
- **mod-111 — Serving, MLOps, and continuous training.** The release pipeline pins the feature-service version (chapter 05) and reloads the online store from the latest offline materialisation (chapter 03).
- **mod-112 — Fairness, diversity, and responsible recsys.** Operationalises the model card (chapter 08) and consumes the datasheets as the governance interface.
