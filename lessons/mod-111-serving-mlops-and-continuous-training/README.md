# mod-111-serving-mlops-and-continuous-training: Serving at Scale, MLOps for Recsys, and Continuous Training

**Estimated effort:** 16 hours

This module is where a level-40 Recommendation Systems Engineer authors the serving + MLOps + continuous-training layer of the mod-101 cascade — the layer that turns a trained ranker, a trained retriever, and a trained reranker into a system that actually serves a 10–50 ms P99 budget, continuously retrains against drift, and rolls bad releases back automatically. The module opens with the **latency budget** (chapter 01) that every downstream decision is measured against, walks through **embedding-table sharding with TorchRec and HugeCTR HPS** (chapter 02), the **ANN serving layer at billion-item scale** (chapter 03), the **inference-server landscape** — Triton, TorchServe, TF-Serving, ONNX Runtime, `torch.export` + AOTInductor — with batch-aware latency and GPU + CPU co-serving (chapter 04), the **continuous-training + backfill-safe-deploy contract** anchored on ByteDance Monolith (chapter 05), the **release-gate + canary + shadow + rollback pipeline** anchored on MLflow / W&B (chapter 06), the **MLPerf DLRM cross-vendor benchmark** (chapter 07), and closes with the **peer-track boundaries** to `ai-infra-performance-learning`, `ai-infra-mlops-learning`, and `ai-infra-ml-platform-learning` (chapter 08).

Chapters 01 and 08 are the two "authoring" artefacts the engineer produces at this level: the budget document that frames every serving decision, and the three peer-contract statements that pin the handoffs around the serving stack.

## Learning objectives

- Engineer low-latency serving (10-50 ms P99) for a multi-stage recsys — feature-fetch + candidate generation ANN + ranker inference + reranker — with embedding-table sharding (TorchRec), hierarchical parameter servers (NVIDIA Merlin HugeCTR HPS), and warm-start reload.
- Deploy ANN retrievers at billion-item scale — Vespa, FAISS GPU + sharded CPU, ScaNN, HNSW — with reasoned trade-offs between latency / recall / memory / update-cost.
- Deploy model inference — Triton Inference Server, TorchServe, TF-Serving, ONNX Runtime, `torch.export` + AOTInductor — with batch-aware latency budgets and GPU + CPU co-serving.
- Author the continuous-training + hot-feature-backfill contract — incremental training cadence, snapshot discipline, feature-drift monitors, embedding-rotation / reset discipline, backfill-safe deploy — and reason about ByteDance Monolith's online learning as a reference shape.
- Engineer the release-gate + canary + rollback pipeline — model + feature registry (MLflow / W&B), staged rollout, shadow deploy, backfill-aware canary, automated rollback on SLO / metric breach.
- Benchmark against MLPerf DLRM (training + inference) as the cross-vendor comparator.
- Cite the boundary to `ai-infra-performance-learning` (peer, level 30) on deep kernel / fused-op depth; to `ai-infra-mlops-learning` (peer, level 25) on release-pipeline implementation; to `ai-infra-ml-platform-learning` (peer, level 30) on the self-service platform.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Latency Budget for a Recsys Surface](01-the-latency-budget-for-a-recsys-surface.md) | Serving-side P99, worked budget for 50 ms (and 10 ms, 100 ms variants), critical-path vs serialised sum, tail-of-tails under fan-out, instrumentation plan. |
| 02 | [Embedding Tables — TorchRec Sharding, HugeCTR HPS, Warm-Start Reload](02-embedding-tables-torchrec-and-hps.md) | Why sparse tables are different; TorchRec sharding plans (TableWise / RowWise / ColumnWise / TableRowWise / DataParallel); the all-to-all primitive; HPS's GPU → RAM → KV cache hierarchy; warm-start inheritance across model versions; feature parity on the embedding side. |
| 03 | [ANN Serving at Billion-Item Scale](03-ann-serving-at-billion-scale.md) | What changes from 100 M to 1 B; Vespa as the search-platform shape; FAISS GPU + sharded CPU; ScaNN; partitioned HNSW; the gatherer tier; freshness patterns at shard scale; monitoring per shard; a decision rubric. |
| 04 | [Inference Servers — Triton, TorchServe, TF-Serving, ONNX Runtime, torch.export + AOTInductor](04-inference-servers-triton-torchserve-tfserving.md) | What an inference server does; Triton primitives (model repo, dynamic batching, instance groups, ensembles); when to pick TorchServe or TF-Serving; ONNX Runtime; torch.export + AOTInductor; dynamic-batching tuning; GPU + CPU co-serving; warm-up and cold-start. |
| 05 | [Continuous Training and the Backfill-Safe Deploy Contract](05-continuous-training-and-backfill-safe-deploy.md) | Why retrain continuously; nightly / hourly / streaming cadence; ByteDance Monolith's online-learning shape; snapshot discipline; feature-drift monitoring (univariate, multivariate, label, availability); embedding rotation + reset; the backfill-safe deploy contract. |
| 06 | [Release Gates, Canary, Shadow Deploy, and Rollback](06-release-gates-canary-shadow-and-rollback.md) | The pipeline end-to-end; MLflow / W&B registry; offline validation; shadow deploy; canary (routing by user, backfill-aware); ramp; automated rollback with drill discipline; the quality-signal flywheel. |
| 07 | [Benchmarking Against MLPerf DLRM](07-benchmarking-against-mlperf-dlrm.md) | What MLPerf Training and MLPerf Inference measure for DLRM; closed vs open divisions; using MLPerf for procurement and cadence decisions; what MLPerf does and does not cover; interpreting cross-vendor results. |
| 08 | [Boundaries — to `ai-infra-performance`, `ai-infra-mlops`, `ai-infra-ml-platform`](08-boundaries-to-performance-mlops-ml-platform.md) | Three peer contracts specialised from mod-101 chapter 04: kernel / compiler / hardware primitives; generic CI/CD + registry + orchestrator; self-service serving platform. What recsys produces and consumes at each boundary. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Latency Budget Authoring for a 50 ms Recsys Surface](exercises/exercise-01-latency-budget-authoring-for-a-50ms-recsys-surface.md) | 2 h |
| 02 | [TorchRec Embedding Sharding and Warm-Start Reload](exercises/exercise-02-torchrec-embedding-sharding-and-warm-start-reload.md) | 4 h |
| 03 | [Vespa or FAISS Sharded ANN Serving](exercises/exercise-03-vespa-or-faiss-sharded-ann-serving.md) | 4 h |
| 04 | [Triton Serving with Batch-Aware Latency + ONNX Export](exercises/exercise-04-triton-serving-with-batch-aware-latency-plus-onnx-export.md) | 4 h |
| 05 | [Continuous Training and Backfill-Safe Deploy Recipe](exercises/exercise-05-continuous-training-and-backfill-safe-deploy-recipe.md) | 4 h |

Exercises chain: the budget in 01 is the contract against which 02's sharding, 03's ANN topology, and 04's Triton tuning are measured; 05 composes the release discipline around the artefacts those three produce.

## Structure

- `01-…md` … `08-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — the level-40 role framing and the multi-stage cascade; chapter 02 of mod-101 is the parent of this module's budget framing.
- **mod-103** of this track — feature stores and parity. Chapter 05 and chapter 06 both depend on mod-103's feature-versioning and point-in-time correctness.
- **mod-104** of this track — ANN retrieval. mod-104 chapter 05 (operating ANN indices in production) is the sibling to this module's chapter 03 (ANN serving at billion-item scale).
- **mod-105** of this track — ranking models. The ranker whose serving this module optimises is the model mod-105 produces.
- **`ai-infra-performance-learning`** (peer, level 30), **`ai-infra-mlops-learning`** (peer, level 25), and **`ai-infra-ml-platform-learning`** (peer, level 30) — the three boundaries chapter 08 names.

## What comes next

- **mod-110 — Evaluation and online experimentation.** Chapter 06's canary and ramp gates consume mod-110's experiment-sizing and minimum-detectable-effect calculations.
- **mod-112 — Fairness, diversity, and responsible recsys.** Chapter 06's offline validation and canary gates consume mod-112's fairness-slice checks and guardrail metrics.
- **mod-113 — Staff-scope recsys program leadership.** mod-113 composes this module's peer-contract statements across teams and designs the cross-team release and compute-budget policies.
