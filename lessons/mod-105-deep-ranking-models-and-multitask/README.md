# mod-105-deep-ranking-models-and-multitask: Deep Ranking Model Families and Multi-Task Learning at Production Rigour

**Estimated effort:** 18 hours

This module is where a level-40 Recommendation Systems Engineer learns to build and operate the **ranking** stage of the mod-101 cascade — the stage that scores a candidate set of hundreds-to-thousands of items from mod-104 retrieval and produces the ordered list that goes to re-rank and policy. From the DLRM dense-plus-sparse pattern-template (Naumov et al. 2019), through the feature-interaction family (Wide & Deep, DeepFM, xDeepFM, DCN v2), into multi-task + multi-objective rankers (MMoE, PLE, ESMM), up through embedding-table sharding + collisionless embeddings (TorchRec, HugeCTR, ByteDance Monolith), closing on the public tech-blog deployed-ranker pattern library and the peer boundaries to `training-pipeline-engineer` and `ai-infra-performance` — this module names the deep-ranking discipline.

Chapter 11 is where this module's "read + extract pattern from the industry" theme lives: Airbnb, DoorDash, Instacart, LinkedIn, Spotify each shipped a differently-shaped ranker, and the level-40 engineer learns which shape applies to which surface. Chapter 12 names the two level-25 / level-30 peer boundaries — distributed-training scale-out and deep kernel / fused-embedding optimisation — that the ranker depends on but does not own.

## Learning objectives

- Build and train DLRM (Meta, Naumov et al. 2019) on Criteo-1TB and MLPerf — with TorchRec embedding-table sharding + FBGEMM GPU kernels — and reason about the model's dense-plus-sparse structure as the pattern-template every production ranker follows.
- Build and train DCN v2 (Google, Wang et al. WWW 2021), Wide & Deep (Cheng et al. 2016), DeepFM (Guo et al. 2017), and xDeepFM (Lian et al. 2018) — and reason about the explicit vs. implicit feature-interaction trade-off (CIN vs. cross-net vs. FM).
- Build multi-task + multi-objective rankers — MMoE (Ma et al. KDD 2018), PLE (Tang et al. RecSys 2020, Best Paper), ESMM (Ma et al. SIGIR 2018) — and reason about per-task heads + shared bottom and the negative-transfer regime that drives PLE.
- Engineer embedding-table sharding + hashing + collisionless embeddings — TorchRec on Meta hardware, HugeCTR Hierarchical Parameter Server on NVIDIA, ByteDance Monolith collisionless embedding table — well enough to pick a strategy for a billion-user, trillion-sparse-feature table.
- Read + extract-pattern-from the public tech-blog deployed rankers — Airbnb Applying Deep Learning (Haldar et al. KDD 2019), Airbnb embeddings (Grbovic & Cheng KDD 2018), DoorDash personalization, Instacart personalization, LinkedIn feed ranking, Spotify home ranking — and know which shapes apply to which recsys surface.
- Cite the boundary to `training-pipeline-engineer-learning` (peer, level 25) on distributed-training-platform scale-out and to `ai-infra-performance-learning` (peer, level 30) on deep kernel / fused-embedding optimisation.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Ranking Stage and the DLRM Pattern-Template](01-the-ranking-stage-and-the-dlrm-pattern-template.md) | The ranker contract (candidates in, scores out), ranker-vs-retriever asymmetry, the dense-plus-sparse DLRM shape every production ranker specialises. |
| 02 | [DLRM — Dense-Plus-Sparse Architecture, Criteo, MLPerf](02-dlrm-dense-plus-sparse-architecture-criteo-mlperf.md) | Naumov et al. 2019 formally; bottom + top MLPs; pairwise dot-product interaction; Criteo-1TB; MLPerf DLRM-v1 → DLRM-dcnv2; TorchRec + FBGEMM reference stack. |
| 03 | [Wide & Deep — Memorisation + Generalisation](03-wide-and-deep-memorisation-and-generalisation.md) | Cheng et al. 2016; manually-engineered cross-product wide features + MLP deep tower; joint training; what the paper got right and what later work replaced. |
| 04 | [DeepFM and xDeepFM — FM Meets Deep Networks](04-deepfm-and-xdeepfm-fm-meets-deep-networks.md) | DeepFM (Guo et al. IJCAI 2017) shared-embedding FM + deep; xDeepFM (Lian et al. KDD 2018) Compressed Interaction Network; vector-wise vs bit-wise interactions. |
| 05 | [DCN v2 — Cross Networks and the Explicit/Implicit Trade-off](05-dcn-v2-cross-networks-and-explicit-implicit-trade-off.md) | DCN (Wang et al. ADKDD 2017), DCN v2 (Wang et al. WWW 2021) — stacked and parallel cross + deep, low-rank + MoE variants, taxonomy CIN vs cross-net vs FM. |
| 06 | [Multi-Task Ranking — Shared Bottom, MMoE, and Negative Transfer](06-multi-task-ranking-shared-bottom-mmoe-and-negative-transfer.md) | Shared-bottom baseline (Caruana 1997); MMoE (Ma et al. KDD 2018) mixture-of-experts with task-specific gates; the negative-transfer regime that motivates PLE. |
| 07 | [PLE — Progressive Layered Extraction](07-ple-progressive-layered-extraction.md) | Tang et al. RecSys 2020 Best Paper; shared vs task-specific experts; CGC single-layer and PLE multi-layer; the seesaw phenomenon this architecture breaks. |
| 08 | [ESMM — Entire-Space Multi-Task Learning for CTR × CVR](08-esmm-entire-space-multi-task-learning-for-ctr-cvr.md) | Ma et al. SIGIR 2018; sample selection bias and data sparsity in CVR; CTR × CTCVR training objective; architecture; why this *is* the e-commerce recipe. |
| 09 | [Embedding Tables at Scale — TorchRec Sharding and FBGEMM](09-embedding-tables-at-scale-torchrec-sharding-and-fbgemm.md) | Why embedding tables dominate memory; sharding strategies (table-wise, row-wise, column-wise, data-parallel, table-wise-row-wise); TorchRec planner; FBGEMM kernels. |
| 10 | [Collisionless Embeddings — Monolith and HugeCTR HPS](10-collisionless-embeddings-monolith-and-hugectr-hps.md) | Hash collisions in fixed-size tables; ByteDance Monolith collisionless hash table (Liu et al. 2022); NVIDIA HugeCTR Hierarchical Parameter Server; strategy-picking for a trillion-feature table. |
| 11 | [Patterns from Public Tech-Blog Rankers](11-patterns-from-public-tech-blog-rankers.md) | Airbnb (Haldar et al. KDD 2019, Grbovic & Cheng KDD 2018), DoorDash personalization, Instacart personalization, LinkedIn feed ranking, Spotify home ranking — pattern-extraction. |
| 12 | [Boundaries — `training-pipeline-engineer` and `ai-infra-performance`](12-boundaries-training-pipeline-engineer-and-ai-infra-performance.md) | What the ranker owner owns (model + loss + feature inputs + training config); what the level-25 peer owns (scale-out, failure tolerance); what the level-30 peer owns (kernels, fused embeddings, memory layouts). |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [DLRM Training on Criteo with TorchRec](exercises/exercise-01-dlrm-training-on-criteo-with-torchrec.md) | 3 h |
| 02 | [DCN v2 vs DeepFM vs xDeepFM Ablation](exercises/exercise-02-dcn-v2-vs-deepfm-vs-xdeepfm-ablation.md) | 3 h |
| 03 | [Wide & Deep Reproduction and Critique](exercises/exercise-03-wide-and-deep-reproduction-and-critique.md) | 3 h |
| 04 | [MMoE and PLE Multi-Task Ranking](exercises/exercise-04-mmoe-and-ple-multitask-ranking.md) | 3 h |
| 05 | [ESMM CTR + CVR Joint Model](exercises/exercise-05-esmm-ctr-plus-cvr-joint-model.md) | 3 h |
| 06 | [Embedding Sharding and a Monolith-Style Collisionless Table](exercises/exercise-06-embedding-sharding-and-monolith-style-collisionless-table.md) | 3 h |

Exercises 01 → 06 chain: the DLRM baseline in 01 pins the TorchRec + FBGEMM reference stack, which 02 extends with feature-interaction heads (DCN v2, DeepFM, xDeepFM) and 03 extends with the W&D control; 04 and 05 add multi-task heads on top of the same embedding backbone; 06 replaces the embedding storage layer itself with a sharded + collisionless variant.

## Structure

- `01-…md` … `12-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — level-40 role framing and the multi-stage cascade; chapter 02 of mod-101 is the parent of chapter 01 of this module.
- **mod-102** of this track — classical foundations. The factorisation-machines chapter is the direct ancestor of DeepFM / xDeepFM here, and the logistic-regression / GBM baselines are the floors every ranker in this module must clear.
- **mod-103** of this track — feature stores and parity. Every dense and sparse feature in this module's rankers originates from the mod-103 hierarchy; training-serving skew in this module is the mod-103 chapter-07 incident you avoid.
- **mod-104** of this track — candidate generation. This module ranks what mod-104 retrieves; the candidate-set contract lives at the mod-104 chapter-01 / mod-105 chapter-01 boundary.

## What comes next

- **mod-106 — Sequential and session recsys.** Sequence-encoder user representations plug into the top-MLP of every architecture in this module; mod-106 trains the user-side sequence encoder depth these rankers consume.
- **mod-107 — Learning to rank and counterfactual evaluation.** Pointwise losses in this module (BCE on CTR) give way to pairwise/listwise losses and off-policy evaluation in mod-107; the same embedding backbone is reused.
- **mod-108 — Bandits, RL, and exploration.** Exploration happens on top of this module's ranker; the ranker's logit is the bandit's "exploitation score".
- **mod-109 — LLM and generative recsys.** Generative candidate scorers extend (do not replace) the DLRM-shaped ranker; mod-109 shows when the extension pays and when it doesn't.
- **mod-110 — Evaluation and online experimentation.** A/B tests of this module's rankers are evaluated under mod-110's framework.
- **mod-111 — Serving, MLOps, and continuous training.** The release pipeline operationalises the embedding-sharding + FBGEMM stack from chapter 09 and the collisionless-embedding stack from chapter 10.
- **mod-112 — Fairness, diversity, and responsible recsys.** Consumes the ranker's score distribution; model-card obligations from mod-103 chapter 08 apply here.
- **mod-113 — Staff-scope recsys program leadership.** Composes the per-surface ranker standards across teams.
