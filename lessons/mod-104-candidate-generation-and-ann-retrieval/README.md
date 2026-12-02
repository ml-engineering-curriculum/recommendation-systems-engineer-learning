# mod-104-candidate-generation-and-ann-retrieval: Candidate Generation and Approximate Nearest Neighbor Retrieval at Scale

**Estimated effort:** 18 hours

This module is where a level-40 Recommendation Systems Engineer learns to build and operate the **retrieval** stage of the mod-101 cascade — the stage that reduces a catalog of millions-to-billions of items to a candidate set of hundreds-to-thousands for the downstream rankers to score. From the two-tower training recipe (Yi et al. 2019 sampling-bias-corrected sampled-softmax), through the negatives strategies (in-batch, mixed, hard, popularity-corrected), into the ANN library landscape (FAISS, ScaNN, HNSW, Annoy), up through graph retrieval (PinSage) and hybrid lexical+semantic fan-in (Vespa / Elasticsearch / Qdrant / Milvus / Weaviate), closing on the multi-interest variant (MIND, ComiRec), the stack-standard artefact the engineer authors, and the boundaries to the RAG, NLP, and future search-engineer peers — the module names the retrieval discipline.

Chapter 09 is where this module's "author the standard" theme lives: the written retrieval-stack document a level-40 engineer produces for the organisation. Chapter 10 names the peer boundaries explicitly, extending mod-101 chapter 04 with three retrieval-specific peer contracts.

## Learning objectives

- Train a two-tower neural retrieval model (Yi et al. 2019 sampling-bias-corrected two-tower) with in-batch negatives + mixed negatives + popularity correction + sampled-softmax; reproduce the EBR-at-Facebook-Search recipe (Huang et al. KDD 2020) and the Airbnb embeddings (Grbovic & Cheng KDD 2018) recipe.
- Operate ANN indices in production — FAISS (IVFPQ, IVF-Flat, HNSW composites, GPU + CPU), Google ScaNN (anisotropic quantization), HNSW (Malkov & Yashunin), Spotify Annoy — with a reasoned choice between recall / latency / memory / update-cost trade-offs.
- Build graph-based retrieval (Pinterest PinSage) at web-scale and reason when a graph-retriever beats a two-tower.
- Compose hybrid lexical + semantic retrieval with Vespa, Elasticsearch / OpenSearch kNN, Qdrant, Milvus, and Weaviate — and know the reciprocal-rank-fusion / learned-combiner options.
- Engineer multi-interest retrieval + diversity-aware retrieval (ComiRec, MIND) when a single user vector collapses too many intents.
- Author the retrieval-stack standard the organisation adopts — encoder family, loss, negatives strategy, ANN library + index params, freshness strategy, hybrid-lexical fan-in, replay-and-reindex playbook.
- Cite the boundary to `rag-engineer-learning` (peer, level 25) on RAG-shaped dense retrieval for Q&A; to `nlp-engineer-learning` (peer, level 30) on encoder training; to a future `search-engineer` track on deep lexical IR / BM25 / learned-sparse depth.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Retrieval Stage in the Cascade](01-the-retrieval-stage-in-the-cascade.md) | Candidate-generation contract, three retriever families (dense / lexical / graph), rule-based side retrievers, dedup-and-fan-in, cost model axes, retrieval metrics. |
| 02 | [Two-Tower Retrieval and Sampled Softmax](02-two-tower-retrieval-and-sampled-softmax.md) | Two-tower architecture, in-batch sampled softmax, the Yi et al. 2019 sampling-bias correction, tower design, TFRS reference skeleton. |
| 03 | [Negatives Strategy — In-Batch, Mixed, Popularity-Corrected, Hard](03-negatives-strategy-in-batch-mixed-and-popularity-corrected.md) | Mixed negatives (Yi et al. 2019 §4.3), online + offline hard negatives (Facebook EBR 2020), Airbnb's market-aware negatives, consistent correction, loss variants. |
| 04 | [ANN Indices — FAISS, ScaNN, HNSW, Annoy](04-ann-indices-faiss-scann-hnsw-annoy.md) | IVF, PQ, IVFPQ, HNSW graphs, anisotropic quantisation (ScaNN), random projection forests (Annoy); recall/latency/memory/update-cost trade-off axes. |
| 05 | [Operating ANN Indices in Production](05-operating-ann-indices-in-production.md) | Embedding store, built-index artefact + manifest, serving topologies, freshness patterns A/B/C, replay-and-reindex runbook, monitoring, hot-swap, cost. |
| 06 | [Graph-Based Retrieval — PinSage](06-graph-based-retrieval-pinsage.md) | GraphSAGE, PinSage's three engineering ideas (random walks, MapReduce pipeline, hard-negative curriculum), when graph retrieval beats a two-tower, LightGCN caveats. |
| 07 | [Hybrid Lexical and Semantic Retrieval](07-hybrid-lexical-and-semantic-retrieval.md) | BM25 / learned-sparse, platforms (Vespa / Elastic / OpenSearch / Qdrant / Milvus / Weaviate), RRF, weighted-sum, learned combiners, filter-first vs filter-last. |
| 08 | [Multi-Interest and Diversity-Aware Retrieval](08-multi-interest-and-diversity-aware-retrieval.md) | MIND dynamic routing (CIKM 2019), ComiRec self-attentive + diversity knob (KDD 2020), MMR, DPP, where to apply diversity. |
| 09 | [Authoring the Retrieval-Stack Standard](09-authoring-the-retrieval-stack-standard.md) | The ten-section standard the level-40 engineer authors; versioning and hygiene; interfaces to other level-40 standards; one-page summary. |
| 10 | [Boundaries — to `rag-engineer`, `nlp-engineer`, and a Future `search-engineer`](10-boundaries-to-rag-nlp-and-search-engineer.md) | RAG-vs-recsys retrieval, content-encoder peer contract, BM25-depth peer, the "we don't have a peer" pattern. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Two-Tower Retrieval with TFRS and Sampled Softmax](exercises/exercise-01-two-tower-retrieval-with-tfrs-and-sampled-softmax.md) | 3 h |
| 02 | [Negatives-Strategy Ablation — In-Batch vs Mixed vs Popularity-Corrected vs Hard](exercises/exercise-02-negatives-strategy-ablation-in-batch-vs-mixed-vs-popularity-corrected.md) | 3 h |
| 03 | [FAISS / ScaNN / HNSW / Annoy — Recall-vs-Latency Sweep](exercises/exercise-03-faiss-scann-hnsw-annoy-recall-latency-sweep.md) | 3 h |
| 04 | [Vespa or Elasticsearch kNN — Hybrid Lexical + Semantic Retrieval](exercises/exercise-04-vespa-or-elastic-knn-hybrid-retrieval.md) | 3 h |
| 05 | [PinSage-Style Graph Retrieval Demo](exercises/exercise-05-pinsage-style-graph-retrieval-demo.md) | 3 h |

Exercises 01 → 05 chain: the two-tower baseline from 01 drives the ablation in 02 and the ANN sweep in 03; the hybrid stack in 04 consumes the item embeddings; the graph retriever in 05 is a side-by-side comparison against 01.

## Structure

- `01-…md` … `10-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — the level-40 role framing and the multi-stage cascade; chapter 02 of mod-101 is the parent of chapter 01 of this module.
- **mod-102** of this track — classical foundations. The BPR baseline (chapter 04) and the item-KNN baseline (chapter 01) are the floors every retriever in this module must clear.
- **mod-103** of this track — feature stores and parity. The two-tower reads user- and item-side features through the chapter-05 feature-store surface; the embedding store this module runs is the slowly-changing feature from mod-103 chapter 01.
- **`nlp-engineer-learning` (peer, level 30)** — the text encoder used for item-side content embeddings. Chapter 10 names the boundary.

## What comes next

- **mod-105 — Deep ranking models and multi-task.** Consumes the retrieval output; rerankers apply cross-features to the chapter-01 candidate set.
- **mod-106 — Sequential and session recsys.** Extends the user tower's sequence-encoder depth; connects to this module's chapter 08 multi-interest discussion.
- **mod-107 — Learning to rank and counterfactual evaluation.** Trains on logged retrieval outputs; the per-retriever provenance from chapter 07 is its input.
- **mod-108 — Bandits, RL, and exploration.** Exploration happens on top of this module's candidate set; the chapter-01 side retrievers include the bandit-pool.
- **mod-109 — LLM and generative recsys.** Extends the hybrid stack with generative components; the retrieval infra from this module stays underneath.
- **mod-110 — Evaluation and online experimentation.** Experiments on retrieval changes are run under the SLOs chapter 05 and chapter 09 define.
- **mod-111 — Serving, MLOps, and continuous training.** The replay-and-reindex runbook (chapter 05) is the retrieval-side instance of the continuous-training release checklist.
- **mod-112 — Fairness, diversity, and responsible recsys.** Consumes retrieval-provenance logs; mod-112 is the owner of the exposure-fairness analysis.
- **mod-113 — Staff-scope recsys program leadership.** Authors the staff-level composition of the chapter-09 standard across teams.
