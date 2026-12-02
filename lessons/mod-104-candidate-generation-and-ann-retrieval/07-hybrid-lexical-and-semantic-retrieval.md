# Hybrid Lexical + Semantic Retrieval

## Motivation

Chapter 01 named three retriever families (dense, lexical, graph) and said the production retrieval stack is almost always a *fan-in* of several. Chapters 02–06 built the dense and graph families. This chapter covers:

- Why you still want a **lexical** retriever alongside the dense retriever, on nearly every surface.
- The **vector-database / search-engine platforms** that host both — Vespa, Elasticsearch / OpenSearch kNN, Qdrant, Milvus, Weaviate — and the relevant trade-offs.
- The **fan-in composition rules**: reciprocal-rank fusion (RRF), weighted-sum combiners, and learned combiners; how to pick between them.

The subject of this chapter is the *stack*, not any one retriever. The level-40 engineer's authored artefact is the stack standard (chapter 09) that pins the choices here.

## Why keep a lexical retriever

The dense retriever's superpower is semantic similarity — "the user wants comfort food" matches "chicken-noodle soup" without any word overlap. Its weakness is also semantic similarity — the vector can drift away from literal user intent in ways the model's training set did not anticipate.

A lexical / token-based retriever (BM25 on an inverted index; or learned-sparse SPLADE / uniCOIL variants) complements the dense retriever on four axes:

- **Exact-match constraints.** The user searches *"iPhone 15 Pro Max 256 GB blue"* and the dense retriever returns the close-but-wrong "iPhone 15 Pro". The lexical retriever returns the literal match. For catalogs where exact SKU / title matching matters (e-commerce, legal document search, finance), lexical is irreplaceable.
- **Long-tail queries.** Dense models trained on common queries drift on rare terms; the BM25 inverted index handles any token in the index regardless of training-distribution rarity. Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, FTIR 2009, remains the definitive reference.
- **Cold-start items with text.** A dense retriever needs an item embedding to be useful; the embedding requires the item to be encoded through the item-tower (and often re-trained if the item is genuinely novel). A lexical retriever indexes text at ingest time — it is useful the moment the item has text.
- **Auditability.** Every lexical match is explainable by the specific tokens that fired. For regulated domains (finance, legal, medical) this is sometimes a hard requirement.

The industry consensus has converged on **hybrid retrieval** — run both, fan in. Chen et al., *Vector Search with Lexical: A Look at Hybrid Search*, Elastic engineering 2023; Pinecone, Weaviate, Qdrant, and Vespa engineering blogs all argue the same point. Lin, *The Neural Hype and Comparisons Against Weak Baselines*, SIGIR Forum 2019 is a useful reminder that the dense-only hype is often tempered by well-tuned BM25.

### The lexical option, short

The lexical retriever side of the hybrid stack is BM25 at a minimum. **Learned-sparse** variants — SPLADE (Formal, Piwowarski & Clinchant, *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking*, SIGIR 2021) and uniCOIL / DeepImpact (Mallia, Khattab, Suel, Tonellotto, *Learning Passage Impacts for Inverted Indexes*, SIGIR 2021) — score token weights with a neural model while keeping the inverted-index data structure. They tend to close much of the lexical-vs-dense gap on IR benchmarks without giving up BM25's operational properties.

Deep BM25 tuning, learned-sparse training, and classical IR evaluation (nDCG / MAP / MRR on labelled relevance sets) are the depth of a future **`search-engineer`** track. This module names the boundary (chapter 10) and uses lexical retrievers as consumers of that depth — enough BM25 to run the hybrid fan-in competently, not enough to win a TREC track.

## The platform options

Five platforms recur in production hybrid stacks. They differ in which half of the stack (lexical vs dense) they start from and how deeply they integrate the other.

### Vespa (Yahoo-origin, Apache 2.0)

- **Posture.** Primary target: unified serving of structured data, text, and vectors in one engine. One of the mature hybrid stacks from its origin as Yahoo's search-and-ads platform.
- **Lexical.** Full BM25 on inverted indexes; weakAND / weakOR / nativeRank for the usual text-matching tricks.
- **Vector.** HNSW native; angular (cosine), euclidean, dot-product metrics; `nearestNeighbor` operator usable alongside BM25 in the same ranking expression.
- **Ranking.** Ranking expressions that combine BM25, dot-product, and learned ranker scores in a single query. Multi-phase ranking (first-phase low-cost, second-phase expensive) is a first-class feature.
- **Operational.** High-cell-count node types, tenant model, strong query-level cost control. One of the few platforms that scales to billions of docs with sub-10 ms p99.
- **When to pick.** When the surface requires *both* lexical and dense retrieval at low latency and you are willing to adopt a full engine (not just a library).

### Elasticsearch / OpenSearch with kNN

- **Posture.** Primary origin: BM25 inverted index at scale. Dense kNN added in later versions. Lucene-backed.
- **Lexical.** Industry-standard BM25 via Lucene, with the full query DSL, aggregations, filter contexts, and relevance tuning pipeline.
- **Vector.** `knn` query (Elasticsearch 8.x+, OpenSearch 2.x+). Underlying implementation is HNSW (via Lucene's `KnnVectorField`). Can combine `knn` with a filter clause in the same query.
- **Ranking.** Hybrid queries via `query`/`knn` combination with a weighted-sum score, or via RRF (Reciprocal Rank Fusion as a first-class operator in Elasticsearch 8.8+ and OpenSearch 2.11+).
- **Operational.** Mature Kubernetes operators, mature log-aggregation and observability, mature capacity-planning tooling.
- **When to pick.** When the organisation already runs Elasticsearch / OpenSearch for search or logging. The marginal cost of adding dense retrieval alongside the existing BM25 index is low.

### Qdrant

- **Posture.** Rust-written vector database; payload filtering and sparse-vector support added in 2023+.
- **Lexical.** Sparse vectors (BM25-encoded or SPLADE-encoded) as a first-class vector type; can run hybrid search via multiple vector fields on the same point.
- **Vector.** HNSW with per-vector quantisation options (scalar, binary). Payload filtering with pre-filter (filter-first) or post-filter semantics; Qdrant's pre-filter during HNSW descent is a differentiator.
- **Ranking.** Query-time RRF via the `Query` API combining dense and sparse vector queries; bespoke composition supported.
- **Operational.** Single-binary deployment story, cloud offering, Kubernetes operator.
- **When to pick.** When you want a focused vector DB with first-class sparse-vector hybrid without the full search-engine surface area.

### Milvus (Zilliz, Apache 2.0)

- **Posture.** Open-source vector database from Zilliz; one of the largest-scale OSS vector DBs by deployed-corpus size.
- **Vector.** Multiple index families (IVF_FLAT, IVF_PQ, HNSW, DISKANN, GPU variants); segment-based storage with tiered compute.
- **Lexical.** Sparse-vector support (BM25 / SPLADE encodings) added in Milvus 2.4+; hybrid queries via WeightedRanker or RRFRanker.
- **Ranking.** Native RRF and weighted-sum rankers; attribute filters composable with vector queries.
- **Operational.** Kubernetes-native; strong story on separation of compute and storage (Milvus distributed mode).
- **When to pick.** When corpora are in the hundreds-of-millions-to-billions range, you want a scale-first OSS vector DB, and sparse + dense hybrid is table-stakes.

### Weaviate

- **Posture.** Open-source vector DB with a schema-first data model and GraphQL-style queries.
- **Vector.** HNSW + product quantisation; cross-tenant isolation; multiple vector-space support per class.
- **Lexical.** BM25 built-in; hybrid search via `hybrid` query with alpha weighting between BM25 and dense (or RRF).
- **Ranking.** `alpha`-weighted combination, with optional query-level reranker modules (e.g., cross-encoder reranker as an additional stage).
- **Operational.** First-class support for embedding modules (text2vec-* that hosts the encoder inside Weaviate); mature multi-tenancy.
- **When to pick.** When the team wants a schema-driven vector DB with managed encoders inline, and operates below the billion-vector scale.

### Managed / cloud comparators

Pinecone, Vertex AI Matching Engine, AWS OpenSearch Managed (and newer Bedrock Knowledge Bases wrapping it), Azure AI Search — each exposes a hybrid-ready API on top of either HNSW / ScaNN / FAISS internals. Operational trade-off is standard managed-service: faster time-to-launch, less control over internals and per-request cost.

### Choice heuristics

- **Already on ELK or OpenSearch?** Use the native `knn` + RRF. The marginal engineering is small.
- **Billion-scale corpus, OSS-first?** Vespa or Milvus.
- **Smaller corpus, vector-DB-first?** Qdrant or Weaviate.
- **Need structured filters + vectors + text ranking in one hop at low latency?** Vespa is purpose-built for this.
- **On Google Cloud and using ScaNN?** Vertex AI Matching Engine (with ScaNN internals) + a separate lexical layer.

The stack standard in chapter 09 names *one* of these as the primary and specifies the failure-mode story (what happens on index outage, how indices are rebuilt, who operates the cluster) as part of the ai-infra-ml-platform contract from mod-103 chapter 09.

## The fan-in composition rules

Given two (or more) retriever outputs — the dense list and the lexical list, each a ranked list of `(item_id, score)` tuples — the fan-in combines them into a single ranked candidate list.

### Weighted-sum combination

```
combined_score(i) = α · dense_score(i) + (1 − α) · lexical_score(i)
```

Simple, but requires **score normalisation**: dense dot-product scores and BM25 scores are on wildly different scales. Common fixes:

- Z-score normalisation per retriever within each query.
- Min-max normalisation.
- Rank-based transformation to `[0, 1]`.

Trade-off: tuning `α` is a per-surface exercise, and the result is unstable across score distributions. Few modern systems use raw weighted-sum without the RRF variant below.

### Reciprocal-rank fusion (RRF)

Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009, is the canonical rank-fusion recipe:

```
RRF_score(i) = Σ_r  1 / (k + rank_r(i))
```

summing over retrievers `r`, with `rank_r(i)` the rank of item `i` in retriever `r`'s output (1-indexed, ∞ if absent), and `k` a tunable constant (the paper suggests `k = 60`). The sum is the item's combined score across retrievers.

Why RRF is the industry default:

- **Score-scale invariant.** Only ranks, not raw scores; no normalisation needed. Dense and BM25 can coexist.
- **Robust.** Works well without per-surface tuning; `k = 60` is a reasonable default.
- **Empirically strong.** Cormack et al. report RRF outperforming Condorcet and individual learning-to-rank methods on the TREC data. Industry blog posts replicate the win in hybrid retrieval.
- **Composable.** Adding a new retriever is adding a term to the sum; no re-tuning.

Both Elasticsearch, OpenSearch, Qdrant, Milvus, and Weaviate implement RRF natively.

### Learned combiners

For well-instrumented teams with enough interaction data, a learned combiner outperforms RRF on the specific surface. The recipe:

- Fix the retriever outputs as fixed features (per-retriever rank, per-retriever score, retriever provenance bit per item).
- Train a small ranker (logistic regression, gradient boosting, or a shallow neural net) on logged interaction outcomes to predict the fine-rank or user click.
- Use the predicted score to re-rank the fan-in.

This is a *small* learning problem — a handful of features per candidate — and sits upstream of the fine-ranker. The pitfall: it's one more model to re-train and monitor. Many surfaces conclude RRF is enough and skip the learned combiner.

### Quota-based composition

A degenerate but production-common pattern: fix a per-retriever *quota* (e.g., 200 from dense, 100 from lexical, 50 from trending, 50 from recent-interactions) and take the top-K from each. Simpler than scoring; effective when the retrievers are known to have disjoint strengths. Useful as a fallback when score-based composition misbehaves.

### Pattern-level: pre- vs post- vs single-pass hybrid

Three implementation patterns, in increasing sophistication:

- **Post-fusion.** Run both retrievers independently; fuse the ranked lists; filter and dedupe. Simplest; works for any platform.
- **Single-pass hybrid in the engine.** Platforms like Vespa and Elasticsearch express the hybrid ranking in one query; the engine scores once over the union of candidates. Lower latency; requires the platform to support it.
- **Pre-filtered dense.** The lexical retriever selects a candidate set; the dense retriever re-ranks only that set. Useful when the lexical hit is strong signal; sacrifices dense coverage. Rare outside search-heavy surfaces.

## Filter-first vs filter-last in the ANN layer

A load-bearing engineering detail for hybrid: when the query carries a filter (`in_stock = true`, `locale = "en_US"`, `price < 50`), does the ANN apply the filter *before* or *after* the vector search?

- **Filter-last (post-filter).** ANN returns top-K; then filter. Fast but may return fewer than K after filtering — "we requested 100 candidates and got 23 in-stock items".
- **Filter-first (pre-filter).** Restrict the ANN search to filter-matching documents. Qdrant's pre-filter during HNSW descent, Milvus's attribute-filter integration, Elasticsearch's `knn` with `filter`. Slower per query but guaranteed to return K filter-matching candidates.
- **Over-fetch then filter.** Compromise: request `top-K × overshoot` from the ANN, then filter, keep top-K. Works when filter selectivity is predictable.

Pre-filter correctness vs post-filter speed is a per-surface choice. Platforms that do *correct* pre-filter in HNSW (Qdrant, Milvus 2.4+, Elasticsearch 8.4+) are preferable where filter selectivity is high.

## Operational realities

- **Index parity across retrievers.** The dense and lexical indices must see the same catalog. A lexical index that includes today's new items but a dense index that doesn't will systematically under-serve new items in the fan-in. The ingestion pipeline is the contract; alert on divergence.
- **Log provenance per item.** Every item in the fan-in should carry `retriever_source` metadata. Downstream feature extractors read it ("was-this-item-retrieved-by-dense" as a feature); the mod-110 audit needs it; the mod-112 fairness analysis needs it.
- **Alert on divergence.** Track the fraction of `top-K` items that appeared in *only* the dense retriever vs *only* the lexical; a sudden collapse of one retriever's contribution is the leading indicator of a broken index.
- **Capacity-plan each half independently.** Dense ANN load and lexical BM25 load have different scaling profiles; don't assume one autoscaler covers both.

## The RAG peer boundary — a short note

The RAG stack pattern from `rag-engineer-learning` — dense + lexical retrieval fanned into an LLM for answer synthesis — is architecturally the same hybrid retrieval. The difference is downstream:

- **Recsys hybrid retrieval** fans candidates into a *ranker* (chapter 01's cascade).
- **RAG hybrid retrieval** fans context chunks into a *generator* (the LLM).

The fan-in mechanics (RRF, weighted-sum, learned combiners), the index operation (chapter 05), and the hybrid stack platforms (Vespa, Elasticsearch, Qdrant, Milvus, Weaviate) are shared. Chapter 10 names this boundary.

## Summary

- The production retrieval stack is almost always **hybrid** — dense (two-tower / graph) + lexical (BM25 / learned-sparse) + a handful of rule-based retrievers — fanned into a single candidate list.
- Keep lexical because dense drifts: exact-match constraints, long-tail queries, cold-start items with text, and auditability.
- Five production-dominant platforms: **Vespa** (unified search engine, hybrid-first), **Elasticsearch / OpenSearch kNN** (BM25-first with native kNN), **Qdrant** (vector-first with sparse-vector hybrid), **Milvus** (scale-first OSS vector DB), **Weaviate** (schema-first vector DB with inline encoders). Managed clouds mirror the choices. Chapter 09's stack standard names one.
- Fan-in composition: **RRF** is the default (rank-only, score-scale invariant, robust); **learned combiners** win on well-instrumented surfaces; **weighted-sum** needs normalisation and is fragile; **quotas** are the fallback floor.
- **Filter-first vs filter-last** in the ANN layer is a per-surface correctness-vs-latency choice; platforms that do correct pre-filter in HNSW are preferable when filters matter.
- Ops disciplines: index parity across retrievers, logged provenance per item, divergence alerting, independent capacity planning.
- Chapter 10 names the `rag-engineer` boundary explicitly.
