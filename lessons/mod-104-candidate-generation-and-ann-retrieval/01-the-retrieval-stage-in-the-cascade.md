# The Retrieval Stage in the Cascade

## Motivation

The mod-101 cascade is `events → feature store → retrieval → coarse rank → fine rank → rerank → policy`. This module owns the *retrieval* box — the stage whose job is to reduce a catalog of millions-to-billions of items to a few hundred *candidates* for the downstream rankers to score. Everything else in the cascade is a function on this candidate set. If retrieval misses a relevant item, no ranker in the world will recover it.

A level-40 Recommendation Systems Engineer owns the retrieval **stack**, not a single retriever. In production that stack is almost always plural — one or more dense (two-tower / graph) retrievers, one or more lexical / token retrievers, a handful of rule-based "always include" lists, and the fan-in that composes them. Covington et al. called this the *candidate generation* stage (Covington, Adams & Sargin, *Deep Neural Networks for YouTube Recommendations*, RecSys 2016); Huang et al. called it *embedding-based retrieval* (Huang et al., *Embedding-based Retrieval in Facebook Search*, KDD 2020). Both papers are about the same design decision at different companies.

This chapter names the retrieval-stage contract — inputs, outputs, cost model, latency budget — before any of the later chapters go deep on specific retrievers or ANN libraries.

## The candidate-generation contract

The retrieval stage is a function:

```
retrieve(request, feature_snapshot) -> List[CandidateItem]
                                       |candidates| ∈ [hundreds, low thousands]
```

Four invariants hold at every production deployment:

1. **Size budget.** The downstream coarse-ranker has a scoring budget that is roughly linear in `|candidates|`. A typical consumer surface targets a retrieval output of **500–2,000 candidates per request** before de-duplication and policy filtering. YouTube's RecSys 2016 paper reports hundreds of candidates fanned out from multiple retrievers; Pinterest reports comparable magnitudes in the PinSage paper (Ying et al., KDD 2018).
2. **Latency budget.** Retrieval sits at the front of the request. On a surface with a ~50 ms p99 total budget, retrieval typically gets **5–15 ms p99 end-to-end** — including feature reads (user embedding from the online store), ANN lookup, lexical fan-out, and fan-in dedup. The exact split with coarse and fine rank is a design decision; retrieval is almost always the tightest single stage.
3. **Coverage, not just precision.** Retrieval's job is **recall** — ensure the ranker *has* the relevant items, not *put them at the top*. A retriever with 90 % recall@500 at the cost of 60 % of candidates being irrelevant is a better retriever than a 70 % recall@500 retriever with 90 % relevance per candidate. The downstream ranker will re-sort; it cannot fix a missed-candidate problem.
4. **Composition.** The retrieval stage is almost never one model. It is a fan-in of several retrievers, de-duplicated by `item_id`. The composition rule (reciprocal-rank fusion, learned combiner, static weights) is part of the stack standard chapter 09 formalises.

## Why retrieval is a distinct stage

A one-stage ranker — "just run the fine-ranker over the whole catalog" — fails for two reasons:

- **Compute.** A fine-ranker that reads 100 features per candidate and runs through a 10 M-parameter network cannot be invoked 100 M times per request. Even at 100 ns per scored candidate (impossible in practice) 100 M candidates is 10 s of serving latency. The cascade exists *because* evaluating a complex ranker over the whole catalog is intractable.
- **Feature economics.** The fine-ranker's richest features — interaction, long-history, cross-features — are expensive to compute and read per `(user, candidate)` pair. Retrieval's features are cheaper and user-only or item-only. The cascade pattern says: pay the cheap cost on the whole catalog, pay the expensive cost only on the top few hundred.

Covington et al. make this explicit as the *funnel* diagram: candidate generation → ranking. Huang et al. put a dense retriever and a lexical retriever side-by-side as parallel first-stage producers. The pattern is universal.

## The three retriever families

Every retrieval stack a level-40 engineer ships is built from three families:

### Dense (embedding) retrievers

- **Shape.** A user tower produces a `d`-dimensional vector; an item tower produces `d`-dimensional vectors for every catalog item; retrieval is `argmax_i user_vec · item_vec_i` or `top-K` under cosine / inner product via an ANN index.
- **Dominant reference.** Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019 (the two-tower training recipe). Huang et al., *Embedding-based Retrieval in Facebook Search*, KDD 2020 (the production operation). Grbovic & Cheng, *Real-time Personalization using Embeddings for Search Ranking at Airbnb*, KDD 2018 (the skip-gram-flavoured embeddings recipe).
- **What they do well.** Capture semantic similarity — "the user wants comfort-food recipes" matches "chicken-noodle soup" even if the two words never co-occur in the clicked-item list.
- **What they struggle with.** Freshness (a new item needs an embedding before it can be served); long-tail items with few interactions; exact lexical constraints ("items whose title contains the word *gluten-free*").

Chapters 02 and 03 build this family end-to-end. Chapter 08 adds the multi-interest variant.

### Lexical / token retrievers

- **Shape.** BM25 over an inverted index on item text fields; learned-sparse variants (SPLADE, uniCOIL) that score token weights with a neural model while keeping the inverted-index data structure.
- **Dominant reference.** Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, FTIR 2009. Formal, Piwowarski & Clinchant, *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking*, SIGIR 2021.
- **What they do well.** Exact-match constraints, long-tail queries, cold-start items with text, auditability — every token that fired is inspectable.
- **What they struggle with.** Pure-embedding semantic retrieval in the absence of overlapping tokens. On a recommendation surface with no user-issued query, the user-side "query" is implicit (from history) and lexical retrievers degrade faster than dense ones.

This module covers lexical retrievers only where they fan in with a dense retriever (chapter 07). A future `search-engineer` track owns deep lexical IR, BM25 variants, learned-sparse, and classical IR evaluation — chapter 10 names that boundary.

### Graph retrievers

- **Shape.** Learn item (and sometimes user) embeddings by message-passing over a bipartite or tripartite interaction graph. PinSage (Ying et al., KDD 2018) is the canonical web-scale instance; serving still goes through an ANN index at query time, but the embeddings come from a GCN trained with random-walk-sampled neighborhoods rather than from a two-tower.
- **What they do well.** Dense neighbourhood structure — "items co-saved by users who saved this one" — and side-feature propagation across the graph.
- **What they struggle with.** Operational complexity (the graph itself is a substantial piece of infrastructure); low-connectivity cold-start items.

Chapter 06 builds this family and names the regime where it beats a two-tower.

## Side retrievers that never go away

Beyond the three families above, every production retrieval stack has a handful of **rule-based / heuristic** retrievers that sit alongside the ML retrievers:

- **Recent-interaction retrievers.** The last N items the user interacted with, or items by creators the user follows. These are degenerate retrievers — pointer lookups — but they anchor the output set in the user's explicit intent.
- **Trending / popularity retrievers.** Top-K items by 24-hour engagement in the user's locale. The cold-start fallback for brand-new users and the bedrock of the exposure-fairness analysis in mod-112.
- **Editorial / programming retrievers.** Human-curated item lists the business commits to showing — featured playlists, programmed home shelves, compliance-required items. These are not learned and do not compete with the ML retrievers; they are *always-include* lists fanned in at the dedup stage.

A retrieval stack that drops its rule-based retrievers is almost certainly wrong. The learned retrievers are the volume, but the rule retrievers are the floor.

## The dedup-and-fan-in layer

Every retriever emits `(item_id, score, retriever_source)` tuples. The dedup-and-fan-in layer:

1. **De-duplicates by `item_id`.** An item retrieved by both the two-tower and the lexical retriever should appear once; the retriever provenance is preserved for the downstream feature extractor (fine-rank can read "was-this-retrieved-by-tower" as a feature).
2. **Applies policy filters.** Business and compliance rules — out-of-stock, user-blocked creator, age-gated content, geo-restricted titles — are applied *at this boundary*, not earlier (a blocked retriever is wasted compute) and not later (a blocked candidate scored by the fine-ranker is wasted compute). The feature store (mod-103) is where the filter inputs live.
3. **Enforces the candidate budget.** If the fanned-in set exceeds `|candidates|` budget, candidates are truncated by composition rank (reciprocal-rank fusion, learned combiner, or static per-retriever quotas).
4. **Logs provenance for the closed-loop audit.** `request_id` → `retriever_source → item_id` is logged for the mod-110 online-eval audit and the mod-107 counterfactual evaluation.

The fan-in composition options — reciprocal-rank fusion (Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009) and learned combiners — are covered in chapter 07.

## The retrieval cost model

A level-40 engineer reasons about retrieval cost along four axes. The stack standard (chapter 09) commits to a position on each.

| Axis | What it is | Typical knob |
|---|---|---|
| **Recall vs latency** | Higher recall@K from a larger ANN search (nprobe, efSearch) vs lower latency | ANN search-time parameter sweep (chapter 05) |
| **Recall vs memory** | More precise quantisation (flat, HNSW) vs compressed (IVFPQ, ScaNN) | Index family + quantisation bits (chapter 04) |
| **Recall vs update cost** | A fresh index that includes items published this hour vs a cheaper daily rebuild | Freshness strategy — streaming insert vs replay-and-reindex (chapter 05) |
| **Coverage vs precision** | A retriever that returns more candidates but with lower per-candidate relevance vs the inverse | Composition weights and quotas (chapter 07) |

Every one of these is a trade-off the ranker owner must *choose*. The retrieval stack standard names the choice for each surface the team owns.

## The retrieval metrics vocabulary

Four metrics are load-bearing for retrieval evaluation. Mod-110 formalises the experimentation, but this chapter names the language:

- **Recall@K.** Fraction of the ground-truth relevant items that appear in the top-K candidates. The primary retrieval objective.
- **Coverage.** Fraction of the catalog (or of each long-tail bucket) that *ever* appears in retrieved sets across a sample of requests. Low catalog coverage is the exposure-fairness failure mode mod-112 formalises.
- **Latency p95 / p99.** End-to-end retrieval latency including feature read, ANN lookup, dedup. Named in milliseconds.
- **Recall-at-the-ranker-boundary.** The fraction of items the downstream ranker *could have promoted* that were present in retrieval. This is the metric the retrieval team actually optimises; recall@K against logged positives is a proxy.

Chapter 05's ANN sweep is a recall@K-vs-latency plot. The stack standard pins the operating point.

## How this module lives inside the broader cascade

```
          mod-103 features
                │
                ▼
        ┌───────────────────────────────────┐
        │ this module — retrieval stack      │
        │                                    │
        │   two-tower retriever (ch 02–03)   │
        │   ANN index (ch 04–05)             │─┐
        │   graph retriever (ch 06)          │ │
        │   hybrid lex+sem (ch 07)           │ │  candidates
        │   multi-interest (ch 08)           │ │  (hundreds → 2k)
        │   fan-in + dedup                   │ │
        └───────────────────────────────────┘ │
                                              ▼
                                  mod-105 coarse + fine rank
                                              │
                                              ▼
                                  mod-107 learning-to-rank
                                              │
                                              ▼
                                  mod-110 online eval
```

Every downstream module reads the *output* of this stage. Every input to this stage (user embeddings, item embeddings, item text, interaction history) is one of mod-103's feature-hierarchy rows.

## Summary

- Retrieval reduces a catalog of millions to billions of items to a candidate set of hundreds to low thousands at a p99 latency of 5–15 ms. The downstream ranker is a function on this set; retrieval cannot be fixed by a better ranker.
- Three retriever families are load-bearing — **dense** (two-tower, chapters 02–03; multi-interest, chapter 08), **lexical / token** (BM25 / learned-sparse, surfaced via the hybrid stack in chapter 07), and **graph** (PinSage, chapter 06) — plus a handful of rule-based side retrievers that never go away.
- The retrieval **stack** is a fan-in of multiple retrievers with a dedup-and-fan-in layer that enforces the candidate budget and policy filters. Composition rules — RRF, learned combiners — are covered in chapter 07.
- Retrieval trade-offs live on four axes: recall vs latency, recall vs memory, recall vs update cost, coverage vs precision. The retrieval stack standard (chapter 09) commits to a position on each for every surface the team owns.
- Retrieval's primary metric is **recall@K**, operationalised as recall-at-the-ranker-boundary. Chapter 05 formalises the sweep; mod-110 formalises the online experiment.
