# Boundaries — to `rag-engineer`, `nlp-engineer`, and a Future `search-engineer`

## Motivation

The retrieval stack this module builds shares infrastructure, techniques, and vocabulary with three peer tracks:

- **`rag-engineer-learning`** (peer, level 25). Dense + lexical retrieval for Q&A — the retrieval half of a Retrieval-Augmented Generation system.
- **`nlp-engineer-learning`** (peer, level 30). Encoder-training depth — tokenisation, pre-training, fine-tuning, distillation.
- **A future `search-engineer` track.** Deep lexical IR / BM25 / learned-sparse / classical IR evaluation (nDCG / MAP / MRR).

Each of these tracks has *some* overlap with this module. The level-40 engineer needs to be able to (a) consume the peer's output, (b) contribute to it where appropriate, and (c) *not* re-invent it. This chapter names the boundaries.

Mod-101 chapter 04 names the eight peer contracts the recsys role interfaces with. This chapter extends that list with three retrieval-specific peers and spells out what each peer owns, what this role owns, and what the contract looks like.

## `rag-engineer-learning` (peer, level 25) — RAG-shaped dense retrieval for Q&A

### What they own

A RAG system is a cascade:

```
user question → retriever → top-K passages → LLM → generated answer
```

The retrieval stage is *architecturally identical* to this module's retrieval — a dense retriever (often a bi-encoder, often with a cross-encoder reranker), a lexical retriever, hybrid fusion. The `rag-engineer` track owns the end-to-end RAG stack: chunking policy, query rewriting, cross-encoder reranking, answer generation, citation / grounding, hallucination mitigation, context-window management.

### What this role contributes

The retrieval infrastructure of a RAG system is *this module*. Specifically:

- **The dense retrieval recipe** (chapters 02–03): bi-encoder, sampled softmax or margin, mixed and hard negatives.
- **The ANN libraries and operation** (chapters 04–05): FAISS, ScaNN, HNSW, Annoy; build / refresh / serve / replay-and-reindex.
- **The hybrid fan-in** (chapter 07): BM25 + dense, RRF, platform choices (Vespa / Elastic / Qdrant / Milvus / Weaviate).
- **The standard** (chapter 09): the written document the RAG team can adopt or adapt.

### Where the boundary is

The *architecture* of retrieval is shared. The *downstream consumer* differs:

| Dimension | This module (recsys retrieval) | RAG retrieval |
|---|---|---|
| Downstream | A multi-stage ranker (coarse → fine → rerank → policy) | An LLM that generates text from the retrieved passages |
| Query | Implicit (user features + context) | Explicit (user's natural-language question) |
| Document | Items / products / content pieces with id-based retrieval | Text passages / chunks |
| Reranking | Learned rankers scoring rich features (mod-105) | Cross-encoder rerankers scoring (question, passage) directly |
| Evaluation | A/B test on engagement metrics; recall@K on logged positives | Grounded-answer eval, hallucination rate, latency, retrieval recall on QA benchmarks |
| Grounding | None — the ranker produces a score, not an answer | Load-bearing — the LLM must cite / attribute |

### What a level-40 engineer should do

- **Recognise when a surface is a RAG surface.** If the output is a generated answer, the surface is RAG and `rag-engineer` owns it. The retrieval stack from this module is a *component* the RAG engineer uses.
- **Hand off, don't duplicate.** If the org is building a Q&A feature, the retrieval stack standard (chapter 09) is a reusable artefact; the chunking policy, prompt design, grounding, and hallucination mitigation are **not** in scope for the recsys engineer.
- **Share the hybrid platform.** Vespa, Elasticsearch, Qdrant, Milvus, and Weaviate all serve both recsys and RAG workloads. The ML-platform peer (mod-103 chapter 09) runs the shared cluster; the two consumers write different index definitions on top.

### Where the boundary blurs

Some LLM-augmented recsys surfaces (mod-109) have RAG-shaped components inside them — e.g., using an LLM to generate a natural-language explanation of why an item was retrieved. Mod-109 covers the generative-recsys boundary; chapter 10 of mod-109 and this chapter are in dialogue.

## `nlp-engineer-learning` (peer, level 30) — encoder training depth

### What they own

The `nlp-engineer` track is responsible for the *text encoder* that produces the item-side text embeddings (titles, descriptions, transcripts) and the *content-embedding* feature that mod-103 chapter 01 names as peer-owned. Their depth covers:

- **Tokenisation.** BPE, WordPiece, SentencePiece. Vocabulary design. Multi-lingual tokeniser choice.
- **Pre-training.** Masked language modelling (BERT), replaced-token-detection (ELECTRA), decoder-only (GPT-family). The LLM-era variants and their trade-offs.
- **Fine-tuning.** Task-specific heads, LoRA / adapters, retrieval fine-tuning (contrastive objectives, MARCO / BEIR / MSMARCO benchmarks).
- **Distillation.** Teacher-student compression (DistilBERT, TinyBERT, MiniLM); the small-but-fast encoders production retrieval runs.
- **Evaluation.** Intrinsic (GLUE, XNLI) and extrinsic (downstream retrieval benchmarks) evaluation.

### What this role contributes

The two-tower item encoder *consumes* the NLP peer's output. Specifically:

- **The content embedding** is produced upstream by the NLP peer. The recsys engineer specifies the feature's shape (dim, cadence, SLA) and reads the embedding at serving time.
- **The item-tower MLP** may further transform the content embedding (project to `d`, combine with other item features, re-normalise). This transformation is the recsys engineer's responsibility.

### Where the boundary is

| Dimension | This module | `nlp-engineer` |
|---|---|---|
| Owns the content embedding model | No | Yes |
| Owns its versioning, pre-training, fine-tuning | No | Yes |
| Owns the down-stream feature contract | Yes — specifies dim, cadence, SLA | No |
| Owns the item-tower transformation | Yes | No |
| Owns the user tower | Yes | No |

### What a level-40 engineer should do

- **Specify the content-embedding contract.** Required dim, freshness SLA, backward-compatibility rules (a version bump of the content encoder triggers a re-encode of every item and a retrieval-model retrain).
- **Don't try to pre-train the encoder.** It's a different discipline with a different compute profile. If the NLP peer is short-staffed, the escalation is up (to the staff-level recsys program lead, mod-113) not sideways (do it yourself).
- **Do fine-tune the item tower.** The item tower's MLP on top of the content embedding is clearly recsys territory — it shapes the embedding for the retrieval task.

### The jointly-trained variant

Some advanced setups fine-tune the content encoder jointly with the retrieval task (end-to-end training through the text encoder and the item tower on retrieval loss). This is a joint design decision between the two peers; it is expensive (compute) and risky (coupling two teams' models). The standard pattern — and what chapter 09 should default to — is a frozen content encoder from the NLP peer with a shallow item-tower transform. Joint training is an optional stretch.

## A future `search-engineer` track — deep lexical IR

### What they own (or will)

Classical information retrieval is a deep discipline with its own four-decade history:

- **BM25 variants.** BM25F for multi-field documents, BM25+ for the saturation bug, BM25-adpt for document-length adaptation.
- **Learned-sparse retrieval.** SPLADE, uniCOIL, DeepImpact, and their training recipes (from the MSMARCO queries corpus).
- **Classical IR evaluation.** TREC-style relevance labelling, nDCG / MAP / MRR / Recall@K on labelled sets; the `trec_eval` tool.
- **Query understanding and rewriting.** Query expansion (RM3, Rocchio), query spelling correction, intent classification, query log mining.
- **Index design for BM25 at scale.** Lucene / Tantivy internals, inverted-index layout, posting-list compression, top-K query optimisation (WAND, BMW, MaxScore).

### Why this track doesn't exist yet in this curriculum

The curriculum is organised around production ML engineering roles. A dedicated "search engineer" track is on the roadmap but not yet authored. In the absence of that track:

- The recsys engineer owns "enough BM25 to run the hybrid fan-in" — chapter 07's depth.
- The RAG engineer owns "enough BM25 to run the hybrid retrieval alongside the LLM".
- Deep BM25 tuning, learned-sparse training recipes, and TREC-evaluation methodology sit on the *next track to be authored*.

### What this role should NOT do

- **Do not try to beat a BM25 baseline with hand-tuned k1 / b.** If BM25 is under-performing, the issue is almost always indexing (tokenisation, field weights, filters) or query construction (quoting, boost), not the k1/b parameters.
- **Do not reimplement an inverted index.** The Lucene (Elasticsearch, OpenSearch) or Tantivy (Qdrant, Vespa) inverted-index libraries are a decade+ ahead of anything a recsys team would build. Use them.
- **Do not take ownership of a TREC-style evaluation.** The evaluation methodology for classical IR has its own literature and workshops. Hand off to the search team when it exists.

### What this role SHOULD do

- **Operate BM25 well in the hybrid.** Correctly configured tokeniser; sensible field weights; correct filter semantics; monitored BM25-only recall@K as a baseline.
- **Keep BM25 honest as a baseline.** Lin's 2019 SIGIR Forum piece (*The Neural Hype and Comparisons Against Weak Baselines*) remains true: a well-tuned BM25 can be competitive with poorly-tuned dense retrievers. The hybrid fan-in should always have BM25 as a check; a dense-only retrieval that beats BM25 on your benchmarks is proof of value.
- **Document the BM25 configuration.** Section 7 of the stack standard pins the lexical retriever's shape.

## The `rag-engineer`, `nlp-engineer`, `search-engineer` triangle

Three peers; each owns a different part of what the recsys retrieval stack *touches*:

```
                 nlp-engineer (L30)
                 owns the text encoder
                         │
                         ▼
              ┌──────────────────────┐
              │  this module —       │
              │  recsys retrieval    │
              │                      │
              │  * two-tower         │
              │  * ANN serving       │
              │  * hybrid fan-in     │
              │  * multi-interest    │
              │  * stack standard    │
              └─────┬───────────┬────┘
                    │           │
                    ▼           ▼
          rag-engineer (L25)   search-engineer (future)
          owns the RAG stack   owns deep lexical IR
          on top of retrieval   and BM25 at scale
```

The level-40 engineer sits in the middle — operating retrieval as a service that the RAG peer consumes and that the (future) search peer provides depth for. The one direction the recsys engineer *produces* for the peers is the ANN + hybrid serving infra and the standard (chapter 09); the two directions the recsys engineer *consumes* from the peers are the text encoder (from NLP) and the BM25 depth (from a future search).

## The ad-hoc "we don't have a peer" pattern

A common reality: the peer track doesn't exist in the organisation. The content-encoder work is done by a data scientist on a different team; the BM25 configuration is done by whoever last set up the search index. The level-40 engineer's job is:

- **Name the missing peer in the stack standard.** Section 2 or section 7 lists "content embedding source: owned by @person; version: v1.2; refresh cadence: quarterly" — not "whatever that person last did".
- **Write the interface contract.** What the recsys team expects from the embedding or the BM25 config, in the same shape as mod-103 chapter 02's event-schema contract: inputs, outputs, SLAs, versioning, escalation.
- **Escalate to the staff-level program.** Mod-113 covers the staff-level program-leadership scope. A persistent missing peer is a staff-level concern.

## Summary

- Three peer tracks share retrieval surface with this module:
  - **`rag-engineer-learning` (L25)** — owns the Q&A RAG stack; this module provides the retrieval infrastructure it stands on.
  - **`nlp-engineer-learning` (L30)** — owns the text encoder; this module consumes the content embedding with an explicit SLA.
  - **A future `search-engineer`** — will own deep lexical IR, BM25 at scale, and classical evaluation; this module operates BM25 well in the hybrid and hands off the depth.
- **Recognise each boundary.** When the output is a generated answer, it's RAG. When the question is the text encoder's quality, it's NLP. When the question is BM25 tuning depth or TREC-style evaluation, it's search.
- **Hand off rather than duplicate.** The recsys engineer should not re-pretrain a text encoder, re-implement an inverted index, or build a RAG grounding pipeline.
- **Consume cleanly.** Each peer's output is referenced by the stack standard (chapter 09) with a version and SLA, mirroring mod-103 chapter 02's contract pattern.
- **Escalate missing peers up to mod-113** — a persistent gap is a staff-level program concern, not a chapter-09 individual contribution.

The retrieval stack sits at the intersection of these three (and future) peers. A level-40 Recommendation Systems Engineer operates that intersection without becoming any of them.
