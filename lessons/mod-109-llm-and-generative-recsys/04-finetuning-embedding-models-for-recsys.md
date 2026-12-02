# Fine-Tuning an Embedding Model for Semantic Retrieval on a Recsys Corpus

## Motivation

Chapters 01–03 are about putting an LLM *inside* the recsys decision — the generator produces the item (TIGER, HSTU) or the prompt produces the score (P5, TallRec, InstructRec). This chapter and the next are about the shape that is actually shipping at most companies today: the LLM contributes a **content embedding** that enters a classical ranker as one more feature.

Content embeddings have been a feature source since word2vec; the modern story is that *fine-tuning* a good general-purpose text embedding model on your own recsys corpus is now a small, cheap intervention with a surprisingly large payoff on cold-start and long-tail items. The four reference families you should know — Sentence-Transformers, E5, BGE, GTE, Nomic — are all strong starting points. The skill the chapter builds is picking one, fine-tuning it on recsys-flavoured triples, and evaluating it against your actual retrieval or reranking objective.

## Core concept 1: why fine-tune, not just use the stock embedding

A stock embedding from an MTEB-top model (Muennighoff et al., *MTEB: Massive Text Embedding Benchmark*, EACL 2023; [arXiv 2210.07316](https://arxiv.org/abs/2210.07316)) is optimised for *general* semantic similarity — a mix of QA, paraphrase, entailment, classification, and retrieval tasks. It is not optimised for *your* engagement signal. Three typical mismatches:

1. **Catalog vocabulary.** "iPhone 15 Pro Max 256 GB" and "Apple iPhone 15 Pro Max 256GB space black" are the same item in your catalog; the stock model treats them as near-duplicates of each other but also near-duplicates of every other iPhone SKU. You want the model to split by *attributes that your users treat as different*.
2. **Engagement geometry.** Users who clicked on item A then item B have revealed a similarity signal the stock model does not know. That signal is what the ranker is trying to capture; the embedding should learn it too.
3. **Domain vocabulary.** Food delivery (Instacart, DoorDash) talks about "rare cuts", "organic", "lactose-free"; fashion talks about "silhouette", "colourway", "drop"; real estate talks about "cap rate", "SFR". Stock embeddings underweight these domain terms unless the training data happened to include them.

Fine-tuning closes the gap. The cost is small — a single-GPU afternoon on 100K–1M triples — and the payoff shows up as a measurable NDCG or Recall@K bump on the retrieval stage plus a feature that improves the fine ranker when used as a dense feature.

## Core concept 2: the four reference encoder families

You do not need to memorise every leaderboard entry. Know these five by shape and know when to pick which:

| Family | Representative models | Strengths | When to pick |
|---|---|---|---|
| **Sentence-Transformers** (Reimers & Gurevych, EMNLP 2019; [arXiv 1908.10084](https://arxiv.org/abs/1908.10084)) | `all-MiniLM-L6-v2`, `all-mpnet-base-v2` | Tiny, battle-tested, great tooling (`sentence-transformers` library) | Small catalogs; your fine-tuning data is thin; you need a baseline fast |
| **E5** (Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training*, 2022; [arXiv 2212.03533](https://arxiv.org/abs/2212.03533)) | `intfloat/e5-base-v2`, `e5-large-v2`, `multilingual-e5-large` | Strong on asymmetric queries (short query, long document), multilingual variants | Cross-lingual catalogs; search-style retrieval surfaces |
| **BGE** (Xiao et al., *C-Pack: Packed Resources for General Chinese Embeddings*, 2023; [arXiv 2309.07597](https://arxiv.org/abs/2309.07597)) | `BAAI/bge-base-en-v1.5`, `bge-large-en-v1.5`, `bge-m3` | Consistently near the top of MTEB; well-maintained | Strong default starting point for English-dominant catalogs |
| **GTE** (Li et al., *Towards General Text Embeddings with Multi-stage Contrastive Learning*, 2023; [arXiv 2308.03281](https://arxiv.org/abs/2308.03281)) | `Alibaba-NLP/gte-base-en-v1.5`, `gte-large-en-v1.5`, `gte-Qwen2-7B-instruct` | Good at long-document retrieval; recent variants extend context length | Catalog items have long descriptions (listings, reviews-aggregated items) |
| **Nomic Embed** (Nussbaum et al., *Nomic Embed: Training a Reproducible Long Context Text Embeddings*, 2024; [arXiv 2402.01613](https://arxiv.org/abs/2402.01613)) | `nomic-ai/nomic-embed-text-v1`, `v1.5` | Fully open training recipe; long-context (8K+); reproducible | You need auditability of the model and its training data (regulated verticals — mod-112 and project-103) |

All five expose Hugging Face checkpoints, all five can be fine-tuned with a contrastive loss, and all five have published MTEB numbers you can anchor against. Pick by shape (size, context, language, licensing); do not pick by leaderboard position from last week.

## Core concept 3: the fine-tuning recipe that works

The staple recipe is **contrastive learning on recsys-derived positive pairs with in-batch negatives**, plus a modest number of hard negatives. Walk through the recipe:

### Step 1: mine positive pairs

Three sources, usually combined:

- **Co-engagement.** Pairs `(item_A, item_B)` that were both engaged with by the same user in the same session or within a short window. Weight by signal strength (click < dwell < purchase < repeat).
- **Query → engaged item.** For search-driven surfaces, `(query_text, engaged_item_text)` pairs. This is the direct query-to-item mapping that modern retrieval encoders reward.
- **Taxonomy / editorial.** `(item, canonical_category_description)` or `(item, curated_shelf_description)` pairs. Cheap, available even in cold-start, and a useful regulariser against the long-tail engagement signal.

Deduplicate aggressively. Filter popularity bias by downsampling pairs involving head items.

### Step 2: mine hard negatives

In-batch negatives alone (every other item in the batch is treated as a negative) are strong baselines but tend to be *easy* negatives — random unrelated items. Hard negatives — items that look superficially similar but are not user-equivalent — move the model much faster:

- **Lexical neighbours, non-engagement.** BM25 top-10 that the user did *not* engage with.
- **Current-encoder neighbours.** Use the current fine-tuned checkpoint to retrieve top-K; the ones that are not actual positives are the hardest teachable negatives (self-mining, as in SimCSE / E5 pre-training).
- **Taxonomy-sibling but engagement-distant.** Items in the same category that users treat differently.

A mix of 1–3 hard negatives plus in-batch negatives per positive is the standard shape.

### Step 3: train with a bi-encoder contrastive loss

Use a bi-encoder (query and document encoded independently) rather than a cross-encoder — bi-encoders are what retrieval needs because the item embeddings are precomputed and searched by ANN. Loss choices in common use:

- **InfoNCE / multiple-negatives ranking.** The default for `sentence-transformers`. Simple, strong.
- **Triplet loss with margin.** Works well when hard negatives dominate the batch; margin is a tuning knob worth sweeping.
- **CoSENT / Cosine-similarity regression.** When you have graded labels (dwell seconds, star rating) rather than binary positives, CoSENT lets you preserve the ordering.

LoRA / adapter tuning (chapter 03) is a cheap alternative to full fine-tuning for the larger backbones (E5-large, BGE-large, GTE-large, nomic-embed-v1 at 137M params). A single `A100` or `L4` is plenty.

### Step 4: evaluate against the actual retrieval objective

**Do not report cosine similarity on held-out pairs as the final metric.** Evaluate the encoder as a retrieval component against the stage's objective:

- Rebuild the ANN index with the new embeddings.
- Run the full retrieval evaluation protocol from mod-104 — Recall@100, NDCG@10, MRR@100, head/torso/tail decomposition.
- Report cold-start and tail metrics as first-class numbers, not footnotes. The embedding fine-tune is specifically where you expect to move those.

Exercise 04 asks you to carry one such fine-tune end-to-end on a public dataset, with retrieval metrics and a tail-slice breakdown.

## Core concept 4: the trade-off against stock-embedding simplicity

Fine-tuning is not free. The costs you should name explicitly when you pitch it:

- **Versioning.** Every embedding retrain is an ANN-index rebuild and an online/offline-parity re-validation (mod-103). This is a mod-111 operational cost, not a modelling cost, and it recurs.
- **Freshness.** The fine-tuned encoder is frozen between retrains. New items get their embeddings from the frozen encoder — good if the encoder generalises well, bad if the new items are outside the distribution seen during fine-tuning. A quarterly refresh cadence is the default; deltas on a dedicated tail-slice holdout are the trigger.
- **Attribution.** When retrieval metrics move, you need to know whether it was the new encoder, the new ANN index parameters, or the new catalog. Separate index-rebuild experiments from encoder-change experiments.
- **Drift.** Engagement patterns shift with product changes, promotions, and seasonality. A fine-tuned encoder locked in on last quarter's co-engagement signal can be worse than a stock encoder after a big product change. Monitor for this.

## Core concept 5: boundary with the RAG, NLP, and fine-tuning tracks

Three peers own adjacent craft that you consume and extend here rather than reproduce:

- **`rag-engineer-learning` (peer, level 25).** Dense-retrieval depth for Q&A — semantic chunking, hybrid BM25+dense, retrieval-augmented generation. The *pipeline primitives* (ANN search, query expansion, rerank with a cross-encoder) are the same. The *signal* is different — RAG optimises for answer quality to a query; recsys optimises for engagement with an item. Borrow their techniques; do not borrow their evaluation. Chapter 07 draws the full boundary.
- **`nlp-engineer-learning` (peer, level 30).** Deep NLP depth — tokenisers, long-context attention, retrieval-encoder architecture research. You use their outputs (checkpoints, training recipes); they own the underlying craft.
- **`fine-tuning-engineer-learning` (peer, level 30).** LoRA, QLoRA, DPO, RLHF, instruction-tuning depth. When you need to adapt a large encoder or a decoder LLM beyond basic SFT + contrastive, the deep craft lives there.

You do not need to re-derive dense-retrieval theory from scratch; you need to be fluent enough to adapt it to the engagement objective and defend the choice at a design review.

## Summary

- Fine-tuning a stock embedding model on your recsys corpus is a small, cheap intervention with a measurable retrieval-metrics bump — especially on cold-start and tail items.
- Sentence-Transformers, E5, BGE, GTE, and Nomic Embed are the five reference families to know; pick by shape (size, context length, language, licensing), not by last-week's leaderboard.
- The recipe is contrastive learning on co-engagement / query-item / taxonomy positives with mined hard negatives and a bi-encoder InfoNCE loss; evaluate against the retrieval stage's own metrics, not cosine similarity on held-out pairs.
- Fine-tuning has recurring operational cost — index rebuilds, parity checks, drift monitoring — that you must name when you pitch it.
- Chapter 05 is where this encoder plugs into a classical ranker as a feature, and chapter 07 draws the boundary to the RAG, NLP, and fine-tuning peer tracks.
