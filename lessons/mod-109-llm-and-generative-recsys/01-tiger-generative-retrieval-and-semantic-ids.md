# TIGER — Generative Retrieval with Semantic-ID Codebooks

## Motivation

The canonical recsys cascade from mod-101 chapter 02 — retrieval → coarse rank → fine rank → rerank — exists because no single model can score a 10⁶–10¹⁰ catalog inside a 100–500 ms request. The ANN-backed two-tower retriever (Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019; mod-104) was the previous "obviously right" default for the retrieval stage.

TIGER (Rajput et al., *Recommender Systems with Generative Retrieval*, NeurIPS 2023; [arXiv 2305.05065](https://arxiv.org/abs/2305.05065)) proposes a different shape: replace the embedding + ANN retriever with a seq2seq transformer that **autoregressively generates the next item's semantic ID** given a user's history. It is the single cleanest "retrieval becomes decoding" paper in the field, and it is the reference every subsequent generative-retrieval system — including the Meta HSTU work in chapter 02 — either builds on or argues against. You should be able to explain, from memory: what a semantic ID is, why the paper replaces random item IDs with them, how decoding produces a ranked candidate list, and the class of surfaces where this shape is a plausible replacement for two-tower retrieval.

## The idea in one paragraph

Each item in the catalog is assigned a *semantic ID* — a short tuple of discrete codes (e.g. `(c₁=117, c₂=42, c₃=9, c₄=204)`) produced by hierarchically quantising the item's content embedding with an RQ-VAE. Semantically similar items share prefixes. A standard T5-style encoder-decoder transformer is then trained on user sessions: input is the sequence of semantic IDs the user interacted with, target is the semantic ID of the next item. At inference time the decoder runs **beam search** over semantic-ID tokens and emits the top-K sequences; each generated tuple is mapped back to a catalog item. Retrieval is now decoding; the ANN index is gone.

## Core concept 1: semantic IDs via RQ-VAE

Random item IDs do not generalise — a transformer trained on random IDs memorises co-occurrences and has nothing useful to say about cold items. TIGER builds item IDs **from content** so that the decoder's next-token distribution carries semantic structure:

1. Encode each item (title, description, category, modality-specific features) with a pretrained text encoder — the paper uses Sentence-T5.
2. Quantise the resulting content embedding with a **residual-quantized variational autoencoder** (RQ-VAE; Lee et al., *Autoregressive Image Generation using Residual Quantization*, CVPR 2022; [arXiv 2203.01941](https://arxiv.org/abs/2203.01941)). RQ-VAE learns `L` codebooks (`L=4` in TIGER); encoding an item produces an `L`-tuple `(c₁, …, c_L)`, where each `c_l` is one of `K` codes (TIGER uses `K=256`).
3. Each level `l` quantises the **residual** left over from level `l−1`, so earlier codes capture coarse semantics (e.g. "sci-fi novel") and later codes capture fine distinctions. Items with identical first-level codes share a semantic *cluster*.
4. Collisions — two catalog items landing on the same `L`-tuple — are broken by appending a short disambiguation suffix (TIGER appends one extra integer per collision bucket).

The resulting token vocabulary for the decoder is roughly `L × K + collision suffix + special tokens` — a few thousand symbols, not a few billion. A generative model over this vocabulary is tractable where a generative model over raw item IDs is not.

## Core concept 2: sequence-to-semantic-ID training

Given per-user interaction sequences `[i₁, i₂, …, i_n]`, TIGER constructs training examples `(prefix, target)` where the prefix is the semantic-ID sequence of the first `k` items concatenated and the target is the semantic-ID tuple of item `k+1`. A standard encoder-decoder transformer is trained with the usual causal cross-entropy loss. Two properties fall out:

- **Shared-prefix generalisation.** Because semantically similar items share semantic-ID prefixes, the decoder's `P(c_l | c_<l, user history)` learned on popular items transfers to rare items in the same cluster. This is where the cold-start gain in the paper comes from.
- **Deterministic back-mapping.** The `L`-tuple (plus collision suffix) is a function on the catalog: given the decoder output, you look up the item in a hash table. There is no nearest-neighbour search, no index refresh, and no distance calibration.

## Core concept 3: beam-search retrieval

At serve time, the user's recent history is tokenised into semantic IDs and fed to the encoder. The decoder runs **beam search of width B** over semantic-ID tokens. Each beam ends when it has emitted an `L`-tuple; each completed tuple is mapped back to a catalog item. Deduping and filtering out generated tuples that do not correspond to a live catalog item yields the final candidate list. Common failure modes to call out when you present this:

- **Invalid-tuple generation.** The decoder can emit a tuple that no catalog item owns. TIGER handles this with a trie-constrained beam search that masks non-catalog continuations at each decoding step. Without the constraint, invalid-tuple rate is non-negligible.
- **Duplicate generation.** Different beams can end on the same tuple. Dedup before scoring.
- **Beam width = candidate budget.** The downstream ranker's budget (hundreds to low thousands of candidates) sets the beam width. Larger beams cost decoder-FLOPs linearly.

## Results you should actually remember

The paper reports NDCG@10 and Recall@10 on three Amazon Reviews splits (*Beauty*, *Sports and Outdoors*, *Toys and Games*), comparing against sequential baselines SASRec (Kang & McAuley, ICDM 2018), BERT4Rec (Sun et al., CIKM 2019), FDSA, and S³-Rec. TIGER wins on all three splits, with the largest gains on tail items and cold-start items — consistent with the "shared-prefix generalisation" story. The deltas are single-digit percentage points of NDCG, not an order of magnitude.

Two caveats a staff-altitude read should carry forward:

1. **Scale.** The paper's splits are ~10⁵ items each — three orders of magnitude smaller than YouTube, Pinterest, or Meta surfaces. Nothing in the paper proves the semantic-ID codebook is a drop-in replacement at 10⁹ items. (HSTU in chapter 02 is the closest industry evidence we have.)
2. **Benchmark hygiene.** The Amazon Reviews splits are one of the datasets flagged by Krichene & Rendle (*On Sampled Metrics for Item Recommendation*, KDD 2020) for sampled-metric pitfalls. The TIGER gains should hold under full-rank evaluation, but when you reproduce the paper (exercise 01) you should check.

## When this shape is attractive for a real surface

Generative retrieval is not a free win on every surface. The settings where TIGER-style retrieval is a serious candidate:

- **Medium catalog, cold-start sensitive.** Catalogs in the 10⁵–10⁷ range where a meaningful fraction of items are tail or new (e-commerce long-tail, UGC content with daily upload). The shared-prefix generalisation pays off.
- **Rich, consistent item content.** Items have strong textual or multimodal content (titles, descriptions, images) that a frozen encoder can represent well. Without content, semantic IDs collapse to random IDs.
- **One retrieval objective dominates.** The decoder is trained on one sequence objective. Platforms that run 5–20 parallel retrievers (recent-history, graph, editorial, trending, cold-start) because each surface has a different objective still need those retrievers around TIGER; they cannot be subsumed into one decoder for free.

The settings where two-tower + ANN still wins:

- **Very large catalog with aggressive latency budget.** The decoder cost is `O(L × B × transformer_cost)`. At `L=4`, `B=512`, and a serving-sized decoder, this is still cheaper than scoring 10⁹ items but more expensive than a well-tuned HNSW query against a 10⁹-item index. The crossover depends on hardware.
- **No usable content signal.** Pure collaborative catalogs (app installs, music tracks with weak metadata, geographies) do not have the content embeddings RQ-VAE needs.
- **Multi-retriever blend is already paying off.** You cannot replace five specialised retrievers with one generative retriever and keep their individual gains. See chapter 06 for the full build-vs-adopt argument.

## Concrete code sketch

A faithful minimal implementation has three moving parts. Pseudocode so the shape is obvious:

```python
# Step 1: build semantic IDs
content_emb = sentence_t5.encode(items.text)          # (N, d)
rq_vae = RQVAE(L=4, K=256, d=d).fit(content_emb)
semantic_ids = rq_vae.encode(content_emb)             # (N, L) int
semantic_ids = resolve_collisions(semantic_ids)       # (N, L+1) int

# Step 2: train seq2seq over semantic-ID tokens
vocab = L * K + max_collision_suffix + special_tokens
model = T5Encoder DecoderForConditionalGeneration(vocab_size=vocab)
for user_seq in dataset:
    for k in range(1, len(user_seq)):
        prefix = flatten(semantic_ids[user_seq[:k]])
        target = semantic_ids[user_seq[k]]
        loss = ce_loss(model(prefix, target), target)
        ...

# Step 3: serve
def retrieve(user_history, beam_width=B, top_k=K_out):
    prefix = flatten(semantic_ids[user_history])
    candidates = model.generate(
        prefix,
        num_beams=beam_width,
        max_length=L + 1,
        prefix_allowed_tokens_fn=catalog_trie_mask,   # mask non-catalog continuations
    )
    items = [semantic_id_to_item[tuple(c)] for c in candidates]
    return dedup(items)[:top_k]
```

Exercise 01 asks you to flesh this out on a public dataset small enough to fit on one GPU, and to reproduce at least Recall@10 within a few points of the paper on one Amazon Reviews split.

## Summary

- TIGER replaces embedding + ANN retrieval with a seq2seq transformer that autoregressively generates a short tuple of discrete codes — the item's **semantic ID** — and looks the item up in a hash table.
- Semantic IDs come from an RQ-VAE over a frozen content encoder; semantically similar items share prefixes, which is where the cold-start gain comes from.
- Beam search is the retrieval; beam width is the candidate budget; a trie constraint keeps the decoder on the live catalog.
- The paper's wins are on 10⁵-item benchmarks; the two-tower + ANN baseline still wins at very large scale, without usable content signal, or when the retrieval stage is already a multi-retriever blend.
- Chapter 02 is the industry-scale counterpart: HSTU argues the whole cascade — not just retrieval — can be replaced by one generative model when you have Meta-scale data and compute.
