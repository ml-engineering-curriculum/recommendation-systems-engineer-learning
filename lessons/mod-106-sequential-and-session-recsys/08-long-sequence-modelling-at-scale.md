# Long-Sequence Modelling at Scale

## Motivation

Chapters 02 – 07 built the sequence-encoder family on sequences of length L = 50 – 200, which is the range reported in the public benchmarks (YOOCHOOSE, MovieLens-1M, Amazon Electronics). At that length, a transformer is cheap and a GRU is tolerable.

A modern consumer app is not that app. Pinterest reports > 400 million MAU; Amazon has catalogued > 10⁸ reviewing users since the Reviews 2023 release; TikTok, YouTube, and Meta's family-of-apps are each at or above 10⁹ monthly users. These users have *lifetime histories* of 10³ – 10⁵ events each. Training and serving a full-attention transformer over the full lifetime history for every user is infeasible without specialised techniques — a 10⁵-length sequence has 10¹⁰ attention operations per layer per user.

This chapter names the four strategies a level-40 engineer picks between at **N × L > 10¹¹ user-events** (the threshold at which naive full attention runs out of budget). Each strategy is a real architecture from a recently-deployed system:

1. **Fixed-window truncation** — the DIN / DIEN default, extended via two-stage search (Alibaba SIM, ETA).
2. **Sampled-item encoder** — the PinnerFormer (Pinterest, KDD 2022) pattern.
3. **Linear-attention / long-sequence transformers** — Performer, Linformer, FlashAttention; the `nlp-engineer-learning` peer-level choice.
4. **Multi-interest compression** — compress L events into K ≪ L interest vectors (MIND, SDM from mod-104 chapter 08; HLLM/SUM variants).

## Strategy 1 — fixed-window truncation plus two-stage search

**Shape.** Take the last K events (K = 50 – 200). Build a DIN-style attention over that window. For long histories, add a **two-stage search** that pre-selects the most-relevant-to-the-candidate behaviours from the full lifetime history, and runs attention only on those.

**Dominant references.**

- **SIM — Search-based Interest Model** (Pi, Zhou, Zhang, Wang, Ren, Fan, Li, Gai. *Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction.* CIKM 2020).
- **ETA — End-to-end Target Attention** (Chen, Pi, Xu, Ren, Zhang, Zhang, Fan, Yu, Gai. *End-to-End User Behavior Retrieval in Click-Through Rate Prediction Model.* arXiv:2108.04468, 2021).

**How SIM works.**

- **General Search Unit (GSU).** A cheap attribute-based filter that selects the top-K behaviours from the full lifetime history whose categories / attributes match the candidate. Implemented as an inverted index — behaviour → attribute → candidate match.
- **Exact Search Unit (ESU).** A full DIN-style target-attention over the K pre-selected behaviours.

The GSU gets the "long" from "long-sequence" without doing long attention; the ESU gets the quality by running normal attention on a small subset.

**ETA refinement.** SIM's GSU is based on hard attribute match (e.g., category id). ETA's GSU uses **SimHash + locality-sensitive hashing** on the behaviour embedding and the candidate embedding, so the selection is embedding-similarity-driven rather than attribute-match-driven. More flexible, more expensive — the right trade depends on the catalogue structure.

**Pick this strategy when.** The ranker's compute budget is tight, the catalogue has decent attribute structure (categories, creators, brands), and a two-stage filter is operationally acceptable. This is the Alibaba production shape and has been copied by Meituan, JD, Kuaishou.

## Strategy 2 — sampled-item encoder (PinnerFormer)

**Shape.** Train a transformer on the user's long sequence *offline*, and *materialise the user's embedding* as a serving-time artifact rather than recomputing the transformer per-request. The transformer is run periodically (daily or hourly) on the user's up-to-date history to refresh the embedding; serving reads the latest cached embedding directly.

**Dominant reference.** Pancha, Pal, Wang, Kemeny, Chen, Eksombatchai. *PinnerFormer: Sequence Modeling for User Representation at Pinterest.* KDD 2022.

**Key ideas, as the paper names them.**

- **Dense all-action learning objective.** Train the user representation on *all* kinds of engagement signals (save, click, long-dwell, repin) — not just the next-item click. This gives the embedding a richer semantic meaning than next-click embedding alone.
- **Offline-trained, online-served.** The transformer runs as a batch job. The output embedding is written to the online user-embedding store. Retrieval and ranking both read from that store — no transformer forward at serve time.
- **Negative sampling at scale.** Mixed in-batch + popularity-corrected uniform + hard-negative sampling, following the mod-104 chapter 03 playbook.
- **Long sequence context.** PinnerFormer uses up to the last ~200 interactions. The batch training is where the sequence-modelling cost lands; serving is a key-lookup.

**Why this works at scale.** The serving budget is ~1 ms per user-embedding lookup (Redis-style KV read), independent of history length. The training budget is bounded by *how often you refresh the embeddings* (Pinterest reports daily batch training). This decouples sequence-model complexity from the serving-latency constraint.

**Pick this strategy when.** You can tolerate the embedding being up-to-a-day stale (true for most consumer surfaces except news / live-events), you have a user-embedding store already (mod-111), and the shared representation is reusable across retrieval and ranking.

**Amazon Reviews 2023.** The Amazon Reviews 2023 release (*A New Era of Amazon Reviews*, McAuley lab, 2023, with associated benchmark publications) has driven a wave of *lifelong-history* sequential models — datasets with user histories up to tens of thousands of reviews. The PinnerFormer pattern — offline sequence training, cached embeddings — is the one most published lifelong-history baselines adopt; the research frontier is how long the encoded history can be while keeping retrieval relevance strong.

<!-- needs-research: cite the specific Amazon Reviews 2023 release paper (McAuley et al.) and the main lifelong-history benchmark paper (e.g., Hou et al. 2024 or similar) with exact title/venue when a reviewer wants hard references. -->

## Strategy 3 — long-sequence transformers (the `nlp-engineer-learning` boundary)

**Shape.** Replace the full attention block with a *sub-quadratic* attention variant that can read 10³ – 10⁴ tokens without O(L²) cost.

**Dominant references (owned by the NLP peer).**

- Katharopoulos, Vyas, Pappas, Fleuret. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML 2020.
- Choromanski, Likhosherstov, Dohan, Song, et al. *Rethinking Attention with Performers.* ICLR 2021.
- Wang, Li, Khabsa, Fang, Ma. *Linformer: Self-Attention with Linear Complexity.* arXiv:2006.04768, 2020.
- Dao, Fu, Ermon, Rudra, Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022, and *FlashAttention-2.* 2023.

**For a level-40 recsys engineer:** this is a *boundary* to the NLP peer, not a native concern. The right play is to consume whatever transformer-backbone the NLP peer has made available — FlashAttention-2 in PyTorch's native scaled_dot_product_attention, or a linear-attention variant in a third-party library — and specialise it for item sequences. Do **not** re-derive FlashAttention or Linformer in this module.

**Pick this strategy when.** You want to actually read a 10³ – 10⁴-length history inside the model forward (not caching), you have the NLP-peer infrastructure to consume, and your serving architecture can afford the transformer's forward pass per request. This is rare in production — most high-scale recsys deployments pick strategy 2 (sampled-item encoder) instead.

## Strategy 4 — multi-interest compression

**Shape.** Compress the L-length history into K ≪ L *interest vectors*, each representing a distinct intent cluster of the user. Score candidates against each interest vector independently; combine (max, sum, learned attention).

**Dominant references** (also appear in mod-104 chapter 08 from the retrieval angle).

- Li, Liu, Xu, Wang, Wang, Ding, Liu. *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall (MIND).* CIKM 2019.
- Cen, Zhang, Zou, Zhou, Yang, Tang. *Controllable Multi-Interest Framework for Recommendation (ComiRec).* KDD 2020.
- Lv, Jin, Yu, Sun, Lin, Yang, Zhang. *SDM: Sequential Deep Matching Model for Online Large-scale Recommender System.* CIKM 2019.

**How MIND works.** The user's L behaviour embeddings go through a **dynamic-routing** (capsule-network) module that outputs K interest-capsule vectors — each capsule represents one semantic cluster of the user's interests. Serving: ANN against each of the K capsules; union the top-k' from each.

**Pick this strategy when.** The user has broad, multimodal interests (a shopper who buys electronics and groceries on the same account); a single interest vector would wash across modes. Retrieval especially benefits — a single-interest two-tower retriever at a shopper of 10 diverse categories returns items in the "average" category, which pleases none of the 10. Multi-interest returns K buckets and surfaces k' per bucket.

## Choosing between the four

Given `N = 10⁸` users, `L_full = 10³` – `10⁴` events, the choice is driven by three questions:

1. **Can the user embedding be stale by a day?** If yes → Strategy 2 (PinnerFormer sampled encoder). This is the biggest latency win and the one most high-scale deployments pick.
2. **Is the ranker's attention budget already blown even on the last-100 window?** If yes → Strategy 1 (SIM / ETA two-stage search).
3. **Does the user have multimodal interest that a single vector cannot capture?** If yes → Strategy 4 (MIND / ComiRec multi-interest).
4. **Do none of 1–3 apply and does the NLP peer offer a production-ready linear-attention backbone?** Then Strategy 3 is defensible.

In practice, strategies compose: PinnerFormer uses a transformer internally (consuming a Strategy-3 backbone implicitly); SIM feeds into a DIN-style head; multi-interest can be added on top of either. The question the chapter 10 standard answers is "what is the *organisation's primary pattern*" — one of these is the default; the others are composed on top.

## Embedding-rotation / reset discipline — a preview of chapter 09

Any long-sequence model runs into a secondary problem: **the item catalogue changes over time**. An item id that existed six months ago may have been deleted; a new item may appear with no training signal yet. If the model's embedding table is ever-growing and never rotated, dead ids accumulate indefinitely (memory cost), and new ids have cold-start embeddings until retrained (quality cost).

Chapter 09 names the rotation / reset discipline — how often to rebuild the embedding table, how to migrate the model across a table reset, and how the mod-105 chapter 10 collisionless-embedding story interacts with sequential models. For this chapter's purposes, it is enough to note that the long-sequence strategies in this chapter *assume* a well-maintained embedding table; the hygiene of maintaining it is a prerequisite.

## Summary

- At `N × L > 10¹¹` user-events, full attention over full history is infeasible; four strategies share the field.
- **Strategy 1 — fixed window + two-stage search** (SIM, ETA; Alibaba). Cheap, works when the catalogue has attribute structure; the modern "DIN at consumer scale".
- **Strategy 2 — sampled-item encoder** (PinnerFormer; Pinterest). Offline-trained, cached-at-serving user embedding. The dominant pattern at consumer scale when a day-stale embedding is acceptable.
- **Strategy 3 — long-sequence transformers** (Performer, Linformer, FlashAttention). Owned by the `nlp-engineer-learning` peer (level 30); the recsys engineer consumes the backbone rather than re-deriving it.
- **Strategy 4 — multi-interest compression** (MIND, ComiRec, SDM). Compresses L events into K interest vectors; the right fit when users have multimodal interests.
- In production, these compose. The chapter-10 standard names the *primary* pattern for a given surface; the chapter-09 embedding-rotation discipline is the prerequisite for any of them.

Chapter 09 names the embedding-rotation / reset discipline that makes any of these strategies operate reliably over time.
