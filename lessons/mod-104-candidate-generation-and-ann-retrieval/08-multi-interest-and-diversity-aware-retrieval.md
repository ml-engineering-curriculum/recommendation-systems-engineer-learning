# Multi-Interest and Diversity-Aware Retrieval

## Motivation

The two-tower from chapter 02 encodes the user as a single `d`-dim vector. This is efficient — one ANN query per request — and sufficient on surfaces where the user has one coherent intent in the moment. But it is a *bottleneck*: when a user has multiple distinct interests ("I follow basketball highlights AND cooking videos AND indie-rock covers"), averaging them into a single vector produces an embedding that is a bad proxy for any of them.

The literature's name for this is **multi-interest retrieval**. Two papers define the modern shape:

- Li, Liu, Lin, Zhang, Qin, Zhu, Xie, Zhang, Zhao, Yu, *Multi-Interest Network with Dynamic Routing for Recommendation at Tmall* (MIND), CIKM 2019.
- Cen, Zhang, Zou, Zhou, Yang, Tang, *Controllable Multi-Interest Framework for Recommendation* (ComiRec), KDD 2020.

Both produce *multiple* user vectors per request, run one ANN query per vector, and merge the candidate sets. This chapter builds the multi-interest machinery and distinguishes it from the related but distinct problem of *diversity-aware retrieval* (where the goal is a varied candidate set regardless of how many user interests exist).

<!-- needs-research: the "SAM-style" reference in the module objectives is ambiguous — several papers abbreviate to SAM (Self-Attentive Models, Self-Attentive Multi-interest, Alibaba's SIM / SAM variants). This chapter covers MIND and ComiRec as the primary references and marks SAM as an open reference to pin against concrete literature. -->

## The single-vector bottleneck, concretely

Consider a user with interactions split across three categories — sports, cooking, music — in roughly equal proportion. The two-tower user-encoder averages the sequence embeddings and produces one user vector. Three failure modes follow:

- **Mode collapse.** The average vector sits in a region of embedding space where no particular category is well-matched; the ANN returns generic items that are the "average of everything" rather than any specific interest.
- **Dominant-interest hijack.** If one interest has more interactions (sports is 60 % of the sequence), the average vector tilts toward sports and the other two interests become invisible in retrieval.
- **No fast-switch.** When the user's session shifts (they are now cooking-mode for 20 minutes), the long-term average vector still has sports in it. Session context must dominate to catch the switch.

A multi-interest retriever addresses all three by representing the user as `K` vectors, each anchored on one interest, and retrieving the union.

## MIND — Multi-Interest Network with Dynamic Routing

### Architecture

MIND (Li et al. CIKM 2019) adapts **capsule routing** (Sabour, Frosst & Hinton, *Dynamic Routing Between Capsules*, NeurIPS 2017) as the interest-extraction mechanism. At a high level:

1. Represent the user's interaction history as a sequence of item embeddings `[e_1, ..., e_n]`.
2. Initialise `K` interest "capsules" (vectors) randomly.
3. Run `T` iterations of dynamic routing: each item embedding sends a weighted vote to each interest capsule; weights are softmaxed across capsules so that each item contributes mostly to one capsule.
4. After routing converges, the `K` capsule vectors are the user's `K` interest representations.

The capsule-routing step is the paper's central contribution — a soft clustering of the user's history into `K` clusters, producing a centroid per cluster. The number `K` can be fixed or adaptive based on history length (the paper uses a size-adaptive variant: `K = min(K_max, log2(num_items))`).

### Training

Positive pair `(user_history, item⁺)` where `item⁺` is a future interaction. The training-time score is:

```
s(user, item) = max over k of  u_k · v(item)
```

That is, at training time, use the *best-matching* interest for the current positive. The gradient flows through only the winning capsule for each example — each capsule specialises on a subset of the user's interests.

The softmax (or sampled softmax) loss is computed with the single best-interest score, with chapter 03's in-batch and mixed negatives.

### Serving

For each request:

1. Run the user encoder → `K` user vectors.
2. Run `K` separate ANN queries (one per user vector), each returning top-`K_cand`.
3. Union the `K · K_cand` items; de-duplicate.
4. Rank by `max_k u_k · v(item)` across the retrieved items; take the final top-N.

Serving cost is approximately `K` × a single-vector retrieval. For `K = 4`, this is a 4× multiplier on ANN cost — significant but tractable.

## ComiRec — Controllable Multi-Interest Framework

ComiRec (Cen et al. KDD 2020) generalises MIND along two dimensions:

### Two interest-extraction mechanisms

- **ComiRec-DR.** The same dynamic-routing mechanism as MIND. Treated as a baseline within the framework.
- **ComiRec-SA.** A **self-attentive** interest extractor that replaces routing with a multi-head self-attention module. The user's history is attended K times with K different query vectors; each attention produces an interest embedding. Faster to train than routing and competitive in quality.

The self-attentive variant is operationally cleaner (standard transformer-style ops; no bespoke routing loop) and has become the more commonly cited design.

### An explicit **diversity** knob at retrieval time

ComiRec introduces a **controllable aggregation** step that balances relevance and diversity when fanning in the `K` per-interest candidate lists. The aggregation score per item is:

```
score(i) = relevance(i) − λ · similarity_to_already_selected(i)
```

iterated greedily (maximal marginal relevance, Carbonell & Goldstein, *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*, SIGIR 1998). The `λ` knob controls the recall-vs-diversity trade-off at retrieval time.

This is the chapter's second theme: **diversity-aware retrieval** is not merely a byproduct of multi-interest retrieval — it is a separate design knob the retrieval layer can expose explicitly.

## Diversity-aware retrieval — the orthogonal theme

Even with a single user vector, a retrieval stack can be *diverse by construction*. Diversity-aware retrieval is a family of techniques for ensuring the candidate list spans the user's likely intents, catalog categories, or item attributes — regardless of whether the model expresses multi-interest explicitly.

### MMR at the retrieval boundary

Maximal Marginal Relevance (Carbonell & Goldstein SIGIR 1998) is the workhorse:

```
MMR(i) = λ · relevance(i, user) − (1 − λ) · max_{j ∈ selected} similarity(i, j)
```

Applied as a *re-ranking* step on the retriever output (not as a replacement for retrieval), MMR picks items that are both relevant and dissimilar from items already selected. The similarity function can be the item-embedding dot-product (reuse the item tower's output) or a category-overlap indicator (reuse the item features).

### DPP — Determinantal Point Processes

Kulesza & Taskar, *Determinantal Point Processes for Machine Learning*, FTML 2012; Chen, Zhang & Zhou, *Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity*, NeurIPS 2018, adapt DPPs to recsys reranking.

A DPP defines a probability distribution over subsets that *favours* subsets whose members are mutually dissimilar. The MAP (most-probable-subset) problem is NP-hard in general but has a near-linear greedy approximation (Chen, Zhang & Zhou, NeurIPS 2018) that is practical for recsys reranking.

Compared to MMR, DPPs give a cleaner probabilistic framing and often better diversity-quality trade-offs; they're also more compute-intensive. Common in production reranking stages (which are downstream of this module); less common at the retrieval boundary itself.

### Taxonomy / category quotas

The simplest diversity knob: enforce a per-category cap on the retrieval output. If the catalog taxonomy has coarse buckets (sports, cooking, music), ensure no bucket exceeds 50 % of the output. This is a rule, not a model; easy to implement at the fan-in dedup layer (chapter 01).

### Where to apply diversity — retrieval, coarse rank, or rerank

The cascade (mod-101) has three places you could apply a diversity rule:

- **Retrieval.** Diversify the candidate set before it reaches the ranker. Prevents the downstream ranker from only seeing one interest.
- **Coarse / fine rank.** The ranker's score is adjusted by a diversity term. Often part of the loss function (listwise).
- **Rerank.** A dedicated reranker (mod-105 / mod-106 territory, or the final-page-layout stage) applies MMR / DPP to the output.

A level-40 engineer *picks one and documents it*. Applying diversity at every stage leads to double-counting (the ranker sees already-diversified candidates and the reranker applies another MMR); applying at none allows mode collapse.

The default for *multi-interest* retrieval: diversity is applied at **retrieval**, built-in through the per-interest fan-in. For single-vector retrieval: diversity is typically applied at **rerank**, as a safety layer.

## When multi-interest wins vs when it doesn't

The headline from MIND and ComiRec on Tmall / Amazon data is a recall@50 lift over single-vector two-tower. The *conditions* under which the lift materialises:

### Multi-interest earns its cost when

- **User histories are long and genuinely multi-topic.** A user with a few thousand interactions spanning 5+ categories is the target. Users with short histories don't have enough signal to differentiate interests.
- **The catalog has coherent clusters.** Movies / music / recipes where the interest is clearly multi-modal. For catalogs where items span continuous feature spaces without clear clusters, single-vector works almost as well.
- **The surface rewards within-session switching.** A home feed that scrolls across categories benefits; a specialised vertical page (only music) does not.

### Single-vector is enough when

- **Short histories dominate.** Cold or near-cold users have no multi-interest signal to extract.
- **Session context is strong.** If recent interactions (the last few minutes) heavily dominate the request, the user is effectively single-interest *at that moment*; the long-term multi-interest is irrelevant.
- **Serving cost is binding.** Multi-interest serves at `K` × the single-vector ANN cost. If retrieval latency is the bottleneck, the extra queries are expensive.

## Operational aspects

### Index independence

Multi-interest retrieval runs `K` ANN queries against the *same* item index. No separate indices. The only extra cost is query-side (CPU + ANN QPS).

### Per-interest provenance

Log which interest capsule / head retrieved each item. Downstream feature extractors ("item was retrieved by the sports interest at rank 3") and fairness analyses (mod-112) need this. It is also useful for debugging why the user saw a given item.

### Interest-count dynamic sizing

MIND's size-adaptive variant (`K = min(K_max, log2(num_items))`) is practical: cold users get `K = 1` (back to single-vector), high-engagement users get `K = 4+`. This smooths the serving cost over the user population — only high-engagement users pay the full multi-query cost.

### Monitoring

- **Interest-head utilisation.** Over a sample of users, how balanced is the distribution of "winning" interest heads at serving time? A collapsed head (one head winning all queries) is a latent bug.
- **Overlap of the K retrieval sets.** If the `K` queries return near-identical items, the multi-interest is not actually expressing diversity; the extra queries are wasted.
- **Downstream exposure fairness.** Does multi-interest change the exposure distribution across catalog clusters? Mod-112 is the owner of this question; the retrieval module provides the raw signal.

## A compact PyTorch sketch — the self-attentive variant

Re-implementing ComiRec-SA in a readable shape:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiInterestEncoder(nn.Module):
    def __init__(self, d, K=4, num_heads=1):
        super().__init__()
        self.K = K
        # K learned query vectors, one per interest
        self.query = nn.Parameter(torch.randn(K, d))
        self.W_k = nn.Linear(d, d)
        self.W_v = nn.Linear(d, d)

    def forward(self, seq_emb, mask):
        """
        seq_emb : [B, L, d] — history item embeddings
        mask    : [B, L]    — 1 where valid, 0 where padding
        returns : [B, K, d] — K interest vectors per user
        """
        K = self.W_k(seq_emb)                            # [B, L, d]
        V = self.W_v(seq_emb)                            # [B, L, d]
        # scores: [B, K, L]
        logits = torch.einsum("Kd,BLd->BKL", self.query, K)
        logits = logits.masked_fill(~mask.unsqueeze(1).bool(), float("-inf"))
        attn = F.softmax(logits, dim=-1)                 # [B, K, L]
        interest = torch.einsum("BKL,BLd->BKd", attn, V) # [B, K, d]
        return F.normalize(interest, dim=-1)
```

Training uses the best-matching interest score:

```python
# user_vecs : [B, K, d]   item_pos : [B, d]
scores = torch.einsum("BKd,Bd->BK", user_vecs, item_pos)  # [B, K]
best_score, _ = scores.max(dim=-1)                        # [B]
# combine with in-batch sampled softmax over best_score ...
```

Serving:

```python
# user_vecs : [K, d] for one user
all_candidates = []
for k in range(K):
    cands = ann_index.search(user_vecs[k], top_K=M)
    all_candidates.extend(cands)
# dedupe by item_id, keep max-k score, optional MMR rerank
```

A minimum-viable multi-interest implementation is ~100 lines of model code plus the usual tower + training harness.

## What the chapter has not covered

- **Sequential / session-based recsys architectures** that produce user embeddings from sequences via transformers (SASRec, BERT4Rec). Those are mod-106.
- **Reranking** for diversity at the final layout stage. Applied *after* the ranker on a dozens-of-items list rather than at retrieval on a thousand-item list. See mod-105/106/112 for the reranker depth.
- **Fairness-aware retrieval** — explicit exposure constraints across protected attributes. Mod-112.
- **Interest drift over time** — long-term vs session multi-interest. Mod-106.

## Summary

- A single user vector is a **bottleneck** for users with multiple distinct interests. Multi-interest retrieval produces `K` user vectors and fans `K` ANN queries into a union candidate set.
- **MIND** (CIKM 2019) uses dynamic capsule routing to cluster the user's history into `K` interests. **ComiRec** (KDD 2020) adds a self-attentive variant and an explicit diversity knob at retrieval-time aggregation.
- **Diversity-aware retrieval** is an orthogonal theme: MMR (Carbonell & Goldstein SIGIR 1998), DPP (Kulesza & Taskar FTML 2012; Chen et al. NeurIPS 2018), or taxonomy quotas apply at retrieval or rerank. Apply at one stage, document the choice.
- Multi-interest wins when histories are long and genuinely multi-topic, the catalog has clusters, and the surface rewards within-session switching. It loses on short histories, strong session context, or binding serving-cost budgets.
- Serving runs `K` ANN queries against the same item index; log per-interest provenance; monitor head utilisation and set overlap.
- Minimal implementation is a self-attentive multi-head user encoder (ComiRec-SA shape) with a best-match training loss.
- Chapter 09's stack standard pins the choice: `K`, dynamic routing vs self-attention, diversity-at-retrieval vs diversity-at-rerank, serving-cost ceiling.

<!-- needs-research: the "SAM-style" reference from the module objectives — identify whether this refers to Self-Attentive Multi-interest (a ComiRec-SA variant), Alibaba's SIM / SAM user-behaviour models, or a different line. Pin the citation before the module's first review. -->
