# DIN — Fixed-Window Attention Over Behaviors

## Motivation

GRU4Rec in chapter 02 is **candidate-independent**: it summarises the user's session into one hidden state, and that hidden state is scored against every candidate the same way. That is the right shape for a retriever's user tower, but it is the wrong shape for a ranker. The ranker reads a bounded candidate set, so it can afford to score each candidate *conditionally on the user's history*: "the candidate is an iPhone case — look specifically at the user's past interactions with iPhone-adjacent items, down-weight the irrelevant past".

**Deep Interest Network** (Zhou, Zhu, Song, Fan, Zhu, Ma, Yan, Jin, Li, Gai. *Deep Interest Network for Click-Through Rate Prediction.* KDD 2018) is Alibaba's answer. It introduced *target-attention over behaviours* — the pattern where the candidate (the "target") is the attention query and the user's recent behaviours are the attention keys/values. The paper reports a ~10 % AUC-to-GAUC improvement over the pre-DIN production baseline at Alibaba's display-advertising surface; DIN has been and remains Alibaba's production ranker shape, and the pattern has been copied across industry (ByteDance, Meituan, Kuaishou, JD, Pinterest all ship DIN-shape variants).

For a level-40 engineer this chapter builds the fixed-window attention-over-behaviours pattern end-to-end, names the GAUC evaluation metric DIN introduced, and sets up DIEN (chapter 04) and SIM / ETA long-sequence variants (chapter 08) that extend it.

## The DIN architecture

DIN is a DLRM-shape ranker (mod-105 chapter 01) with the **user-side slice replaced by an attention module**:

```
user features (profile, aggregates) ───────────┐
                                                │
user behaviour sequence B = [b_1, …, b_N] ──┐   │
candidate item e_c ──────────────────────┐  │   │
                                         ▼  ▼   │
                                   ┌──────────┐ │
                                   │Local      │ │
                                   │Activation │ │
                                   │Unit per   │ │
                                   │b_j:       │ │
                                   │  a_j =    │ │   ← target-attention
                                   │  f(e_c,   │ │     weight
                                   │     b_j)  │ │
                                   └─────┬────┘ │
                                         ▼      │
                                 u_c = Σ_j a_j·b_j   ← candidate-conditional
                                         │           user interest
                                         ▼
                      [u_c  ‖  user_profile  ‖  e_c  ‖  context] ──▶ MLP ──▶ p(click)
```

The components, for a candidate item being scored:

1. **Item-embedding table.** One embedding per item id, plus per-attribute embeddings (category, shop, brand). The ad candidate `e_c` is the concatenation of its id and attribute embeddings.
2. **User behaviour embeddings.** The user's last N interacted items (N = 50 – 200 in the paper; more in later deployments), each embedded the same way. Position in the sequence is not explicitly encoded in base DIN — the attention is permutation-invariant. (DIEN in chapter 04 fixes this.)
3. **Local Activation Unit.** For each behaviour `b_j`, compute an attention weight `a_j = g(e_c, b_j)` where `g` is a small MLP that takes `[e_c, b_j, e_c − b_j, e_c ⊙ b_j]` (concatenation + element-wise difference and product — the "out-product" trick that makes the attention value-aware). No softmax over `j` — just raw weights, which allows the `Σ_j a_j` mass to be larger or smaller depending on how relevant the whole history is to the candidate.
4. **Weighted sum.** `u_c = Σ_j a_j · b_j`. This is the user's *candidate-conditional interest vector*.
5. **DLRM top.** Concatenate `[u_c, user_profile_embed, e_c, context_features]` and feed into the ranker's top MLP. Output is `p(click)` (and in multi-task extensions, `p(convert)`, etc.).

## Why no softmax over the attention weights

DIN's attention does **not** normalise to a probability distribution. The paper's rationale:

> "softmax-attention normalises over all behaviours, so a user with many behaviours gets each one weighted ∝ 1/N on average, which washes out the signal from the few behaviours that actually matter to the candidate."

The engineering effect: the raw-sum attention means a user with 100 behaviours, 2 of which are relevant to the candidate, produces `u_c ≈ a_1 · b_1 + a_2 · b_2` with small contributions from the other 98 — rather than `0.01 · b_j` across the board. Modern re-implementations sometimes replace the raw-sum with a sigmoid-gated variant or a scaled dot-product + softmax, and empirical results are typically close; the paper's choice is a defensible default.

## Dice — the activation replacement

A second DIN contribution is **Dice** (Data-dependent Activation function), an activation that generalises PReLU:

```
Dice(x) = p(x) · x + (1 − p(x)) · α · x
p(x) = sigmoid((x − E[x]) / sqrt(Var[x] + ε))
```

The statistics `E[x]`, `Var[x]` are tracked per-batch (and smoothed into running estimates at inference, like batch-norm). The paper reports a small-but-consistent lift from replacing PReLU with Dice in the top MLP. Not every DIN re-implementation includes Dice — it's a secondary choice.

## GAUC — the evaluation metric DIN introduced

AUC is defined over all (positive, negative) pairs in the test set. In recsys that is an *unfair* average: it compares pairs where the two items were shown to *different users*. **GAUC (Group AUC)** computes AUC per-user (each user's impressions form a group), then averages weighted by group size:

```
GAUC = (Σ_u |impressions_u| · AUC_u) / Σ_u |impressions_u|
```

GAUC is the right metric for a *personalised* ranker, because it only rewards getting each user's own ranking right. DIN's ablation table reports both AUC and GAUC, and the GAUC lift is consistently larger than the AUC lift — evidence that the attention-over-behaviours head is improving within-user ordering, not just global calibration. Every production ranker shipped after DIN reports GAUC in its evaluation.

## Example — PyTorch sketch

```python
import torch
import torch.nn as nn

class LocalActivationUnit(nn.Module):
    def __init__(self, embed_dim, hidden=(64, 32)):
        super().__init__()
        layers, last = [], 4 * embed_dim  # [e_c, b_j, e_c - b_j, e_c * b_j]
        for h in hidden:
            layers += [nn.Linear(last, h), nn.PReLU()]
            last = h
        layers += [nn.Linear(last, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, candidate, behaviors, mask):
        """
        candidate: (batch, D)
        behaviors: (batch, N, D)
        mask:      (batch, N) — 1 for valid, 0 for padding
        returns:   (batch, D) — attention-pooled user interest
        """
        B, N, D = behaviors.shape
        c = candidate.unsqueeze(1).expand(B, N, D)             # (B, N, D)
        feats = torch.cat([c, behaviors, c - behaviors, c * behaviors], dim=-1)
        weights = self.net(feats).squeeze(-1)                   # (B, N)
        weights = weights * mask                                # zero-out padding, no softmax
        pooled = torch.einsum('bn,bnd->bd', weights, behaviors) # (B, D)
        return pooled

class DIN(nn.Module):
    def __init__(self, n_items, embed_dim=16, mlp=(200, 80)):
        super().__init__()
        self.item_embed = nn.Embedding(n_items, embed_dim)
        self.attn = LocalActivationUnit(embed_dim)
        layers, last = [], 3 * embed_dim  # [user_interest, candidate, user_profile_stub]
        for h in mlp:
            layers += [nn.Linear(last, h), nn.PReLU()]
            last = h
        layers += [nn.Linear(last, 1)]
        self.top = nn.Sequential(*layers)

    def forward(self, user_profile_id, behavior_ids, candidate_id, mask):
        user_profile = self.item_embed(user_profile_id)
        behaviors = self.item_embed(behavior_ids)
        candidate = self.item_embed(candidate_id)
        interest = self.attn(candidate, behaviors, mask)
        x = torch.cat([interest, candidate, user_profile], dim=-1)
        return self.top(x).squeeze(-1)
```

Three things to notice in the sketch:

1. The attention is **candidate-conditional** — `forward` takes a single candidate per row; to score K candidates for a user, call it K times. In production this is batched differently: expand the user history to shape `(batch, K, N, D)` and score in one pass.
2. The attention weights are **not softmax-normalised** — the `weights = weights * mask` just zeroes padding and keeps the raw values.
3. The user profile goes in as a *separate* feature next to the candidate-conditional interest. DIN does not replace the mod-103 user features; it augments them.

## Scaling notes

- **Candidate expansion cost.** Per request: `|candidates| × N` behaviour vectors to attend over. At `|candidates| = 500`, `N = 100`, this is 50,000 attention computations — cheap in modern kernels (small matmul) but non-trivial on a 10ms budget. Batching candidates across the user history is the standard optimisation.
- **Behaviour window.** The paper uses N = 50 – 200. In production, that window is truncated for latency; chapter 08 names the SIM / ETA long-sequence extensions (Alibaba's own follow-ups) that restore longer histories using a two-stage search.
- **Serving cache.** The user's behaviour-embeddings are embedding-table lookups — cache them per-request (not per-candidate) and the attention head is just `K × N × D` dot-products.

## Where DIN stops — DIEN preview

DIN has one architectural limitation: it is **order-blind**. The attention is permutation-invariant over the behaviour sequence, so `[view_laptop, view_mouse, view_keyboard]` and `[view_keyboard, view_laptop, view_mouse]` produce the same user interest for a given candidate. For a lot of surfaces (clicks on content), the order carries intent — "last thing clicked" is more indicative than "clicked 7 things ago".

**DIEN** (Zhou et al., AAAI 2019; chapter 04) fixes this by replacing the raw behaviour embeddings with the outputs of a GRU over the history (the "Interest Extractor Layer") and adds a second AUGRU (attention-updated GRU, the "Interest Evolution Layer") on top. The engineering cost is non-trivial; whether that cost pays depends on the surface.

## Summary

- DIN (Zhou et al., KDD 2018) is a DLRM-shape ranker whose user-side slice is **target-attention over a fixed window of recent behaviours**. The attention *query is the candidate being scored*, not a learned parameter.
- The Local Activation Unit is a small MLP over `[e_c, b_j, e_c − b_j, e_c · b_j]` that outputs a raw (not softmax-normalised) weight per behaviour; weighted sum of behaviours gives the candidate-conditional user interest.
- DIN introduced two auxiliary contributions: **Dice**, a data-adaptive PReLU generalisation, and **GAUC**, the per-user AUC metric that is now standard in deployed-recsys papers.
- The attention is permutation-invariant, so order information in the sequence is lost — DIEN (chapter 04) adds the recurrent component on top.
- Scales as `|candidates| × N × D` per request; long histories need the SIM / ETA two-stage search (chapter 08).
- Every production ranker at Alibaba, and many across industry, is a DIN-shape variant. If your ranker does not have a target-attention head in 2026, it is below floor.

Chapter 04 builds DIEN — the order-aware extension.
