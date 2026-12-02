# DeepFM and xDeepFM — FM Meets Deep Networks

## Motivation

Chapter 03 named the weakness Wide & Deep inherits from classical LR: the wide stream's cross-product features are hand-engineered. For a surface with 50 categorical features, there are 1,225 pairwise crosses and 19,600 three-way crosses — far too many to hand-pick. **DeepFM** (Guo, Tang, Ye, Li, He, *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction*, IJCAI 2017) is the paper that replaces the wide stream with a **factorisation machine** (FM, mod-102 chapter 03) that discovers pairwise crosses automatically through shared embeddings. **xDeepFM** (Lian, Zhou, Zhang, Chen, Xie, Sun, *xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems*, KDD 2018) extends the idea to arbitrary-order crosses with the **Compressed Interaction Network** (CIN).

Three things make these two papers worth reading together:

1. They are the direct successors of Wide & Deep in the "explicit feature interactions" family.
2. They introduce the distinction between **vector-wise** (feature-granularity, like FM and CIN) and **bit-wise** (dimension-granularity, like a plain MLP) interactions — a distinction xDeepFM owns and chapter 05 inherits.
3. They are the baselines every DLRM-variant paper benchmarks against. Reading them straight teaches you the vocabulary of ranker-ablation tables.

This chapter walks FM first (as the primitive both papers share), builds DeepFM, extends to xDeepFM's CIN, and names the production trade-off against DCN v2.

## Factorisation Machines — the primitive

A factorisation machine (Rendle, *Factorization Machines*, ICDM 2010) models a prediction as a sum of per-feature linear terms plus a sum of pairwise interactions:

```
ŷ_FM(x) = w_0 + Σ_i w_i x_i  +  Σ_{i<j} ⟨v_i, v_j⟩ x_i x_j
```

where:

- `x ∈ R^n` is the (sparse) input feature vector.
- `w_0 ∈ R`, `w_i ∈ R` are the bias and per-feature linear weights.
- `v_i ∈ R^d` is a `d`-dimensional embedding for feature `i`.
- `⟨v_i, v_j⟩` is the dot product that produces the interaction weight for the `(i, j)` pair.

The genius of FM is the shared-embedding trick: instead of a free parameter per `(i, j)` pair (which would be `O(n²)`), each feature has one embedding `v_i` and the interaction weight is derived. This reduces parameters from `O(n²)` to `O(n × d)` and — crucially for recsys — makes the model generalise to pairs that never co-occurred in training, because each embedding is learned from all pairs involving that feature.

For categorical features with one-hot encoding (the recsys case), `x_i ∈ {0, 1}` and the formula simplifies: each example has a handful of nonzero `x_i`, the sum runs over those features only, and the FM becomes `w_0 + Σ_{active i} w_i + Σ_{pairs of active i, j} ⟨v_i, v_j⟩`.

A closed-form rewriting lets FMs compute the pairwise sum in `O(n × d)` rather than `O(n² × d)` time:

```
Σ_{i<j} ⟨v_i, v_j⟩ x_i x_j = 1/2 [ (Σ_i v_i x_i)² - Σ_i (v_i x_i)² ]   element-wise over d
```

This is the fundamental identity every FM-style network uses for efficient training; DeepFM and xDeepFM both rely on it.

## DeepFM — architecture

DeepFM is **Wide & Deep with an FM in the wide slot**:

```
                           ┌──────────────────┐
sparse ids ────▶ embed ──▶ │  FM component    │────┐
                           │  (pairwise sum,  │    │
                           │   linear sum,    │    │
                           │   bias)          │    │
                           └──────────────────┘    │
                                                   ▼
                                              ┌───────────┐
                                              │ sigmoid   │─▶ p(click)
                                              └───────────┘
                                                   ▲
                           ┌──────────────────┐    │
sparse ids ────▶ embed ──▶ │  Deep component  │────┘
dense feats ─────────────▶ │  MLP             │
                           └──────────────────┘
```

Two architectural points that distinguish it from Wide & Deep:

1. **Shared embeddings.** Both the FM component and the deep MLP read the *same* `v_i` embedding vectors — one embedding table per sparse feature, consumed by both streams. In Wide & Deep the two streams had independent parameters; in DeepFM they share the embeddings and differ only in how they consume them.
2. **No manual feature engineering.** There is no hand-engineered cross-product feature. The FM discovers pairwise interactions automatically; the deep MLP captures higher-order and nonlinear interactions.

The output is:

```
ŷ = sigmoid(y_FM + y_deep)
```

### DeepFM in PyTorch

```python
import torch
import torch.nn as nn


class DeepFM(nn.Module):
    def __init__(self, sparse_vocab_sizes, emb_dim, dense_in, mlp_sizes):
        super().__init__()
        self.linear_emb = nn.ModuleList(
            [nn.Embedding(v, 1) for v in sparse_vocab_sizes]
        )                                                             # for the FM linear term
        self.factor_emb = nn.ModuleList(
            [nn.Embedding(v, emb_dim) for v in sparse_vocab_sizes]
        )                                                             # for FM pairwise + deep
        self.bias = nn.Parameter(torch.zeros(1))
        # Deep MLP input: dense features + flattened factor embeddings
        deep_in = dense_in + len(sparse_vocab_sizes) * emb_dim
        layers, prev = [], deep_in
        for h in mlp_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.deep_mlp = nn.Sequential(*layers)
        self.deep_head = nn.Linear(prev, 1)

    def forward(self, dense, sparse_ids):
        # sparse_ids: list of (B,) long tensors, length K
        linear_terms = sum(emb(sparse_ids[k]).squeeze(-1) for k, emb in enumerate(self.linear_emb))
        # Factor embeddings for FM pairwise + deep
        v = torch.stack([emb(sparse_ids[k]) for k, emb in enumerate(self.factor_emb)], dim=1)
        # v: (B, K, emb_dim). FM pairwise via the closed-form identity:
        sum_sq = v.sum(dim=1) ** 2
        sq_sum = (v ** 2).sum(dim=1)
        fm_pairwise = 0.5 * (sum_sq - sq_sum).sum(dim=-1)                   # (B,)
        y_fm = self.bias + linear_terms + fm_pairwise
        # Deep stream reads the same embeddings
        deep_in = torch.cat([dense, v.flatten(start_dim=1)], dim=-1)
        y_deep = self.deep_head(self.deep_mlp(deep_in)).squeeze(-1)
        return torch.sigmoid(y_fm + y_deep)
```

Note the closed-form pairwise sum — three lines, not a double loop. This is why DeepFM scales to hundreds of features: the FM component is `O(K × d)`, not `O(K² × d)`.

## xDeepFM — the Compressed Interaction Network

DeepFM captures **second-order** interactions explicitly (pairwise) and higher-order interactions implicitly (via the deep MLP). xDeepFM makes **all orders** explicit via the Compressed Interaction Network (CIN).

### The bit-wise vs vector-wise distinction

A central contribution of xDeepFM is the vocabulary:

- A **bit-wise** interaction treats each embedding dimension as an independent feature. An MLP over flattened embeddings is bit-wise: it can learn interactions between `v_1[3]` and `v_2[7]` (dimension 3 of feature 1 crossed with dimension 7 of feature 2). The "bit" here is a single embedding coordinate.
- A **vector-wise** interaction preserves the per-feature grouping. FM's pairwise `⟨v_i, v_j⟩` is vector-wise: all dimensions of `v_i` interact with all dimensions of `v_j` jointly, not independently.

The paper's argument: vector-wise interactions align better with the *semantic* feature structure (a user-id's full embedding has a meaning that a single coordinate does not), and they are more sample-efficient when the number of features is large relative to the training data. CIN is the vector-wise explicit-interaction primitive xDeepFM introduces.

### CIN algorithm

Let `X^0 ∈ R^{K × d}` be the matrix of sparse-feature embeddings — one row per feature, `d` dims each. CIN builds a sequence of hidden "feature maps" `X^1, X^2, …, X^L`, each a matrix of some `H_l × d`, by an iterated **outer-product + 1D-convolution** step:

```
Z^l = X^0 ∘ X^{l-1}                         # outer product along the feature axis
                                            # Z^l ∈ R^{H_{l-1} × K × d}
X^l[h, :] = Σ_{i, j} W_l[h, i, j] · Z^l[i, j, :]   for h = 1 … H_l
                                            # 1D convolution across the (i, j) feature pairs
```

Three things to see:

1. **Outer product.** `X^0 ∘ X^{l-1}` produces, for every pair `(i, j)` of features in `X^0` and `X^{l-1}`, an element-wise (Hadamard) product of their embedding vectors. This is `H_{l-1} × K` vector-wise pairwise interactions — the explicit order `l + 1` crosses.
2. **1D convolution.** The learnable weights `W_l` sum these pairwise products weighted by per-pair coefficients; each output `X^l[h, :]` is a weighted linear combination of the `H_{l-1} × K` pairwise products. The weights are *dimension-independent* — the same scalar `W_l[h, i, j]` is applied across all `d` embedding dimensions, preserving the vector-wise property.
3. **Depth increases interaction order.** `X^1` captures second-order interactions (products of two feature embeddings). `X^2` reads `X^0 × X^1`, giving three-order. `X^L` captures `(L+1)`-order interactions explicitly.

The CIN output is a sum-pooling over `d` of each `X^l`, concatenated across all layers, then linearly projected to the logit:

```
p^l = sum_d X^l[:, d]                       # p^l ∈ R^{H_l}, one scalar per feature-map row
p = concat(p^1, p^2, …, p^L)                # all orders stacked
y_CIN = w^T · p + b
```

### xDeepFM architecture

```
                           ┌──────────────────┐
sparse ids ────▶ embed ──▶ │  Linear          │─┐
                           │  (FM linear      │ │
                           │   term)          │ │
                           └──────────────────┘ │
                                                │
                           ┌──────────────────┐ │
sparse ids ────▶ embed ──▶ │  CIN             │─┤
                           │  (explicit high- │ │
                           │   order,         │ │
                           │   vector-wise)   │ │
                           └──────────────────┘ │
                                                ▼
                                           ┌───────────┐
                                           │ sigmoid   │─▶ p(click)
                                           └───────────┘
                                                ▲
                           ┌──────────────────┐ │
sparse ids ────▶ embed ──▶ │  Deep MLP        │─┘
dense feats ─────────────▶ │  (implicit,      │
                           │   bit-wise)      │
                           └──────────────────┘
```

The final logit is:

```
y = y_linear + y_CIN + y_deep
```

with a single sigmoid over the sum.

### CIN hyperparameters

Lian et al. report their best Criteo results with:

- `H_l` (number of feature maps per CIN layer) in `[100, 200, 100]` — three CIN layers.
- Embedding dim `d = 10` in the paper's experiments (very small by DLRM standards — 2018 hardware).
- Deep MLP: three layers, `[400, 400, 400]`.
- All streams joint-trained with Adam, BCE loss, early-stopped on validation AUC.

The CIN parameter count is `Σ_l H_{l-1} × K × H_l` — on Criteo with `K = 39`, three layers of 100 feature maps, this is ~1.2 M parameters for CIN alone. Not big — the embeddings dominate — but nontrivial compared to a plain DLRM's zero-parameter pairwise-dot interaction.

### CIN vs FM vs DCN — orders captured

| Model | Order of explicit interactions | Granularity |
|---|---|---|
| FM / DeepFM | Pairwise (2) | Vector-wise |
| DCN / DCN v2 | Arbitrary (up to depth `L`) | Bit-wise |
| CIN / xDeepFM | Arbitrary (up to depth `L`) | Vector-wise |
| DLRM pairwise-dot | Pairwise (2) | Vector-wise |
| Plain MLP | Implicit, all orders | Bit-wise |

Chapter 05 fills in the DCN rows — the key insight is that CIN and the cross-net are both arbitrary-order, but they differ in granularity, and the two can be composed.

## Where each one lives in production

- **DeepFM.** Shipped widely in Chinese tech — Huawei (the paper's authors), Alibaba, Tencent — on ad-ranking surfaces. The combination of "automatic second-order crosses + MLP for higher-order" is good enough for many surfaces without the CIN cost.
- **xDeepFM.** Widely cited; less common in open-source production configurations than DCN v2. CIN is more expensive than cross-net at the same interaction order, and the paper's results show DCN-style architectures edging it out on many public benchmarks. Modern open-source toolkits (`DeepCTR`, `FuxiCTR`) ship xDeepFM as a comparator rather than a default.

In 2026 practice, a greenfield ranker-team will usually prototype with DLRM + DCN v2 first; DeepFM/xDeepFM is more commonly seen in older deployments and in papers that argue for a specific interaction primitive.

## Common failure modes

- **FM closed-form numerical instability.** The identity `0.5 × (sum²  - sum of squares)` works fine for moderate `d` but can produce catastrophic cancellation when the embedding norms are large and nearly equal. A fix: normalise embeddings or compute the identity in FP32 even when training in FP16.
- **Shared-vs-separate embedding ambiguity.** The DeepFM paper is explicit that the FM and deep streams share embeddings. A common bug is to split them (one embedding table for FM, one for deep); this makes the model equivalent to Wide & Deep with an FM wide stream and loses the shared-representation benefit. Fix: audit the model definition to ensure a single embedding lookup per sparse feature feeds both streams.
- **CIN exploding or vanishing.** At higher depths, the iterated outer products can explode or vanish in magnitude. The paper mitigates with batch normalisation between CIN layers; subsequent reproductions report residual connections (`X^l = X^l + α · X^{l-1}`) stabilise training further.
- **xDeepFM parameter count blow-up.** Setting `H_l` too high at every layer blows up parameter count quadratically (`H_{l-1} × K × H_l`). The paper's recipe keeps `H_l ≤ 200`; deeper is rarely productive.

## What this chapter has not covered

- **The cross-network family** (DCN, DCN v2) — the explicit-interaction competitor to CIN. Chapter 05.
- **AutoInt** (Song et al., CIKM 2019) — attention-based explicit interaction layer. Not in this module; worth knowing it exists as an alternative to CIN / cross-net.
- **Field-aware FM** (FFM, Juan et al. 2016) — the FM variant with field-specific embeddings. The precursor to the DeepFM / xDeepFM line.
- **Serving-time compilation** of FM and CIN layers. mod-111 territory.

## Summary

- **DeepFM** (Guo et al. 2017) replaces Wide & Deep's hand-engineered wide stream with a Factorisation Machine (FM) that shares embeddings with the deep MLP — automatic pairwise cross-feature discovery, no manual feature engineering.
- The FM pairwise sum uses the closed-form identity `0.5 × (sum² - sum of squares)` to avoid `O(K²)` compute.
- **xDeepFM** (Lian et al. 2018) adds the **Compressed Interaction Network (CIN)** — iterated outer products + 1D convolution — to make **arbitrary-order feature interactions** explicit and **vector-wise**.
- The vector-wise vs bit-wise distinction (xDeepFM's framing) separates CIN (vector-wise) from MLPs and cross-nets (bit-wise) and matters for sample efficiency on sparse tabular data.
- In 2026 practice, DCN v2 (chapter 05) has largely displaced CIN as the explicit-interaction primitive of choice, but xDeepFM remains a strong baseline and is the natural comparator in any explicit-interaction ablation.

Chapter 05 builds the cross-network family — DCN and DCN v2 — and names the explicit-vs-implicit trade-off from the cross-net side of the taxonomy.
