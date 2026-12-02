# Factorization Machines and the Bridge to Deep Feature Interaction

## Motivation

Matrix factorization (chapters 02–04) learns one embedding per user ID and one per item ID. The whole feature palette is reduced to two categorical variables. Real ranking features are much richer — recency, device, country, time-of-day, category, brand, genre, budget, dietary tag, delivery radius — and most of them are categorical. **Factorization Machines** (Rendle, *Factorization Machines*, ICDM 2010; follow-up journal in ACM TIST 2012) extend MF to **arbitrary sets of categorical features** while preserving the linear training cost and the dot-product scoring shape.

FM is the piece of the recsys puzzle that bridges "classical collaborative filtering" (user ID × item ID) and "deep learning–based ranking" (the full feature palette). Every production deep ranker since Wide & Deep (Cheng et al., DLRS 2016) implicitly or explicitly embeds the FM idea. DeepFM (Guo et al., IJCAI 2017), xDeepFM (Lian et al., KDD 2018), AutoInt (Song et al., CIKM 2019), DCN v2 (Wang et al., WWW 2021), and DLRM (Naumov et al., 2019) all share the same core: *learn embeddings per feature value and model interactions via dot products*. If you understand FMs, you can read any of those papers in one sitting.

## Core concept: feature-wise embeddings and pairwise interactions

Input to an FM is a feature vector $x \in \mathbb{R}^n$ where $n$ is the total number of **features**. In practice $x$ is highly sparse — one-hot or multi-hot encodings of categorical variables, possibly plus a few dense real-valued features. For a MovieLens-style example, the feature vector might look like:

```
features = [user_id=42, movie_id=1337, genre=action, genre=sci-fi, hour_of_day=20, device=mobile]
```

A degree-2 FM scores the example as:

$$
\hat y(x) = w_0 + \sum_{i=1}^n w_i x_i + \sum_{i=1}^n \sum_{j=i+1}^n \langle v_i, v_j \rangle x_i x_j
$$

- $w_0 \in \mathbb{R}$ is the global bias.
- $w_i \in \mathbb{R}$ is a per-feature linear weight.
- $v_i \in \mathbb{R}^k$ is a per-feature **embedding vector** of size $k$.
- The last term is the pairwise interaction: for every pair of features, the score adds $\langle v_i, v_j \rangle$ times the product of their activations.

Two equivalences make this a direct generalisation of MF:

- **MF is the special case** where the only features are user ID and item ID. The pairwise term reduces to $\langle v_u, v_i \rangle$, which is $P_u \cdot Q_i$.
- **Linear regression** is the special case where $k = 0$ (no interaction term).

## Why FM, not plain polynomial regression

A degree-2 polynomial over $n$ features has $O(n^2)$ parameters — one per pair. For categorical features one-hot encoded into $n \sim 10^8$ dimensions (user IDs + item IDs + everything else), that is $10^{16}$ parameters: infeasible, and most pairs occur zero times in the training set anyway.

FM replaces the $O(n^2)$ pair-specific weight with a **factorised** approximation: each feature $i$ gets a single $k$-dimensional embedding $v_i$; the pair weight is $\langle v_i, v_j \rangle$. Parameter count drops to $O(nk)$. More importantly, **two feature pairs that never co-occur in training can still share information through the embedding space** — the embeddings of "user 42" and "movie 1337" are learned from every other pair those features participate in.

This is the same trick that makes dense embeddings work in two-tower retrieval and in every deep recsys. FM is where recsys first saw it formalised.

## Linear-time scoring

The naive pairwise sum is $O(n^2 k)$ per example. Rendle's key algebraic identity reduces it to $O(nk)$:

$$
\sum_{i=1}^n \sum_{j=i+1}^n \langle v_i, v_j \rangle x_i x_j = \frac{1}{2} \sum_{f=1}^k \left( \left(\sum_{i=1}^n v_{i,f} x_i\right)^2 - \sum_{i=1}^n v_{i,f}^2 x_i^2 \right)
$$

Each factor $f$ of the embedding is a quadratic form that can be computed in two $O(n)$ sums. Because $x$ is sparse, the practical cost is $O(k \cdot \text{nnz}(x))$ — linear in the number of non-zero features in the example. This is the property that lets FMs train and score in the same latency budget as linear logistic regression.

## Training

Three loss shapes dominate:

- **Regression** (squared error) for explicit-rating data.
- **Binary classification** (logistic / BCE) for implicit feedback or binary labels like click / no-click. This is the dominant choice in production CTR prediction.
- **Pairwise ranking (BPR, chapter 04)** when ordering is the objective.

SGD, Adam, and ALS-style coordinate descent all work. The Rendle paper derives ALS updates for FM; in practice the SGD / Adam variants dominate open-source implementations.

## Reference implementations

### libFM (Rendle)

The original reference implementation. Written in C++. Source: <https://github.com/srendle/libfm> and docs at <http://www.libfm.org>. Trains regression, classification, and BPR objectives with SGD, ALS, and MCMC optimisers. Still the fastest CPU FM for its shape.

### xLearn

A performant, more modern C++ FM / Field-aware FM trainer with Python bindings. Source: <https://github.com/aksnzhy/xlearn>. Supports FM, Field-aware FM (FFM), and linear models. Historically the library of choice for Kaggle CTR-prediction competitions.

### pytorch-fm

A modern PyTorch reference implementation covering FM, FFM, DeepFM, xDeepFM, AutoInt, DCN, and DLRM in one codebase. Source: <https://github.com/rixwew/pytorch-fm>. Useful for teaching because the implementation is small enough to read in a single file.

### Cornac

Cornac's `FM` wraps the Rendle objective inside Cornac's benchmarking framework, making it the natural slot for a classical FM baseline against BPR, WMF, and NCF on the same split.

### A one-screen PyTorch FM

```python
import torch
from torch import nn

class FactorizationMachine(nn.Module):
    def __init__(self, num_features, k):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Embedding(num_features, 1)
        self.v = nn.Embedding(num_features, k)
        nn.init.normal_(self.w.weight, std=0.01)
        nn.init.normal_(self.v.weight, std=0.01)

    def forward(self, feature_indices, feature_values):
        # feature_indices, feature_values: (B, F) — F non-zero features per example
        linear = self.w(feature_indices).squeeze(-1) * feature_values
        linear_term = linear.sum(dim=1)
        v = self.v(feature_indices) * feature_values.unsqueeze(-1)   # (B, F, k)
        square_of_sum = v.sum(dim=1).pow(2)                           # (B, k)
        sum_of_square = v.pow(2).sum(dim=1)                           # (B, k)
        pair_term = 0.5 * (square_of_sum - sum_of_square).sum(dim=1)  # (B,)
        return self.w0 + linear_term + pair_term
```

This is the entire FM. Everything that follows (DeepFM, xDeepFM, DLRM) is additions on top of this scaffold.

## Field-aware Factorization Machines

A FM assigns one embedding $v_i$ per feature value regardless of which other feature it interacts with. Field-aware FMs (Juan, Zhuang, Chin, Lin, *Field-aware Factorization Machines for CTR Prediction*, RecSys 2016) relax this: each feature value learns a separate embedding **for each other field it interacts with**.

- Parameters jump from $O(nk)$ to $O(nFk)$ where $F$ is the number of fields.
- Quality on dense CTR-style data (Criteo, Avazu) improves materially but at a non-trivial compute and memory cost.
- xLearn and libffm are the canonical implementations.
- FFM was the dominant winner of pre-deep CTR Kaggle competitions (Criteo Display Ads 2014, Avazu 2015) — a historical marker for how far feature-interaction modelling could push a linear-ish model before deep architectures took over.

## From FM to deep: Wide & Deep, DeepFM, xDeepFM, DCN v2, DLRM

Each successor keeps the FM core and adds a deep network on top. The mental model is **FM = shallow feature-interaction block; deep model = FM block + MLP**.

- **Wide & Deep** (Cheng et al., DLRS 2016). Linear "wide" part (hand-engineered cross-features) plus a deep MLP. Does *not* share embeddings between parts. Early sign that mixing memorisation (wide) and generalisation (deep) matters.
- **DeepFM** (Guo et al., IJCAI 2017). FM and deep MLP that **share** the same feature embeddings. Removes the manual cross-feature engineering of Wide & Deep.
- **xDeepFM** (Lian et al., KDD 2018). Adds the Compressed Interaction Network (CIN) — explicit vector-wise higher-order interactions beyond the pairwise FM.
- **AutoInt** (Song et al., CIKM 2019). Self-attention over feature embeddings as the interaction mechanism — a transformer encoder restricted to feature tokens.
- **DCN v2** (Wang et al., WWW 2021). "Deep & Cross" architecture with explicit polynomial-cross layers; retained by Google in production.
- **DLRM** (Naumov et al., Facebook, 2019). FM-style pairwise interactions on top of per-feature embeddings, plus a dense MLP above; Facebook's reference deep recsys architecture, canonical primary source for DLRM-style sharded embedding tables.

Depth on these lives in mod-105. The point of calling them out here is that the entire deep-recsys ranking family **is the FM feature-interaction idea plus a deep tower**. You cannot read those papers without the FM formulation in your head.

## Where FM shows up in the cascade

- **As a fine ranker on tabular CTR-prediction surfaces.** FM and FFM were the dominant ranker shape at ad networks and e-commerce through the 2014–2018 era. Still a credible baseline today.
- **As a feature-interaction block inside a deep ranker.** DeepFM / xDeepFM / DLRM style.
- **As the retrieval scorer for cold-start candidates.** Because FM learns an embedding per feature value, items with zero interactions can still be scored via their content / metadata features — the hybrid-CF-plus-content hybridisation chapter 07 picks up more fully.
- **In causal / counterfactual recsys baselines.** FM is a natural choice for inverse-propensity-weighted estimators because the feature palette is explicit — mod-107 revisits this.

## Common pitfalls

- **Hashing collisions on high-cardinality features.** FM libraries typically hash feature IDs into a bucket (`xlearn`, `libfm`, tensor-based implementations all do this). Too few buckets collides frequent features and tanks quality. Too many buckets wastes memory. Collisionless ID embeddings are the Monolith (Liu et al., 2022) fix.
- **Scaling real-valued features into the same regime as one-hots.** FM sums products $v_i x_i$; a continuous feature with values in [0, 10⁶] dominates the sum. Bucketise, log-transform, or standardise.
- **Over-regularising the biases.** Linear bias terms $w_i$ carry the per-feature popularity signal and should usually be under-regularised relative to the embedding norms.
- **Confusing degree-2 FM with higher-order models.** FM as formulated is pairwise only. Higher-order FM (Rendle 2010 appendix) and xDeepFM / AutoInt / DCN v2 are the generalisations. If you need triple-interaction behaviour, FM-alone will not deliver it.

## Summary

- Factorization Machines (Rendle, ICDM 2010) learn a $k$-dimensional embedding per feature value and score any example by summing pairwise dot products between embeddings.
- The algebraic identity makes scoring $O(k \cdot \text{nnz}(x))$ — linear in the sparse feature count, like logistic regression.
- FM generalises MF (the user-ID × item-ID special case), handles arbitrary categorical and real-valued features, and is still a credible classical baseline on CTR-style data.
- Field-aware FM (Juan et al., RecSys 2016) relaxes the single-embedding assumption to per-field embeddings and historically dominated pre-deep CTR competitions.
- Every modern deep ranker — Wide & Deep, DeepFM, xDeepFM, AutoInt, DCN v2, DLRM — is the FM core plus a deep network on top. Reading those papers is faster once FM is internalised.
- Exercise 04 trains an FM on a tabular MovieLens feature set with libFM and/or a PyTorch reference and compares it against BPR-MF and ALS. Chapter 06 picks up Neural CF, the direct bridge from MF to deep ranking.
