# Two-Tower Retrieval and Sampled Softmax

## Motivation

The dominant dense retriever in production recsys is the **two-tower neural retrieval model**. A user tower produces a `d`-dim vector from user and context features; an item tower produces a `d`-dim vector from item features; the retrieval score is their dot product. Serving is `top-K dot-product` via an ANN index (chapters 04–05) over the pre-materialised item embeddings.

The architecture is the result of two decades of convergence. Shallow matrix factorisation (mod-102 chapter 02) is the degenerate case where both "towers" are identity lookups into embedding tables. Deep candidate generation with sampled-softmax dates to Covington, Adams & Sargin, *Deep Neural Networks for YouTube Recommendations*, RecSys 2016. The sampling-bias correction that makes in-batch softmax correct at scale is Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019. The production serving recipe — including hard-negative mining, hybrid retrieval, and ANN deployment — is Huang et al., *Embedding-based Retrieval in Facebook Search*, KDD 2020. A different flavour, trained with word2vec-style skip-gram on session sequences, is Grbovic & Cheng, *Real-time Personalization using Embeddings for Search Ranking at Airbnb*, KDD 2018.

This chapter builds the two-tower from first principles. Chapter 03 fills in the negatives strategy — the one decision that most separates papers-that-work from papers-that-don't.

## The two-tower, formally

Let `x ∈ X` be a user context (user features + request context) and `y ∈ Y` be a candidate item. Let `|Y|` be the catalog size. We learn:

- A **user encoder** `u(x; θ_u) ∈ R^d`.
- An **item encoder** `v(y; θ_v) ∈ R^d`.
- A **scoring function** `s(x, y) = u(x) · v(y)`.

The parameters are trained to make `s(x, y⁺)` large on observed positive pairs and small on items the user did not interact with. "Did not interact with" is where the whole design lives — chapter 03 is about picking *which* items.

### Why two towers and not one network over `(x, y)`

A cross-network `f(x, y)` is strictly more expressive — the ranker in mod-105 is exactly that shape. But cross-networks cannot be served via ANN because the score cannot be factored into independent per-user and per-item work. The two-tower constraint is the price of being able to pre-compute `v(y)` for every item once, and do only one `u(x)` + ANN query per request. Any cross between the user and item features *must* happen inside one of the towers or inside the eventual ANN score; the retriever architecture buys indexability at the cost of expressivity.

Mod-101 names this trade-off explicitly: retrieval optimises recall under tight compute; the fine-ranker (mod-105) is where cross-features earn their keep.

## The softmax objective

The most common training objective is **sampled softmax** over the catalog. The *full* softmax is:

```
P(y | x) = exp(s(x, y)) / sum over y' in Y  of exp(s(x, y'))
```

The log-likelihood of a positive pair `(x, y⁺)` is:

```
L(x, y⁺) = -s(x, y⁺) + log sum_{y' in Y} exp(s(x, y'))
```

This is intractable to compute exactly when `|Y|` is 10⁶ or 10⁹. Two standard workarounds:

- **Sampled softmax with explicit negatives.** Sample `K` items from a proposal distribution `q(y)` and approximate the normalising constant. The gradient is unbiased when the logits are corrected for `q`. (Jean, Cho, Memisevic, Bengio, *On Using Very Large Target Vocabulary for Neural Machine Translation*, ACL 2015; Bengio & Senécal, *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model*, IEEE TNNLS 2008.)
- **In-batch negatives.** Treat every *other* item in the mini-batch as a negative for the current example. This is the recipe the YouTube 2016 paper and the Yi et al. 2019 paper standardise. It is almost free — the item tower output is already computed for every positive in the batch, so the scores `u(x_i) · v(y_j)` form a batch-size × batch-size matrix with the positives on the diagonal. The negatives come from the batch "for free".

### In-batch negatives, as a tensor

Let `B` be the batch size. Compute:

```
U = stack([u(x_i) for i in 1..B])      # B × d
V = stack([v(y_i) for i in 1..B])      # B × d  (y_i is the positive for user x_i)
S = U @ V^T                             # B × B — score of every (user, item) pair in the batch
```

The row `i` of `S` is the score of user `x_i` against all `B` items in the batch. The positive is `S[i, i]`; the negatives are `S[i, j]` for `j ≠ i`. The softmax cross-entropy is:

```
L = -mean_i log( exp(S[i, i]) / sum_j exp(S[i, j]) )
```

This is the classical in-batch sampled softmax: one dense `B × B` score matrix per batch, one log-softmax over each row, mean over the batch.

The payoff is huge — **no extra item-tower evaluations are needed for the negatives**. The pitfall is the Yi et al. 2019 paper's whole subject: the proposal distribution is the *in-batch item distribution*, which is heavily popularity-skewed. Without correction, the model learns to suppress popular items because they appear as negatives disproportionately often.

## The Yi-et-al sampling-bias correction

The sampled-softmax theorem (Bengio-Senécal) says that if you sample negatives from a proposal distribution `q(y)` and want an unbiased estimator of the full softmax gradient, you must correct the logits with `−log q(y)`:

```
s_corrected(x, y) = s(x, y) - log q(y)
```

When negatives are drawn from the *batch*, the proposal distribution is the empirical distribution of items *in the batch* — which, for a batch sampled from the stream of user interactions, is proportional to the item's **frequency in the stream**. That is item popularity. Yi et al.'s central contribution is a *streaming frequency estimator* that estimates `log p_j` for every item `j` seen in training *without a global pass over the catalog*:

- Maintain two hash arrays `A[h]` (last step item `h` was seen) and `B[h]` (number of steps between last two observations of item `h`).
- At step `t`, when item `j` arrives, update `A[h(j)] ← t` and `B[h(j)] ← α · (t − A[h(j)]) + (1 − α) · B[h(j)]`.
- Estimate `p_j ≈ 1 / B[h(j)]`.

The corrected score used in training is:

```
s_hat(x, y) = u(x) · v(y) - log p_y
```

with the softmax applied over `s_hat`. At serving time, you drop the correction — the ANN retrieves on the raw dot product `u(x) · v(y)`.

The intuition: subtracting `log p_y` during training removes the "popular items are negatives more often" pressure, so the model stops suppressing them. At serving time, popularity is a *useful* ranker feature, so you let the raw dot product reflect it (or you enforce debiasing elsewhere, e.g. the policy layer or the exposure-fairness module in mod-112).

### Why this correction specifically

The alternative — "sample uniformly from the catalog" — is unbiased out of the box but statistically inefficient. Uniform negatives are mostly easy. The in-batch proposal is sample-efficient (many informative negatives per batch) at the cost of the correction term. Sampled-softmax with learned-proposal (adaptive sampling) is the other direction, but the in-batch recipe is what every open-source implementation ships.

## Tower architectures

The towers themselves are relatively standard feed-forward or attention-based networks. The architectural budget is almost always on the user side; item-side networks are usually simpler.

### The user tower

Inputs are everything mod-103 called user, context, and interaction features:

- Dense features (counts, rates, engagement statistics) → normalised.
- Sparse / categorical features (country, device, language) → embedded.
- Sequential features (last N clicked items) → average-pooled embedding, or an attention-weighted pool, or a sequence encoder (chapter mentions mod-106 for the sequential-recsys depth).
- Content embeddings propagated from peer features (image embedding for the user's last-seen video thumbnail).

The concatenation is passed through a few MLP layers with `tanh` or `GELU`, and the final linear layer projects to `d`. The YouTube 2016 paper uses a 3-layer MLP with ReLU; Yi et al. 2019 uses a similar depth; Huang et al. (Facebook EBR 2020) uses a few-layer MLP and documents the tower-architecture ablation.

Key tower design decisions a level-40 engineer makes:

- **Embedding dimension `d`.** Typical production is 32–128. Larger `d` is marginally better for recall but costs online-store bytes per item and quadratically more ANN compute. Facebook EBR reports `d = 64` as a sweet spot for their search surface.
- **L2 normalisation of outputs.** Whether `u(x)` and `v(y)` are L2-normalised before the dot product. Normalised outputs make the score a cosine similarity, bound in `[-1, 1]`, and make the softmax temperature a meaningful hyperparameter. Most production recipes normalise and use a temperature `τ ≈ 0.05 – 0.2`.
- **Sequence encoder choice.** Mean pool is the baseline; attention pool is a cheap win; a full transformer is mod-106 territory.

### The item tower

Inputs:

- Item id (via a hash-embedding or a learned embedding table).
- Item categorical features (category, brand, creator id, language).
- Item dense features (age, engagement rates, price, duration).
- Item content embeddings (NLP title/description embedding; CV thumbnail embedding).

Both towers typically share **nothing** — there is no weight sharing. The exception is if the catalog and query vocabulary overlap (e.g. a Q&A or passage-retrieval setting, which is `rag-engineer` territory). In recsys the user and item feature spaces are disjoint, so the towers have independent parameters.

### Temperature and L2 normalisation together

With L2-normalised outputs:

```
s(x, y) = u(x) · v(y)   with ||u(x)|| = ||v(y)|| = 1
         ∈ [-1, 1]

logit(x, y) = s(x, y) / τ
```

The softmax then operates on logits in a sensible range. Without L2 normalisation, raw dot-product magnitudes vary by orders of magnitude and the softmax temperature loses its meaning. This is one of the small-but-high-leverage choices — the whole popularity-correction plot can be dominated by an unnormalised-tower temperature bug.

## The reference stack (TFRS + the Keras recipe)

The TensorFlow Recommenders (TFRS) library ships the canonical two-tower recipe with in-batch softmax. The minimal skeleton:

```python
import tensorflow as tf
import tensorflow_recommenders as tfrs

class UserTower(tf.keras.Model):
    def __init__(self, vocab_sizes, d=64):
        super().__init__()
        self.user_id_emb = tf.keras.layers.Embedding(vocab_sizes["user_id"], d)
        self.country_emb = tf.keras.layers.Embedding(vocab_sizes["country"], d)
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(d, activation=None),
        ])

    def call(self, feats):
        x = tf.concat([self.user_id_emb(feats["user_id"]),
                       self.country_emb(feats["country"])], axis=-1)
        x = self.mlp(x)
        return tf.math.l2_normalize(x, axis=-1)


class ItemTower(tf.keras.Model):
    def __init__(self, vocab_sizes, d=64):
        super().__init__()
        self.item_id_emb = tf.keras.layers.Embedding(vocab_sizes["item_id"], d)
        self.cat_emb = tf.keras.layers.Embedding(vocab_sizes["category"], d)
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(d, activation=None),
        ])

    def call(self, feats):
        x = tf.concat([self.item_id_emb(feats["item_id"]),
                       self.cat_emb(feats["category"])], axis=-1)
        x = self.mlp(x)
        return tf.math.l2_normalize(x, axis=-1)


class TwoTower(tfrs.Model):
    def __init__(self, user_tower, item_tower, candidates, item_frequencies):
        super().__init__()
        self.user_tower = user_tower
        self.item_tower = item_tower
        self.task = tfrs.tasks.Retrieval(
            metrics=tfrs.metrics.FactorizedTopK(
                candidates=candidates.batch(128).map(item_tower)
            ),
            # Yi et al. 2019 correction:
            remove_accidental_hits=True,
            temperature=0.05,
        )
        self.item_frequencies = item_frequencies   # tf.Tensor shaped [num_items]

    def compute_loss(self, feats, training=False):
        u = self.user_tower(feats)
        v = self.item_tower(feats)
        # log-q correction via candidate_sampling_probability:
        item_ids = feats["item_id"]
        q = tf.gather(self.item_frequencies, item_ids)   # p_j estimate per positive
        return self.task(u, v, candidate_sampling_probability=q, compute_metrics=not training)
```

Two production-critical flags:

- `remove_accidental_hits=True` — when an in-batch negative happens to equal the positive (collision), the corresponding logit is masked to −∞ before softmax. Without this, the model receives conflicting gradient on the same `(x, y)` pair in the same batch.
- `candidate_sampling_probability=q` — passes the Yi et al. frequency estimates into the TFRS retrieval task, which subtracts `log q` from the logits internally. This is the one call that turns in-batch softmax into the Yi et al. sampling-bias-corrected variant.

The analogous PyTorch recipe is nearly identical in shape — the only difference is that you implement the `B × B` score matrix and the masked log-softmax yourself (or use `torch.nn.functional.cross_entropy` with the diagonal as labels after adding `-log q` to each column).

## Serving: offline embedding materialisation, online user embedding, ANN lookup

At serving time:

1. **Offline — materialise item embeddings.** Run `v(y)` over every item in the catalog. Store `(item_id, v(y))` in the ANN index (chapter 04–05). This is a batch job run on a cadence matched to the item-side freshness class from mod-103 — typically daily for stable catalogs, more often for fast-moving ones.
2. **Online — compute user embedding.** Read user features from the online store (mod-103); run `u(x)`. Latency is a few milliseconds on modern CPU / GPU for a small MLP.
3. **Online — ANN query.** Query the ANN index with `u(x)` for `top-K` under inner product (or cosine if L2-normalised). Return `(item_id, score)` tuples.
4. **Online — policy filter + fan-in.** The dedup-and-fan-in layer from chapter 01 takes it from here.

The *invariant* is that the score at serving time is *exactly* the dot product of the tower outputs the model was trained to maximise. Any discrepancy — a different normalisation, a different embedding table, a stale embedding file — is a training-serving skew mod-103 chapter 07 is designed to catch.

## What the chapter has not covered

- The **negatives strategy** past in-batch softmax — mixed negatives, hard-negative mining, popularity-corrected mixing. Chapter 03.
- The **ANN library** the item embeddings are served from — FAISS, ScaNN, HNSW, Annoy. Chapters 04–05.
- The **graph flavour** of the item tower — PinSage, LightGCN. Chapter 06.
- The **multi-interest** variant where the user tower emits more than one vector. Chapter 08.
- The **hybrid lexical + dense** fan-in at serving time. Chapter 07.
- The **replay-and-reindex playbook** — how you redeploy the item embeddings when a model changes without breaking recall. Chapter 09.

Each of those is a decision the level-40 engineer owns on top of the two-tower spine this chapter built.

## Summary

- The two-tower is the canonical dense retriever: user tower + item tower + dot-product score, served via an ANN index over pre-materialised item embeddings.
- The architecture buys *indexability* (one user query, millions of items in sublinear time) at the cost of *expressivity* (no cross-features between user and item inside the retriever).
- Training is almost always **in-batch sampled softmax**. The in-batch proposal distribution is popularity-skewed, so Yi et al. 2019's **sampling-bias correction** — subtract `log q_y` from the logits where `q_y` is a streaming frequency estimate — is a necessary piece of the recipe, not an optional one.
- L2 normalisation and a temperature `τ ≈ 0.05 – 0.2` are the standard conditioning on top of the softmax. The `remove_accidental_hits` flag masks in-batch label collisions.
- Serving decomposes into: offline item-embedding materialisation, online user-embedding computation, online ANN query, and the dedup-and-fan-in from chapter 01.
- Open source reference: TFRS (`tfrs.tasks.Retrieval` with `candidate_sampling_probability`). PyTorch variants reproduce the `B × B` matmul + masked log-softmax by hand.

Chapter 03 is the one decision this chapter deferred: *how* you pick the negatives when in-batch is not enough.
