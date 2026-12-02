# Wide & Deep — Memorisation + Generalisation

## Motivation

Chapter 02 built DLRM — the direct descendant of the model this chapter covers. **Wide & Deep** (Cheng et al., *Wide & Deep Learning for Recommender Systems*, DLRS 2016 / arXiv:1606.07792) is the 2016 paper that productionised the dense-plus-sparse neural ranker at Google Play. It is historically important because it was one of the first papers to show that a deep ranker *beats* carefully hand-engineered logistic regression on a real app-recommendation surface. It is architecturally important because its two-stream decomposition — **wide** (memorisation, hand-crossed features into a linear model) + **deep** (generalisation, MLP over embeddings) — is the explicit statement of a trade-off that every ranker after it inherits.

The level-40 engineer reads Wide & Deep for two reasons:

1. **Pattern-template context.** The wide side's manually-engineered cross-product features are the thing DCN (chapter 05), DeepFM (chapter 04), and xDeepFM (chapter 04) each automate in different ways. Knowing *why* feature crosses were added by hand clarifies *what* the later papers are replacing.
2. **The memorisation-vs-generalisation framing.** The phrase is Cheng et al.'s and it is still the most useful vocabulary for reasoning about ranker behaviour in production. "This model is over-memorising; it is unable to generalise to unseen `(user, item)` pairs" is a Wide-and-Deep-shaped thought even on models that look nothing like the paper.

This chapter walks the architecture, the Google Play deployment context, the joint-training choice that distinguishes it from a simple ensemble, and the two criticisms that motivated the chapter-04/05 successors.

## Memorisation vs generalisation, the paper's argument

Cheng et al. frame recommendation as a trade-off between two goals:

- **Memorisation.** Learning the *frequent co-occurrences* of feature pairs in the training data. If the training set shows that `(user_installed_netflix = 1, impression_app = hbo_max)` has a high click rate, a memorisation-biased model will light up for exactly that pair. Linear models with manually crossed features do this well: each crossed feature gets its own weight.
- **Generalisation.** Learning transferable patterns that extend to *unseen* feature combinations. The embedding-based deep component handles this: `user_installed_netflix` and `user_installed_hulu` can have similar embeddings, so the model's response to `hbo_max` is similar for both even if the second combination was rare in training.

The claim is that production recsys needs **both**. Memorisation gives precision on well-trodden combinations; generalisation gives recall on the long tail. A model with only memorisation over-fits the dense head of the distribution; a model with only generalisation smooths away the long-tail precision the business depends on. The Wide & Deep architecture is the paper's answer: one network, two streams, trained jointly.

## The architecture

```
                 ┌──────────────────┐
                 │  Wide stream     │
                 │  linear model    │
sparse ids ────▶ │  over manually-  │────┐
                 │  crossed         │    │
                 │  features        │    │
                 └──────────────────┘    │
                                         ▼
                                    ┌───────────┐
                                    │ Joint     │
                                    │ sigmoid   │─▶ p(click)
                                    │ head      │
                                    └───────────┘
                                         ▲
                 ┌──────────────────┐    │
                 │  Deep stream     │    │
sparse ids ────▶ │  embedding + MLP │────┘
dense feats ───▶ │  over            │
                 │  dense+embedded  │
                 └──────────────────┘
```

Formally:

```
# Wide stream — linear over sparse + hand-engineered crosses
y_wide = w_wide^T · x_wide + b_wide
#   x_wide includes raw sparse features AND cross-product features like
#   phi(x_i, x_j) = 1 if x_i = v_i and x_j = v_j, else 0

# Deep stream — MLP over dense features + embedded sparse features
h0 = concat(dense_features, embed(sparse_features))
h_l = ReLU(W_l h_{l-1} + b_l)   for l = 1 … L
y_deep = w_deep^T · h_L + b_deep

# Joint head
P(y = 1 | x) = sigmoid(y_wide + y_deep)
```

### The wide stream in detail

The wide stream is **a logistic-regression model**. Its parameters are per-feature (and per-cross-feature) scalar weights. The novelty is in the feature engineering, not the model class:

- **Raw sparse features.** One-hot encodings of categorical features (`user_installed_app`, `impression_app`, `user_demographic_region`).
- **Cross-product features (`phi_k(x)`).** For each hand-chosen pair of categorical features, an indicator function that fires iff the input matches a specific value combination. `cross(user_installed_netflix, impression_app)` fires for exactly one (user-has-Netflix, impression-is-X) combination; with `V_a × V_b` possible combinations, this is a huge sparse feature space.

The hand-engineered crosses are the point of the wide stream. They capture *specific co-occurrences the engineer thinks matter*. Cheng et al. document a small number of crosses for the Google Play surface — on the order of 5–20 hand-chosen pairs — not an exhaustive sweep. The wide stream is light, bounded in capacity, and highly interpretable.

### The deep stream in detail

The deep stream is the DLRM-ish side:

- **Inputs.** Dense features (user-level statistics, item-level engagement rates) concatenated with embeddings of the sparse features. Each sparse feature gets its own embedding table; vectors are concatenated into one wide input vector.
- **Architecture.** A 3-layer feed-forward MLP with ReLU activations. The paper reports layer sizes `[1024, 512, 256]` on the Google Play deployment.
- **Output.** A single linear projection to a scalar, summed with the wide stream's output before the sigmoid.

Two decisions distinguish this from a standalone deep ranker:

- **Embeddings are learned**, not separately trained. The embeddings for each sparse feature are randomly initialised and updated along with the MLP and the wide-stream weights.
- **Dense features bypass the embeddings.** They are concatenated into the first layer as-is; no bottom MLP (the DLRM innovation that comes later).

## Joint training vs ensembling

The design decision that most distinguishes Wide & Deep from "train two models separately and combine the scores" is **joint training**. Both streams share a single loss (BCE on the sigmoid output) and are optimised together with one backward pass.

Why this matters:

- **Different optimisers per stream.** The wide stream has many sparse features and is optimised with **FTRL** (Follow-the-Regularised-Leader; McMahan et al., *Ad Click Prediction: A View from the Trenches*, KDD 2013). The deep stream has dense gradients and is optimised with **AdaGrad**. Different optimisers on different parameter groups, one shared loss.
- **Capacity sharing.** Because both streams contribute to the same logit, each stream can focus its capacity where the other is weak. The deep stream doesn't need to learn exact memorisations because the wide stream handles them; the wide stream doesn't need to generalise to unseen pairs because the deep stream handles them.
- **Correct calibration.** An ensemble of two independently-trained models would need a calibration layer on top (and that layer's weights are a new parameter group to maintain). Joint training with a single sigmoid naturally calibrates: the two streams' outputs sum into one calibrated probability.

An ensemble of a wide LR and a deep MLP, with the scores combined post-hoc, is a worse design — worse metrics *and* worse calibration — than Wide & Deep's joint-trained architecture. This is the reason "ensemble the LR and the deep" is the straw man Wide & Deep argues against in the paper.

## The Google Play deployment, as context

Cheng et al. ran Wide & Deep in production on the Google Play Store's app-recommendation surface. The paper reports:

- **3.9 % relative lift in app acquisitions** over a strong LR baseline on an online A/B test.
- **No latency regression** at serving — the deep stream's MLP is cheap enough to fit inside the existing budget when the wide stream's featurisation path is shared.
- **Training-infrastructure cost** measured in Google-internal units; the paper doesn't give absolute numbers but notes the deep-stream parameter count was ~1 M (small by today's standards).

Three production details from the paper that still travel:

- **Online learning compatibility.** The paper's wide stream is designed for online training (FTRL supports it natively). The deep stream was retrained periodically (daily) and the wide stream updated continuously. This split — "retrain the deep infrequently, update the shallow continuously" — survives in several of the chapter-11 case studies.
- **Warm-start the deep stream.** On each retrain, the deep stream was warm-started from the previous week's checkpoint rather than from random init. A full cold-start retrain was prohibitively slow (feature statistics drift was slow, not fast).
- **Feature-engineering discipline.** The paper lists specific crosses by name: `AppCategory × UserDemographics`, `InstalledApps × ImpressionApp`. This is the piece the later papers automate: DeepFM, DCN v2, and xDeepFM each propose an architecture that discovers useful crosses without a human picking them.

## Where Wide & Deep succeeded, where it was superseded

Wide & Deep's *successes* persisted — DLRM (chapter 02) and every deep ranker since adopts the "dense+sparse+MLP" shape Wide & Deep pioneered, and the memorisation-vs-generalisation framing is the vocabulary of ranker-design conversations. Wide & Deep's *limitations* motivated the chapters that follow:

- **The wide stream requires manual feature engineering.** For any new surface, an engineer has to hand-pick the cross-product features. On a modern recsys with hundreds of features, this is expensive and quickly stale. **DeepFM** (chapter 04) and **DCN** (chapter 05) each replace the hand-engineered wide stream with an architecture that learns the crosses from data.
- **Only two-way crosses in the wide stream.** The paper's crosses are pairwise (`user_installed_app × impression_app`). Three-way or four-way crosses are possible in principle (`user_region × impression_app × device`) but combinatorially expensive and never implemented in the Google Play deployment. **xDeepFM** (chapter 04) and **DCN v2** (chapter 05) both extend to arbitrary-order crosses explicitly.
- **No interaction between the deep stream's embeddings.** The deep stream concatenates embeddings and feeds them into an MLP; the MLP is responsible for discovering any interactions between them. **FM-style interaction heads** (DeepFM) and **cross-network interactions** (DCN v2) explicitly compute these interactions on top of the embeddings, not through MLP depth alone.

In 2026, Wide & Deep is rarely shipped as-is on a greenfield surface. The historical importance remains — the shape every modern ranker inherits — but the state-of-the-art has moved to the chapter-04 and chapter-05 architectures. Where Wide & Deep still appears is in: (a) an incremental deployment path from an existing LR baseline (the wide stream is identical to the LR), and (b) a pedagogical floor every ranker-family ablation uses as a control.

## A minimal PyTorch Wide & Deep

```python
import torch
import torch.nn as nn


class WideAndDeep(nn.Module):
    def __init__(
        self,
        wide_feature_dim,          # total dim of raw + crossed sparse features
        sparse_vocab_sizes,        # for the deep stream
        emb_dim,
        dense_in,
        deep_mlp_sizes,            # e.g. [1024, 512, 256]
    ):
        super().__init__()
        self.wide = nn.Linear(wide_feature_dim, 1)
        self.embeddings = nn.ModuleList(
            [nn.Embedding(v, emb_dim) for v in sparse_vocab_sizes]
        )
        deep_in_dim = dense_in + emb_dim * len(sparse_vocab_sizes)
        layers = []
        prev = deep_in_dim
        for h in deep_mlp_sizes:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.deep_mlp = nn.Sequential(*layers)
        self.deep_out = nn.Linear(prev, 1)

    def forward(self, wide_features, dense, sparse_ids):
        # wide_features: (B, wide_feature_dim), typically sparse-encoded
        # sparse_ids: list of (B,) long tensors
        y_wide = self.wide(wide_features).squeeze(-1)                        # (B,)
        embs = [emb(sparse_ids[k]) for k, emb in enumerate(self.embeddings)]
        deep_in = torch.cat([dense] + embs, dim=-1)                          # (B, deep_in_dim)
        y_deep = self.deep_out(self.deep_mlp(deep_in)).squeeze(-1)           # (B,)
        return torch.sigmoid(y_wide + y_deep)
```

Note the simple detail: `y_wide` and `y_deep` are summed *before* the sigmoid, not after. The paper is explicit about this — a sum-of-sigmoids is a different (and worse) model than a sigmoid-of-sum.

At serving, the wide stream is typically expressed as an inverted-index lookup against the crossed-feature vocabulary (because almost all crossed features are zero for any given impression) rather than a dense dot product. This is the only non-trivial piece of serving infra beyond a standard MLP; the paper doesn't dwell on it but TorchServe and TensorFlow Serving both support it via sparse-vector inputs.

## What this chapter has not covered

- **Learned cross-product features** that replace the hand-engineered wide stream. Chapters 04 (DeepFM / xDeepFM) and 05 (DCN v2).
- **Multi-task extensions.** Wide & Deep is strictly single-task CTR; multi-task architectures are chapters 06–08.
- **Scaling the deep stream's embeddings** past what fits on a single GPU. Chapter 09 (TorchRec sharding).
- **Serving the wide stream** — the inverted-index trick is production folklore; mod-111 chapter on serving infra is the place to dig in.

## Summary

- Wide & Deep (Cheng et al. 2016) is the paper that productionised the dense-plus-sparse deep ranker at Google Play, launching the memorisation-vs-generalisation vocabulary the rest of the ranker literature inherits.
- **Wide stream:** logistic regression over sparse features + hand-engineered pairwise cross-product features, optimised with FTRL — memorisation.
- **Deep stream:** MLP over concatenated dense features + learned sparse embeddings, optimised with AdaGrad — generalisation.
- **Joint training** (one sigmoid over the sum of the two streams' logits, one BCE loss) is the key design decision — strictly better than a post-hoc ensemble.
- The weakness the later chapters respond to is **manual cross-feature engineering**: DeepFM / xDeepFM / DCN v2 each propose an architecture that learns useful crosses from data.
- In 2026, Wide & Deep is primarily an *ancestry chapter*: every modern ranker inherits its shape, but the state-of-the-art is the explicit-interaction family chapters 04–05 build.

Chapter 04 is the direct automation of the wide stream — DeepFM uses an FM head to discover pairwise crosses, and xDeepFM extends that to arbitrary order with the Compressed Interaction Network.
