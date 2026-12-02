# TF-Ranking — Neural LTR and the GBDT-vs-Neural Ablation

## Motivation

Chapter 03 named LambdaMART-in-LightGBM / XGBoost as the production default on tabular LTR features. That recommendation is grounded in a decade of public benchmarks where GBDT LTR consistently beats neural rankers on Yahoo / Microsoft / Istella. But neural LTR is not dead — it is where **sequence encoders, embeddings, cross-batch features, and multi-task heads** show up, and in modern recsys those four ingredients are increasingly dominant inputs. The engineer must know when the neural detour pays and when the GBDT default is the honest answer.

**TF-Ranking** (Pasumarthi, Bruch, Wang, Li, Bendersky, Najork et al., *TF-Ranking: Scalable TensorFlow Library for Learning-to-Rank*, KDD 2019) is the reference neural-LTR library and the one this chapter builds against. The paper's contribution is not a new loss — it is a clean TensorFlow 2 API that implements every LTR loss family (pointwise, pairwise, listwise, LambdaLoss) over a scorer interface that can be any neural network. The follow-up PT-Ranking paper (Bruch, Han, Bendersky, Najork, 2020, *An Analysis of the Softmax Cross Entropy Loss for Learning-to-Rank with Binary Relevance*) is its theoretical companion.

By the end of this chapter the engineer can (1) build a TF-Ranking neural scorer, (2) train it with an NDCG-aware loss, (3) ablate it against LambdaMART on the same features, and (4) name the three conditions under which the neural ranker is worth its operational cost.

## What TF-Ranking actually provides

The library's three layers:

- **Loss catalogue.** Approximate NDCG loss (Qin, Liu, Li, 2010), the **LambdaLoss** framework (Wang, Li, Golbandi, Bendersky, Najork, CIKM 2018) that re-derives LambdaRank variants as actual loss functions with provable NDCG-lower-bounds, softmax cross-entropy loss (ListNet-family), pairwise logistic loss (RankNet), pairwise hinge loss, pointwise losses. The engineer picks one from the catalogue rather than hand-rolling a listwise loss.
- **Scorer interface.** Three scoring modes:
  - **Univariate scoring** — `s(xᵢ)` depends only on item `i`'s features. The classical LTR shape; works with any neural scorer (DNN, DLRM, DCN, wide-and-deep).
  - **Bivariate scoring** — `s(xᵢ, xⱼ)` depends on the pair, for pairwise architectures (Groupwise Scoring Networks, Ai et al. ICTIR 2019).
  - **Groupwise / listwise scoring** — `s(xᵢ | x_{list})` depends on the whole list, so the scorer can attend across candidates. This is the shape that the attention-based rankers in the SetRank line (Pang et al. SIGIR 2020) and the Permutation-Equivariant architectures live in.
- **Training infrastructure.** Standard tf.keras training loop, with per-query batching (the `tf.data.experimental.group_by_window` primitive), eval callbacks that compute NDCG@K / MRR / MAP honestly, and distribution strategies for multi-GPU / TPU training.

The crucial handle: **groupwise scoring** is the thing LambdaMART structurally cannot do. A GBDT scores each `(xᵢ)` independently; whatever inter-candidate information the ranker gets must be pre-computed as a feature and fed in. A neural groupwise scorer can learn inter-candidate interactions end-to-end — "this item is similar to what's already in the top-3, demote it" — without hand-engineered features. For surfaces where that matters (diversified feeds, multi-item results pages) the TF-Ranking groupwise mode is where neural starts to win.

## A minimal TF-Ranking pipeline

```python
import tensorflow as tf
import tensorflow_ranking as tfr
from tensorflow_ranking.python.keras import losses, metrics, pipeline

# ... assume you have a tf.data.Dataset that emits
#     features: dict of (query_size, feature_dim) tensors per batch element (one query)
#     labels:   (query_size,) tensor of relevance grades
#     mask:     (query_size,) 1 for real items, 0 for padding

def scorer_fn(context_features, example_features, mask):
    # example_features: (batch, list_size, item_feature_dim)
    x = tf.keras.layers.Dense(256, activation="relu")(example_features)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dense(1)(x)
    return tf.squeeze(x, axis=-1)

ranker = tfr.keras.model.FunctionalModel(
    context_feature_columns=None,
    example_feature_columns=example_fcs,
    scorer=scorer_fn,
    mask_feature_name="mask",
)

ranker.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=tfr.keras.losses.ApproxNDCGLoss(),       # or SoftmaxLoss, LambdaWeightLoss, PairwiseLogisticLoss, ...
    metrics=[
        tfr.keras.metrics.NDCGMetric(topn=5,  name="NDCG@5"),
        tfr.keras.metrics.NDCGMetric(topn=10, name="NDCG@10"),
        tfr.keras.metrics.MRRMetric(name="MRR"),
    ],
)

ranker.fit(train_ds, validation_data=valid_ds, epochs=30, callbacks=[...])
```

Three TF-Ranking idiosyncrasies the engineer should know:

- **Per-query batching requires padding.** Different queries have different candidate counts; TF-Ranking pads up to a `list_size` and passes a `mask` tensor. Loss functions apply the mask to exclude padded positions. The alternative (variable-length sequences via `tf.RaggedTensor`) is supported but older; most TF-Ranking examples pad.
- **Loss choice interacts with the head.** `ApproxNDCGLoss` and `SoftmaxLoss` want a single-scalar scorer; pairwise losses want two scores per pair; the `LambdaWeightLoss` family wires in the LambdaRank-style metric weighting. Reading the loss docstring once pays off.
- **`list_size` is a hyperparameter.** TF-Ranking doesn't invent a truncation scheme for you; the engineer sets `list_size` = maximum real query size in the batch (or a capped number with `shuffle+sample`). The **LambdaLoss** family has an internal truncation (as in LightGBM's `lambdarank_truncation_level`) that is independent of `list_size`.

## The LambdaLoss framework

The one TF-Ranking contribution worth reading in detail is the **LambdaLoss framework** (Wang, Li, Golbandi, Bendersky, Najork, *The LambdaLoss Framework for Ranking Metric Optimization*, CIKM 2018). The paper's claim: LambdaRank's heuristic gradient is the gradient of a concrete loss function in a specific parametric family, and the family contains losses whose minimum is provably a lower bound on 1 – NDCG. That gives three useful consequences:

- The approach that was heuristic in 2006 is a proper loss now, with provable guarantees.
- You can derive new metric-aware losses mechanically — swap NDCG for ERR, MRR, or any discount function.
- The theoretical equivalence makes it clean to ablate "which loss shape works best on this data" without re-deriving the gradient each time.

TF-Ranking's `LambdaWeightedLoss` + `NDCGLambdaWeight` combination implements LambdaMART's gradient as a TF-ranking loss; it is the "neural LambdaMART" shape. Training a DNN with this loss is the apples-to-apples comparator to LightGBM `lambdarank`.

## The ablation discipline

The level-40 engineer's job here is to **make an honest comparison** between the GBDT and the neural ranker. Four knobs for a legitimate ablation:

1. **Same features.** Both models eat the same feature table. If the neural ranker gets an extra input (e.g., a user embedding) that LambdaMART doesn't, the ablation is contaminated. Either give both access, or explicitly declare "we are measuring the feature, not the model shape".
2. **Same per-query data budget.** Both models see the same training set at the same scale. Neural rankers often look worse at small data (10K queries) and catch up at large data (10M queries); the ablation needs to name the scale it is at.
3. **Same metric, same K, same evaluation protocol.** See chapter 03 — compute NDCG yourself, with one explicit formula, the same way for both models.
4. **Same compute budget.** Train both until validation metric plateaus. It is unfair to run LambdaMART to convergence (2000 trees, early-stopped) and compare to a 10-epoch neural ranker; equally unfair the other way. Match wall-clock on identical hardware.

### The three regimes where neural beats GBDT

With the ablation discipline, empirically the neural ranker beats LambdaMART in:

- **Groupwise / listwise scoring regimes.** When the per-item score should depend on the other candidates (diversification, de-duplication, slate-aware scoring), the neural groupwise scorer wins because GBDT structurally can't see the other candidates. If your product metric is slate-level (NDCG on a 3-item carousel, say), neural is the shape.
- **Rich embedding inputs.** When upstream inputs are embeddings — mod-106 sequence-encoder outputs, mod-104 two-tower user/item vectors, mod-109 LLM embeddings — the neural ranker consumes them natively. GBDTs can take the dot-product of two embeddings as a feature, but the full k-dimensional vector is awkward to feed in. For surfaces where embeddings carry most of the signal, this matters a lot.
- **Multi-task training with shared representations.** When the ranker must predict click + dwell + purchase simultaneously, the MMoE / PLE / ESMM architectures from mod-105 chapters 06 – 08 fit naturally into a neural LTR trunk. LambdaMART per-task is a competitive alternative but you lose the shared bottom.

### The two regimes where GBDT beats neural

- **Pure tabular numeric features.** On MSLR-WEB10K, Yahoo! LTR, Istella — the public benchmarks — LambdaMART is at or near the top of the leaderboard. Neural rankers (TF-Ranking's DNN, DASALC, SetRank) reach comparable numbers but typically don't beat a well-tuned LambdaMART by a statistically-reliable margin. On tabular data at under ~1M queries, LambdaMART is the honest answer.
- **Operational simplicity matters.** GBDTs serialise to a plaintext file, serve on CPU at single-digit microseconds per row, and have no PyTorch / TF version headache. Neural rankers need a serving stack that handles TF SavedModel / TorchScript / ONNX, with GPU or well-tuned CPU inference. For a surface where the quality delta is < 1 % NDCG, the operational tax of neural often isn't justified.

<!-- needs-research: The numeric claim "LambdaMART is at or near the top of MSLR / Yahoo LTR leaderboards" is grounded in the TF-Ranking KDD 2019 paper and multiple subsequent benchmark papers. If a reviewer wants a hard pointer, cite the TF-Ranking paper's Table 3 and subsequent neural-LTR benchmark papers that reproduce the pattern. -->

## The modern frontier — DASALC, SetRank, and beyond

Three later neural rankers worth naming so the engineer can recognise them in a design doc:

- **DASALC** (Qin, Yan, Zhuang, Wang, Bendersky, Najork, ICLR 2021) — *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* The headline result: with careful feature engineering (log transforms + Gaussian normalisation), dropout, data augmentation (negative sampling + listwise augmentation), the DASALC neural ranker *matches* LambdaMART on MSLR / Yahoo LTR without beating it. The paper's honest framing is that neural LTR has caught up, not pulled ahead.
- **SetRank** (Pang, Xu, Ai, Lan, Guo, Cheng, SIGIR 2020) — self-attention over the candidate list, with multi-head attention replacing per-item scoring. Groupwise-scoring in its cleanest form.
- **Permutation-Equivariant rankers** (Lee, Lee, Kim, Kang, Kim, ICML 2019; follow-ups) — architectures that guarantee the score for an item does not depend on its *position in the input list*, only on the set of other candidates. Theoretically clean; useful when you want score invariance to upstream ordering.

A level-40 engineer should not default to any of these; they are the right reach when the ablation discipline above says GBDT isn't enough.

## Serving considerations for neural LTR

Three deltas vs. the GBDT serving story from chapter 03:

- **Model format.** TF SavedModel / TorchScript / ONNX. Every serving tier has to support the format; neural LTR picks the format the serving tier already supports.
- **Batching.** A neural scorer's per-row cost is amortised when batched; GBDTs have no such amortisation. If your request has 1000 candidates, batching them into one forward pass through the scorer is near-optimal; 1000 separate calls blows latency up. The serving pipeline must build the per-query batch.
- **Groupwise scorers.** If the scorer attends across candidates, the whole batch is the attention domain — serving latency scales with the *square* of the candidate count. For a 1000-candidate query, a 1024-token self-attention is non-trivial. Chapter 08 of mod-106 is the right reference for long-sequence attention optimisations here too.

## Summary

- TF-Ranking (Pasumarthi et al. KDD 2019) is the reference neural-LTR library: loss catalogue, scorer interface, training infrastructure.
- The LambdaLoss framework (Wang et al. CIKM 2018) re-derives LambdaRank-family losses as proper losses with provable NDCG lower bounds, giving the neural-LambdaMART comparator.
- The ablation discipline — same features, same data budget, same metric, same compute budget — is non-negotiable; any of those four knobs being uncontrolled makes the comparison meaningless.
- Neural rankers beat GBDT when you need groupwise scoring, when your inputs are rich embeddings, or when multi-task shared representations matter. GBDTs beat neural when the features are tabular numeric, when the data is under ~1M queries, or when operational simplicity dominates.
- DASALC (ICLR 2021) is the honest current state: neural LTR has *caught up* to LambdaMART on tabular public benchmarks; it has not pulled ahead.

Chapter 05 moves to the second half of the module. The training data we've been using so far is "ideal" editorial relevance; recsys logs are not ideal, and position bias is the first thing to admit.
