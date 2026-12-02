# RankNet, LambdaRank, LambdaMART, and ListNet

## Motivation

Chapter 01 named the three loss shapes — pointwise, pairwise, listwise — and claimed that each has a regime where it is the right choice. This chapter builds the four canonical losses that occupy those regimes, in the historical order in which they were developed because that order *is* the derivation:

1. **RankNet** (Burges et al. ICML 2005) — the pairwise logistic loss. Simple, differentiable, the starting point.
2. **LambdaRank** (Burges et al. NIPS 2006) — RankNet plus an NDCG-aware gradient weighting. A heuristic that turned out to be optimising a metric-aware loss.
3. **LambdaMART** (Burges, 2010 technical report *From RankNet to LambdaRank to LambdaMART*) — the LambdaRank gradient dropped into a gradient-boosted regression tree ensemble. The *only* LTR algorithm that has been consistently at or near the top of Yahoo/Microsoft/open LTR benchmarks for over a decade, and the engine behind LightGBM `lambdarank` and XGBoost `rank:ndcg` (chapter 03).
4. **ListNet** (Cao, Qin, Liu, Tsai, Li, ICML 2007) — the first properly listwise loss: cross-entropy over the *permutation distribution*. The alternative shape; closely related to Plackett-Luce.

By the end of this chapter the engineer can answer: *given this surface and this training-data shape, which loss?* And can state the derivation of LambdaMART in enough detail to debug when it misbehaves.

## RankNet — the pairwise logistic loss

### Setup

For a query `q` with candidate items `{iᵃ, iᵇ, ...}` and a per-item scoring function `s(x; θ)` (the model), define for each labelled pair `(i, j)` where `grade_i > grade_j` the predicted preference logit:

```
oᵢⱼ = s(xᵢ) − s(xⱼ)
```

RankNet models the probability that the model puts `i` above `j` as the sigmoid of this logit:

```
Pᵢⱼ = σ(oᵢⱼ) = 1 / (1 + exp(−oᵢⱼ))
```

The target `P̄ᵢⱼ ∈ {0, 0.5, 1}` encodes `grade_i > grade_j`, `grade_i = grade_j`, or `grade_i < grade_j`. The loss is binary cross-entropy between predicted and target preference probabilities, summed over within-query pairs of unequal relevance:

```
L_RankNet = Σ_q Σ_{i,j : grade_i ≠ grade_j, i∈q, j∈q}
                  CE(P̄ᵢⱼ, Pᵢⱼ)
```

### The gradient

The gradient of the per-pair loss with respect to the model output on item `i` (holding `j` fixed) is the much-cited:

```
λᵢⱼ = ∂L/∂s(xᵢ) = σ(oᵢⱼ) − P̄ᵢⱼ
                   = −σ(−oᵢⱼ)       when P̄ᵢⱼ = 1 (i is the positive)
                   = σ(oᵢⱼ)         when P̄ᵢⱼ = 0 (i is the negative)
```

The gradient for `s(xᵢ)` summed over all `j` in the same query is `Σⱼ λᵢⱼ`, and by symmetry the contribution on `j` is `−λᵢⱼ`. The lambda name is historical and recurs throughout the family — every later variant redefines `λᵢⱼ` and re-uses the same backprop machinery.

### What RankNet does well and badly

- **Well:** differentiable, cheap, and theoretically clean — it is just logistic regression over pairs. Any neural network, any GBDT, any linear model can host it.
- **Badly:** it optimises the *number of correctly ordered pairs* (a rank-correlation-like quantity), which is **not** NDCG, MAP, ERR, or any of the metrics product cares about. A swap in positions 1 ↔ 2 and a swap in positions 999 ↔ 1000 contribute equal loss, but the first is catastrophic for NDCG@10 and the second is invisible. This is the mismatch LambdaRank fixes.

RankNet is the right choice when (a) you need a simple pairwise baseline you can unit-test, (b) your evaluation metric really is pairwise agreement (e.g., AUC on pair-of-rows), or (c) you are a textbook explaining LTR from first principles.

## LambdaRank — the NDCG-aware gradient weighting

### The core observation

Burges et al. noticed that at the end of a RankNet training step, the *direction* of the gradient (push `i` above `j`) is correct, but the *magnitude* is wrong: every pair contributes equally regardless of what the swap would cost the evaluation metric. The fix is a per-pair scaling:

```
λᵢⱼ^Lambda = λᵢⱼ^RankNet · |ΔMetric(i, j)|
```

where `ΔMetric(i, j)` is the change in the ranking metric that would result if items `i` and `j` were swapped in the current ranked list. For NDCG specifically:

```
|ΔNDCG(i, j)| = | gain(grade_i) − gain(grade_j) | · | 1/log₂(1 + rank_i) − 1/log₂(1 + rank_j) |
             / IDCG_q
      gain(g) = 2^g − 1
```

The gradient is still the RankNet shape, but every pair's influence is amplified when a swap would move an item through the top of the list (large `1/log₂` discount difference) and damped when the swap would barely budge the metric.

### Why this was a surprise in 2006

The lambda definition was proposed as a *heuristic*, not as a derived gradient of a loss function — there was no obvious closed-form `L_LambdaRank` whose gradient produced `λᵢⱼ · |ΔMetric|`. Subsequent analysis (Donmez, Svore, Burges, 2009 and successors) showed that the heuristic approximately optimises a well-defined listwise loss when summed over all pairs. For the level-40 engineer the practical takeaway is that *the metric weighting matters more than the choice of RankNet logistic vs. hinge vs. Plackett-Luce*. Teams that re-derive LambdaRank with a different base loss typically find the behaviour nearly identical, whereas teams that forget the metric weight get RankNet quality.

### Metric-aware variants

The family is parametric in the metric:

- **LambdaRank-NDCG** — the default; what LightGBM `lambdarank` ships.
- **LambdaRank-MAP** — swap NDCG's discount for MAP's; relevant when the product metric is MAP.
- **LambdaRank-ERR** — Chapelle et al. CIKM 2009; cascade-aware weighting.

A level-40 engineer should know that the metric choice is a hyperparameter; most teams ship the NDCG default and then separately re-tune the metric weighting in chapter 05's click-model world.

## LambdaMART — the gradient in a GBDT

### The claim

Take LambdaRank's gradient `λᵢ = Σⱼ λᵢⱼ`, treat it as the "residual" each tree in a gradient-boosting ensemble must fit, and iterate. The result is **LambdaMART**: gradient boosting (MART = Multiple Additive Regression Trees, Friedman 2001) with the per-item pseudo-residual set to LambdaRank's `λᵢ`.

### Why this works so well

Three effects compound:

- **GBDTs eat tabular features for breakfast.** Dense + sparse LTR features (BM25, click-through rates, co-occurrence counts, embeddings, position features) are exactly what GBDTs are the best class of model for. Chapter 03 of mod-105 named this; LTR amplifies it.
- **The second-order Newton step is cheap.** LambdaMART's standard implementation uses Newton's method within each tree leaf (second-order information from the pairwise loss), which reduces the number of boosting rounds needed vs. first-order gradient descent on the same loss.
- **Early stopping on NDCG@K.** The per-pair metric weighting means the model's early-stopping criterion (validation NDCG@10) is aligned with the training gradient. Standard GBDT regularisation — max depth 6 – 10, min child weight, L2 — just works.

Benchmarks from Microsoft's MSLR-WEB10K / WEB30K and the Yahoo! Learning to Rank Challenge consistently put LambdaMART at or very near the top of the leaderboard, often beating much larger neural models. The TF-Ranking paper (chapter 04) explicitly names LambdaMART as the baseline it has to clear.

### The things that make LambdaMART finicky

- **Group-boundary bugs.** LightGBM and XGBoost both infer per-query partitions from a `group` / `qid` vector. If the vector is wrong, the pairwise construction mixes items across queries and the model silently trains on nonsense.
- **Monotone feature handling.** Features like "position in the previous ranker" are naturally monotone; GBDTs will happily overfit non-monotonic noise around them. LightGBM's `monotone_constraints` and XGBoost's equivalent exist for a reason.
- **Learning rate × num_leaves × num_trees** is a three-way trade-off: too many leaves per tree without enough regularisation overfits, too few trees underfits. Chapter 03's exercise runs this sweep.

## ListNet — the listwise alternative

### The claim

If RankNet is "classify every pair" and LambdaRank is "classify every pair, metric-weighted", **ListNet** (Cao, Qin, Liu, Tsai, Li, ICML 2007) is "classify the *whole permutation*". Concretely, ListNet defines a distribution over permutations of the candidate list — the **Plackett-Luce** distribution — and computes cross-entropy between the true-relevance-induced distribution and the model-score-induced distribution.

For a query with candidates `{1, ..., n}` with true relevance `y₁, ..., yₙ` and model scores `s₁, ..., sₙ`:

```
P_top(i; z) = exp(zᵢ) / Σⱼ exp(zⱼ)
```

That is, the softmax probability that candidate `i` is at the top of the ranked list. ListNet's **top-1 approximation** of the full permutation cross-entropy is:

```
L_ListNet = − Σ_q Σ_i P_top(i; y) · log P_top(i; s)
```

This reads as "cross-entropy between the softmax over true relevances and the softmax over predicted scores". Full-permutation cross-entropy is combinatorial (`n!` terms); the top-1 approximation is the one that gets shipped.

### Properties

- **Properly listwise.** The loss depends on *all* items in the query at once, not on any pairwise construction.
- **Differentiable, smooth, scale-free.** Softmax does the work.
- **Closely related to the sampled-softmax losses in mod-104 and mod-106.** If you think of retrieval as "top-1 ListNet with a very long candidate list", the connection is direct.

### When ListNet beats LambdaMART

The honest answer is "rarely in GBDT territory, sometimes in neural-ranker territory". LambdaMART's NDCG-aware weighting captures the metric so directly that ListNet's softmax-over-list doesn't typically beat it on NDCG-graded benchmarks (MSLR, Yahoo LTR). Where ListNet does pay:

- **Neural rankers with batch-sized candidate lists.** ListNet's softmax composes cleanly with batched neural training; LambdaRank's per-pair weighting requires a harder bookkeeping pass. This is why TF-Ranking (chapter 04) ships a ListNet-family loss (`softmax_cross_entropy_loss`) as its default alongside a LambdaLoss.
- **Metrics other than NDCG.** For a cascade-aware or dwell-weighted metric, the ListNet softmax is easier to re-weight than LambdaMART's gradient surgery.

A level-40 engineer should know the shape and when to reach for it, but should not default to it over LambdaMART for a new tabular LTR problem.

## The decision matrix

| Loss | Shape | Metric-aware? | Best host | Default when ... |
|---|---|---|---|---|
| Pointwise BCE | row-independent | no | anything (DLRM, GBDT) | you need calibrated probabilities OR surface is immature OR list sizes ≤ 5 |
| RankNet | pairwise logistic | no | neural | you want the simplest pairwise baseline, or a calibration-neutral pair-AUC optimiser |
| LambdaRank | pairwise NDCG-weighted | yes (NDCG / MAP / ERR) | neural | you want LambdaMART's gradient but trained with SGD on a neural ranker |
| **LambdaMART** | pairwise NDCG-weighted, in a GBDT | yes | **LightGBM `lambdarank`**, XGBoost `rank:ndcg` | **this is the production default on tabular LTR features** |
| ListNet | listwise cross-entropy over Plackett-Luce top-1 | indirectly (via softmax shape) | neural | you ship a neural ranker and want a loss that composes with batched training |

The **production default** is LambdaMART in LightGBM, unless you have a reason to reach for a neural ranker (chapter 04's TF-Ranking ablation). Chapter 03 builds the LightGBM recipe end-to-end.

## Pitfalls and debugging

Four pitfalls the level-40 engineer should recognise on sight:

- **Missing `group` / `qid` vector.** Silent pointwise training. Always smoke-test with a *shuffled* `group` vector and verify NDCG@10 collapses — if it doesn't, the library isn't using the groups.
- **Equal-relevance pairs eating memory.** RankNet skips pairs where `grade_i = grade_j`; a naive implementation that generates all `n·(n−1)/2` pairs per query and filters afterwards blows up at `n ≥ 1000`. LightGBM / XGBoost handle this internally; a from-scratch PyTorch RankNet needs a sparse pair-enumeration.
- **Implicit-feedback 0 ≠ negative.** Click logs have "position-K was shown, no click" — those are *not* graded 0 in the LTR sense; they are *unexamined* or *examined-and-rejected* and the distinction is exactly the position-bias problem chapters 05 – 07 fix. Training LambdaMART on raw clicks as graded relevance perpetuates the production policy, as named in chapter 01.
- **NDCG@K computed differently in different libraries.** LightGBM's `ndcg_at` default is NDCG@{5, 10, 20} on the top 10K rows; the Yahoo! LTR challenge computed on all rows. Evaluating a model with a different NDCG convention than it was trained on silently drops ~2 – 5 % of the reported score. Always verify the metric helper's exact formula.

## Summary

- **RankNet** is the pairwise logistic loss; cheap and simple but blind to the ranking metric.
- **LambdaRank** adds a per-pair metric weighting (|ΔNDCG|); this is the fix that aligns the loss with the metric.
- **LambdaMART** drops LambdaRank's gradient into a GBDT and is the production-default LTR algorithm — the engine behind LightGBM `lambdarank` and XGBoost `rank:ndcg`.
- **ListNet** is the listwise cross-entropy over Plackett-Luce top-1; it is the right default for neural rankers but typically does not beat LambdaMART on tabular LTR features.
- The `group` / `qid` vector is the structural handle that makes the library actually train LTR. Forgetting it silently retrains pointwise — the most common first-week-on-the-job LTR bug.

Chapter 03 builds LambdaMART end-to-end in LightGBM on MSLR-WEB10K, with an XGBoost `rank:ndcg` comparator, and makes the metric-definition and `group`-vector discipline concrete.
