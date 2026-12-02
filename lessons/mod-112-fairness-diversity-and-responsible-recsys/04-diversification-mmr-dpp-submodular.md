# Diversification — MMR, DPP, Submodular Rerankers

## Motivation

The ranker from mod-105 scores each item independently given the user and context. Sort by score, truncate to K, and the top-K list is "the K most likely clicks." That sorting rule is *correct* for pointwise expected-click-count optimisation and *wrong* for almost everything else a mature feed surface is actually graded on.

Consider the failure mode. A user searches "yoga mat." The ranker's top 10 is 10 near-identical yoga mats from the same manufacturer at the same price point. Mechanically, each item is individually the most-likely-click prediction for a yoga-mat query. Collectively, the list is useless to the user — once they've rejected mat #1 they almost-certainly reject mats #2 through #10. The ranker optimised for *pairwise* expected click but did not model the fact that the user's click decision on item 2 is *conditional* on their reaction to item 1.

Diversification is the response: reranking the top-N ranker output to maximise an objective that includes both predicted relevance *and* a set-level diversity term. Three canonical rerankers dominate the literature and show up in production; this chapter walks each.

This chapter is also the mechanical tool for several of the previous chapters' interventions. Chapter 02's exposure-fair reranker, chapter 03's group-fairness reranker, and chapter 05's calibrated reranker are all *special cases* of the same diversification pattern — they differ only in what "diverse" means. Learning the diversification machinery here is a lot of leverage.

## The set-value objective

Rewrite the top-K problem as:

```
choose S ⊂ candidates, |S| = K
maximise f(S) = (1 − λ) · Σ_{i ∈ S} rel(i)  +  λ · diversity(S)
```

- `rel(i)` is the ranker's predicted relevance (click probability, utility, or whichever score the ranker returned).
- `diversity(S)` is a set-level function; it penalises redundancy within S.
- `λ ∈ [0, 1]` is the accuracy-vs-diversity knob.

Solving this exactly is NP-hard in general (equivalent to set-cover / weighted max-cover under certain diversity functions). The three canonical rerankers are three different ways of approximating it well.

## MMR — Maximal Marginal Relevance (Carbonell & Goldstein SIGIR 1998)

The oldest and still the most-shipped. MMR is a *greedy* algorithm that builds S one item at a time:

```
S ← ∅
for k in 1 .. K:
    i* = argmax_{i ∈ candidates \ S} [
             (1 − λ) · rel(i)
           − λ · max_{j ∈ S} sim(i, j)
         ]
    S ← S ∪ {i*}
```

Reading: at each step, pick the item that is simultaneously relevant *and* dissimilar to everything already picked. `sim(i, j)` is a per-pair similarity score — cosine on item embeddings, Jaccard on item-category sets, or a hand-tuned mix.

Properties:

- **O(K · N)** running time with cached pairwise similarities — fast enough to run per request at N = a few hundred.
- **Deterministic** given the same input.
- **Interpretable** — the engineer can inspect the greedy choice at each step and ask "why was this item swapped in."
- **Not provably near-optimal** for the general set-value objective, but in practice within a small fraction of the LP optimum on recsys-shaped surfaces.

The canonical production use is: set `sim(i, j)` to item-embedding cosine, pick `λ` on a held-out A/B slice, ship. λ = 0 is the engagement-only ranker; λ ≈ 0.3 – 0.5 is a typical production starting point.

## DPP — Determinantal Point Processes (Chen, Chen, Zhao NeurIPS 2018 is the recsys application; Kulesza & Taskar FnT ML 2012 is the foundation)

DPPs are a probabilistic family where the probability of a *set* is proportional to the determinant of a kernel matrix restricted to that set:

```
P(S) ∝ det(L_S)
```

`L` is a `[N × N]` positive-semidefinite kernel; `L_S` is the principal submatrix indexed by items in S. The determinant is large when the rows (items) in S are both high-norm (high relevance, so the diagonal entries are big) and orthogonal (dissimilar, so the off-diagonal entries are small). Items that are both relevant *and* unlike each other get high set-probability.

The useful decomposition: factor L as `L = B @ B^T` where `B[i, :] = sqrt(rel(i)) · φ(i)` and `φ(i)` is a unit-norm item embedding. Then:

```
det(L_S) = Π_{i ∈ S} rel(i) · det( Φ_S @ Φ_S^T )
```

The product of relevances × the determinant of the item-embedding Gram matrix. The second factor is a volume: items whose embeddings span a bigger parallelepiped in embedding-space are a more "diverse" set.

**Greedy MAP inference** (Chen et al. NeurIPS 2018) is the production-practical recipe:

```
S ← ∅, L ← kernel matrix
for k in 1 .. K:
    i* = argmax_{i ∉ S} log( det(L_{S ∪ {i}}) / det(L_S) )
    S ← S ∪ {i*}
```

The ratio of determinants is efficiently computed using a Cholesky update — the per-step cost is `O(N · K)` rather than `O(N³)` from solving a fresh determinant. Chen et al.'s paper is the standard reference for the fast update.

Properties:

- **Probabilistic model** — the greedy MAP is one algorithm, but the DPP also supports sampling (for stochastic rerankers; Singh & Joachims 2018's doubly-stochastic policies have DPP-shaped interpretations).
- **Volume-based diversity** — unlike MMR's pairwise-max similarity, DPP looks at the *span* of the chosen items in embedding space. More items in a cluster get penalised more, in a way MMR's "max similarity to any already-picked item" can miss.
- **Parameterisable** via `L = diag(rel) · Φ · Φ^T · diag(rel)` and a temperature knob on the relevance exponent.
- **Running time** O(N · K²) for greedy MAP on a dense kernel; fine at N ≤ 2000 or so.

The canonical production use is the Hulu reranker (Chen et al. NeurIPS 2018 is the published version); YouTube's Determinantal-Point-Process reranker is in the lineage.

## Submodular-set rerankers

A set function `f(S)` is *submodular* if adding an item to a small set helps more than adding it to a large set:

```
f(S ∪ {i}) − f(S)   ≥   f(T ∪ {i}) − f(T)   for all S ⊆ T, i ∉ T
```

The classical result (Nemhauser, Wolsey, Fisher 1978): for *any* monotone submodular `f`, the greedy algorithm achieves a `(1 − 1/e)` ≈ 0.63 approximation of the optimum under a cardinality constraint `|S| ≤ K`. That is a formal lower-bound guarantee that MMR's greedy construction — and most other greedy diversifiers — inherit *when their objective is submodular*.

Example submodular diversity functions:

- **Set coverage**: given item-to-feature assignments, the number of distinct features covered by S. Covers the "we need at least one item in each of the following categories" rerankers (common in search, news feeds, marketplaces).
- **Facility-location**: Σ_{j ∈ catalog} max_{i ∈ S} sim(i, j). Measures how well S "represents" the whole catalog. Common on exploration surfaces.
- **Entropy of category mixture**: − Σ_c p_c log p_c where p_c is the fraction of S in category c. Encourages the category histogram to be flat.

The practical importance of the submodular frame: once you've verified your custom diversity function is submodular, the greedy reranker *is* the right algorithm up to the 0.63-approximation. You don't need to keep searching for a cleverer algorithm. This is the single biggest conceptual win for a diversification engineer who is tempted to over-engineer.

Verifying submodularity: for a proposed `f`, pick a few sample pairs (S, T) with S ⊆ T and a candidate item i, and compute the marginal gains. If the gain-at-S ≥ gain-at-T for every sample, you have empirical evidence; a short mathematical argument (coverage is union-of-sets which is submodular; facility-location is max-of-decreasing-functions which is submodular) is the proof.

## Tuning the accuracy-vs-diversity frontier

The three rerankers share the λ knob (or its DPP temperature equivalent). Tuning:

1. **Pick the diversity metric the product team cares about**, independent of the reranker. Common choices: intra-list similarity (mean pairwise cosine), α-NDCG (Clarke et al. SIGIR 2008 — graded relevance with per-rank novelty discounting), category coverage, Gini on category histogram.
2. **Sweep λ over `{0, 0.1, 0.2, ..., 1.0}`** on a held-out logged slice. For each λ, compute both the engagement-side metric (NDCG, click-at-K) and the diversity-side metric.
3. **Plot the Pareto frontier.** Engagement on the y-axis, diversity on the x-axis. You'll see a curve — the knee of the curve is where small additional diversity costs modest engagement; past the knee, diversity costs a lot of engagement.
4. **Pick λ at the knee** unless the product team has a diversity *target* (coverage ≥ X%, Gini ≤ Y) that forces a specific operating point.
5. **A/B test the chosen λ**, not just the offline Pareto choice. Chapter 10 of mod-107's launch-gate pattern applies: offline-promising λ may regress long-horizon metrics that offline doesn't capture.

The level-40 tuning discipline: the λ knob is the *single* engineering interface the responsible-recsys reranker exposes. Keep it to one knob, tune it against an explicit frontier, defend the chosen operating point with the Pareto plot.

## Reranker code sketch (MMR)

```python
def mmr_rerank(candidates, rel, embeddings, k, lam):
    """
    candidates: list of item ids
    rel:        [N] relevance scores from the ranker
    embeddings: [N, d] L2-normalised item embeddings
    k:          output list size
    lam:        diversity weight in [0, 1]
    """
    selected = []
    remaining = list(range(len(candidates)))
    sim = embeddings @ embeddings.T  # [N, N] cosine (if L2-normalised)

    while len(selected) < k and remaining:
        scores = []
        for i in remaining:
            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(sim[i, j] for j in selected)
            scores.append((1 - lam) * rel[i] - lam * redundancy)

        pick = remaining[int(np.argmax(scores))]
        selected.append(pick)
        remaining.remove(pick)

    return [candidates[i] for i in selected]
```

DPP-greedy (Chen et al. NeurIPS 2018 fast update) and submodular-set greedy are structurally similar — the only change is the inner scoring rule. Exercise 02 of this module builds all three.

## Where each reranker is the right choice

- **MMR** when the diversity notion is well-captured by pairwise-max-similarity and the engineer wants the simplest shippable reranker. Default for "we need to not show 10 of the same thing" search and feed surfaces.
- **DPP** when the diversity notion is volume / span (across many clusters) and you can afford the O(N·K²) per-request cost. Default for carousels / short feeds where N is a few hundred.
- **Submodular-set** when the diversity notion is *coverage* (set-of-categories, set-of-tags, set-of-providers) and you have an explicit submodular objective. Default for news feeds, marketplaces, catalogs with a strong category hierarchy.

None of the three dominates; the choice is a function of what "diverse" means on your surface.

## Composing with earlier chapters

- **Chapter 02 (exposure fairness)**: Singh & Joachims' LP-based reranker is structurally similar but with an exposure-fairness constraint in place of the diversity objective. An approximate greedy version is implementable with the submodular pattern (the group-exposure gap is submodular when expressed as deviation from a target).
- **Chapter 03 (group fairness)**: a post-hoc group-fairness reranker is the submodular-set reranker with "cover each group at least p_g of the slots" as the coverage objective. Reuses the same machinery.
- **Chapter 05 (calibrated recommendations)**: Steck 2018's calibrated reranker is a greedy MMR variant with the "similarity" term replaced by "distance from the user's taste-genre distribution." Same shape.

The point: one reranking framework, four different instantiations. The engineer builds the framework once and parameterises the diversity term per use case.

## Summary

- Diversification is a reranker that trades per-item relevance against set-level diversity, with knob λ controlling the trade-off.
- MMR (Carbonell & Goldstein 1998) is greedy with a pairwise-max-similarity diversity term; cheap, shippable, the default.
- DPP-greedy (Chen et al. NeurIPS 2018) is greedy with a determinant-of-kernel-submatrix objective; volume-based diversity, slightly more expensive, well-studied.
- Submodular-set rerankers (Nemhauser, Wolsey, Fisher 1978 approximation guarantee) handle coverage / category-mixture diversities with the (1−1/e) guarantee. Verify submodularity first.
- The accuracy-vs-diversity frontier is a Pareto curve. Tune λ at the knee unless product has a diversity target.
- The same reranking framework generalises to exposure-fair (chapter 02), group-fair (chapter 03), and calibrated (chapter 05) reranking by changing the diversity term.

Chapter 05 instantiates this framework for the single most high-leverage responsible-recsys reranker — Steck 2018 calibrated recommendations.
