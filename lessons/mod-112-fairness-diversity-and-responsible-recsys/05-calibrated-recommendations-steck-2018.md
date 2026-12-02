# Calibrated Recommendations — Steck 2018

## Motivation

Harald Steck's "Calibrated Recommendations" (RecSys 2018 Best Paper) stated a problem that, in retrospect, feels obvious. The pointwise next-click ranker from mod-105 optimises `P(engagement | user, item)`. That objective is indifferent to a specific failure mode: a user whose historical taste is **70% documentaries and 30% comedies** can end up with a top-10 list that is 100% documentaries, because the ranker's top-10 documentary scores slightly exceed the ranker's top-10 comedy scores on a particular day. Every single recommendation is individually a good next-click prediction. The *list* is a bad fit for the user's actual long-run taste.

Steck's reframing: the top-K recommendation list should match the **distribution** of the user's historical engagement, not just the point estimate of the next-most-likely click. This chapter walks the paper's framing, the KL-divergence calibration metric, and the calibrated-reranker recipe. The chapter is short because the paper is tight, but the operational importance is very large — on mature content surfaces, calibrated reranking is among the three or four interventions most likely to move long-horizon user retention.

## The failure mode, more precisely

Call the user's historical engagement distribution across some partition of items (genres, categories, topics, publishers) `p(g | u)`. For the documentary/comedy user above, `p(documentary | u) = 0.7`, `p(comedy | u) = 0.3`.

Call the engagement distribution *induced by the recommender's output* `q(g | u)` — the fraction of the top-K list that falls in each genre. For a 100%-documentary top-10, `q(documentary | u) = 1.0`, `q(comedy | u) = 0.0`.

If the engagement model is well-calibrated per item but each top-K list is collapsed onto the modal genre, then integrated over many sessions `q ≠ p` systematically — the user is served their modal genre far more than their taste proportion. Comedies are *never* recommended because the specific day's comedy top scores were slightly below the documentary top scores. The user, as a user, is being under-served: they explicitly consumed comedies 30% of the time, and the recommender treats them as a 100% documentary user.

Why does the ranker collapse like this? Because next-click prediction has almost nothing to constrain it toward the *distribution*. Scoring item-by-item and sorting is a point-estimate operation. Even a perfectly calibrated per-item probability model (D4 from chapter 03) can produce a distributionally-miscalibrated top-K list on every single session.

## The metric — KL divergence between q and p

Steck 2018 uses the Kullback-Leibler divergence to quantify the miscalibration:

```
C_KL(p, q) = Σ_g p(g | u) · log( p(g | u) / q̃(g | u) )
```

The tilde on q̃ handles the zero-support issue: if the top-K list has zero items in genre g but the user's history has non-zero mass there, the raw KL blows up. The standard smoothing is `q̃(g) = (1 − α) · q(g) + α · p(g)` with small α (Steck uses 0.01). KL is 0 when q matches p perfectly; it grows as q's distribution diverges from p's.

A worked example. User history: `p = [0.7, 0.3]` across `[documentary, comedy]`. Top-10 list: `q = [1.0, 0.0]`.

```
q̃ = [0.99·1.0 + 0.01·0.7, 0.99·0.0 + 0.01·0.3] = [0.997, 0.003]
C_KL = 0.7 · log(0.7 / 0.997) + 0.3 · log(0.3 / 0.003)
     = 0.7 · (−0.353) + 0.3 · (4.605)
     ≈ 1.135
```

A C_KL of 1.1+ is a very miscalibrated list. Steck shows that on MovieLens 20M, uncalibrated top-K recommenders routinely produce C_KL > 1 per user on average, and that is a measurable harm.

## The calibrated reranker

Steck's reranker is a greedy swap. Given the ranker's top-N scored list, re-select K items to minimise the following objective:

```
f(S) = (1 − λ) · Σ_{i ∈ S} rel(i) / log₂(2 + rank_in_S(i))
     − λ · C_KL(p, q_S)
```

The first term is the standard DCG-like score of S; the second term is the calibration cost. λ is the accuracy-vs-calibration knob, same role as the diversification knob of chapter 04. Steck shows that greedy addition — at each slot pick the item that maximises f — closely approximates the optimum and has a submodularity argument for a near-(1−1/e) guarantee.

Implementation:

```python
def calibrated_rerank(candidates, rel, item_genre, user_genre_dist, k, lam, alpha=0.01):
    """
    candidates:         list of item ids
    rel:                [N] ranker relevance scores
    item_genre:         [N, G] distribution over genres per item
                        (one-hot for single-genre items, soft for multi-genre)
    user_genre_dist:    [G] user's historical genre distribution p(g|u)
    k:                  output size
    lam:                calibration weight in [0, 1]
    """
    selected = []
    remaining = list(range(len(candidates)))
    cum_genre = np.zeros_like(user_genre_dist)  # unnormalised q accumulator

    for slot in range(k):
        best_i, best_f = None, -np.inf
        for i in remaining:
            trial_cum = cum_genre + item_genre[i]
            q = trial_cum / trial_cum.sum()
            q_smooth = (1 - alpha) * q + alpha * user_genre_dist
            c_kl = (user_genre_dist * np.log(user_genre_dist / q_smooth)).sum()
            dcg_gain = rel[i] / np.log2(2 + slot)
            f = (1 - lam) * dcg_gain - lam * c_kl
            if f > best_f:
                best_i, best_f = i, f

        selected.append(best_i)
        cum_genre += item_genre[best_i]
        remaining.remove(best_i)

    return [candidates[i] for i in selected]
```

The complexity is O(K · N · G) — tractable at the sizes that show up in production reranker budgets (K ≤ 100, N ≤ 1000, G ≤ 50).

## Picking the partition

The partition over which calibration is measured is a product choice, not a mathematical one. Common choices:

- **Genre / category** — the Steck paper's default. Movies have genres; music has genres; news has topics; marketplaces have categories.
- **Topic cluster** — for domains without an explicit taxonomy, cluster items by content-embedding and use the cluster assignment as the partition. k = 20 – 50 clusters is a typical starting point.
- **Provider / publisher** — for surfaces where provider diversity *is* the fairness goal (chapter 02 connections), partitioning by provider turns calibration into a lightweight provider-diversity constraint.
- **Hybrid** — a genre × publisher cross-product partition when the surface has strong multi-dimensional taste signals.

The level-40 question is: what distribution does the product team consider the "user's taste"? Answer that first, pick the partition that captures it, and the calibration metric follows.

## Soft vs hard partition membership

Many items belong to multiple genres (a "science-fiction drama" is 0.5 sci-fi + 0.5 drama). The `item_genre` matrix in the reranker code is therefore a distribution per item, not a one-hot. Steck's paper explicitly supports this. Operationally, you precompute `item_genre` once (from the item taxonomy or from a content model) and treat it as a per-item constant during reranking.

A subtlety: if the item taxonomy is sparse — some items are "miscellaneous" with no explicit genre — the smoothed distribution still works, but the C_KL for those items is noisy. Standard practice is to either back-fill with content-embedding-cluster assignments (a form of latent-genre imputation) or to include a "miscellaneous" bucket in the partition that counts toward calibration.

## The engagement trade-off

Steck's paper reports that calibrated reranking (a) measurably lowers C_KL across users on MovieLens 20M, (b) causes a small but real drop in the engagement metric (NDCG@10 on the paper's splits), and (c) is nonetheless correlated with better long-horizon metrics in the follow-up literature on simulated long-term user models.

That shape — a small short-term engagement cost in exchange for a long-term alignment with the user's expressed taste — is the pattern across most responsible-recsys reranking interventions. The level-40 defensive posture to a skeptical PM: "we're accepting a small engagement loss here because the user's historical taste is the ground-truth signal of what they *want*, and closing that gap is the product promise we committed to."

The A/B evidence has to carry that argument. Chapter 10 of mod-107's launch gate extends to add a calibration regression check: a candidate model that improves NDCG by 1% but worsens C_KL by 30% should probably not ship by default.

## Composing with earlier chapters

- **Chapter 04 (diversification)**: calibration *is* diversification against a specific target distribution — the user's historical taste. The reranker is the same greedy pattern; only the "diversity cost" term differs.
- **Chapter 03 (group fairness)**: calibration *within* a protected group is the natural extension — does the per-group recommendation distribution match the per-group historical taste? Mismatches here often signal group-fairness regressions.
- **Chapter 07 (debiasing)**: the user's historical engagement distribution is itself biased (popularity bias, exposure bias — if the user was never shown comedies, their comedy watches are under-sampled). The calibration target `p(g|u)` should be debiased before being used as the reranker target. This is a direct composition with chapter 07's IPS correction.

## The level-40 engineering artefacts

For a production calibrated reranker:

1. **The partition definition** (genre taxonomy / cluster assignment) checked into the feature store with a version.
2. **Per-user `p(g|u)` computation** as a feature-store derived feature, with the smoothing α and the lookback window documented.
3. **The reranker service** — O(K·N·G) per request; typically runs after the ranker and before any policy-level reranker.
4. **A per-request C_KL metric** emitted to the observability stack so the serving system can detect drift (if C_KL creeps up over time, either the taxonomy is stale or the ranker has regressed to a modal collapse).
5. **An entry in the pre-A/B launch gate** (mod-107 chapter 10) asserting the candidate model does not regress C_KL beyond a threshold.

## Boundary — what this chapter does not cover

- **Reinforcement-learning-based long-horizon optimisation** (train the ranker to optimise cumulative user utility, not immediate click) is a related direction treated in mod-108 (bandits/RL) and later extensions. Calibrated reranking is the *reranker-stage* response to the same underlying failure; RL is the *training-stage* response.
- **Fairness-through-awareness and causal calibration** (conditional on sensitive attributes) is `ai-risk-engineer-learning` depth.
- **Multi-task / multi-objective rankers** (train the ranker to directly predict multiple objectives at once) are mod-105's native extension and compose with but are not replaced by calibrated reranking.

## Summary

- The pointwise next-click ranker produces lists that are individually calibrated per item but *distributionally* miscalibrated — the top-K's genre histogram diverges from the user's historical genre histogram.
- Steck 2018 defines the miscalibration as KL divergence between the user's history and the top-K-induced distribution, and proposes a greedy reranker with a λ knob that trades engagement for calibration.
- The partition (genre / topic / publisher / hybrid) is a product choice; the calibration metric follows from it.
- The engagement cost is small; the long-horizon alignment with user taste is often significant.
- Calibrated reranking is the diversification machinery of chapter 04 with a specific "distance-from-target" diversity term; the engineering plumbing is largely shared.
- Exercise 03 reproduces Steck's experiment on a public dataset.

Chapter 06 shifts from "the user has a long history" to "the user has no history yet" — the cold-start recipes.
