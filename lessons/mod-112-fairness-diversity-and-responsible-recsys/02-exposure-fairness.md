# Exposure Fairness — Singh & Joachims, Diaz Expected Exposure, Biega Equity of Attention

## Motivation

Pick a two-sided surface — a job board, a short-video app, a marketplace, a music catalog, a lending platform. The ranker's job is to score items for users. But every item has a provider on the other side: a company that posted the job, a creator who uploaded the video, a merchant who listed the product, an artist who recorded the song, a lender who funded the offer. The provider's economic outcome — getting hired, earning royalty revenue, making the sale, booking the loan — is a function of **how many times, and in what position, the ranker exposed their item to a user**.

Position matters a lot. On a classical PBM click-model (mod-107 chapter 05), examination probability at position 1 is on the order of 1.0 and at position 10 it is on the order of 0.3 – 0.5 depending on surface. On infinite-scroll feeds the drop-off is steeper. Two items with nearly identical relevance scores, placed one at position 1 and one at position 10, receive wildly unequal amounts of user attention and therefore unequal economic outcomes.

The engagement-only ranker (mod-105 – mod-107) is indifferent to that: it sorts by predicted probability of click and lets the tails fall where they fall. For many surfaces that is fine — the provider-side distribution of outcomes is a *consequence* of the surface's product goals, not a problem to engineer around. On surfaces where provider outcomes are a stakeholder in their own right — a marketplace that needs long-tail sellers to survive, a creator platform fighting lifecycle drop-off, an employment-matching service under NYC LL 144 bias-audit obligation — provider-side fairness becomes a first-class engineering problem. This chapter is the measurement toolkit.

Three canonical formulations exist in the literature and they measure different things. The level-40 move is naming which one is the right question for your surface *before* building the reranker that optimises it.

## The provider-side exposure quantity

Define, for a single user-request `q` and a single item `i`:

```
exposure(i | q, π) = P(user examines i | ranker π shows list for q)
```

Under a position-based click model, `exposure(i | q, π) = pos_bias[rank_of_i_in_π(q)]`, where `pos_bias[k]` is the examination probability at position k (`1 / log₂(1 + k)` is a common default, but surface-calibrated values from chapter 05 of mod-107 are what you actually use).

Aggregating across queries, the expected exposure of item `i` under policy `π` is:

```
Exposure(i | π) = Σ_q P(q) · exposure(i | q, π)
```

That is a scalar per item. Provider-side fairness is a statement about the *distribution* of this scalar across items (or across provider-groups of items).

Three kinds of statement show up in the literature, each with a different "fair" target:

### 1. Merit-proportional exposure

"Exposure should be proportional to relevance." A top-10% relevance item should get ~10× the exposure of a bottom-10% item. Singh & Joachims call this *disparate exposure* when the proportionality fails. The constraint is a *ratio*: for groups G0 and G1,

```
Exposure(G0 | π) / Merit(G0)  ==  Exposure(G1 | π) / Merit(G1)
```

Merit is a surface-specific definition — average relevance, a quality score, a reviewer rating. The engineer picks the merit function *first*, then measures.

### 2. Equal-exposure amortised across queries

"Each item, or each provider, should get an equal slice of total examination over time." Biega et al. 2018 call this *equity of attention*: for an individual item i, exposure accumulated over a session of queries should equal the item's share of attention (defined as relevance divided by total relevance across the item set, for example).

### 3. Target-distribution-matched exposure

Diaz et al. 2020 define *Expected Exposure* as the expected exposure induced by a stochastic ranking policy, and define the fairness metric as the gap between that induced exposure vector and a *target* exposure vector. The target can be merit-proportional (1), equal (2), or any surface-specific distribution. The framework unifies the earlier two and makes the metric a vector-norm computation.

The three formulations agree when merit is uniform and queries are many; they disagree when merit is skewed or when the surface shows a single list once (one impression, no amortisation).

## Singh & Joachims 2018 — the baseline exposure-fairness framing

Singh & Joachims (KDD 2018) frame exposure fairness as a *linear-programming* problem over stochastic ranking policies. The key move is to admit that no deterministic ranking of K items can give two items at positions 1 and 2 the same exposure — position 1 always gets more examination — so the policy has to be **stochastic**: a probability distribution over permutations.

Operationally, the policy is represented as a *doubly-stochastic matrix* `P` of shape `[N items, N positions]`, where `P[i, k]` is the probability that item i is placed at position k. Doubly-stochastic means every row sums to 1 (each item ends up somewhere) and every column sums to 1 (each position holds one item). Given a position-bias vector `v` of length N, the expected exposure of item i is:

```
Exposure(i) = Σ_k P[i, k] · v[k] = (P @ v)[i]
```

Singh & Joachims' optimisation:

```
maximise   expected utility (∝ Σ_i rel[i] · Exposure(i))
subject to doubly-stochastic P
           fairness constraint on Exposure
```

A standard fairness constraint: for two groups G0, G1,

```
(1 / |G0|) · Σ_{i ∈ G0} Exposure(i) / rel[i]
    ==
(1 / |G1|) · Σ_{i ∈ G1} Exposure(i) / rel[i]
```

(the group-level merit-proportional-exposure constraint). The LP is small enough — sub-millisecond on top-N with N ≤ 1000 — to run per request, but in production it is more commonly solved amortised across a traffic window.

Sampling a concrete permutation from the solved `P` uses the Birkhoff-von Neumann decomposition: any doubly-stochastic matrix is a convex combination of permutation matrices, and you sample one permutation according to the combination weights. That is the serving path.

## Biega et al. 2018 — equity of attention over sessions

Biega, Gummadi, Weikum (SIGIR 2018) reframe fairness as a property that holds *across many impressions of the same item set*. For a single query repeated T times, the cumulative attention each item has received is a function of its position in each of the T rankings. If the goal is to make cumulative attention proportional to merit, the system must *vary* the ranking across impressions.

That re-framing has two engineering consequences:

- It is natural on repeated-query surfaces (job search where the user keeps coming back to the same query, music catalog browsing). It is unnatural on long-tail-query surfaces (each query happens only once).
- It allows a reranker to pay off unfairness *over time* rather than *within one impression*. If you want item A and item B to get equal lifetime exposure and A is more relevant, you serve A at the top for the first few impressions and B at the top for the next few; neither single impression is Singh-&-Joachims-fair but the amortisation is.

The core metric Biega et al. define is:

```
unfairness = Σ_i | attention_received(i) - attention_merited(i) |
```

Attention merited is `merit(i) / Σ merit(·)`; attention received is `exposure_cumulative(i) / Σ exposure_cumulative(·)`. The sum is the total absolute deviation.

## Diaz et al. 2020 — Expected Exposure

Diaz, Mitra, Ekstrand, Biega (CIKM 2020) unify the previous two into a single framework: a ranking policy π produces an *expected exposure vector* `ε_π ∈ R^N` across items. A target vector `ε_* ∈ R^N` encodes the fairness notion:

- `ε_* = merit / ||merit||_1` → merit-proportional (approximately Singh & Joachims).
- `ε_* = 1 / N` → equal exposure (approximately Biega).
- Any surface-specific choice.

The *Expected Exposure Loss* is the squared L2 distance `||ε_π − ε_*||²`, decomposable into a *disparity* term (variance of exposure within items of equal merit) and a *relevance* term (expected drop in exposure-weighted relevance). The paper makes explicit the exposure-vs-relevance Pareto frontier the engineer tunes along.

The practical importance of the Diaz et al. framing: *the target vector is the API*. You pick the target, the reranker optimises against it, and the metric that measures success is the same L2 distance. That consistency across choose-a-target / optimise / evaluate is why Expected Exposure is the reference framing in the 2024+ academic literature.

## The amortised-vs-single-impression distinction

This is the metric-choice forcing function and it is the single most important point in the chapter.

**Single-impression surfaces** show each list once (or near-once). Examples: a search query that is rare, an email digest, a one-off onboarding recommendation. Fairness for a single-impression surface *cannot* be about equalising cumulative attention across impressions because there is no "across impressions". The relevant framing is Singh & Joachims within one list: use a stochastic policy, accept the probability-of-fairness interpretation, serve a sampled permutation.

**Amortised / repeated-query surfaces** show items in many impressions over time. Examples: music home-page carousels that refresh daily, job-search queries repeated across sessions, infinite-scroll feeds. Fairness for an amortised surface *is naturally* defined over the time horizon: Biega et al. equity-of-attention, or a Diaz et al. Expected Exposure with cumulative exposure as the measurement.

The engineer's job: name which category your surface is in, name the target exposure distribution, pick the matching framing, and then build the measurement before the reranker. Mismatching here is the single most common first-year-on-the-job responsible-recsys bug: shipping a per-impression stochastic reranker on an amortised surface wastes variance, and shipping an amortised reranker on a single-impression surface fails to meet the fairness target at all.

A decision-flow sketch:

```
is this surface amortised (same query / same item set shown many times)?
├── yes → Biega / Diaz-amortised framing; measure cumulative exposure
│         over a windowed horizon (hourly / daily / 7-day)
│
└── no → Singh & Joachims single-impression framing; measure per-impression
         exposure against the LP-induced doubly-stochastic policy
```

## A reference measurement implementation

Something minimal that the exercise builds on. Pseudocode in numpy shape:

```python
def expected_exposure(rankings, position_bias):
    """
    rankings:       [T impressions, K positions]   # item IDs
    position_bias:  [K positions]                  # examination probs

    returns exposure vector [n_unique_items]
    """
    T, K = rankings.shape
    unique_items = np.unique(rankings)
    exposure = {i: 0.0 for i in unique_items}

    for t in range(T):
        for k in range(K):
            exposure[rankings[t, k]] += position_bias[k]

    exposure = np.array([exposure[i] for i in unique_items])
    return exposure / T  # average per impression


def expected_exposure_loss(exposure, target):
    """
    exposure, target: [n_items] exposure vectors, L1-normalised
    returns the Diaz et al. squared-L2 EE loss
    """
    return np.sum((exposure - target) ** 2)
```

This runs in seconds on a 7-day impression log of a mid-size surface. The exercise fleshes this out into a real evaluation pipeline against a public dataset.

## Where the reranker lives

Exposure-fair reranking is a *post-ranking* stage. The ranker (mod-105 – mod-107) outputs a top-N scored list; the exposure-fair reranker takes that list plus a target exposure vector and emits a permutation (deterministic) or a distribution over permutations (stochastic). Three families of reranker implementation:

- **LP-based**: solve Singh & Joachims' doubly-stochastic LP per request. Correct, slow for large N, needs an LP solver (SciPy's `linprog`, Google OR-Tools).
- **Greedy**: at each rank slot k, pick the item that minimises a linear combination of expected utility loss and exposure-gap penalty. Fast, approximate.
- **Policy-gradient**: train a small neural reranker whose loss is `λ · utility + (1−λ) · exposure_loss`. Pays a training-time cost in exchange for serving latency. Appropriate at very-large N.

Chapter 04 revisits these as the *diversification* family generalises to exposure-aware diversification; the math shares a lot of shape.

## Boundary — what this chapter does not cover

- **Group-fairness definitions** (demographic parity, equal opportunity, etc.) for protected attributes are chapter 03. Exposure fairness is *provider-side* — about item outcomes. Group fairness is *user-side* — about whether different user populations receive systematically different ranking qualities.
- **Causal-fairness** framings (counterfactual fairness, Kusner et al. NeurIPS 2017) are an orthogonal direction; this chapter stays within the observational / statistical-parity frame that the recsys literature actually ships.
- **Deep governance-evidence packaging** — what does the exposure-fairness report look like for a DSA Article 27 filing — is `ai-risk-engineer-learning` at level 25 and chapter 10 draws that boundary.

## Summary

- Provider-side exposure is a scalar per item (or per provider-group) defined as position-weighted examination summed over queries.
- Three canonical framings: Singh & Joachims 2018 (per-impression LP over stochastic policies), Biega et al. 2018 (amortised equity of attention), Diaz et al. 2020 (Expected Exposure with a target distribution; subsumes the earlier two).
- The amortised-vs-single-impression distinction is the metric-choice forcing function. Name the surface before the metric.
- Exposure-fair reranking is a post-ranking stage; LP / greedy / policy-gradient are the three implementation families.
- Exercise 01 of this module builds the measurement pipeline end-to-end on a public dataset.

Chapter 03 moves from provider-side to user-side — group fairness, protected attributes, and the mathematical incompatibility between the reasonable definitions.
