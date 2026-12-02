# IPS-LTR and Recommendations-as-Treatments — The Standard Unbiased-LTR Recipe

## Motivation

Chapter 05 wrote the click-model factorisation. Chapter 06 estimated the position propensities `θ_k`. This chapter assembles the full training recipe: **inverse propensity scoring** applied to LTR losses so that the training objective is an unbiased estimator of what the model would optimise on relevance-labelled data. The two canonical references:

- **Joachims, Swaminathan, Schnabel, *Unbiased Learning-to-Rank with Biased Feedback*, WSDM 2017.** The IPS-LTR paper. Shows that for additive ranking metrics (NDCG, DCG, MRR, ERR), propensity-weighting clicks by `1/θ_k` produces an unbiased estimator of the metric and that gradient descent on the IPS-weighted loss converges to the same ranker you'd get from relevance labels.
- **Schnabel, Swaminathan, Singh, Chandak, Joachims, *Recommendations as Treatments: Debiasing Learning and Evaluation of Explicit Feedback*, ICML 2016.** Generalises the frame: a recommendation is a **treatment**, the user's response is an **outcome**, and unbiased estimation of policy value is the **causal-inference** problem of estimating a treatment effect from biased observational data. IPS and self-normalised IPS apply.

By the end of this chapter the engineer can implement IPS-LTR on top of a LambdaMART / neural ranker, has a working variance-control strategy (propensity clipping, self-normalisation), and can read the Recommendations-as-Treatments paper as the generalisation.

## The IPS estimator for ranking

### Setup

Logged data from the production policy `π₀`:

```
D = {(q, y_q, π₀ list, click vector c_q)}
      q       ::= query (user + request context)
      y_q     ::= the ranked list shown                (length n_q)
      c_q     ::= the click vector                     (c_{q,k} ∈ {0, 1})
```

We want to learn a new ranker `π̂` whose score function is `s(x; θ)`. Under the PBM assumption `P(c_{q,k} = 1) = θ_{rank_k} · r(q, y_{q,k})`, the Joachims et al. WSDM 2017 result is:

For an additive metric `Δ_q(π̂) = Σ_i λ_i(π̂) · r(q, i)` where `λ_i(π̂)` is the per-item contribution (e.g., `1/log₂(1 + rank_π̂(i))` for DCG), the **IPS estimator**

```
Δ̂_q(π̂) = Σ_{i : c_{q,i} = 1} λ_i(π̂) / θ_{rank_{π₀}(i)}
```

is an *unbiased estimator* of the expected metric under the policy `π̂`:

```
E_{clicks}[Δ̂_q(π̂)] = Δ_q(π̂)    (in expectation over the click model, given π₀'s displays)
```

This generalises: for any additive-over-items metric, you can estimate it from clicks by summing the per-item contribution weighted by the inverse propensity of the position at which `π₀` showed the clicked item.

### The IPS-LTR training objective

Instead of training against graded labels, train against the IPS-weighted click signal. Concretely, for an LTR loss `L(s, data)`:

```
L_IPS(s; D) = Σ_q Σ_{i : c_{q,i} = 1}   L_pair(s; q, i) / θ_{rank_{π₀}(i)}
```

A level-40 engineer should understand the implementation this translates to:

- Clicked items at low-propensity positions (e.g., position 10) contribute more to the training signal than clicked items at high-propensity positions (e.g., position 1). The ranker learns that a click at position 10 is a *strong* positive signal (because few users even saw it), and a click at position 1 is a *weak* positive signal (because most users saw it).
- Non-clicked items are treated by the specific loss — RankNet pairs them with clicked items with per-pair IPS weighting; LambdaMART-style losses weight the `|ΔMetric|` by the IPS factor.
- Only clicked items need a propensity weight; the "unexamined" positions are handled implicitly by the loss (RankNet / LambdaMART naturally pair clicked positives with unlabelled negatives).

### Code sketch (pairwise variant)

```python
# For each query q, iterate clicked-positives × everything-else pairs
# and apply IPS weight to the per-pair loss.

for q in batch:
    scores = scorer(x_q)                               # (n_q,)
    propensities = theta[production_ranks[q]]          # (n_q,)
    clicked = (c_q == 1)                               # (n_q,) bool
    for i in positive_positions(q):
        for j in negative_positions(q):
            weight = 1.0 / propensities[i]             # IPS weight
            pairwise_loss += weight * pairwise_logistic(scores[i], scores[j])
```

Real implementations vectorise this over `(positive, negative)` pairs per query, apply `|ΔNDCG|` weighting (LambdaRank) multiplicatively on top of the IPS factor, and optionally subsample pairs to keep the quadratic cost bounded.

## Variance control — propensity clipping and self-normalisation

### The variance problem

IPS estimators are unbiased in expectation but have **unbounded variance** in the worst case: if `θ_k → 0` for some position `k`, a single click at that position produces a training signal weighted by `1/θ_k → ∞`. In practice, `θ_K` at the tail (position 20, 50, 100) is both small and uncertain, so the IPS weights have a heavy tail.

Three practical fixes:

### Propensity clipping

```
θ_k^clipped = max(θ_k, τ)
```

for a clipping threshold `τ > 0`. Clipped IPS is biased (because large weights are cut off) but has bounded variance. The bias-variance trade-off is usually favourable: `τ = 0.01` (so no training example is weighted more than 100×) is a standard starting point.

Clipped IPS loses the unbiasedness guarantee but typically wins on *practical* MSE of the ranker's quality metric. Chapter 08's doubly-robust family offers a more principled variance control.

### Self-normalisation (SNIPS)

**Self-normalised IPS** (Swaminathan & Joachims NeurIPS 2015) replaces

```
Δ̂_IPS = (1/|D|) Σ_q (Σ_i clicked_q,i / θ_i)
```

with

```
Δ̂_SNIPS = Σ_q (Σ_i clicked_q,i / θ_i) / Σ_q (Σ_i 1 / θ_i)
```

i.e., normalises the IPS-weighted click sum by the IPS-weighted exposure sum. SNIPS is *consistent* but no longer *unbiased* (the ratio of two unbiased estimators is not unbiased). Empirically SNIPS has much lower variance than vanilla IPS, often several orders of magnitude, and is the standard off-policy evaluator (chapter 08). For *training*, vanilla IPS with clipping is more common because SNIPS's ratio form interacts awkwardly with gradient descent.

### Doubly robust (DR) weighting

The third option — plug in a *direct method* reward-model estimate and combine with IPS so you get an unbiased estimator that has variance only when the reward model is wrong *and* the propensity is extreme. Chapter 08 builds this; for training it is less commonly used because of the extra model complexity, but it is the gold-standard off-policy evaluator.

## Recommendations as Treatments — the generalisation

### What the paper shows

Schnabel, Swaminathan, Singh, Chandak, Joachims, ICML 2016. The frame:

- Consider a user × item matrix of explicit ratings (Netflix / Yahoo! Music style).
- Users do not rate all items; they rate the ones they *chose* to engage with. The set of rated `(u, i)` pairs is the "treatment" set — exposure to the item.
- The missing data are **MNAR** — missing not at random — because users systematically rate items they like.
- Training a matrix factorisation on observed-only data and evaluating by sampling held-out observed cells gives *biased* MSE estimates in both directions.

The fix: estimate the exposure probability `P(u rates i)` and weight the training loss / evaluation metric by its inverse. For an outcome metric `L` and an observed-rating indicator `O_{u,i}`:

```
L_IPS = (1 / (|U| · |I|)) Σ_{u,i : O_{u,i} = 1} ℓ(u, i) / P(O_{u,i} = 1)
```

This is exactly the same structure as IPS-LTR, with "position-based exposure" generalised to "whatever determines which items the user interacts with" (search intent, personalisation history, UI prominence). The paper demonstrates IPS and SNIPS on the Yahoo! R3 and Coat Shopping datasets, both of which have a small MCAR (missing completely at random) test slice that lets them verify the correction.

### Why this is important for a level-40 engineer

- **It unifies ranking and matrix-factorisation unbiased-learning literatures.** The IPS-LTR paper's results for ranking and the Schnabel et al. paper's results for matrix factorisation are instances of the same propensity-weighted empirical risk minimisation story. One recipe, two surfaces.
- **It names the missing-data assumption explicitly.** The user × item matrix is MNAR because of self-selection. Ignoring that is the canonical mistake.
- **It provides a data pattern you can use for validation.** Yahoo! R3 and Coat Shopping are small datasets with a deliberate MCAR test slice; any propensity-weighting method you build should be sanity-checked on these. Chapter 09 names KuaiRec as the modern large-scale analogue.

## The Agarwal 2019 extension — trust-aware IPS

If chapter 05's trust-bias model is in play (non-zero `ε⁻_k`), the IPS estimator above is biased. **Agarwal, Takatsu, Zaitsev, Joachims, *A General Framework for Counterfactual Learning-to-Rank*, SIGIR 2019** extends the WSDM 2017 result to additive metrics under the trust-bias click model. The estimator is slightly more complex:

```
Δ̂_q(π̂) = Σ_i  λ_i(π̂) · (c_{q,i} − ε⁻_{rank_{π₀}(i)}) / (θ_{rank_{π₀}(i)} · (ε⁺_{rank_{π₀}(i)} − ε⁻_{rank_{π₀}(i)}))
```

The structure is the same — subtract off the trust-bias noise floor, divide by the trust-aware exposure. When `ε⁺_k = 1, ε⁻_k = 0` this reduces to the WSDM 2017 estimator.

In practice, most production teams use the WSDM 2017 pure-PBM form, validate against intervention data (chapter 06), and only upgrade to the SIGIR 2019 trust-aware form when the validation shows systematic bias.

## Implementation — IPS in LightGBM `lambdarank`

LightGBM supports per-row weights via the `weight` argument to `lgb.Dataset`. The IPS-LTR recipe in LightGBM:

```python
weight_vector = np.where(clicked == 1, 1.0 / theta[production_rank], 0.0)
# Clip for variance
weight_vector = np.clip(weight_vector, 0, 1.0 / tau)

dtrain = lgb.Dataset(
    X,
    label=clicked.astype(int),         # binary click, not graded relevance
    group=group_vector,
    weight=weight_vector,
)
```

Three things to verify once you ship this:

- **Weights sum per-query should be sensible.** Compute `weight_vector.sum() / group_vector.sum()`; it should be O(1), not O(1000). If it is huge, your clipping threshold is too permissive and you have a handful of position-50 clicks dominating the loss.
- **Unclicked rows get weight 0** (so they contribute no direct training signal). The pairwise loss itself still pairs them with clicked positives; the IPS weight on the positive carries the correction.
- **A pointwise sanity-check: IPS-weighted CTR should be approximately constant by position.** On the training data, `Σ clicked_at_k / θ_k / Σ impressions_at_k / θ_k` should flatten across positions once the IPS correction is applied (because `θ_k / θ_k = 1`). If it still has a strong position dependence, the propensities are wrong.

## A warning on propensity model drift

Once IPS-LTR is live, the ranker changes behaviour, which changes the exposure distribution, which invalidates the propensity estimates. Two safeguards:

- **Re-estimate `θ_k` periodically.** If the surface is drifting (new personalisation features, UI change, slate size change), the propensity profile changes with it. Monthly or quarterly re-estimation is typical; alert if `θ_k` shifts by more than, say, 20 % between estimates.
- **Validate against intervention data each time.** A small rotating RandPair slice (chapter 06) is the honest check. If online-logged EM `θ_k` disagrees with RandPair `θ_k`, debug.

## Summary

- **IPS-LTR** (Joachims, Swaminathan, Schnabel WSDM 2017) weights each clicked-position's training contribution by `1/θ_k` and produces an unbiased estimator of additive ranking metrics under PBM.
- **Recommendations as Treatments** (Schnabel et al. ICML 2016) is the parallel result for matrix factorisation / explicit feedback: a recommendation is a treatment, observed ratings are MNAR, propensity-weighting is the fix.
- Variance control matters: propensity clipping (biased, bounded variance), SNIPS (consistent, lower variance for evaluation), DR (chapter 08). For training, clipped IPS is standard.
- Trust-bias extension (Agarwal et al. SIGIR 2019): same recipe, more parameters, use when PBM-IPS fails validation.
- Shipping IPS-LTR in LightGBM: use `weight=1/θ_{rank} · [clicked]`, with clipping; verify the weights don't blow up and that the IPS-weighted CTR flattens by position.
- Propensities drift as the ranker changes; re-estimate periodically and validate against a small rotating intervention slice.

Chapter 08 turns to the *evaluation* side: given a candidate ranker `π̂`, how do you estimate its policy value **from logs** without shipping it to a full A/B test? The off-policy evaluation estimator family — IPS, SNIPS, DR, POEM — is the answer.
