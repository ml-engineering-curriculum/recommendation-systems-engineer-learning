# Popularity, Selection, and Exposure Bias — the Chen et al. TOIS 2022 Taxonomy

## Motivation

mod-107 tackled position bias: the training click is conditioned on the user examining the position, and if the position-examination probability varies across slots, naive click-as-label training learns a position-biased ranker. The IPS / DR correction solved that.

Position bias is one of seven canonical biases enumerated in Chen, Dong, Wang, Feng, Zhu, Chua's *Bias and Debias in Recommender Systems: A Survey and Future Directions* (ACM TOIS 2022), and it is not the one that bites recommender systems hardest in practice. This chapter walks the full taxonomy, names which biases the earlier modules already addressed, which ones remain, and how to compose the debiasing techniques with the mod-107 IPS / DR counterfactual-estimator machinery.

The practical importance: a ranker can be unbiased with respect to position (mod-107 solved) and still be systematically biased against long-tail items (popularity bias), against never-exposed items (exposure bias), and against under-reported user segments (selection bias). These three are the biases this chapter engineers against.

## The Chen et al. taxonomy, in one page

The survey organises recommender biases along *who* introduces the bias — the user, the data, the model, the system — into seven categories. Summarised in the ranker's native terms:

| Bias | What it is | Where it enters | Example effect |
|---|---|---|---|
| **Selection bias** | Users self-select which items to rate; rated items are not a random sample of all items the user has preferences on. | Data collection | Classic "Yahoo! R3 Music" setting: ratings in the wild are biased toward items the user already liked; ratings on a random-exposure slice are unbiased. |
| **Exposure bias** | The system only logs interactions on items it chose to show. Items never shown have no engagement data; the ranker treats unobserved as negative. | Logging policy (mod-105 negative-sampling collides here) | Closed-loop reinforcement of the current ranker's choices; long-tail items never surfaced never collect positive signal. |
| **Conformity bias** | Users engage with popular items partly because they're popular (social proof, rating-median herding). | User behavior | Explicit ratings drift toward the community average; implicit engagement over-counts popularity. |
| **Position bias** | Engagement is conditional on position-dependent examination. | Logging mechanism | Mod-107's territory. |
| **Popularity bias** | Popular items get more training-data representation; the ranker learns to favour them further; feedback loop. | Training-data distribution + model objective | "Only shows top items" complaint; long-tail invisible. |
| **Unfairness** | Protected-attribute-correlated biases cascade through the data into the model. | Society → data | Chapter 03's territory. |
| **Inductive bias** | Model architecture / loss embeds assumptions that are correct for some data regimes and wrong for others. | Modeling | Generic ML concern; outside the survey's main focus. |

The three biases this chapter engineers against — because they are not already covered elsewhere in the track — are **selection bias**, **exposure bias**, and **popularity bias**. All three compose with the mod-107 IPS / DR machinery; all three have canonical measurements; all three have shipped debiasing recipes.

## Selection bias

The canonical formulation. For a rating matrix R with observed entries O ⊂ U × I, standard matrix-factorisation / ERM assumes the observed ratings are missing-at-random. In practice they're missing-not-at-random: users rate items they've already decided to engage with. A training objective of "minimise prediction error on observed ratings" is optimising on a biased sample.

**Measurement.** The canonical test: compare a model's predictions on a *held-out missing-at-random slice* against a *held-out missing-not-at-random slice*. If the model performs much better on the MNAR slice, it has selection bias — it has learned the "who rates what" distribution rather than the "who prefers what" distribution. The Yahoo! R3 Music Ratings dataset and the Coat dataset (Schnabel et al. ICML 2016) ship with explicit MAR holdouts for this test.

**Debiasing.** Three recipes, in order of production popularity:

1. **IPS on the training loss** (Schnabel et al. ICML 2016, *Recommendations as Treatments*): weight each observed interaction by `1 / P(observation | user, item)`. The propensity is estimated by a separate model (user-propensity · item-propensity logistic regression is a common shape). The reweighted loss is an unbiased estimator of the counterfactual full-coverage loss. This directly composes with mod-107's IPS framework.
2. **Doubly robust** (Wang et al. ICML 2019 *Doubly Robust Joint Learning for Recommendation on Data MNAR*): combine IPS with a direct-method prediction model; the combined estimator is unbiased when either component is correct. Standard recipe for production MNAR correction.
3. **Causal-structural models** (Bonner & Vasile RecSys 2018 *Causal Embeddings for Recommendation*, Wang et al. SIGIR 2020): explicitly model the treatment assignment (exposure) and the outcome (engagement) as separate structural equations. More machinery, higher ceiling, less common in production.

The dominant choice at scale is (1) with the propensities estimated from the explicit MAR holdout where available, or from a proxy model otherwise.

## Exposure bias

Close cousin of selection bias but with a different point of entry: the system *chose* which items to expose, so unobserved items are not missing-at-random, they are missing-because-the-policy-did-not-pick-them. In the extreme, exposure bias is the "closed-loop" problem: the ranker trains only on items the ranker chose to show, so the ranker never learns about anything it didn't pick.

**Measurement.** Two canonical tests:

- **Random-exposure slice.** A small traffic fraction (1 – 5%) receives randomised exposure; the resulting data is uncorrelated with the main policy and serves as a measurement. mod-108's exploration budget is the same mechanism applied for a different purpose.
- **Fully-observed dataset validation.** KuaiRec (Gao et al. CIKM 2022, see mod-107 chapter 09) and the sibling KuaiRand are rare datasets where exposure is approximately fully observed for a user cohort; off-policy estimators can be graded against the ground truth.

**Debiasing.** The three recipes, mapped to recsys shape:

1. **Propensity-weighted training**: weight each logged interaction by `1 / exposure_probability`. The propensity is the production policy's probability of showing item i to user u — which the policy itself can log, or which must be estimated from a logistic model on propensity-stratified features. This is directly mod-107's IPS-LTR recipe applied to the exposure direction.
2. **Negative-sampling with exposure correction.** Standard implicit-feedback training (BPR, two-tower) samples negatives uniformly from the catalog. Exposure-corrected sampling (He et al. WWW 2017, Yang et al. SIGIR 2018) samples negatives proportional to the exposure propensity — biased toward items the user *could have* engaged with but didn't.
3. **Online exploration.** mod-108's territory: epsilon-greedy / Thompson sampling / UCB inserts exposure into the policy on a schedule; the inserted exposure generates the propensity-known data that debiases training and evaluation going forward. Operationally, exploration + IPS is the composed recipe.

Exposure bias is the responsible-recsys bias with the largest compounding effect: a model that is 10% exposure-biased today, with no correction, drifts further every training cycle because the next cycle's data reflects the current biased policy. The feedback loop is the thing to interrupt.

## Popularity bias

The simplest of the three to state and the most visible to users. Popular items dominate the training data (because they have more engagement), the ranker learns to score popular items highly (because they're prevalent and often engaging), and because the ranker scores them highly, the policy shows them, and they stay popular. The long-tail is invisible.

**Measurement.** Three standard metrics:

- **Average recommendation popularity (ARP).** For a model's top-K list, average the global engagement count of the recommended items. Compare to the catalog's mean engagement count. A ratio of ARP / mean-catalog-popularity far above 1.0 is a quantitative popularity-bias score.
- **Long-tail coverage.** Fraction of items in the bottom-80% of the catalog's engagement distribution that appear in at least one user's top-K list over a measurement window. Low coverage (< 10% is typical for uncorrected models) means the long tail is invisible.
- **Popularity-stratified NDCG.** Compute NDCG on head items (top-20% popularity) and tail items (bottom-80%) separately. Large gap means the model is much better at head than tail.

**Debiasing.** Six recipes, in roughly ascending order of machinery:

1. **Pop-aware loss term.** Add `+ γ · Σ popularity(i) · score(i, u)` penalty to the loss; the ranker learns to discount high-popularity items.
2. **Propensity-weighted loss with popularity as the propensity.** IPS with `P(engagement | item) ∝ popularity(item)`. The weighted loss is an unbiased estimator of popularity-balanced relevance. This directly composes with mod-107's IPS machinery.
3. **Causal popularity decomposition** (Zhang et al. SIGIR 2021 *Causal Intervention for Leveraging Popularity Bias in Recommendation*): separate the popularity cause from the quality cause and recommend on quality alone.
4. **Post-hoc reranker with a popularity-floor constraint.** Chapter 04's submodular-set reranker with "cover at least X items from the bottom-80% of popularity" as a coverage objective. Lightweight; shippable.
5. **Exposure-fair reranker.** Chapter 02's framing applied with popularity-defined groups (head vs tail) as the two groups. The LP or greedy version both work.
6. **Model-architecture changes.** User-item two-towers with explicit disentangling of popularity and quality signals (Wei et al. KDD 2021, Zheng et al. WWW 2021). Higher-ceiling, more engineering.

The level-40 default for a first pass is (4) — the reranker is the cheapest, most-reversible intervention. If the reranker alone can't close the measured popularity gap to the target, escalate to (2) training-time correction or (6) architectural changes.

## Composing the biases — the pairing with mod-107

mod-107 taught IPS / DR as a position-bias correction. The structural insight of the Chen et al. survey is that IPS / DR is a *framework*, not a position-bias-specific recipe. Any of the biases above can be IPS-corrected by:

1. Defining the biasing mechanism as a probability distribution over "observed given existence."
2. Estimating that distribution from logs or from a dedicated randomisation slice.
3. Weighting the training loss by the inverse of that probability.
4. Validating on the IPS-shaped holdout (random-exposure slice or fully-observed dataset).

The tri-fold application:

```
                ┌────────── position bias (mod-107) — propensity = position-examination
                │
mod-107 IPS ────┼────────── selection bias (this chapter) — propensity = P(observed | prefers)
                │
                └────────── exposure bias (this chapter) — propensity = P(shown | u, i)
                                └────── popularity bias is a special case —
                                        propensity ∝ item popularity
```

One framework, four biases, four propensity-estimation recipes. The engineer writes the IPS training-loop once and parameterises the propensity by the bias being corrected.

## Measurement pattern — the debiasing dashboard

Production debiasing is an observability problem as much as a modeling one. Minimum dashboard:

1. **Top-K popularity histogram** per week. Flag weeks where the top-20% items receive > 80% of the top-K exposures (an inflection away from Pareto distribution).
2. **Long-tail coverage** per week. Flag when coverage drops below the surface's target (set by the product team; 10 – 30% is a common range).
3. **Popularity-stratified NDCG** per cohort of items grouped by engagement quintile. Flag when the head-vs-tail gap widens.
4. **Exposure-weighted recall** on the held-out MAR slice (if you have one). Compare to the ERM training's recall on the MNAR slice; the gap is the selection-bias estimate.
5. **Alerting thresholds** tied to the above. Chapter 10 of mod-107's launch gate extends to include "candidate model does not regress long-tail coverage below the floor."

## Boundary — what this chapter does not cover

- **Position bias and the IPS / DR estimator derivations** are mod-107 (chapters 05 – 08). This chapter uses the result; does not re-derive.
- **Fully-observed-dataset off-policy evaluation** on KuaiRec is mod-107 chapter 09. This chapter references it.
- **Reinforcement-learning solutions for closed-loop breaking** (training the policy and the data-collection together) is mod-108.
- **Causal-fairness depth** — modeling the structural causes of the bias end-to-end — is `ai-risk-engineer-learning` level 25.

## Summary

- Chen et al. TOIS 2022 enumerate seven recsys biases; this chapter owns selection, exposure, and popularity bias (position bias is mod-107; unfairness is chapter 03; conformity is user-behavior; inductive bias is general ML).
- Selection bias: observed interactions are not MAR; correct with IPS-weighted loss (Schnabel et al. 2016), DR (Wang et al. 2019), or causal-embeddings (Bonner & Vasile 2018).
- Exposure bias: unobserved interactions are missing-because-not-shown; correct with propensity-weighted training (mod-107 IPS-LTR), exposure-corrected negative sampling, or online exploration (mod-108).
- Popularity bias: feedback loop makes popular items more popular; correct with pop-aware loss, IPS with popularity as propensity, causal decomposition, or — easiest first — a reranker with popularity-floor coverage.
- One IPS / DR framework, four biases, four propensity-estimation recipes. The engineer writes the loop once.
- Production debiasing is an observability problem: dashboard the popularity histogram, long-tail coverage, popularity-stratified NDCG, MAR-vs-MNAR gap; alert on regressions; gate candidate models.
- Exercise 05 builds the debiasing pipeline end-to-end on a public dataset.

Chapter 08 moves from "the ranker's training-data distribution" to "the ranker's training-data access" — privacy-preserving personalization.
