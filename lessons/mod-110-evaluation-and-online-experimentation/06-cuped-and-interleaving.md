# CUPED and Interleaving — Accelerating the A/B Loop

## Motivation

Chapter 05's power formula says that detection probability scales as `n / σ²`. A team can get more power by (a) increasing `n` (more traffic, longer window) or (b) reducing `σ²` (lower variance in the metric). Option (a) is expensive — larger samples cost real traffic exposure to a candidate that may be harmful — and slow. Option (b) is engineering work, not resource expenditure, and for most teams option (b) is where the biggest wins live.

This chapter covers the two standard variance-reduction techniques in the recsys A/B toolkit:

1. **CUPED** (Deng, Xu, Kohavi, Walker, *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*, WSDM 2013) — regress out the component of the outcome metric that is predicted by a user's pre-experiment behaviour. Standard variance reduction: **25 – 60 %**, translating into **1.3× – 2.5× effective sample size**.
2. **Interleaving** (Joachims 2003 for search; Chapelle, Joachims, Radlinski, Yue, *Large-Scale Validation and Analysis of Interleaved Search Evaluation*, TOIS 2012; Team-Draft Interleaving — Radlinski, Kurup, Joachims CIKM 2008; Netflix's Interleaving framework — Hofmann et al. and Netflix Tech Blog) — present *both* control and treatment items in the same user's result list and infer preference from which items the user clicks. Variance reduction: **~10× – 100× effective sample size** for ranking comparisons.

Both techniques have well-defined applicability regimes. A level-40 engineer knows which to reach for in which scenario and can implement the simple case of each in a weekend.

## CUPED — regress out pre-experiment behaviour

### The core idea

The observed outcome metric `Y_u` for user `u` is the sum of two things: (a) the component driven by the treatment (if any) and (b) the component driven by the user's own baseline behaviour. Users differ enormously in their baseline behaviour — some click 10× / day, some click 10× / month. Most of the variance in `Y_u` across users is actually **between-user heterogeneity**, not treatment effect. If you could subtract out the between-user heterogeneity, the remaining variance would be dominated by the treatment signal, and you could detect smaller effects with the same sample.

CUPED's trick: regress `Y_u` on a pre-experiment covariate `X_u` (typically, the same metric computed on the pre-experiment period), form the residual `Y_u − θ · X_u`, and compute the treatment effect on the residuals.

### The method

Let `Y_u` be the user's outcome during the experiment (e.g., sessions in the 2-week window). Let `X_u` be the user's same metric computed on a comparable pre-experiment period (e.g., sessions in the 2 weeks before the experiment started).

1. **Fit** `θ = Cov(Y, X) / Var(X)` on the combined data (both arms pooled). This is a simple univariate OLS slope.
2. **Transform** `Y_u^CUPED = Y_u − θ · (X_u − E[X])` for every user in every arm.
3. **Compare** the two arm means on `Y_u^CUPED` using the standard two-sample test. Compute the CI the usual way.

The transformed outcome has mean equal to `E[Y]` (by construction, since `E[X_u − E[X]] = 0`), so the treatment effect estimated on `Y^CUPED` is an unbiased estimate of the true treatment effect on `Y`. The variance is reduced by a factor of `(1 − ρ²)` where `ρ = Corr(Y, X)`.

If pre-experiment and in-experiment metrics correlate at `ρ = 0.8`, the variance reduction is `1 − 0.64 = 0.36`, i.e., **64 % variance reduction**, equivalent to `1 / 0.36 ≈ 2.8×` more users at the same statistical power.

### Why this works

The intuition is the same as any regression adjustment for a pre-treatment covariate in a randomised trial. Because users were randomly assigned to arms, `X_u` is independent of the treatment assignment; subtracting a fitted linear function of `X_u` doesn't bias the arm-mean difference. It does, however, remove the portion of `Y_u`'s variance that's predictable from `X_u`, which for behavioural metrics is a large fraction.

### Practical details

- **The covariate `X` must be pre-experiment.** Using an in-experiment covariate is a serious bias; if `X` is affected by the treatment, you're over-subtracting. Pick a time window that strictly precedes the experiment's start for both arms.
- **The covariate should correlate with the outcome.** For sessions / CTR / revenue metrics, same-metric-in-the-prior-window is usually the best choice. For a conversion metric where only ~2 % of users ever convert, the same prior metric is sparse and `ρ` is low; try alternative covariates (total sessions, past-conversion-probability from a predictive model).
- **New users have no pre-period data.** CUPED only reduces variance on users with pre-period activity. For users with zero pre-period data (new users since the experiment started), the covariate is 0 (or NaN and dropped); CUPED gives no variance reduction for them. This is usually fine — new users are often a minority of the sample — but the reported variance reduction is `(1 − ρ²)` only on the subset with non-trivial `X`.
- **Multiple covariates.** CUPED extends to multiple covariates via multivariate OLS: `θ_1 X_{1,u} + θ_2 X_{2,u} + …`. The fitted `Y^CUPED` subtracts the fitted linear combination. Diminishing returns past 2 – 3 covariates; the marginal `Δρ²` from adding features drops fast.
- **CUPED-ML.** Deng et al. and follow-up work (Jin, Tang, Xu, et al.) extend CUPED to use arbitrary ML predictions of `Y` from pre-experiment features. Instead of a univariate OLS slope, train a model `f(X_u)` that predicts `Y_u`, then compute `Y_u^CUPED = Y_u − (f(X_u) − E[f(X)])`. Larger variance reductions at the cost of a trained model per experiment type.

### Implementation sketch

```python
import numpy as np

def cuped_adjust(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Y: outcome per user, shape (n,)
    X: pre-experiment covariate per user, shape (n,)
    Returns: adjusted Y with variance reduction.
    """
    theta = np.cov(Y, X, bias=False)[0, 1] / np.var(X, ddof=1)
    return Y - theta * (X - X.mean())

# Per-arm adjustment, then standard two-sample test on adjusted values.
Y_adj = cuped_adjust(np.concatenate([Y_c, Y_t]),
                     np.concatenate([X_c, X_t]))
Y_c_adj, Y_t_adj = Y_adj[:len(Y_c)], Y_adj[len(Y_c):]
```

Two subtleties: (1) fit `θ` on the pooled data from both arms to preserve unbiasedness (fitting per-arm leaks arm label into θ); (2) centre `X` by its grand mean, not per-arm means.

### The variance reduction in practice

Empirical variance reductions reported by Microsoft (Deng et al.) and later by LinkedIn, Pinterest, and Netflix engineering blogs:

- **Sessions / page-views per user:** 40 – 60 % variance reduction. The strongest correlator with past activity.
- **Clicks / interactions per user:** 30 – 50 %.
- **Conversion / revenue per user:** 10 – 30 % because of sparsity.
- **Retention (binary):** 5 – 20 %. Pre-period activity is a modest predictor of retention.

The right question before running an experiment is: *"what is `ρ` for this metric on this surface?"* — computed from a prior-period sample, before the A/B starts. If `ρ > 0.5`, CUPED will meaningfully accelerate the experiment; if `ρ < 0.2`, CUPED's benefit is marginal and the complexity may not be worth it.

### Composing CUPED with the slice table

CUPED-adjusted top-line metrics should be the default report; slice tables should also show CUPED-adjusted deltas per slice (a slightly larger `θ` estimation effort, but straightforward). Don't report one number as CUPED and another as raw — pick one consistent reporting basis.

### Caveats

- **The base metric is still what the business wants.** You use CUPED to detect the effect; you ship on the **raw** metric. The raw metric is what moves the business; CUPED is a statistical tool for detection, not a replacement for the business metric.
- **Novelty effects can distort `ρ`.** If treatment changes user behaviour mid-experiment (chapter 05's novelty), the `θ` fitted on pooled data may not match either arm's underlying relationship. For big UI changes, consider fitting `θ` on control data only (the "control-side CUPED" variant).
- **CUPED does not fix bias.** If your experiment has SRM or any sampling asymmetry, CUPED preserves that bias. CUPED is variance reduction, not confounding correction.

## Interleaving — the within-user comparison

### The claim

For ranking experiments specifically, there is a technique that dwarfs CUPED's variance reduction: **interleave** the two ranked lists into a single list shown to each user, and infer preference from which items the user clicks. The paired within-user comparison eliminates between-user variance entirely — only the treatment effect remains.

Reported variance reductions from the Chapelle et al. TOIS 2012 and Netflix's interleaving work: **10× – 100× effective sample size**. An interleaving experiment with 1 000 users can distinguish rankers that an A/B experiment would need 100 000 users to distinguish.

### The setup

Two candidate rankers `R_A` and `R_B` produce two ordered lists `L_A = [a_1, a_2, ...]` and `L_B = [b_1, b_2, ...]` for the same query/context. An **interleaving policy** merges the two lists into a single list `L_merged` shown to the user. The user interacts (clicks some items). For each clicked item, we attribute the click to whichever ranker ranked it higher (ties handled per the policy). Over many users, count the per-user "A-credits vs. B-credits" and test whether A wins more often than B.

### Three interleaving policies

**Team-Draft Interleaving** (Radlinski, Kurup, Joachims CIKM 2008): alternate drafting positions between rankers. Pick a random order of rankers (say A, then B); the first picks its top-remaining-unpicked item; the second picks its top-remaining-unpicked item; alternate until the merged list is full. Attribution: each clicked item is credited to the ranker that drafted it.

Simple to implement, robust, the dominant choice in production. Netflix's open-source [Metaflow](https://metaflow.org/) ecosystem and various engineering blogs (LinkedIn, Pinterest, Yelp) report using Team-Draft.

**Balanced Interleaving** (Joachims 2003): maintain pointers into both lists, always append the next item that keeps the position-overlap balanced. Older, slightly less-used in production because of edge cases.

**Probabilistic Interleaving** (Hofmann, Whiteson, de Rijke SIGIR 2011): sample positions from a Plackett-Luce distribution over the merged list. More statistical regularity, less widely adopted.

For a level-40 engineer, Team-Draft is the practical default; the other two are literature to recognise.

### Why the variance reduction is so large

Consider the A/B alternative: two users, one in each arm, independently clicking. Their difference in click count is dominated by their individual propensities, not by the ranker. Interleaving's within-user pairing removes the propensity term: both A-credits and B-credits come from the same user with the same propensity, so the per-user `A_credits − B_credits` directly reflects which ranker served items the user preferred. Between-user variance cancels.

### When interleaving is the right choice

- **Comparing two ranking policies head-to-head.** This is the native use case. Two candidate rankers, same surface, same user traffic.
- **Fast iteration on candidate rankers.** The 10×+ effective sample size means you can run an interleaving experiment overnight that an A/B would need weeks to power.
- **Pre-A/B signal.** Many organisations run interleaving as the "quick decision" step: fast interleaving comparison narrows 5 candidates to 1 – 2, then A/B is run on those for the full launch decision.

### When interleaving is not the right choice

- **The treatment changes more than ranking.** Interleaving measures *within-page* preference signal — "did the user click more A-ranker items or more B-ranker items on this page". If the treatment also changes the UI, the layout, the number of items shown, the pricing, the content, interleaving no longer isolates the ranker effect. For those, A/B is the right tool.
- **The outcome metric is downstream of the ranked list.** If what you care about is "did the user's 30-day retention change", interleaving doesn't measure that — it measures within-session click preference. The two can diverge: an interleaved ranker can "win" by surfacing engaging short-term items that hurt long-term retention. Interleaving is **a leading indicator**, not a full-stack launch signal.
- **Low-click surfaces.** Interleaving needs clicks per user to produce credit counts. On a surface where most sessions have 0 clicks (long-tail content, marketplace browsing without engagement), interleaving's signal is sparse and the variance advantage shrinks.
- **Fairness-critical surfaces.** Interleaving mixes two rankers' outputs on every user; if the two rankers surface different sub-populations, users see a mixture. For surfaces with policy or fairness constraints that rankers enforce, the mixed surface may violate them.

### Analysis — the right test

For a user `u`, define the per-user interleaving outcome `Δ_u = credits_A(u) − credits_B(u)`. Over users, the null hypothesis is `E[Δ] = 0`.

Standard tests:

- **Sign test / binomial test.** For each user, assign `+1` if `Δ_u > 0`, `−1` if `Δ_u < 0`, 0 otherwise. Test whether the proportion of positives is `> 0.5` (binomial). Robust to magnitude; the default for Team-Draft.
- **Wilcoxon signed-rank test.** Uses magnitudes of `Δ_u`, more powerful when magnitudes carry information.
- **Paired bootstrap.** Compute the mean `Δ`, bootstrap the per-user `Δ_u` to get a CI. Interpretable.

The effect-size unit is the **expected preference probability** — `P(user prefers A) = (P(Δ > 0) + 0.5 P(Δ = 0))`. A value of 0.55 means "55 % of users prefer A over B"; values of 0.52 are often shippable; values of 0.48 are losses; a confident `0.50` is a tie.

### Netflix's framing — "A/B is downstream of interleaving"

Netflix engineering has publicly described their experimentation stack as a pipeline: candidate rankers compete in interleaving; the winner (or top 2) go to A/B; the A/B winner ships. The interleaving stage is **cheap** (days, 10× fewer users needed per decision) and the A/B stage is **expensive but ground-truth** (weeks, full statistical power on the real launch metric). The pipeline shape matches the mod-107 ch. 10 offline-gate + mod-110 A/B composition: multiple progressively-expensive filters before committing to the slow / costly step.

## CUPED + Interleaving — composing them

Within an A/B experiment, CUPED-adjusting the outcome is the default. Within an interleaving experiment, CUPED is typically not needed — within-user pairing has already eliminated the between-user variance CUPED would attack. One exception: if the interleaving outcome is a user-level metric (e.g., "per-user credit margin over the whole experiment window") rather than per-session, a weak CUPED adjustment on it can still trim residual variance.

## When these are not enough

If CUPED + interleaving together are not enough to power the comparison you want, the remaining options:

- **Run longer.** Standard first-line. Variance reduction techniques scale the effective sample; they don't change the fundamental `n / σ²` ceiling.
- **Increase traffic allocation.** Shift from 1 % / 1 % to 10 % / 10 %. Costly if the candidate is harmful.
- **Use a more informative outcome metric.** Downstream conversion rate has high variance; proxy metrics (click-through rate, dwell time, saved-item count) have lower variance and often move earlier. Pick a metric that is close to the treatment effect's mechanism.
- **Switch to a cluster-randomised or switchback design** (chapter 07) if the fundamental issue is network effects, not noise.

## Pitfalls specific to this chapter

- **CUPED with `X` sampled after treatment start.** Anything that could be affected by the treatment is not a valid pre-period covariate. Enforce a strict time window.
- **Fitting `θ` per-arm.** Introduces bias; fit `θ` pooled over both arms.
- **Reporting "CUPED-adjusted +1.5 %" without clarifying.** The adjusted number is a detection tool; the business value should be reported on the raw metric. Report both.
- **Interleaving on experiments where the treatment is more than ranking.** You will measure a confound. Use A/B.
- **Attribution leakage in Team-Draft.** If both rankers rank the same item in position 1, Team-Draft's random-first-picker gets the credit; the attribution is correct in expectation but noisy per-user. Keep enough traffic to average out.
- **Comparing interleaving outcome to A/B outcome and expecting them to match.** They measure different things. Interleaving measures ranking preference within a session; A/B measures downstream business metric. Correlation is often high but not perfect.

## The exercise

Exercise 05 of this module is the hands-on: on a simulated log or a public dataset, implement (a) CUPED on a user-level metric (session count), reporting the variance reduction `(1 − ρ²)` empirically, and (b) Team-Draft Interleaving between two candidate rankers, reporting the preference probability and its CI. Compare the detection speed of a CUPED-adjusted A/B vs. an interleaving experiment at the same sample size.

## Summary

- **CUPED** (Deng et al. WSDM 2013) reduces A/B outcome variance by regressing out the component predictable from a pre-experiment covariate. Typical variance reduction: 25 – 60 %, equivalent to 1.3× – 2.5× more users. Simple to implement (one slope fit and a residual).
- CUPED requires a strictly pre-experiment covariate; fit `θ` pooled across arms; still ship on the raw metric.
- **Interleaving** (Team-Draft, Radlinski et al. CIKM 2008; Chapelle et al. TOIS 2012; Netflix) presents both rankers' outputs to the same user and infers preference from clicks. Variance reduction is enormous (10× – 100× effective sample size) but applies only to ranker-vs-ranker comparisons.
- Interleaving is a leading indicator, not a replacement for A/B. The mature pattern: interleaving narrows the candidate set cheaply; A/B does the launch-decision-grade read.
- CUPED and interleaving compose: CUPED inside A/B is the default; CUPED inside interleaving is usually not needed.
- Reach for cluster-randomised or switchback designs (chapter 07) when the issue is network effects, not noise.

Chapter 07 moves to the harder class of experiments: marketplace surfaces where user-level randomisation fails because the arms interfere with each other. DoorDash, Instacart, and Airbnb's experimentation discipline is the reference, and the designs — cluster-randomised, switchback, graph-cluster — are the recsys engineer's toolkit for those surfaces.
