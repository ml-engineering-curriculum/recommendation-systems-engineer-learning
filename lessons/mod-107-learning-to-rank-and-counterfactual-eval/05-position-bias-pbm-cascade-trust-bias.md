# Position Bias — PBM, Cascade, and Trust-Bias Click Models

## Motivation

Chapters 01 – 04 trained rankers as if the labels were ideal. For editorial MSLR / Yahoo LTR data they are — paid annotators grade each `(query, document)` pair in isolation. For recsys logs they are not. A production click log is a record of what the **current ranker's policy showed** at what position, not a record of the user's intrinsic preferences. A click on position 1 is overwhelmingly determined by the fact that position 1 was shown first and got examined by essentially everyone; a click on position 10 was conditional on the user scrolling that far, which they did only ~20 % of the time.

Treating a click directly as "the user likes this item" and a no-click directly as "the user doesn't" perpetuates the production policy: the ranker that put this item in position 1 is rewarded with click training data that *validates* position-1, and the never-exposed items receive no learning signal at all. The feedback loop is called **position bias**, and it is the most consequential form of confounding in recsys training data.

This chapter builds the three canonical **click models** that factorise observed clicks into a *bias* term and a *relevance* term. Chapter 06 estimates the bias term empirically. Chapter 07 plugs the estimated biases into training (IPS-LTR). Together they are the standard unbiased-LTR recipe.

## The click, decomposed

For a shown item at position `k` in response to query `q`, observe a click `C ∈ {0, 1}`. The click is a function of several latent events. The field has converged on three canonical factorisations:

- **PBM (Position-Based Model)** — `C = E · R` where `E` is "the user examined position `k`" (depends only on `k`) and `R` is "the user judged the item relevant" (depends only on query and item, not position).
- **Cascade Model** — the user scans top-to-bottom; examination of position `k+1` depends on whether the user clicked (or stopped) at position `k`. Formalises the observation that users do not examine positions in parallel; they scan a ranked list.
- **Trust-Bias (DCTR, Trust-Aware, Agarwal et al. WWW 2019)** — the user's willingness to click an examined position depends on whether they *trust* the ranker. Position-1 clicks are more likely even conditional on examination; non-relevant items in high positions get spurious clicks because the user trusts the ranker's placement.

These three are not mutually exclusive — real user behaviour is a mix — but each is tractable, each has a parametric form, and each supports propensity estimation (chapter 06). The chapter builds all three in order of increasing structural fidelity.

## The Position-Based Model (PBM)

### Factorisation

For an item of true relevance `r` at position `k`:

```
P(C = 1 | position = k, relevance = r) = θ_k · r
                         θ_k ::= P(examination | position = k)   // the propensity
                         r   ::= P(click | examined)             // the relevance
```

The examination probability `θ_k` is the **position propensity** — the probability that an average user even looks at position `k`. It is the parameter position-bias correction needs to estimate. The relevance `r` is what we actually want to learn.

Critical properties of PBM:

- **Examination depends only on position.** Not on the item at that position, not on other items. This is a strong independence assumption — real users probably examine position 5 differently depending on whether positions 1 – 4 were engaging — but it is the simplest factorisation that admits clean propensity estimation.
- **`θ_k` is monotonically decreasing in `k`.** Position 1 gets the most examinations; position K gets the fewest. Empirical web-search studies (Joachims et al., CHI 2007; Chapelle et al. WSDM 2012) find typical web-search `θ_k ≈ k^{−1}` with heavy tails; recsys-feed `θ_k` can be flatter because the surface is scroll-oriented.
- **Normalisation convention.** Fix `θ_1 = 1` by convention (so propensities are relative to position 1). All other `θ_k < 1`. Alternative normalisations work; the convention matters only for interpretation.

### What PBM gives you

With `θ_k` known, every click's contribution to an estimator can be *re-weighted* by `1/θ_k` to undo the position-exposure effect. A click at position 10 counts for `1/θ_{10}` times more than a click at position 1, because the position-10 click's user already cleared the examination bar that only `θ_{10} ≈ 0.2` of users clear. Chapter 06 estimates `θ_k`; chapter 07 plugs it into training (IPS-LTR).

### What PBM gets wrong

- **Examinations are not independent of surrounding items.** A user who sees positions 1 – 3 full of garbage leaves the result; the examination probability of position 5 falls. PBM can't model this.
- **No notion of scanning order.** A user who clicks position 3 and stops has an examination profile very different from one who scrolls to position 10 and never clicks. PBM lumps them.
- **Clicks on relevant items don't change the model.** In reality, a relevant click gives *more* examination to subsequent positions (the user is engaged); PBM treats that as fixed.

Cascade-family models fix the second two problems.

## The Cascade Model

### Factorisation

The cascade model (Craswell, Zoeter, Taylor, Ramsey, WSDM 2008) assumes the user scans positions `1, 2, 3, ...` until they click, then stops. For an item of relevance `rᵢ` at position `i`, the per-position click and continuation probabilities are:

```
P(click at i | not-yet-clicked at 1..i-1) = rᵢ
P(continue past i | not-clicked at i)     = 1 (cascade) or 1 − rᵢ or a learned ε_i (variants)
```

The *strict* cascade model stops at the first click. The *DBN* (Dynamic Bayesian Network) model (Chapelle & Zhang, WWW 2009) generalises: after clicking item `i`, continuation has probability `γ` (user might keep scanning or might stop). The *user browsing model* (UBM) (Dupret & Piwowarski, SIGIR 2008) replaces position `i` with `(position_i, position_of_last_click)` to let the propensity depend on both.

### What cascade gives you

- **Scan-order fidelity.** A click at position 10 implies the user examined positions 1 – 9 and didn't click any of them. This is a per-session certification that those items were examined-and-rejected, not merely-not-examined. PBM loses this signal.
- **Negative signals get richer.** An item at position 5 in a session where position 7 was clicked is *strongly* a non-relevant observation; an item at position 5 in a session where no position was clicked is a *weak* non-relevant observation. Cascade separates these.

### What cascade gets wrong

- **Multiple-click sessions.** Real users often click more than one result; strict cascade terminates at the first. DBN/UBM relax this.
- **Scroll-and-return navigation.** On mobile feeds the user scrolls down, scrolls back up, maybe clicks something they'd previously passed. The strict top-to-bottom assumption doesn't hold.
- **Position-independent trust.** Even conditional on examining, users click high-position items more readily — a residual effect the cascade model doesn't capture. This is what trust bias fixes.

## Trust Bias

### Factorisation

Agarwal, Wang, Li, Dupret, Grossman, Najork, *Addressing Trust Bias for Unbiased Learning-to-Rank*, WWW 2019 — makes explicit a second parametric bias layer on top of PBM:

```
P(C = 1 | position = k, relevance = r) = θ_k · (ε⁺_k · r + ε⁻_k · (1 − r))
                              θ_k       ::= P(examination | position = k)
                              ε⁺_k      ::= P(click | examined, relevant, position = k)
                              ε⁻_k      ::= P(click | examined, not relevant, position = k)
```

Two per-position parameters replace the simple `r`. `ε⁺_k` is the true-positive click rate (correctly clicking relevant items when examined); `ε⁻_k` is the false-positive click rate (incorrectly clicking non-relevant items that happen to be in a high position). PBM corresponds to `ε⁺_k = 1`, `ε⁻_k = 0`.

The paper's core observation: **`ε⁻_k > 0` at high positions**. Users clicked non-relevant items in position 1 just because they trusted the ranker. Ignoring this biases every IPS correction high at the top of the list — the correction over-weights clicks at position 1 that were trust artefacts, not relevance signals.

### Why the generalisation matters

- A pure-PBM IPS estimator is unbiased only when the PBM is actually the true click model. If trust bias is present, PBM-based IPS is *biased* in a specific direction (upward on high-position items).
- The Agarwal et al. estimator corrects by jointly identifying `θ_k, ε⁺_k, ε⁻_k`.
- The three-parameter model is harder to identify — chapter 06's interventions have to be richer.

Real production deployments typically use one of: pure PBM (simplest), PBM + a position-feature in the ranker input (*black-box* bias absorption), or trust-aware. The level-40 engineer should know which simplification their system is using and what it is giving up.

## Why black-box position features don't actually fix the problem

A common engineering "solution" is to just add **position** as a feature to the ranker and let the model learn whatever position-specific residual there is. This is tempting because it is a one-line change. It has two failure modes:

- **At serving time position is unavailable.** The ranker's job is to *produce* the ranking — at inference, the position of each candidate is unknown. Common workaround: pass a constant (position = 1 for every candidate at inference), which is train-serve skew of exactly the type mod-103 chapter 07 named.
- **The model fits position bias into the feature, not out of it.** If `position` is an input, the model can learn "position 1 → high score, position 10 → low score" and get an excellent training-NDCG — because it is literally memorising the production policy. The model's score becomes a function of *where the production policy put the item*, not of the item's intrinsic relevance.

The right fix is **propensity-weighted training**, built on an explicit click-model factorisation. Chapter 07 shows how.

## Which click model to use in practice

A practical decision tree for a level-40 engineer deciding what to build:

- **No position-bias correction at all.** Fine when (a) you are a cold-start system without exposure history, (b) the ranked list is small (≤ 5 items so propensities are near-equal), or (c) a downstream exploration policy (mod-108) is already breaking the feedback loop. Explicitly name this choice in the design doc — do not slide into it by default.
- **PBM.** The 80/20 choice. Estimate `θ_k` (chapter 06), re-weight training examples by `1/θ_k`. Works even on surfaces where strict scan-order doesn't hold, because the independence assumption is wrong but the direction of the correction is right. This is where most teams land.
- **Cascade / DBN / UBM.** The 95/5 choice when you have enough data to identify the per-position parameters and when the scan-order assumption is credible (classic web search, not infinite-scroll feeds). Pays an additional 1 – 3 % in off-policy evaluation accuracy over PBM.
- **Trust-aware (Agarwal et al. 2019).** Reach for it when you have evidence of trust bias — e.g., the pure-PBM-corrected estimator systematically over-estimates high-position items vs. the ground truth from random-swap interventions (chapter 06).

<!-- needs-research: The "1 – 3 %" and "trust bias evidence" numeric claims are directional; a reviewer wanting precision should cite the Agarwal 2019 paper's Section 5 experiments and the Chuklin / Serdyukov book on click models for the DBN / UBM comparisons. -->

## Summary

- Click-model factorisations are the vocabulary for admitting that production training data is drawn from a biased exposure distribution.
- **PBM** factorises `click = examination(position) × relevance(item)`; it is the simplest and most common choice, and it supports propensity estimation and IPS correction.
- **Cascade / DBN / UBM** add scan-order structure; they identify per-session examination profiles that PBM lumps together.
- **Trust bias** adds per-position true-positive and false-positive click rates to catch the residual effect that non-relevant items still get clicked when placed high (Agarwal et al. WWW 2019).
- Adding a black-box `position` feature *does not* fix position bias — at serving time position is unavailable, and the model ends up fitting the production policy rather than relevance. The honest fix is a click-model-grounded propensity correction.
- Practical choice: most teams land on PBM with periodic validation against random-swap interventions (chapter 06); cascade / trust-bias extensions are warranted when the PBM-corrected estimator fails that validation.

Chapter 06 moves from click-model theory to data: how to *estimate* the per-position propensities `θ_k` (and the trust parameters when needed) from logged + intervention data.
