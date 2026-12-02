# exercise-05: Popularity and Selection Bias Debiasing with IPS

**Estimated effort:** 2.5 hours

## Objective

Reproduce two of the debiasing recipes from chapter 07 — Schnabel et al. ICML 2016 IPS-weighted training for selection bias, and chapter-07-recipe-2 popularity-propensity IPS for popularity bias — on a dataset with a controlled missing-at-random holdout. The deliverable is an IPS training loop that measurably closes the MAR-vs-MNAR gap, plus a debiasing dashboard with popularity-stratified NDCG.

## Prerequisites

- Chapter 07 of this module.
- mod-107 chapters 05 – 08 of this track (position-bias / IPS / DR foundation; this exercise reuses the propensity-weighted-loss pattern).
- Python 3.10+, `numpy`, `pandas`, `pytorch` or `jax` (for the training loop).
- **Yahoo! R3 Music Ratings** (small; has explicit MAR holdout — Schnabel's dataset) OR **Coat Shopping** (Schnabel et al. 2016) OR **KuaiRec** (large; near-fully-observed, mod-107 chapter 09).

## Problem statement

1. Train a baseline matrix-factorisation recommender on the MNAR training split.
2. Measure its performance on both the MNAR test slice and the MAR test slice. Expect the MAR-slice performance to be worse; the gap is the selection-bias estimate.
3. Implement an IPS-weighted training loop with propensities estimated from a simple model.
4. Measure the IPS model's performance on the MAR slice. Expect the MNAR-vs-MAR gap to shrink.
5. Compute popularity-stratified NDCG and long-tail coverage for both models.

## Requirements

### Part A — data preparation

1. Pick one of the datasets above. Preferred: **Yahoo! R3 Music** — small, has explicit `test.txt` MAR holdout, well-known in the Schnabel et al. literature.
2. Load into a `[user_id, item_id, rating]` DataFrame. Split:
   - **MNAR training**: the "observed" interactions.
   - **MNAR test**: hold out a 10% random slice of the MNAR interactions.
   - **MAR test**: Yahoo! R3 ships this as a separate file — users rated randomly-presented items.
3. Report split sizes and compare the rating distributions (MAR vs MNAR — they should differ noticeably, with MNAR skewed toward positive ratings).

### Part B — baseline ERM training

Implement a simple MF model: embedding tables `U ∈ R^{|U| × d}`, `V ∈ R^{|I| × d}`, scalar biases, prediction `sigmoid(u_i · v_j + b_u + b_i)`, loss = binary cross-entropy on `rating ≥ 4` as the positive signal (or regression on raw ratings — pick one and document).

Train on the MNAR training split. Evaluate NDCG@5, NDCG@10, HR@10 on both MNAR test and MAR test. Report the two numbers side by side.

### Part C — propensity estimation

Implement a propensity model:

```python
def estimate_propensity(user_pop, item_pop, alpha=0.5, pow_user=0.5, pow_item=0.5):
    """
    Propensity ∝ (user_popularity^pow_user) * (item_popularity^pow_item)
    Normalise so the max propensity is 1.
    """
    ...
```

The simplest useful propensity is `P(observed | u, i) ∝ item_popularity(i)^alpha` with alpha tuned on a small validation slice (Schnabel suggests α ≈ 0.5 for Yahoo). Alternative: fit a logistic regression on user and item features to predict `observed` from the implicit-feedback matrix.

Clip propensities to a floor (`max(prop, 0.01)`) to avoid variance blowup in the IPS weight.

### Part D — IPS-weighted training

Modify the baseline loss to the IPS-weighted version:

```
L_IPS = (1 / |obs|) Σ_{(u,i) ∈ obs} ( 1 / P(observed | u, i) ) · loss(u, i)
```

Train with the same hyperparameters as the baseline. Evaluate on both test slices.

Track **two metric trajectories** on training: (1) training loss, (2) effective sample size `(Σ 1/p)² / Σ (1/p)²` (small ESS → variance blowup). Document the ESS and whether weight clipping helped.

### Part E — popularity-bias dashboard

For both baseline and IPS model, compute and report:

1. **Popularity-stratified NDCG**: split items into popularity quintiles. Compute NDCG@10 within each quintile. Plot as a bar chart.
2. **Long-tail coverage**: fraction of bottom-80%-popularity items that appear in at least one user's top-10 list over the test set.
3. **Average recommendation popularity (ARP)**: per model, the average (over all users' top-10 lists) of item popularity.

### Part F — write-up

Under `exercises/exercise-05/your-work/report.md`:

1. Dataset + split description with the MNAR-vs-MAR comparison.
2. Baseline results: NDCG on MNAR and MAR; the gap.
3. IPS results: NDCG on MNAR and MAR; the gap; the delta vs baseline.
4. Debiasing dashboard: popularity-stratified NDCG bar chart, long-tail coverage, ARP.
5. **Analysis paragraph**: did IPS close the MNAR-vs-MAR gap? If yes, by how much? If not, name three plausible reasons (propensity misspecification, variance blowup / ESS too low, dataset-specific effects).
6. **Composability with mod-107 note**: 2 – 3 sentences on how the propensity-weighted loss here differs from the propensity-weighted loss in mod-107 chapter 07 (same framework, different propensity source).

## Starter guidance

- **Yahoo! R3 Music is small**: ~ 300K training ratings, 54K MAR test ratings. Train in minutes on CPU. Start there even if you plan to scale to KuaiRec later.
- **Weight clipping matters.** Without clipping, a few very-low-propensity items get IPS weights of 10⁴+, variance explodes, and training becomes unstable. Clip to `max(p, 0.01)` or `max(p, 0.05)` and document.
- **Watch the loss normalisation.** The 1/|obs| averaging in IPS must be over *observed* interactions, not over the full user×item grid. Mixing these up is the #1 bug.
- **Propensity direction**: the propensity is `P(observed | u, i)`, which is *high* for popular items (they are more observed). The IPS weight is 1/p, so popular items get *small* weights. This is the right direction — it de-emphasises the over-represented popular items. If you see IPS giving large weights to popular items, you've inverted somewhere.

## Acceptance criteria

- Baseline MF trains and reports MNAR + MAR metrics.
- Propensity model implemented and clipped.
- IPS-weighted training runs and reports MNAR + MAR metrics.
- Popularity-stratified NDCG bar chart saved as `popularity_stratified_ndcg.png`.
- Long-tail coverage and ARP reported.
- The analysis paragraph names whether IPS closed the gap and by how much.
- The MAR-NDCG for IPS should be higher than the MAR-NDCG for the baseline on Yahoo! R3 (a few % absolute); if it isn't, document why (weight clipping too aggressive, propensity misspecified, model too small).

## Stretch goals

- Implement the **Doubly Robust** estimator (Wang et al. ICML 2019): combine IPS with a direct-method prediction model. Compare to IPS alone.
- Fit the propensity with a **logistic regression** rather than the popularity power-law heuristic. Report whether the better propensity improves the MAR-gap closing.
- Add a **chapter-04 popularity-floor reranker** on top of either the baseline or the IPS model. Compare the dashboard (popularity-stratified NDCG, long-tail coverage) before vs after reranking.
- Reproduce on **KuaiRec** using its fully-observed slice as the MAR-equivalent. Report whether the IPS debiasing effect transfers to the larger, more realistic dataset.
- Extend to the **exposure-bias** direction: use the exposure probabilities logged by the production policy (if the dataset has them) as the propensity, not popularity.
