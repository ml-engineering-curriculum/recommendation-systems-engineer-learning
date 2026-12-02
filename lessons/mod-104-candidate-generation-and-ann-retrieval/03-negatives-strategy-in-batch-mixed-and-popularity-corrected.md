# Negatives Strategy — In-Batch, Mixed, Popularity-Corrected, Hard

## Motivation

Chapter 02 built the two-tower and trained it with in-batch sampled softmax under the Yi et al. 2019 sampling-bias correction. That recipe is the *baseline*. Everyone — Yi et al. (RecSys 2019), Huang et al. (Facebook EBR, KDD 2020), Grbovic & Cheng (Airbnb KDD 2018) — reports that moving past vanilla in-batch negatives is where retrieval models actually start to beat the shallow baselines they are supposed to replace.

The three decisions a level-40 engineer makes on top of in-batch softmax are:

1. **Mix in uniformly-sampled or frequency-sampled negatives from outside the batch** — the *mixed-negatives* trick (Yi et al. 2019 §4.3).
2. **Mine hard negatives** — items the current model scores high but that the user did not interact with — the *hard-negative mining* loop (Huang et al. 2020 §4; Grbovic & Cheng 2018 §3.1).
3. **Correct for popularity bias in the in-batch proposal** — the sampling-bias correction from chapter 02, applied *consistently* across whichever mix of negatives you end up with.

Negatives dominate retrieval quality more than tower depth, embedding dimension, or optimiser choice. A ranker with a mediocre tower and a good negatives recipe beats a ranker with a great tower and vanilla in-batch negatives nearly every time this is ablated in the literature. This chapter is the one place in the module you should feel most tempted to run your own ablation — exercise 02 is exactly that ablation.

## The negatives taxonomy

Every candidate item in a training batch falls into one of four roles with respect to a positive pair `(x, y⁺)`:

- **Positive** — the item the user interacted with.
- **In-batch negative** — another positive from a different example in the same batch, treated as negative from this example's perspective.
- **Random negative (mixed)** — an item drawn from the catalog from outside the batch, uniformly or from a fixed distribution.
- **Hard negative** — an item that is *not* a positive but that the model currently scores high.

Each role is cheap in a different way and teaches the model something different. The production recipes mix all three non-positive roles.

## In-batch negatives — the baseline

Chapter 02 covered this. Three properties define it:

- **Free compute.** The item tower output is already materialised for every positive in the batch; the in-batch score matrix `S = U V^T` is `B × B`.
- **Popularity-skewed proposal.** The empirical distribution of items in the batch is the item-popularity distribution (because batches are sampled from the interaction stream). Popular items appear as negatives far more often than tail items.
- **Easy negatives.** Random positives from the batch are, on average, unrelated to the current user. The gradient signal is low — the model rapidly learns to separate unrelated items but learns little about close-but-wrong items.

The Yi et al. sampling-bias correction (chapter 02) *does not* fix the "easy negatives" problem. It only fixes the popularity-skew problem. Both must be addressed.

## Mixed negatives — Yi et al. 2019 §4.3

Mixed negatives replace a portion of the in-batch negatives with items drawn from a separate **index negatives** stream — usually a uniform sample over the catalog (or a power-of-popularity sample with a low exponent, e.g. `p(y) ∝ popularity(y)^0.75`).

The `B × B` in-batch matrix becomes a `B × (B + M)` matrix where `M` is the number of mixed negatives per batch. The extra `M` items are drawn each step from a separate queue — in practice a Beam / tf.data pipeline that reads a pre-shuffled Parquet of `item_id` samples — and their embeddings are computed with one extra item-tower forward pass per step.

### Why it works

- **Tail coverage.** Mixed negatives sampled uniformly from the catalog expose the model to items that are *never* seen as positives (and therefore never seen as in-batch negatives). This forces the item tower to produce usable embeddings for the long tail.
- **Reduces coupling with batch composition.** The in-batch negatives distribution follows the batch — which, if batches are grouped by surface or by hour of day, becomes correlated with the positives. Mixed negatives from a shuffled queue break that coupling.

Yi et al. report (§5.3) that adding mixed negatives improves recall@K vs the in-batch-only baseline on their YouTube internal benchmark. The specific magnitude is paper-dependent and not generalisable; run the ablation on your surface.

### Applying the sampling-bias correction with mixed negatives

The correction logic generalises. The proposal distribution now has two components:

- With probability `B / (B + M)`, the negative comes from the in-batch distribution — the empirical item-stream distribution — and `q_y ≈ p_y` (the popularity estimate from chapter 02's streaming estimator).
- With probability `M / (B + M)`, the negative comes from the uniform (or `p^0.75`) mixed stream — `q_y = 1/|Y|` (uniform) or `q_y ∝ p_y^0.75` (power-of-popularity).

In practice you store one `log q_y` per negative in the batch and subtract it from the corresponding logit before the softmax. The TFRS `tfrs.tasks.Retrieval` task takes a per-column `candidate_sampling_probability` tensor; building the mixed-negatives recipe inside TFRS is a matter of concatenating the in-batch item embeddings with the mixed-sample item embeddings before passing both into the task.

## Hard negatives — Facebook EBR §4 and Airbnb §3.1

Hard negatives are items the *current model* scores high but that are not positives. They are the most expensive negatives to generate (the model must score candidates to pick them) and the most informative (the gradient on a hard negative teaches the model about close-but-wrong distinctions). Two canonical recipes.

### Facebook EBR (Huang et al. KDD 2020)

The Facebook Search team describes two hard-negative sources:

- **Online hard negatives.** For each positive `(x, y⁺)`, score every item in the batch with the current model; pick the top-scored *non-positive* as the hard negative (the hardest in-batch negative). This is the same `B × B` matrix as before, with `argmax over j ≠ i` on each row producing one hard negative per positive. No extra compute.
- **Offline hard negatives.** Periodically run the current model over the full catalog with ANN retrieval; for each training example `(x, y⁺)`, retrieve the model's top-K and pick a hard negative from the top-K that is *not* a positive. These negatives update on a cadence — every N training steps, or every training epoch. The paper reports the cadence as a tuning knob.

Facebook EBR §4.5 is explicit that *too many* hard negatives degrades the model — if every negative is hard, the model learns nothing about the easy distinctions and the embedding space collapses. The reported mix is "one hard negative per `K` easy negatives" with `K` tuned per surface.

### Airbnb (Grbovic & Cheng KDD 2018)

Airbnb's listing-embedding paper trains with a skip-gram + negative-sampling recipe (word2vec-flavoured) rather than a two-tower softmax, but the *negatives* lesson transfers:

- **Context-aware hard negatives.** They explicitly mine negatives that share city / region with the booked listing — items that are *geographically close* to the positive. Without this, the model learns a trivial separator (city) and fails on the within-city retrieval that is actually the hard problem.
- **Booked vs rejected signal.** They distinguish between the booked positive and *rejected* listings that the user clicked but did not book, and treat the rejections as hard negatives with explicit weight.

The lesson is **the hard-negatives distribution should look like the hard-decisions distribution at serving time**. On a surface where the hard decision is "which of these similar items is best", hard negatives should be similar items, not random items.

### The hard-negatives training loop

A typical hard-negatives pipeline:

```
   training batches (positives)
            │
            ▼
    ┌───────────────────────┐
    │  current model θ_t    │
    └─────────┬─────────────┘
              │
              ▼  score full catalog
    ┌─────────────────────┐
    │  ANN over current   │   every N steps / epochs
    │  item embeddings    │
    └─────────┬───────────┘
              │
              ▼  top-K per positive, excluding known positives
    ┌─────────────────────┐
    │  hard-negatives     │
    │  cache (per user)   │
    └─────────┬───────────┘
              │
              ▼
    next training step reads batch
    + mixed negatives + hard negatives
```

The critical production discipline: **the hard-negatives cache must be invalidated when the model embeddings change substantially**. Running step `t+1`'s training on hard negatives mined from step `t-1000`'s embeddings is almost pointless — the gradient signal on them is stale.

## Popularity correction — applied *consistently*

Chapter 02 introduced the `−log q_y` correction. With mixed and hard negatives, the proposal `q_y` is a mixture distribution; the correction must reflect that mixture. In practice three disciplines:

1. **Estimate `p_y` on the full interaction stream**, not on a particular batch. Yi et al.'s streaming estimator with two hash arrays per step is the canonical implementation.
2. **Record `q_y` per negative**, not per positive. The logit correction is `s(x, y_j) − log q_{y_j}` for each `j` in the negatives set, with `q` depending on which stream the negative came from.
3. **Never apply the correction at serving time.** The correction exists only to make the training loss an unbiased estimator of the full softmax under a biased proposal. Serving is a pure dot-product over the ANN index.

The failure mode a level-40 engineer watches for: training that *is* popularity-corrected but a hard-negative cache that silently reintroduces the bias by over-sampling popular hard negatives (popular items score high for many users and are therefore retrieved as hard negatives for many users). The fix: apply the correction to hard-negative logits too, using the hard-negatives' own frequency in the cache.

## The EBR-at-Facebook-Search recipe, condensed

Huang et al.'s KDD 2020 paper is the single best production reference for assembling the pieces. The recipe in one list:

- **Unified embedding model.** One two-tower with user-side and document-side encoders. Query features (text + user context) → user vector; document features (text + popularity + taxonomy) → document vector. Dot-product retrieval.
- **Loss.** Triplet loss with margin on the Facebook internal benchmark; the retrieval community has since shown that softmax-based retrieval often matches or exceeds triplet retrieval and the field has converged on sampled-softmax. Either is fine if calibrated.
- **Negatives.** Mix of easy (random in-batch), online-hard (hardest in-batch non-positive per row), and offline-hard (ANN-retrieved top-K minus positives). Ratio tuned per surface.
- **ANN.** FAISS at Facebook scale; serving-time k-NN with IVFPQ (chapter 04). Index refreshed at a surface-specific cadence (chapter 05).
- **Hybrid fan-in.** EBR runs *in parallel* with the lexical retriever and a fan-in combines the two candidate lists before the downstream ranker. Chapter 07 covers this fan-in.
- **Progressive rollout.** A logged shadow pass before online activation; mod-110 territory for the experimentation framework.

Every one of these decisions is reasoned about in the stack standard of chapter 09.

## The Airbnb recipe, condensed

Grbovic & Cheng 2018 trains a different flavour:

- **Session-based skip-gram with negative sampling.** User sessions become the "documents"; listings are the "tokens". A booked listing in the session is upweighted via a bespoke positive-pair term.
- **Two embedding tables.** `listing_embedding` (used in similarity search for the "similar listings" surface) and `user_type × listing_type` embeddings (for the "query listings" surface, where an existing user with a search query is matched against listings). This is a *multi-interest* flavour — the same listing has multiple co-existing embeddings for different surfaces.
- **Hard negatives from the same market.** Negatives drawn from the same city / region as the positive, forcing within-market discrimination.
- **Cold-start.** Brand-new listings get an initial embedding by averaging embeddings of listings in the same `location × price × room_type` bucket, which keeps the ANN index populated before the listing has interaction data.

Airbnb is the canonical case study for *marketplace* retrieval — two-sided, with explicit supply and demand, strong geographic structure, and inventory that turns over on a different cadence from user behaviour. The lessons generalise to any marketplace surface (DoorDash restaurants, Uber drivers, Shopify products).

## Loss variants — softmax vs margin vs BPR

Three loss functions appear in the literature. All three are reasonable; the choice usually matters less than the negatives mix.

### Sampled softmax (cross-entropy on `B × (B+M)` logits)

- What chapter 02 built.
- Natural when training with many negatives per positive.
- Produces calibrated-ish probabilities under the correction; works directly with the Yi et al. correction.

### Pairwise margin / triplet loss

```
L = max(0, margin + s(x, y⁻) − s(x, y⁺))
```

- Enforces a margin between positive and negative scores, not a probability.
- Works well with hard negatives — the margin term is only "active" when `s(x, y⁻) + margin > s(x, y⁺)`, which is the hard-case. Easy negatives contribute no gradient once the margin is satisfied.
- Does *not* interact with the Yi et al. correction naturally; margin loss doesn't have a proposal-distribution interpretation.

### BPR (Bayesian Personalised Ranking, Rendle et al. UAI 2009)

```
L = -log σ(s(x, y⁺) − s(x, y⁻))
```

- The pairwise logistic loss that mod-102 chapter 04 built as a baseline.
- Still competitive on small-catalog retrieval tasks. Rarely used alone on web-scale retrieval any more.

Facebook EBR 2020 uses a triplet-loss variant. Yi et al. 2019 uses sampled softmax. The Google / TFRS stack converged on softmax. Pick one and justify it in the stack standard.

## Operational hygiene for the negatives pipeline

Four disciplines the production code should enforce, regardless of which negatives recipe you pick:

1. **Dedup positives from negatives.** Before computing the softmax (or the margin), mask any negative column whose `item_id` equals a known positive for the same user. `remove_accidental_hits=True` in TFRS does this for in-batch; for mixed and hard negatives you implement it yourself by joining against the user's recent positives.
2. **Freshness of the hard-negatives cache.** Pin the model checkpoint used to mine hard negatives; invalidate whenever a new checkpoint is promoted. A stale hard-negatives cache is worse than no hard negatives at all.
3. **Monitor the batch popularity distribution.** Plot the per-batch item-ID histogram over training. If one item dominates many batches, the sampling-bias correction is already under strain; consider stratified sampling at the data-loader level.
4. **Log the correction term separately.** Instrument the `log q_y` subtraction as a separate tensor in training; a loss that is NaN *after* correction is often `log 0` from an item that was never-before-seen by the frequency estimator. Smooth with a small floor (e.g. `q_y ← max(q_y, 1/|Y|)`).

## The ablation exercise 02 forces

Exercise 02 is the ablation that fixes this chapter in your hands. It compares:

- Baseline: in-batch softmax, no correction.
- +Correction: in-batch softmax with Yi et al. frequency correction.
- +Mixed: adds a mixed-negatives stream with power-of-popularity sampling.
- +Hard: adds online hard negatives from the in-batch matrix.
- +Hard-offline: adds offline hard negatives from an ANN pass over the model's own embeddings.

On MovieLens-25M or Amazon Reviews 2023 Books, the recall@100 progression reproduces the qualitative pattern Yi et al. and Facebook EBR report. The *magnitudes* will differ from the papers (different corpora, different compute) — what matters is the ordering and the trade-off against training compute.

## Summary

- Vanilla in-batch softmax is the *baseline*; the production two-tower recipe always extends it.
- **Mixed negatives** (Yi et al. 2019 §4.3) add uniform / power-of-popularity negatives from a separate queue. They cover the long tail and break the in-batch popularity coupling.
- **Hard negatives** — online (hardest in-batch non-positive) and offline (ANN-retrieved top-K minus positives) — teach the model about close-but-wrong items. Facebook EBR 2020 describes both; Airbnb 2018 adds the geographic / market-aware variant.
- The **sampling-bias correction** must be applied *consistently across the whole negatives mixture*. `q_y` is a mixture distribution when the negatives are mixed. The correction is a training-time trick only; serving is a pure dot product.
- The **loss choice** (sampled softmax vs margin vs BPR) matters less than the negatives mix. Softmax interacts naturally with the correction; margin loss does not.
- Operational disciplines: dedup positives from negatives, freshness of the hard-negatives cache, batch-popularity monitoring, separate logging of the correction term.
- Chapter 09's stack standard pins which recipe the team adopts — concretely, as "in-batch + 20 % mixed-uniform + 5 % online-hard + weekly offline-hard refresh, Yi et al. correction, L2-norm, τ = 0.1" — not as hand-waving.
