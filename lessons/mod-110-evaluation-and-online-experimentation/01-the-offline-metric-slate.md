# The Offline Metric Slate — Recall@K, NDCG, MRR, HR, AUC, Logloss, Slices, Wilson CIs

## Motivation

Before this module touches A/B tests, it has to settle the offline-evaluation side of the house. Offline metrics are what every intermediate iteration of a recommender is judged on: the nightly training run, the hyperparameter sweep, the "should we even A/B this candidate" decision (mod-107 chapter 10's pre-A/B gate), and the postmortem readout when a launch underperforms. If the slate of offline metrics is mis-authored — ambiguous @K, no confidence intervals, no slicing, single-seed point estimates compared across model families with different hyperparameter budgets — then every downstream statement about "this model is better than that one" is unsound, and the organisation is burning A/B capacity on noise.

A level-40 recsys engineer is expected to:

1. Name the canonical offline metrics (recall@K, NDCG@K, MRR, HR@K, AUC, logloss), their exact formulas, and the regimes where each is the right default.
2. Attach **uncertainty** to every reported number — Wilson score intervals for rate-style metrics (HR@K, recall@K), bootstrap for everything else — so that "model A beat model B" is a statement with a confidence interval, not a 4-decimal-place point comparison.
3. **Slice** every top-line metric by user-segment, item-segment, and temporal slice. Top-line parity hides sub-group regressions; this is also where the fairness handoff to mod-112 begins.
4. Run the ablation and seed-variance discipline that distinguishes real improvements from "I happened to pick the lucky seed".
5. Spot the three failure modes — sampling-induced metrics (chapter 02), unmatched baselines/hyperparameter budgets (chapter 03), and benchmark leakage — before they corrupt the launch gate.

By the end of this chapter the engineer can author their team's **offline metric slate document**: the artefact that names which metrics the team reports, how they compute them, how CIs are attached, and how slice-level reports are structured. This slate is the prerequisite for every subsequent chapter in the module.

## The canonical metrics

### Retrieval / ranking rate metrics

**Hit Rate at K (HR@K)** — also called **Recall@K** in the implicit-feedback / leave-one-out setting:

```
HR@K  =  (1 / |U|) · Σ_u  𝟙[ test_item_u ∈ TopK_u ]
```

Per-user indicator that the held-out positive item is in the top-K of the model's ranked candidate list, averaged over users. In the fully-observed multi-positive setting, the generalisation is

```
Recall@K  =  (1 / |U|) · Σ_u  |TopK_u ∩ Relevant_u| / |Relevant_u|
```

Standard choices of K: 5, 10, 20, 50, 100, 500. The right K depends on the surface's slot budget — a feed showing 20 items wants @20; a "next-best-item" one-shot wants @1 or @3. Report K explicitly and never let "the default @K" drift between runs.

**Mean Reciprocal Rank (MRR)**:

```
MRR  =  (1 / |U|) · Σ_u  1 / rank_u
```

where `rank_u` is the 1-indexed rank of the first relevant item in the user's ranked list (0 if none in the evaluation cutoff). MRR is the right metric when the product guarantees one answer and the user cares about the first hit — question answering, next-song, search navigational queries. It is unforgiving: moving the first hit from rank 1 to rank 2 halves the per-user contribution.

**NDCG@K** (Järvelin-Kekäläinen 2000; graded-relevance version in Chapelle et al. CIKM 2009):

```
DCG@K   =  Σ_{k=1..K}  gain(grade_k) / log₂(k + 1)
IDCG@K  =  DCG@K computed on the ideal (oracle) top-K ordering
NDCG@K  =  DCG@K / IDCG@K
gain(g) =  2^g − 1
```

Properly graded-relevance; handles multi-level editorial grades. NDCG@K is the dominant ranking metric when (a) editorial grades exist, (b) the surface shows K items and position matters, (c) the team wants a scale-free score in `[0, 1]`. Compute per-query, average across queries. The log₂ discount makes the metric position-aware but not cascade-aware; ERR (Expected Reciprocal Rank) is the cascade-aware alternative and is often the right pick on web-search-style surfaces (chapter 05 of mod-107).

**AUC** (area under the ROC curve): the probability that a random positive scores above a random negative. Pairwise, not ranking-position-aware. AUC is the right metric for *calibration-neutral pair classification* — CTR prediction evaluated as "did the model rank clicks above non-clicks across the whole eval set"; it is the **wrong** metric as a ranking-surface proxy because it treats every swap as equally bad regardless of position (chapter 02 of mod-107). Teams that report AUC as their ranking metric should expect NDCG-aware comparators to disagree.

**Logloss** (binary cross-entropy):

```
logloss  =  −(1 / N) · Σ_i  [ y_i log p_i + (1 − y_i) log(1 − p_i) ]
```

Point-calibration metric. Logloss rewards *well-calibrated probabilities*, not well-ordered ones. Shipping an uncalibrated model with great NDCG can still break the downstream auction / bidding / revenue layer; shipping a well-calibrated model with poor NDCG shows up as "logloss improved, HR@K flat". Reporting both logloss AND a ranking metric is the minimum for any team that has an economic layer downstream.

### Choosing which to report

A responsible slate reports **at least three metrics**: one position-aware (NDCG@K), one top-K hit (HR@K or Recall@K), and one calibration-sensitive (logloss or Brier). Reporting a single metric invites Goodhart drift; reporting a slate forces the team to recognise when a candidate improves one but regresses another.

| Surface | Primary offline metric | Secondary | Tertiary |
|---|---|---|---|
| Feed / home page (retrieval + ranker) | Recall@K (retrieval), NDCG@10 (ranker) | HR@1, HR@5 | logloss on CTR head |
| Search (Q→items) | NDCG@10 or ERR@10 | MRR | logloss on relevance head |
| Next-song / next-video (one-shot) | MRR | HR@10 | logloss |
| CTR prediction (standalone) | logloss | AUC (sanity) | calibration plots |
| Ads ranking | logloss, calibration-weighted NDCG | NDCG@K | revenue-weighted proxy |
| Shopping / marketplace | NDCG@K with revenue gain | Recall@K | conversion-weighted logloss |

The level-40 engineer should resist pitches to "collapse the slate to one number for simplicity". A slate exists precisely because production surfaces have multiple objectives.

## Confidence intervals — stop reporting point estimates

### Why CIs are not optional

A HR@10 difference of `0.3421` vs `0.3387` across two candidates looks meaningful. On a 10 000-user evaluation slice with per-user Bernoulli outcomes, the 95 % Wilson interval around `0.34` is roughly `± 0.009` — the whole gap is inside the margin. Reporting the point estimate without the CI invites the team to A/B a candidate that isn't actually different offline, burning the A/B tax for nothing.

### Wilson score interval for rate metrics

For a rate-style metric (HR@K, Recall@K, click-through rate) with `k` successes in `n` trials, the Wilson score interval (Wilson 1927) is:

```
p̂    = k / n
z    = 1.96  (for 95 %)
den  = 1 + z²/n
cen  = (p̂ + z²/(2n)) / den
hw   = (z / den) · sqrt( p̂·(1 − p̂)/n + z²/(4n²) )
[CI_lo, CI_hi] = [cen − hw, cen + hw]
```

Why Wilson and not the normal approximation `p̂ ± 1.96·√(p̂(1−p̂)/n)`? Two reasons: (a) the normal approximation performs poorly at `p̂` near 0 or 1, exactly where HR@1 and tail-slice HR@50 live; (b) Wilson has correct coverage down to `n ≈ 20`, which matters for small per-slice reports. The Clopper-Pearson exact interval is a conservative alternative; for the slate, Wilson is the standard.

### Bootstrap for everything else

NDCG@K, MRR, logloss, and any per-query-averaged metric are not single-rate quantities and don't have a Wilson closed form. Use the **per-query bootstrap**:

1. Compute the per-query metric `m_q` for every query `q` in the eval set.
2. Draw `B = 1 000` (fast) to `B = 10 000` (publishable) bootstrap samples of the query set with replacement.
3. For each sample, compute `mean(m_q over sample)`.
4. The 2.5-th and 97.5-th percentiles across samples are the 95 % CI.

Resampling the **query / user** dimension (not the item dimension within a query) is the right level — the independence assumption is "different queries are independent draws", not "different items within a query are independent".

For **pairwise comparisons** — the actual question of interest — the bootstrap should resample the same users for both candidates and compute the per-user delta `m_q^A − m_q^B`, then bootstrap the delta. Pairing eliminates the between-user variance; the paired CI is substantially tighter than two independent CIs.

### A reporting rule of thumb

Any offline comparison in the launch gate should carry **one of**: a Wilson CI (rate metrics) or a paired bootstrap CI (ranking/calibration metrics). "Candidate +0.9 % NDCG, 95 % CI [+0.4 %, +1.4 %]" is a meaningful statement. "Candidate +0.9 % NDCG" is not.

## Slicing — every top-line is a lie until you slice it

### Why top-line parity is insufficient

Top-line NDCG averaged over 10 M users can be +1 % while the heavy-user slice is +3 %, the new-user slice is −2 %, and the fairness-protected slice is −5 %. Shipping the +1 % top-line candidate degrades new users and risks a compliance incident; the team only discovers this post-launch because the slate was top-line-only. Every top-line metric in the slate must be sliceable.

### The minimum slice dimensions

- **User-activity segment.** `new (0 – 7 days)`, `light (< 10 actions/week)`, `medium (10 – 50)`, `heavy (> 50)`. Different user cohorts respond to ranking changes very differently; heavy users often dominate the mean but are also the slowest to tolerate changes (novelty bias, chapter 05).
- **Item-popularity segment.** `head (top 1 %)`, `torso (next 10 %)`, `tail (remainder)`. A candidate that gains on head and loses on tail is a different product than one that gains uniformly; the former narrows catalogue coverage, which mod-112 cares about.
- **Temporal slice.** `last 7 days of eval window` vs `first 7`. Models that only win on recent data are candidates for drift; models that only win on older data likely overfit the train window.
- **Fairness-protected sub-groups.** The specific definition is a mod-112 handoff and is domain-specific; the slate should allocate space for sub-group columns even if the exact definition is owned elsewhere.

### Format

A well-authored slate report looks like:

```
NDCG@10 report — candidate ranker-v47 vs. production ranker-v46
Eval window: 2026-11-15 to 2026-11-30  (held-out)
N users = 2 148 331, N queries = 12 894 207

                      prod      cand       Δ(rel %)   paired 95 % CI
overall               0.4674    0.4721    +1.00      [+0.72, +1.28]
----- user slice
new (0-7d)            0.3881    0.3812    -1.78      [-2.41, -1.15]
light                 0.4217    0.4249    +0.76      [+0.31, +1.21]
medium                0.4698    0.4760    +1.32      [+1.01, +1.63]
heavy                 0.5102    0.5174    +1.41      [+1.14, +1.68]
----- item slice
head items            0.5812    0.5901    +1.53      [+1.21, +1.85]
torso items           0.4397    0.4451    +1.23      [+0.88, +1.58]
tail items            0.2904    0.2857    -1.62      [-2.14, -1.10]
```

The slate immediately surfaces: candidate wins top-line and most slices, but regresses new users (−1.78 %) and tail items (−1.62 %). The launch decision is now informed; without the slice table it would be "ship the +1 %".

## Ablation and seed variance

### Seeds are not optional

Modern recommender models — neural retrievers, two-tower models, DLRM-family rankers, LightGBM LambdaMART with randomised bagging — have **stochastic components**: random initialisation, data shuffling, dropout, sub-sampling per tree. Training the same model with the same hyperparameters and different seeds produces different models with different metrics. The seed-to-seed standard deviation of NDCG@10 on a typical ranker is in the `0.1 – 0.5 %` range — which is larger than the gap most "new model beats old" claims report.

**Rule:** a candidate's metric report should name the seed, and either (a) run `≥ 5` seeds and report mean and standard deviation, or (b) run `≥ 3` seeds and bootstrap over the pooled per-query-per-seed matrix. Single-seed comparisons are evidence of methodological inexperience.

### Ablation — change one thing at a time

The claim "ranker-v47 beats v46" is not a scientific statement until the team can name *what changed and whether each change individually improves*. The standard structure is a four-column table:

| Variant | ΔNDCG@10 vs v46 | 95 % CI | Which change |
|---|---|---|---|
| v46 (baseline, seed=42) | 0.000 | ref | — |
| v46 + new feature X | +0.42 % | [+0.18, +0.66] | add feature X |
| v46 + 2x width | −0.03 % | [−0.21, +0.15] | scale backbone |
| v46 + feature X + 2x width | +0.44 % | [+0.19, +0.69] | combined |
| **v47 = v46 + feature X + loss tweak** | **+1.00 %** | [+0.72, +1.28] | **final** |

The ablation says the loss tweak contributed `~0.56 %` of the `1.00 %` gain; the width scaling was noise; feature X was a real `0.42 %` gain. The launch decision is now interpretable — the team knows which part of the change is load-bearing and can revert selectively if production regresses. **No ablation = no launch gate signal.** The Dacrema-Cremonesi-Jannach reproducibility critique (chapter 03) is in essence "if you can't produce this table, your result is not replicable".

## The three failure modes to spot on sight

1. **Sampled-metrics drift.** If the "metric" is NDCG computed by ranking the one true positive against 100 sampled negatives, the number is *not* NDCG — it is a severely biased estimator of NDCG whose rank correlation with the true metric is weak (Krichene & Rendle KDD 2020). Chapter 02 is dedicated to this; recognise `HR@10 ≈ 0.6` or `NDCG@10 ≈ 0.4` on million-item datasets as the fingerprint of sampled metrics.

2. **Unmatched baselines / hyperparameter budgets.** Ranking "neural model NDCG = 0.47 vs. ItemKNN NDCG = 0.42" without specifying that the neural model ran 100 hyperparameter configurations and ItemKNN ran one is not a comparison — it is a tuning-budget asymmetry. Chapter 03 formalises the matched-budget rule.

3. **Train-test leakage and temporal leak.** Random-split evaluation when the problem is causally temporal (user actions at `t > T_test` present in training) silently inflates every metric. The right split for sequential / next-item problems is **leave-last-out by user with a global cutoff time**; any random train/test split in a recsys evaluation is a red flag unless the problem is genuinely static.

## The slate as a deliverable

The slate is a **document** the team owns. It names:

- The metrics reported (names, exact formulas, `K` choices).
- The eval dataset(s), split protocol, cutoff times.
- How CIs are computed (Wilson vs paired-bootstrap, `B` samples, confidence level).
- The slice dimensions and their exact definitions.
- The seed discipline (how many seeds, which aggregation).
- The ablation discipline (one change at a time, table format).

Most mature teams ship this as a `metrics.md` in the model repository. When a new engineer joins, their week-one task includes reading the slate document. When a launch proposal is written, it must use the slate's terms. The slate is why cross-team arguments about "is this candidate better" are settled in hours rather than weeks.

## Summary

- The offline metric slate is a **named set of metrics** the team reports: at minimum NDCG@K, HR@K / Recall@K, logloss. Each has a well-defined formula and a surface-appropriate K.
- Every reported number carries a **confidence interval**: Wilson for rates, paired bootstrap for ranking / calibration metrics. Point-estimate-only comparisons are not launch-gate signal.
- Every top-line metric is **sliced** by user segment, item segment, temporal slice, and fairness-protected sub-groups. Top-line parity hides sub-group regressions.
- Candidates report with **multi-seed variance** (≥ 3 – 5 seeds) and a **single-change ablation table**. Single-seed, no-ablation reports are methodologically incomplete.
- Three failure modes are disqualifying: sampled-metrics drift (chapter 02), unmatched baselines / hyperparameter budgets (chapter 03), and temporal leakage.
- The slate itself is a team-owned document, usually `metrics.md` in the model repo. Launch proposals must speak in the slate's terms.

Chapter 02 handles the sampled-metrics failure mode in its own right: the Krichene-Rendle KDD 2020 "On Sampled Metrics for Item Recommendation" critique, which showed that an entire sub-field had been reporting metrics that did not rank-correlate with the metrics they claimed to be.
