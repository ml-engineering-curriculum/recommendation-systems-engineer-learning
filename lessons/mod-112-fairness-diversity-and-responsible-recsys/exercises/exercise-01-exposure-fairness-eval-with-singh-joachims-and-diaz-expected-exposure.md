# exercise-01: Exposure Fairness Eval With Singh-Joachims and Diaz Expected Exposure

**Estimated effort:** 2 hours

## Objective

Implement three exposure-fairness metrics from chapter 02 — Singh & Joachims' disparate exposure gap (KDD 2018), Biega et al.'s equity-of-attention unfairness (SIGIR 2018), and Diaz et al.'s Expected Exposure Loss (CIKM 2020) — and run them against a public dataset's logged rankings. The deliverable is a reusable `exposure_fairness.py` module plus an evaluation report that names which framing fits the dataset and what the three metrics disagree about.

The emphasis is on the metric-choice reasoning (chapter 02's amortised-vs-single-impression distinction), not on building a reranker. Reranker engineering is in exercise 02.

## Prerequisites

- Chapter 02 of this module.
- mod-107 chapter 05 of this track for the position-bias / PBM click-model background.
- Python 3.10+, `numpy`, `pandas`, `matplotlib`, `scipy`.
- One of:
  - **MovieLens-1M** or **MovieLens-20M** with a pre-computed ranker output (e.g., output of `implicit`'s `AlternatingLeastSquares`).
  - **KuaiRec** (from mod-107 chapter 09) with its small_matrix.csv exposure data.
  - **Amazon reviews** (Books subset, or similar) with a trained two-tower output.

## Problem statement

Given a logged ranking dataset (per-query top-K lists produced by some policy π₀), implement:

1. **Singh & Joachims disparate-exposure metric.** For two item-groups G₀ and G₁ (e.g., head-vs-tail popularity, or new-vs-old items), compute the per-impression exposure of each group under the logged policy and report the disparity ratio.
2. **Biega et al. equity-of-attention unfairness.** For the same groups, compute the *amortised* unfairness: `Σ_i |attention_received(i) − attention_merited(i)|`.
3. **Diaz et al. Expected Exposure Loss.** Compute the induced exposure vector, define a target exposure vector (merit-proportional and equal), and compute the squared-L2 EE loss to each target.

Report all three metrics on the same data and write 1 – 2 paragraphs naming which framing the surface is a natural fit for, and what the three metrics tell you that any one alone would miss.

## Requirements

### Part A — data preparation

1. Load the logged-ranking dataset into a `pandas.DataFrame` with columns `[query_id, rank, item_id]` for the ranked lists and `[item_id, relevance_score]` or `[item_id, merit]` for item quality.
2. Define two item-groups. Suggested: head-vs-tail popularity (top 20% of engagement count as head, bottom 80% as tail), or new-vs-old items (items added in last 30 days vs older).
3. Report the number of impressions, number of unique queries, number of unique items, group sizes, and the group-conditional merit distribution.

### Part B — position-bias vector

1. Use a PBM-shaped position-bias vector. Two options:
   - **Default**: `pos_bias[k] = 1 / log2(2 + k)` for rank k = 0, 1, 2, ...
   - **Surface-calibrated**: if the dataset has click data, estimate a position-bias curve with a simple cascade or PBM click model (mod-107 chapter 05 approach).
2. Normalise so `pos_bias[0] = 1.0` (position 1 is the reference).

### Part C — implement the three metrics

Place code under `exercises/exercise-01/your-work/exposure_fairness.py` with at least:

```python
def singh_joachims_gap(rankings, pos_bias, group_of):
    """
    rankings: DataFrame[query_id, rank, item_id]
    pos_bias: np.ndarray[K]
    group_of: dict item_id -> group label ∈ {0, 1}

    returns dict: {
      'exposure_g0': float,   # avg per-impression exposure for group 0 items
      'exposure_g1': float,
      'gap_ratio':   float,   # smaller / larger (∈ [0, 1], 1 = perfect parity)
      'merit_proportional_ratio': float,   # exposure / merit per group
    }
    """
    ...


def biega_unfairness(rankings, pos_bias, merit):
    """
    rankings: DataFrame[query_id, rank, item_id]
    pos_bias: np.ndarray[K]
    merit: dict item_id -> float   # merit, e.g., mean rating or quality score

    returns:
      total_attention_received  dict item_id -> float   # cumulative exposure
      total_attention_merited   dict item_id -> float   # proportional to merit
      unfairness: float   # Σ_i |received - merited|
    """
    ...


def diaz_expected_exposure_loss(rankings, pos_bias, target_vector):
    """
    rankings: DataFrame[query_id, rank, item_id]
    pos_bias: np.ndarray[K]
    target_vector: np.ndarray[N_items]   # desired exposure, L1-normalised

    returns:
      induced_vector: np.ndarray[N_items]   # measured exposure, L1-normalised
      ee_loss: float   # squared L2 distance
      decomposition: dict {'disparity': float, 'relevance': float}   # (optional)
    """
    ...
```

Unit tests under `exercises/exercise-01/your-work/test_exposure_fairness.py` for:

1. A perfectly fair ranking (uniform random ordering) → Singh-Joachims gap ratio close to 1.0; Biega unfairness small.
2. A pathological ranking where group-0 items always lead → Singh-Joachims gap ratio close to the ratio of position-0 to position-K exposure.
3. A single-item dataset (degenerate) → all three metrics return defined, documented values.

### Part D — run on your dataset and produce a report

Place the report at `exercises/exercise-01/your-work/report.md`:

1. Dataset description: name, size, group definition, merit definition.
2. Metric table (one row per metric; include both merit-proportional and equal targets for Diaz EE).
3. A single plot: cumulative exposure (y-axis) by item (x-axis, ordered by merit descending), separately for the two groups. This is the Biega-style amortised chart.
4. **The metric-choice paragraph**: a 1 – 2 paragraph argument naming whether the surface is a single-impression or an amortised setting (chapter 02's distinction), and which of the three metrics is the primary metric for the surface. Reference the specific dataset properties (query-repetition rate, impression horizon) that force the choice.
5. **The disagreement paragraph**: a short section naming at least one case where the three metrics disagree on which of two policies is "more fair" and why.

## Starter guidance

- **Start with the position-bias vector.** Plot it to confirm it's shaped as expected (monotone decreasing). Small bugs here propagate everywhere.
- **Validate with a sanity check.** Pass a *sorted-by-merit* ranking to the three metrics. Singh-Joachims gap should be close to 1.0 if the groups have similar merit distributions; Biega unfairness should be small; Diaz EE loss (to merit-proportional target) should be small.
- **Watch for merit normalisation.** All three metrics are sensitive to whether merit is L1-normalised, L2-normalised, or raw. Pick one convention (L1-normalised) and stick to it.
- **Group labels on cold items**. Items with no interactions have undefined merit. Document your convention (impute global-mean merit, drop, or treat as a third group).

## Acceptance criteria

- All four deliverables present under `your-work/`: `exposure_fairness.py`, `test_exposure_fairness.py`, `report.md`, and a README that names the dataset.
- Unit tests pass.
- The report's metric table reports all three metrics on the *same* data.
- The metric-choice paragraph names the amortised-vs-single-impression classification and defends it with a dataset-specific property.
- The disagreement paragraph gives at least one concrete two-policy example where the metrics disagree (even if constructed synthetically).

## Stretch goals

- Implement the **Singh & Joachims LP** (chapter 02's linear-programming over doubly-stochastic policies) and apply it to the dataset's logged rankings. Report the exposure gap under the LP-induced policy versus the logged policy.
- Add **bootstrap confidence intervals** on all three metrics (resample queries with replacement). Report the 95% CI in the metric table.
- Replace the default position-bias vector with a **surface-calibrated** PBM estimated from a randomised-swap intervention (mod-107 chapter 06).
- Run the pipeline on a *third* group-definition — e.g., provider-based (if the dataset has provider labels) — and compare how the metrics shift.
- Compute the **Diaz EE decomposition** (disparity vs relevance terms, from the paper) and report both terms separately.
