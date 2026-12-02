# exercise-03: Steck Calibrated Recommendations Reproduction

**Estimated effort:** 2 hours

## Objective

Reproduce the core experiment from Steck's *Calibrated Recommendations* (RecSys 2018 Best Paper). Implement the KL-divergence calibration metric from chapter 05, build the greedy calibrated reranker, and demonstrate on MovieLens-20M (or an equivalent) that (a) uncorrected recommenders produce distributionally miscalibrated top-K lists, (b) the calibrated reranker closes the C_KL gap, and (c) the engagement cost is small.

## Prerequisites

- Chapter 05 of this module.
- Exercise 02 of this module (reranker template; this exercise is structurally similar).
- Python 3.10+, `numpy`, `pandas`, `matplotlib`, `scipy`, `implicit` (or an equivalent CF library).
- **MovieLens-20M** (recommended — this is Steck's dataset). Alternative: MovieLens-1M for a smaller / faster run, or a dataset with explicit per-item genre tags (Last.fm with tags, Amazon with product categories).

## Problem statement

1. Train or load a baseline recommender that produces per-user top-N scored candidates.
2. For each user, compute `p(g | u)` — the user's historical genre distribution — from training interactions.
3. For each user's top-K recommendation list, compute `q(g | u)` — the induced genre distribution — and the KL divergence `C_KL(p, q)`.
4. Implement the Steck calibrated reranker and evaluate C_KL, NDCG@10, and HR@10 as a function of the calibration weight λ.
5. Report the C_KL-vs-engagement Pareto frontier and name the shippable operating point.

## Requirements

### Part A — data preparation

1. Load MovieLens-20M (`ratings.csv`, `movies.csv`). Split 80 / 10 / 10 train / val / test by user × time (hold out each user's most recent interactions).
2. From `movies.csv`, extract the genre set per movie (one movie can belong to multiple genres).
3. Compute per-user `p(g | u)`:
   - For each user's training interactions, assign the item's genre distribution (uniform over the item's genres, or weighted).
   - Average across the user's interactions.
   - L1-normalise to get `p(g | u) ∈ R^G` with `Σ_g p(g|u) = 1`.
4. Report the distribution of users by `|support(p(g|u))|` — how many users have narrow vs broad historical tastes.

### Part B — baseline ranker

Train a baseline CF recommender (`implicit.AlternatingLeastSquares`, LightFM, or similar). Save per-user top-200 scored candidates for the validation and test sets.

### Part C — calibration metric

Under `exercises/exercise-03/your-work/calibration.py`:

```python
def kl_calibration(p, q, alpha=0.01):
    """
    p, q: [G] genre distributions (L1-normalised)
    alpha: smoothing weight for q to avoid zero-support KL blowup
    returns: scalar C_KL
    """
    q_tilde = (1 - alpha) * q + alpha * p
    return (p * np.log(p / q_tilde + 1e-12)).sum()


def induced_genre_distribution(list_items, item_genre, user_genre_dist=None):
    """
    list_items:       [K] item ids
    item_genre:       dict item_id -> np.ndarray[G] (L1-normalised per item)
    returns q: [G] L1-normalised induced distribution
    """
    ...
```

Unit tests:

1. `p == q` → C_KL ≈ 0.
2. `q` orthogonal to `p` → C_KL large.
3. Swapping one off-support genre into `q` vs. matching-support change — document behaviour.

### Part D — calibrated reranker

Under `exercises/exercise-03/your-work/calibrated_reranker.py`:

```python
def calibrated_rerank(candidates, rel, item_genre, user_genre_dist, k, lam, alpha=0.01):
    """
    candidates:         list of item ids, length N
    rel:                [N] base ranker scores
    item_genre:         [N, G] per-item genre distribution
    user_genre_dist:    [G] user's p(g|u)
    k:                  output list size
    lam:                calibration weight in [0, 1]
    returns:            [k] selected item ids in rank order
    """
    ...
```

Implement with the chapter-05 greedy addition rule: at each slot pick the item maximising `(1 − λ) · dcg_gain(i, slot) − λ · C_KL(p, q_S∪{i})`. Use a DCG-like relevance gain `rel[i] / log2(2 + slot)`.

### Part E — evaluation

For each λ ∈ {0.0, 0.1, 0.2, ..., 1.0}:

1. Rerank every user's top-200 candidates to K=10.
2. Compute mean C_KL across users.
3. Compute NDCG@10 and HR@10 against the held-out test set.
4. Store results in a DataFrame; export as CSV.

Plot the **C_KL-vs-NDCG Pareto frontier** with λ as the sweep parameter. Mark λ=0 (base ranker) and the knee.

### Part F — write-up

Under `exercises/exercise-03/your-work/report.md`:

1. Dataset + base-ranker description.
2. Distribution plot: histogram of baseline `C_KL` across users (λ=0). This is the miscalibration measurement.
3. The C_KL-vs-NDCG Pareto plot.
4. **Shippable operating-point selection**: 1 – 2 paragraphs picking a λ, naming the C_KL and NDCG at that point, and defending the choice against a skeptical PM who asks "why are we accepting an NDCG regression."
5. **Reproduction fidelity**: did the shape of your findings match Steck 2018? If not, what differed (dataset split, baseline ranker choice, genre encoding)? Short section.

## Starter guidance

- **The `alpha` smoothing matters.** Too small (1e-6) and the KL blows up for near-zero-support genres. Too large (0.1) and the KL is dominated by the smoothing. Steck uses 0.01; stick with it.
- **Genre normalisation per item**: a movie with 3 genres should contribute 1/3 to each genre in the user's history-based `p`. Confirm this normalisation is consistent between (a) building the user's `p` and (b) computing the induced `q`.
- **Watch for the single-genre-user case.** A user with p(g) = [1.0, 0, 0, ..., 0] (watched only Action) has a C_KL that is especially sensitive to the smoothing; either filter them out of the report or document the behavior.
- **Vectorise the reranker.** The O(K · N · G) inner loop can be slow in pure Python. Vectorise the genre-accumulator update to run reranking in seconds per user.

## Acceptance criteria

- `calibration.py` + `calibrated_reranker.py` + unit tests passing.
- The Pareto plot saved as `pareto.png`.
- The miscalibration-histogram plot saved.
- Report names the shippable operating point with a defensible rationale.
- Base ranker's mean C_KL > 0.5 (confirms the failure mode exists in your setup); calibrated reranker at the knee has mean C_KL < 0.2 (confirms the reranker closes the gap).

## Stretch goals

- Replace the explicit genre partition with a **learned topic-cluster partition**: k-means on content embeddings (chapter 06's content embeddings work), use the cluster IDs as the partition. Report how the Pareto shifts.
- Compose the calibrated reranker with the **MMR reranker from exercise 02**: first rerank for diversity (λ_div = 0.3), then rerank for calibration (λ_cal = 0.5). Report whether the composition helps or regresses either metric.
- **Debiased calibration target**: chapter 07 notes that `p(g|u)` is itself biased (the user watched what they were shown). Use IPS to debias `p` (weight each training interaction by 1/exposure_probability), re-run the reranker, and report the delta.
- Run on a **second dataset** (Last.fm with tags, or Amazon Books with categories) and report whether the Pareto shape is dataset-specific.
- Implement the **off-policy evaluation** version: given a policy π_calibrated, estimate its expected engagement via SNIPS on a logged bandit dataset. Composes with mod-107 chapter 08.
