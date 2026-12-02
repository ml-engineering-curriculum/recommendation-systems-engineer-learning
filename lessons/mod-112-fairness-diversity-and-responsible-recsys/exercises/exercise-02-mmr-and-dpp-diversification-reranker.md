# exercise-02: MMR and DPP Diversification Reranker

**Estimated effort:** 2.5 hours

## Objective

Implement two diversification rerankers from chapter 04 — Maximal Marginal Relevance (Carbonell & Goldstein SIGIR 1998) and greedy-MAP DPP reranking (Chen et al. NeurIPS 2018) — and evaluate both against a pointwise-sorted baseline. The deliverable is a reusable `rerankers.py` module, a diversity-vs-accuracy Pareto plot, and a short write-up naming which reranker fits the dataset.

## Prerequisites

- Chapter 04 of this module (MMR, DPP, submodular rerankers).
- mod-105 and mod-106 of this track for an existing ranker whose output you can rerank. If you don't have one, use `implicit`'s ALS output on MovieLens.
- Python 3.10+, `numpy`, `scipy`, `pandas`, `matplotlib`.
- Item embeddings — either CF-trained (from your own ranker) or content-based (TF-IDF over item metadata, or a sentence-transformer encoding of item titles).

## Problem statement

Given a dataset of `(user, scored_candidates, embeddings)` plus held-out ground-truth engagement, implement MMR and DPP-greedy rerankers, sweep the diversity knob λ ∈ {0, 0.1, 0.2, ..., 1.0}, measure both accuracy (NDCG@10, HR@10) and diversity (intra-list similarity, α-NDCG, category coverage), and plot the Pareto frontier.

## Requirements

### Part A — data preparation

1. Pick a dataset with items that have meaningful "categories" or "genres" (MovieLens with genres, Amazon Books with categories, Last.fm with tags).
2. Train a baseline ranker (ALS, two-tower, or similar) and save per-user top-200 scored candidates to a CSV / Parquet file: `[user_id, item_id, score, rank]`.
3. Compute item embeddings (two options):
   - **CF embeddings**: the item factors from the trained model.
   - **Content embeddings**: TF-IDF over titles + genres, or a sentence-transformer over the title+description.

Document which you chose and why.

### Part B — implement MMR

Under `exercises/exercise-02/your-work/rerankers.py`:

```python
def mmr_rerank(candidates, rel, embeddings, k, lam, sim_fn=None):
    """
    candidates: list of item ids, length N
    rel:        [N] relevance scores from the base ranker
    embeddings: [N, d] item embeddings (L2-normalised for cosine)
    k:          output list size
    lam:        diversity weight in [0, 1]; lam=0 is the base ranker, lam=1 is pure diversity
    sim_fn:     optional pairwise similarity function (default: cosine)
    """
    ...
```

Properties to verify in unit tests:

1. λ=0 → output is the base ranker's top-K (modulo ties).
2. λ=1 and all items same relevance → output maximises the minimum pairwise dissimilarity among K items.
3. Running twice on the same input is deterministic.

### Part C — implement DPP greedy MAP

Under the same `rerankers.py`:

```python
def dpp_greedy_rerank(candidates, rel, embeddings, k, theta=1.0):
    """
    candidates: list of item ids, length N
    rel:        [N] relevance scores (in [0, 1] or an arbitrary positive quality)
    embeddings: [N, d] L2-normalised item embeddings
    k:          output list size
    theta:      relevance-exponent knob (temperature); theta=0 is pure volume, theta→∞ is pure relevance

    Uses the Chen et al. NeurIPS 2018 fast-greedy-update (Cholesky trick).
    """
    ...
```

Properties to verify:

1. θ→∞ → output is the base ranker's top-K.
2. θ=0 and all items same embedding norm → output is the K items spanning the maximum volume.
3. Reading θ from the ratio `theta * log(rel)` instead of exponent is equivalent; document your parameterisation.

### Part D — diversity metrics

Implement at least three diversity metrics:

```python
def intra_list_similarity(list_items, embeddings):
    """Mean pairwise cosine similarity within the list. Lower is more diverse."""
    ...


def alpha_ndcg(list_items, relevances, categories, alpha=0.5, k=10):
    """
    Clarke et al. SIGIR 2008 alpha-NDCG: NDCG with a novelty-at-rank discount
    that penalises repeat appearances of the same category.
    """
    ...


def category_coverage(list_items, categories, total_categories):
    """Fraction of the catalog's categories represented in the list."""
    ...
```

### Part E — Pareto sweep and plot

1. For each λ ∈ {0.0, 0.1, ..., 1.0} (MMR) and each θ ∈ {0.1, 0.5, 1.0, 2.0, 5.0, 10.0} (DPP), compute:
   - Accuracy: NDCG@10, HR@10 on the held-out ground truth.
   - Diversity: intra-list similarity, α-NDCG@10, category coverage.
2. Plot the **accuracy-vs-diversity Pareto frontier** with two curves (MMR, DPP) on the same chart. x-axis = intra-list similarity (lower = more diverse), y-axis = NDCG@10.
3. Identify the **knee** of each curve and mark it on the plot.

### Part F — write-up

Under `exercises/exercise-02/your-work/report.md`:

1. Dataset + embedding choice description.
2. The Pareto plot.
3. A table of the chosen operating points for MMR and DPP (one λ each, at the knee).
4. **Which reranker fits the dataset?** 1 – 2 paragraphs: does the Pareto frontier favour MMR or DPP, at what λ / θ, and what dataset property explains the result (e.g., "DPP wins when the item catalog has a clear volume structure in embedding space," or "MMR wins when the diversity signal is dominated by one-level category membership").
5. A short note on **running time** per reranker — mean and 95th-percentile latency per request at N = 200, K = 10.

## Starter guidance

- **Cache the pairwise similarity matrix** once per user (or globally, if N is manageable). Both rerankers call it hot.
- **L2-normalise embeddings** before cosine. Forgetting this is the #1 bug in the DPP implementation — the determinant becomes dominated by norm, not direction.
- **DPP Cholesky trick**: chapter 04's code sketch shows the update. The reference Python implementation in `dpp_py` or Google's Research repo is a good crosscheck.
- **α-NDCG**: watch the "ideal" DCG definition — it uses the items with the highest novelty-weighted gain, not the items with highest base gain.

## Acceptance criteria

- `rerankers.py` + `test_rerankers.py` with the unit tests described above. Tests pass.
- Pareto plot generated and saved as `pareto.png` or similar.
- Metric table and knee-point selection justified in the write-up.
- Report names which reranker fits the dataset and why.

## Stretch goals

- Add a **submodular-set reranker** (chapter 04) with category coverage as the submodular function. Plot on the same Pareto chart.
- Add a **calibrated reranker** (chapter 05) — a Steck-style greedy reranker — and report how calibration (C_KL) tracks with the MMR/DPP settings. Previews exercise 03.
- Replace the diversity knob with a *target* intra-list similarity and solve "minimum relevance loss subject to diversity target." Report whether this is easier or harder for product teams to reason about than the λ knob.
- Run on **two datasets** (MovieLens + Amazon Books) and compare whether the MMR-vs-DPP winner is consistent or dataset-specific.
