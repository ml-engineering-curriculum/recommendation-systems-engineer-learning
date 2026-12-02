# exercise-02: Negatives-Strategy Ablation — In-Batch vs Mixed vs Popularity-Corrected vs Hard

**Estimated effort:** 3 hours

## Objective

Run the chapter-03 ablation. Starting from the exercise-01 two-tower baseline, train five variants that differ only in their negatives strategy, compare recall@K and catalog coverage across them, and produce a written analysis of the trade-offs.

The point is not to find the "best" recipe — it is to *feel* the trade-off. The ordering and relative magnitudes you see on this ablation reproduce (qualitatively) the pattern Yi et al. 2019 and Huang et al. 2020 report.

## Prerequisites

- Exercise 01 completed — the baseline two-tower training pipeline exists.
- Chapter 03 (negatives strategy) of this module.
- Same framework and dataset as exercise 01.
- Modest GPU recommended (CPU is tractable but slow for the hard-negatives run).

## Problem statement

Train five retrieval models with the *same* towers, data, and training-step count. Vary only the negatives strategy. Compare them on identical held-out test data.

The five variants:

1. **Baseline (in-batch, no correction).** Vanilla in-batch softmax; no `candidate_sampling_probability`; `remove_accidental_hits=True`.
2. **+Yi correction (in-batch + log-q).** As exercise 01: in-batch softmax with the streaming / count-based frequency estimate.
3. **+Mixed-uniform.** Replace 20 % of the in-batch negatives per step with items drawn uniformly from the catalog. Correction term applied per-negative (uniform `q`).
4. **+Mixed-pow075.** As variant 3 but the mixed stream samples from `p(y) ∝ popularity(y)^0.75`. Correction term uses the power-of-popularity probability.
5. **+Online-hard.** Baseline Yi + mixed-pow075 (same as variant 4) with an additional 5 % of negatives selected as the *hardest in-batch non-positive per row* (the `argmax over j ≠ i` of the score matrix). Correction applied as normal.

## Requirements

### Part A — ablation harness

1. One training script `ablate.py` with a `--variant` flag selecting which of the five to run.
2. All five variants use **identical**: tower architectures, embedding dims, optimiser, learning-rate schedule, batch size, random seed.
3. Pin and persist each variant's training log: per-step loss, per-step mean `log q_y` applied, batch-level negative-distribution stats (count per source: in-batch / mixed / hard).

### Part B — the shared evaluation

1. Evaluate all five variants on the *same* held-out test split from exercise 01.
2. For each variant, compute:
   - `recall@10`, `recall@50`, `recall@100` on the test positives.
   - **Catalog coverage at K=100**: fraction of items ever appearing in any user's top-100.
   - **Per-popularity-decile recall:** bucket items into 10 deciles by training-set popularity; report recall@100 within each decile. This exposes the popularity-bias of each recipe.
   - **Mean score of top-10 positives vs top-10 negatives** on a held-out user sample — a proxy for the embedding geometry.

### Part C — the written analysis

Produce `analysis.md` with:

1. **A table** of recall@K, coverage, and per-decile recall across the five variants.
2. **A plot** of recall@100 vs variant (bar chart) and catalog coverage vs variant.
3. **A plot** of per-decile recall@100 — one line per variant, x-axis = popularity decile.
4. **A one-paragraph interpretation per variant** — what the model learned differently and why.
5. **A recommendation**: which variant the production stack standard (chapter 09) would adopt for the surface, with reasoning.

### Part D — deliverables

- `ablate.py`, `eval_ablation.py`, `analysis.md`, five checkpoint directories, five result JSON files.
- A `README.md` describing how to run all five variants (`make ablate` style) and the compute cost.

## Starter guidance

- **Don't vary anything except the negatives.** If the variants disagree on optimiser, batch size, or random seed, the ablation is meaningless. Factor the common parts into a shared `Trainer` or `train_variant()` function and parameterise only the negatives.
- **The hardest non-positive in the batch** is the `argmax over j ≠ i` of each row of the `B × B` score matrix. Compute it *inside* the loss function and mask the positive column with `−∞` before taking the argmax.
- **Correction consistency.** When multiple negative sources contribute, the `log q_y` per negative must come from its source. Build a tensor of per-negative `log q_y` values and subtract once before the softmax. A common bug is applying the correction twice or on the wrong items.
- **Save embeddings, not just checkpoints.** The downstream eval needs materialised item embeddings for each variant — produce those explicitly rather than re-computing from checkpoints.
- **Keep the mixed-negatives stream shuffled across epochs** but repeatable within one. A fixed shuffled queue reset at each epoch is the standard pattern.

## Acceptance criteria

- All five variants trained to the same step count with identical compute budget.
- Five sets of recall / coverage / per-decile-recall numbers reported.
- `analysis.md` includes the three plots, the interpretation paragraphs, and a defended recommendation.
- The qualitative ordering is sensible: the Yi correction should widen top-K beyond the raw popular-item collapse; mixed negatives should improve long-tail decile recall at some cost to very-popular-decile recall; online-hard should sharpen the embedding geometry (positive-vs-negative score margin) and may slightly improve overall recall@100.
- If a variant *does not* follow the expected direction, the analysis identifies the reason (data quirk, hyperparameter interaction, bug) rather than hand-waving it away.
- The code is a diff from exercise 01, not a rewrite. Reviewers can inspect the diff and see "only the negatives logic changed".

## Stretch goals

- Add a sixth variant: **+Offline-hard.** After every N training steps, run the current model's item embeddings through an ANN and mine top-K hardest negatives per training user; cache them; feed them as 5 % of negatives in subsequent steps. Reproduces Facebook EBR 2020 §4.5's offline-hard-negatives recipe.
- Measure the **wall-clock time per training step** for each variant and include a cost-per-recall-point plot. The best recipe is not always the best per-recall-point.
- Reproduce one of the Airbnb embeddings (Grbovic & Cheng KDD 2018) tricks: constrain the mixed-negative sampler so negatives share a categorical attribute (category / genre / city) with the positive. Measure the recall uplift on within-category queries.
- Run the ablation on a second dataset (e.g., both MovieLens and Amazon Reviews 2023 Books) and report whether the ordering transfers.
- Add a *control* with a completely random untrained model and verify every learned variant beats it on recall@100 by a wide margin — a sanity check many production evaluations forget.
