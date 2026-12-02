# exercise-02: DIN Behaviour-Attention on Amazon Reviews

**Estimated effort:** 3 hours

## Objective

Build the **DIN** ranker from chapter 03 on the Amazon Reviews dataset (Electronics or Books subset, following the DIN paper's experimental protocol) and ablate against two baselines: (a) a plain DLRM-style MLP over mean-pooled user history (the "no attention" control), and (b) a DIN with softmax-normalised attention weights (the "with softmax" control that chapter 03 said is not what the paper does). Report **AUC** and **GAUC** per the paper's protocol; produce a per-user ablation that shows where the candidate-conditional attention is actually doing work.

The emphasis is on the **target-attention mechanism**: writing the Local Activation Unit correctly, keeping it un-normalised, and interpreting the resulting attention weights.

## Prerequisites

- Chapter 03 of this module (DIN architecture, Local Activation Unit, Dice, GAUC).
- mod-105 chapter 01 (DLRM pattern-template — DIN is a DLRM variant).
- Python 3.10+, PyTorch 2.x. A single GPU with ≥ 8 GB HBM is comfortable.
- Amazon Reviews dataset. The DIN paper uses the McAuley lab's older releases (Amazon-Books, Amazon-Electronics). You may use either the Reviews 2014 / 2018 release or the newer **Amazon Reviews 2023** — the latter is larger and more current; the former is the exact one the DIN paper used.

## Problem statement

Train DIN on the Amazon Reviews **next-item CTR** task: given a user's chronological history of reviewed items, predict whether they will *review* a given candidate item next (positive) or not (negative, sampled from items they did not review). Score the DIN against the two control architectures and report AUC + GAUC on a held-out time slice.

The headline numbers to compare: **AUC** (global), **GAUC** (per-user-weighted AUC — chapter 03), and the paper's ablation table on the local-activation-unit design.

## Requirements

### Part A — data preparation

1. Load the Amazon Reviews subset of choice (Electronics is small and fast — ~1.6 M reviews, ~480 K items; Books is larger — ~22 M reviews, ~2.3 M items). Columns needed: `(user_id, item_id, category, brand, timestamp, rating)`.
2. Filter to **users with ≥ 10 reviews** (so each user has a non-trivial history). Reindex users and items to dense ids.
3. Build the **target-advertising** dataset the DIN paper uses:
   - For each (user, item) review event, the review is a positive example.
   - Sample a negative item the user has *not* reviewed, uniformly or from the long-tail if you want to control popularity bias.
   - The user's history for that event is *all items reviewed strictly before the event's timestamp*, truncated to the last N = 100 (or 50 — pick, state the choice).
4. Chronological split: train = first 80 % of events, test = last 20 %.
5. Report `|users|`, `|items|`, `|categories|`, `|brands|`, `|positive_train|`, `|positive_test|`, avg history length at test time.

### Part B — model variants

Build three models with a shared backbone (item embedding table + user-profile stub + top MLP), varying only the user-interest head:

1. **Mean-pool baseline.** User interest = mean of behaviour embeddings. No attention. This is your "aggregated feature" floor.
2. **DIN (paper variant).** Local Activation Unit over `[e_c, b_j, e_c − b_j, e_c · b_j]` with a 2-layer MLP; weights are **not softmax-normalised**; zero-mask for padding. Weighted sum of behaviour embeddings.
3. **DIN with softmax (ablation).** Identical to variant 2 but the attention weights are softmax-normalised over the history. This is the ablation chapter 03 says underperforms.

Share:
- Item-embedding table, dim 16 (DIN paper's dim; feel free to grow to 32 – 64 on modern GPUs).
- Category + brand embeddings, dim 8 each. Concatenate with item embed to form the per-item representation.
- User-profile stub: aggregated features — user's total review count (bucketed), average rating (bucketed) — fed as sparse embeddings.
- Top MLP: `[concat(user_interest, candidate, user_profile), 200, 80, 1]` with PReLU or Dice.

Optionally include **Dice** in the top MLP to measure the "Dice vs. PReLU" delta from the paper.

### Part C — training

1. Loss: BCE on the CTR target.
2. Optimiser: Adam, LR 1e-3, batch size 1024.
3. Train each variant for 3 – 5 epochs or until validation AUC plateaus.
4. Log train loss, validation AUC, validation GAUC per epoch.
5. Pin a random seed and run each variant twice to estimate run-to-run variance.

### Part D — evaluation

1. Compute **AUC** on the test split. This is the global metric that DIN paper's Table 1 reports.
2. Compute **GAUC** per chapter 03's definition — group by user, compute per-user AUC on each user's test events, weight by impression count. (In the review setting, each user's impressions = their test-set reviews × 1 (positive) + negatives.)
3. Produce a comparison table:

   | Variant                | AUC  | GAUC | Δ vs. mean-pool |
   |------------------------|------|------|-----------------|
   | Mean-pool              |      |      | 0               |
   | DIN (paper)            |      |      |                 |
   | DIN with softmax       |      |      |                 |
   | DIN with Dice (opt)    |      |      |                 |

4. **Qualitative check.** Pick 5 users and 5 candidates per user from the test set. For each (user, candidate), print the attention weights over the user's last 20 behaviours. Look for structure: *is the model weighting items in the same category / brand as the candidate higher?* Write 2 – 3 sentences on what you see.

### Part E — deliverables

Under `lessons/mod-106-sequential-and-session-recsys/exercises/exercise-02/your-work/`:

1. `data.py`, `model.py`, `train.py`, `eval.py`.
2. `attention_viz.py` — the qualitative attention-weight print-out.
3. `results.md` — comparison table + attention-viz narrative + 2 – 3 sentences on what the DIN architecture is and is not doing.

## Starter guidance

- **Write the Local Activation Unit first.** Unit-test it with a tiny example: candidate = [1, 0], three behaviours = [[1, 0], [0, 1], [1, 0]], expect weights 1, 2, and 3 of similar magnitudes for 1 and 3, lower for 2. If the test fails, the LAU is broken.
- **Zero-mask the padding, do not softmax.** The common mistake is to apply `softmax(weights.masked_fill(pad_mask, -inf))` out of habit. Do not. Chapter 03's whole point is that the raw-sum attention is a different inductive bias.
- **Batch efficiently.** For each (user, candidate) training example, you need the user history (len N) attended over by the single candidate. Avoid Python loops; broadcast the candidate across the history dimension.
- **Verify GAUC numerically.** On a toy user with 2 impressions (1 pos, 1 neg), GAUC_user should be 1.0 if the positive is ranked higher, 0.0 otherwise. Average across users weighted by `|impressions_user|`.
- **Check negative sampling bias.** If you sample negatives uniformly, you will undersample head items. If you sample by popularity, you'll oversample them. Pick one, state it, and be consistent across variants.

## Acceptance criteria

- All deliverables present.
- DIN (paper variant) strictly beats mean-pool on **GAUC**. (The AUC margin may be smaller than the GAUC margin — that's the point of GAUC, chapter 03.)
- DIN (paper variant) ≥ DIN-with-softmax on GAUC or justify in prose why not (small datasets can flip this).
- The attention-viz section shows at least one convincing qualitative pattern (same-category items weighted higher, or same-brand items weighted higher, or recency effect — any of the three is acceptable).
- The comparison table is complete across the three required variants; Dice is optional.

## Stretch goals

- Scale to **Books** (the larger subset). Measure how the training-time and GAUC change; expect the DIN margin to grow.
- Replace the raw-sum LAU with a **scaled dot-product attention head** (Transformer-style, one head, no softmax). Compare. This is the first step toward replacing DIN with a mini-transformer, which chapter 05's exercise does properly.
- Add a **multi-task head** per mod-105 chapter 06 (ESMM — train `p(review)` and `p(5-star rating | review)` jointly). Measure the GAUC per head.
- **Long-history ablation.** Truncate the history to last 10, 30, 100, 300. Plot GAUC vs. truncation length. This previews chapter 08 strategy 1 (fixed-window truncation).
- Implement a mini **SIM-GSU** (chapter 08) — a category-match pre-filter that selects behaviours sharing the candidate's category — and measure the GAUC delta at long-history truncations.
