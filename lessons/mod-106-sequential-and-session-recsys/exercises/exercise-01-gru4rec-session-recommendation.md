# exercise-01: GRU4Rec Session Recommendation

**Estimated effort:** 2 hours

## Objective

Reproduce the GRU4Rec baseline from chapter 02 on a public session-based dataset. The output is a working training pipeline, a trained GRU4Rec model, and an evaluation report comparing **Recall@20** and **MRR@20** against the item-popularity floor and the item-CF (mod-102) comparator.

The emphasis is on the *two engineering tricks* that make GRU4Rec practical — **session-parallel mini-batches** and the **BPR-max sampled loss** — not on beating the state-of-the-art. This exercise is the **baseline** that exercises 03 (SASRec) and 04 (BERT4Rec) ablate against.

## Prerequisites

- Chapter 02 of this module (GRU4Rec architecture, session-parallel batching, TOP1/BPR/BPR-max losses).
- mod-102 of this track for the item-CF baseline you will compare against.
- Python 3.10+, PyTorch 2.x. A single GPU is sufficient but CPU training works for the small datasets.
- One of the standard public session datasets: **YOOCHOOSE** (RecSys 2015 Challenge clickstream, ~1 M sessions), **Diginetica** (CIKM Cup 2016, ~200 K sessions), or the Last.fm 1K-user listening dataset (sessionised by 30-minute idle gap). All are free and widely used in GRU4Rec reimplementations.

## Problem statement

Build a GRU4Rec recommender from scratch and evaluate it against item-popularity and item-CF baselines on sessions drawn from one of the datasets above. Report **Recall@20** and **MRR@20** at every next-item prediction position (standard evaluation protocol for session-based recsys). Measure the *throughput* delta from enabling session-parallel batching and confirm that the sampled-loss variants produce comparable quality at a fraction of the full-softmax cost.

## Requirements

### Part A — data preparation

1. Download the dataset of choice and load it into a dataframe of `(session_id, item_id, timestamp)` rows sorted by session and then timestamp.
2. Sessionise if the dataset does not already have session ids — split by a 30-minute idle gap per user.
3. Filter rare items (count < 5) and short sessions (length < 2). Reindex the surviving items to a dense `[0, N_items)` range.
4. Split chronologically: train = everything before the last day, test = the last day (standard protocol).
5. Report `|sessions_train|`, `|sessions_test|`, `|items|`, average session length, max session length.

### Part B — model + batching

1. Implement a `GRU4Rec` module per chapter 02: `nn.Embedding(n_items, embed_dim)` → `nn.GRU(embed_dim, hidden_dim, n_layers)` → tied-weight dot-product head.
2. Implement a **session-parallel mini-batch** iterator per chapter 02: at each step, yield one event per active session; swap in fresh sessions as they end; carry a `reset_mask` that zeros the GRU state at swapped slots.
3. Confirm that your iterator yields *constant throughput in session length* — measure wall-clock per 10 000 steps on short sessions vs. long sessions and verify the delta is < 2×.

### Part C — training

1. Train the model with **BPR-max** sampled loss (chapter 02). Use in-batch negatives (other sessions' targets at the same step) plus K uniform-sampled negatives per positive; K = 100 is a reasonable start.
2. Compare against two loss variants:
   - **Full categorical cross-entropy** (softmax over all items). Measure the wall-clock difference per step.
   - **TOP1** (the paper's original). Measure the quality difference.
3. Hyperparameters (starting point; tune if time):
   - Embedding dim 128, hidden dim 128, 1 GRU layer, dropout 0.1.
   - Optimiser Adam, LR 1e-3, batch size 128.
   - Epochs: train until validation Recall@20 plateaus (usually 10 – 30 epochs).
4. Log train loss, validation Recall@20, validation MRR@20 per epoch.

### Part D — evaluation

1. Compute **Recall@K** and **MRR@K** for K = 20 on the test sessions. Standard protocol: at each event in a session (except the first), rank all items by predicted score given the prefix, and evaluate the position of the true next item.
2. Compute the same metrics for the **item-popularity** baseline (always recommend the N most frequent items) and the **item-CF** baseline (recommend the top-N items most co-occurring with the previous item in the session).
3. Produce a comparison table: baseline | Recall@20 | MRR@20 | train time | step throughput.

### Part E — deliverables

Place all files under `lessons/mod-106-sequential-and-session-recsys/exercises/exercise-01/your-work/` (the solution lives in a separate solutions repo — do not commit it here).

1. `data.py` — dataset loader + session-parallel batcher.
2. `model.py` — GRU4Rec module.
3. `train.py` — training loop with BPR-max.
4. `eval.py` — Recall@K / MRR@K evaluation.
5. `results.md` — comparison table + 2 – 3 sentences on what you observed.

## Starter guidance

- **Start with the loss, not the model.** The GRU module itself is trivial; the losses are where mistakes happen. Write `bpr_max_loss`, write a unit test that it is minimised when the positive scores dominate the negatives, *then* plug the GRU in.
- **Verify the reset mask with a toy sequence.** Feed in `[A, B, C, EOS, X, Y]` with a reset after `C`. Confirm the model's output after `X` does not depend on `A B C` (hidden state has been reset).
- **In-batch negatives are free.** Each step in a session-parallel batch gives you `B − 1` negatives from other sessions. These should be the *first* negatives you use; uniform sampling on top is cheap.
- **Watch for popularity bias.** If your BPR-max loss collapses to "always recommend the K most popular items", your sampling is probably biased — the uniform-sampled negatives may be too easy. Try popularity-weighted negatives or a mix.
- **Train to convergence, not to a cherry-picked step.** Recall@20 is noisy; plot the curve and report the plateau, not the best step.

## Acceptance criteria

- All five deliverables present under your working directory.
- Recall@20 strictly above the item-popularity baseline on the test split. (On YOOCHOOSE, a well-tuned GRU4Rec gets Recall@20 ≈ 0.6 – 0.7 vs. popularity ≈ 0.3.)
- Recall@20 at least on par with the item-CF baseline. If item-CF beats GRU4Rec on your data, debug — this is a sign of broken batching or loss, not of a legitimate quality limit.
- The comparison table in `results.md` names at least two of: (a) the BPR-max vs. full softmax quality delta, (b) the BPR-max vs. full softmax training-time delta, (c) the TOP1 vs. BPR-max quality delta, (d) the session-parallel vs. fixed-length batching throughput delta.

## Stretch goals

- Implement the **Hidasi 2018 follow-up** with popularity-corrected uniform negatives; report the Recall / MRR delta over plain BPR-max.
- Add a short **cold-start analysis** — segment test sessions by length and report Recall@20 for sessions of length 2, 3 – 5, 6 – 10, 11+. Verify that GRU4Rec's lift over item-CF is largest on longer sessions.
- Replace the GRU with an LSTM and measure the quality/speed trade. The paper claims GRU is strictly better; confirm or refute on your dataset.
- Port the trained model to serve one event at a time (carry the hidden state across requests). Measure per-event serve latency.
- Train on a larger slice (full YOOCHOOSE 6-month log) with TorchRec sharding of the item-embedding table. This connects into mod-105 chapter 09 and is a stepping-stone to exercise 05.
