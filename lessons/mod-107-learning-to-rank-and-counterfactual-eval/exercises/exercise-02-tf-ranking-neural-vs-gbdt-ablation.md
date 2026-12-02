# exercise-02: TF-Ranking Neural vs GBDT Ablation

**Estimated effort:** 2 hours

## Objective

Reproduce the TF-Ranking neural LTR baseline from chapter 04 and run an honest head-to-head ablation against the LightGBM `lambdarank` result from exercise 01. The goal is not to "beat" LambdaMART — chapter 04 is clear that neural LTR has caught up to but not consistently beaten GBDT on public tabular benchmarks — but to **run the ablation with the discipline chapter 04 names** (same features, same data budget, same metric, same compute budget) and report what you see.

By the end of the exercise the engineer has a working TF-Ranking pipeline, has trained a DNN scorer with both the ApproxNDCG and LambdaLoss losses, and has produced a comparison table with LambdaMART as the GBDT control.

## Prerequisites

- Exercise 01 of this module (LambdaMART baseline on MSLR-WEB10K).
- Chapter 04 of this module (TF-Ranking architecture, LambdaLoss framework, ablation discipline).
- Python 3.10+, `tensorflow >= 2.14`, `tensorflow-ranking >= 0.5`. CPU works for the small model sizes; a single GPU speeds training by ~5×.
- The same MSLR-WEB10K data from exercise 01, reused.

## Problem statement

Build a TF-Ranking pipeline on MSLR-WEB10K fold 1 that trains a 3-layer MLP univariate scorer under three losses:

1. **ApproxNDCG loss** (Qin, Liu, Li, 2010) — the differentiable NDCG surrogate TF-Ranking ships.
2. **Softmax cross-entropy loss** (TF-Ranking's `SoftmaxLoss`, ListNet-family).
3. **LambdaLoss with NDCG weights** (Wang et al. CIKM 2018) — the neural-LambdaMART comparator.

Ablate each against the LightGBM LambdaMART result from exercise 01 **under the chapter-04 discipline**:

- Same features (MSLR-WEB10K's 136 columns; no extra engineering).
- Same data budget (same train / valid / test split).
- Same metric (NDCG@{5, 10, 20} computed with the exercise-01 implementation).
- Same compute budget (match wall-clock on identical hardware; cap at 30 minutes per model if needed).

Report findings honestly, including when GBDT beats neural.

## Requirements

### Part A — data pipeline

1. Reuse the `(X, y, group)` arrays from exercise 01. Convert into a TF-Ranking-friendly format: a `tf.data.Dataset` that yields `(features, labels, mask)` per query, with padding up to the max query size in each batch.
2. Normalise features. Chapter 04 notes that neural rankers benefit from log transforms + Gaussian normalisation; apply `np.log1p` to count-like features and z-score the rest. (This is one of the preprocessing moves from DASALC, ICLR 2021.)
3. Report normalisation statistics so the pipeline is reproducible.

### Part B — scorer and losses

1. Implement a univariate scorer: `Dense(256, relu) → Dropout(0.1) → Dense(128, relu) → Dropout(0.1) → Dense(1)`.
2. Wrap it in TF-Ranking's `FunctionalModel` with the example-feature path and a `mask_feature_name="mask"` setup.
3. Compile three model variants:
   - `tfr.keras.losses.ApproxNDCGLoss()`
   - `tfr.keras.losses.SoftmaxLoss()`
   - `tfr.keras.losses.LambdaWeightedLoss(lambda_weight=tfr.keras.losses.NDCGLambdaWeight(topn=20))` (neural-LambdaMART)
4. Train each with Adam, LR 1e-3, batch size 16 queries, max 30 epochs with early stopping on validation NDCG@10 (patience 5).

### Part C — evaluation

1. Use the exercise-01 NDCG implementation. Produce `(qid, score, grade)` rows for each of the three neural models, plus the LambdaMART rows from exercise 01, plus a pointwise BCE row for the floor.
2. Compute NDCG@{5, 10, 20} and MRR for each.
3. Record training wall-clock on identical hardware.

### Part D — the ablation table

Produce a table in `results.md`:

| model | loss | library | NDCG@5 | NDCG@10 | NDCG@20 | MRR | train time | GPU? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pointwise BCE | binary CE | LightGBM | ... | ... | ... | ... | ... | no |
| LambdaMART | lambdarank | LightGBM | ... | ... | ... | ... | ... | no |
| TF-Ranking DNN | ApproxNDCG | TensorFlow | ... | ... | ... | ... | ... | yes/no |
| TF-Ranking DNN | SoftmaxLoss | TensorFlow | ... | ... | ... | ... | ... | yes/no |
| TF-Ranking DNN | LambdaLoss-NDCG | TensorFlow | ... | ... | ... | ... | ... | yes/no |

### Part E — honest analysis

Write 3 – 5 sentences in `results.md` naming:
- Which neural variant performed best and by what margin over LambdaMART.
- Whether the margin is statistically significant (bootstrap 95 % CI on per-query NDCG differences).
- The wall-clock trade — neural models typically take 5 – 20× longer to train than LambdaMART; report yours.
- A design-doc recommendation: given your results, would you ship the neural or the GBDT variant on a surface like MSLR? Justify in one sentence.

### Part F — deliverables

Place all files under `lessons/mod-107-learning-to-rank-and-counterfactual-eval/exercises/exercise-02/your-work/`:

1. `data_tfr.py` — the TF-Ranking `tf.data` pipeline over MSLR.
2. `model.py` — the univariate scorer and three loss variants.
3. `train.py` — the training loop.
4. `evaluate.py` — NDCG computation from `(qid, score, grade)` rows.
5. `results.md` — the comparison table + honest analysis.

## Starter guidance

- **Normalise before anything else.** Neural rankers on MSLR without `log1p` on the click-rate-like features typically plateau at NDCG@10 ≈ 0.35; with normalisation they reach 0.43+. This is one knob, not dozens.
- **Verify the mask is honoured.** Pad a batch with obvious sentinel values (e.g., features all 1e9); train one step; if the scorer attends to the padding the mask isn't being applied.
- **Use `tfr.keras.metrics.NDCGMetric`** as the training-time metric, but trust only your own NDCG computation for the final table.
- **Match wall-clock, not epochs.** A neural model that trains for 30 epochs over 3 hours is not a fair comparison to a LambdaMART that trains for 10 minutes. Cap both at the same wall-clock.

## Acceptance criteria

- All five deliverables present under your working directory.
- The three TF-Ranking variants train to convergence and produce NDCG@10 in the 0.40 – 0.47 range (approximate published-range from chapter 04).
- The ablation table is complete; wall-clock numbers are from identical hardware.
- The `results.md` analysis names at least one of: (a) which loss family won, (b) whether the win margin is statistically meaningful, (c) the wall-clock trade, and ends with an explicit "ship neural" or "ship GBDT" recommendation for a surface matching MSLR's shape.
- If LambdaMART beats all three neural variants on your data, say so. That is the chapter-04 expectation on 10K tabular queries.

## Stretch goals

- Add a **groupwise scorer** (TF-Ranking's `GroupwiseScoringFunction` or equivalent) with self-attention over the candidate list. Chapter 04 names groupwise as the regime where neural starts to win; measure whether this holds on MSLR.
- Implement the **DASALC preprocessing recipe** fully (Qin et al. ICLR 2021) — log transforms, Gaussian normalisation, data augmentation via negative sampling — and report the NDCG lift.
- Add a **feature-count ablation**: train on random subsets of 50 / 100 / all 136 features. Chapter 04 claims that in the "rich embedding inputs" regime neural beats GBDT; verify on feature-count as a proxy.
- Port the trained TF-Ranking model to TensorFlow Serving and measure per-query serving latency; compare to LightGBM. The operational cost of neural LTR is partly the serving latency and partly the serving stack complexity.
