# exercise-02: DCN v2 vs DeepFM vs xDeepFM Ablation

**Estimated effort:** 3 hours

## Objective

Implement three explicit-feature-interaction rankers — **DeepFM** (chapter 04), **xDeepFM** (chapter 04), and **DCN v2** (chapter 05) — on top of the same DLRM backbone and feature pipeline from exercise 01, and run a controlled ablation. The output is a benchmark table comparing AUC, log-loss, step time, and parameter counts, plus a one-page analysis arguing which interaction primitive you would ship on this surface.

The point of the exercise is **method-vs-method under controlled conditions**: the same features, the same training recipe, the same backbone, only the interaction layer varies. Ablation discipline — not best-metric-wins — is the skill being practised.

## Prerequisites

- Exercise 01 of this module (DLRM baseline on Criteo) — the trained baseline and its code are the starting point.
- Chapters 04 and 05 of this module — the DeepFM / xDeepFM / DCN v2 architectures and the explicit/implicit taxonomy.
- Python 3.10+, PyTorch 2.x, TorchRec, FBGEMM-GPU.
- Same hardware as exercise 01.

## Problem statement

Starting from the DLRM pipeline from exercise 01, swap the interaction layer for each of the three architectures below and run a controlled training-and-evaluation sweep. Compare on AUC, log-loss, training-step time, and parameter count. Write a one-page analysis.

## Requirements

### Part A — architectures to implement

All three share the same **shared backbone**: the Criteo embedding bags from exercise 01, the same bottom MLP over dense features. Only the interaction layer differs.

1. **DeepFM.** Replace the DLRM pairwise-dot interaction with:
   - An **FM head**: shared factor embeddings between FM and deep; closed-form `0.5 × (sum² - sum_of_squares)` identity.
   - A **deep MLP** that reads the flattened factor embeddings concatenated with the bottom-MLP output.
   - Sum of FM logit and deep logit through a single sigmoid.
2. **xDeepFM.** On top of the same shared embeddings:
   - A **linear FM term** (bias + per-feature linear embedding).
   - A **CIN** (Compressed Interaction Network) with 3 layers, `H_l = 128` feature maps each. Implement the outer-product + 1D-convolution forward correctly; include a batch-norm between CIN layers.
   - A **deep MLP** (same shape as DeepFM's deep stream).
   - Sum of (linear, CIN, deep) logits, one sigmoid.
3. **DCN v2.** On the same backbone:
   - A **cross-network**: 4 cross-layers with full-rank `W_l ∈ R^{D × D}` and bias. Use the **parallel** composition — cross-net || deep MLP, concatenated into the final head.
   - Also implement the **low-rank variant** (`r = D / 4`) as a secondary configuration.
   - The deep MLP has the same shape as DeepFM / xDeepFM for fair comparison.

### Part B — training protocol

1. Same training recipe as exercise 01: same optimizer split, LR schedule, batch size, number of epochs, mixed-precision setting. Keep everything *except the interaction layer* identical.
2. Fix seeds across runs so the comparison is reproducible.
3. Train each model for the same number of epochs (or the same number of training samples, if epoch definitions differ). Document the stopping rule.
4. Save checkpoints and training logs for each run.

### Part C — ablation table

Produce a results table with columns:

| Model | AUC | Log-loss | Train step (ms/batch) | # params (interaction) | # params (total) |
|---|---|---|---|---|---|
| DLRM (exercise 01 baseline) | | | | | |
| DeepFM | | | | | |
| xDeepFM (CIN) | | | | | |
| DCN v2 (full-rank, parallel) | | | | | |
| DCN v2 (low-rank, parallel) | | | | | |

Add a row for each variant with hyperparameters that materially differ.

### Part D — analysis (one page)

Argue, with the evidence from your table:

1. Which model you would ship on this surface and why.
2. Where the trade-off lies: AUC vs step time vs parameter count.
3. Whether the explicit-interaction family (DeepFM, xDeepFM, DCN v2) beat the baseline DLRM and by how much — and whether the delta is in the "worth a production migration" range (typically > 0.001 AUC with no other regression).
4. Whether the vector-wise (xDeepFM CIN) vs bit-wise (DCN v2 cross-net) distinction (chapter 05) was decisive on Criteo. If AUC differences are within 0.0005, say so explicitly.

### Part E — deliverables

1. `model_dcn_v2.py`, `model_deepfm.py`, `model_xdeepfm.py` — one file per architecture, sharing the `DLRM`-style backbone from exercise 01.
2. `train_all.py` — runs all four (baseline + three ablations) in a single invocation with shared config.
3. `results.md` — the ablation table plus the one-page analysis.
4. Training logs (TensorBoard or JSON) for each run.
5. A `README.md` describing how to reproduce.

## Starter guidance

- **Share the embedding backbone.** All three architectures should read the *same* `EmbeddingBagCollection`. Don't accidentally create new tables per model — that would change the parameter count and the training dynamics.
- **Keep the deep MLP shape identical.** Any difference in the deep stream between models makes the comparison unfair.
- **Verify the FM closed-form.** Compute the closed-form pairwise sum and a reference double-loop implementation on a small input; they should agree to float tolerance.
- **Stabilise CIN with batch-norm.** Without batch-norm between CIN layers, the outer-product chain can blow up or vanish. The xDeepFM paper does this explicitly.
- **DCN v2 residual connection.** Don't forget the `+ x_l` term. A unit test on random inputs verifies the cross-net preserves scale.
- **Report with two seeds.** A single seed is a brittle comparison; run at least 2 seeds per model and report mean + range.
- **Don't change the batch size per model.** Larger batches help some models more than others; keep the comparison controlled.

## Acceptance criteria

- All four models (baseline + three) train to completion with the same recipe.
- The results table is complete with AUC (4 decimal places), log-loss (4 decimal places), step time, and parameter counts.
- Each model's interaction-layer parameter count matches theoretical expectations:
  - DeepFM: minimal extra (per-feature linear embeddings only).
  - xDeepFM CIN: `L × H_{l-1} × K × H_l` roughly.
  - DCN v2 full-rank: `L × D²`.
  - DCN v2 low-rank: `L × 2 × D × r`.
- The analysis explicitly addresses: which to ship, why, the AUC magnitude, and whether CIN beat the cross-net or not.
- Two-seed runs are reported for at least the top-performing model, with the range noted.
- The code is reproducible: a reader can run `train_all.py` and reproduce the table within ε = 0.001 AUC on each row.

## Stretch goals

- Add **AutoInt** (Song et al. CIKM 2019) as a fourth comparator — multi-head attention over feature embeddings as the interaction primitive.
- Run the **DCN v2 stacked** vs **parallel** variants side-by-side. The paper claims parallel is better; verify on Criteo.
- Measure **inference-time latency** (forward-only on batch size 1 and 64) for each model and add it to the table.
- Run on a **second dataset** (Avazu or Taobao user-behavior) and check whether the ranking of the four models is stable across datasets. (Spoiler: it isn't, and that's the point.)
- Replace the deep MLP with the **exact Criteo DLRM top-MLP** (`[1024, 1024, 512, 256, 1]`) for each variant and verify the comparison is unchanged.
