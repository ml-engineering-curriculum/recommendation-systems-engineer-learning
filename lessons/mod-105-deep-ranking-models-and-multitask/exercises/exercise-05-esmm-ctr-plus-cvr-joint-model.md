# exercise-05: ESMM CTR + CVR Joint Model

**Estimated effort:** 2 hours

## Objective

Implement **ESMM** (chapter 08) — the entire-space multi-task architecture for CTR × CVR — on a public e-commerce dataset with both click and conversion labels. The output is a trained ESMM, a comparison against two baselines (click-conditional CVR and shared-bottom multi-task CTR + CVR), a calibration analysis of the CVR tower, and an argument for whether ESMM is the right production choice on the dataset you used.

The point of the exercise is to **see sample-selection bias and data-sparsity correction** in action, and to produce the calibration + AUC numbers that would justify an ESMM deployment in a real e-commerce stack.

## Prerequisites

- Chapter 08 of this module (ESMM, entire-space factorisation, sample selection bias, CTCVR product).
- A dataset with per-impression click + conversion labels. Candidates:
  - **AliCCP (Ali-CCP)** from Taobao — the public dataset the ESMM paper used. Contains impression, click, and conversion labels.
  - **Criteo attribution dataset** (`criteo-attribution` on Kaggle) with click and conversion labels.
  - A synthetic dataset built on top of Criteo where you *simulate* conversions — e.g., sample a random subset of clicks as conversions with a context-dependent probability. Least realistic but acceptable if public data isn't available.
- Python 3.10+, PyTorch 2.x. Does not require TorchRec; a plain PyTorch implementation is fine for this exercise's scale (unless you want to reuse your exercise-01 pipeline).

## Problem statement

Train three models on the same dataset:

1. **Click-conditional CVR baseline** — a standard CVR model trained only on clicked impressions (the naive approach ESMM is designed to fix).
2. **Shared-bottom CTR + CVR** — a two-head model trained jointly on CTR (all impressions) and CVR (click-conditional).
3. **ESMM** — the chapter-08 architecture, entire-space BCE on `pCTR` and `pCTCVR = pCTR · pCVR`.

Compare AUC on CTR and CVR, calibration on both, and report whether ESMM's entire-space training fixes the sample-selection-bias problem.

## Requirements

### Part A — data preparation

1. Load the chosen dataset. Confirm impression, click, and conversion labels at the row level.
2. Chronological split 80 / 10 / 10 (train / val / test).
3. Compute per-impression base rates: `P(click)` and `P(conversion)`. Report.
4. Compute the click-conditional conversion rate `P(conversion | click)`. Report.
5. Build a feature-encoding pipeline (sparse hashing + dense log-normalisation; mirror exercise 01's pipeline where possible).

### Part B — model implementations

All three models share the same **embedding backbone** (same sparse-feature embedding tables, same embedding dim).

1. **Click-conditional CVR.** A single-head MLP ranker. Training data: clicked impressions only. Label: conversion (0/1). Serving: evaluate on all test impressions.
2. **Shared-bottom CTR + CVR.** One shared embedding backbone + bottom MLP. Two heads: CTR and CVR. Loss: `BCE(pCTR, click) + BCE(pCVR, conversion)` where the CVR BCE is computed only on clicked rows (mask out non-clicked rows for the CVR loss).
3. **ESMM.** Chapter-08's architecture. Shared embeddings + two sub-networks (CTR tower, CVR tower). Compute `log pCTR` and `log pCVR` in log-space; derive `log pCTCVR = log pCTR + log pCVR`. Losses: `BCE(pCTR, click) + λ · BCE(pCTCVR, conversion)`.

### Part C — training protocol

1. Same optimizer, LR, batch size, number of epochs for all three models.
2. `λ` for ESMM: try `λ = 1.0` and `λ = 5.0`; pick based on validation.
3. Use numerically-stable log-space BCE computation as shown in chapter 08.
4. Save per-epoch validation AUC + log-loss for both tasks.

### Part D — evaluation

1. **Per-task AUC and log-loss** on the test set:

| Model | CTR AUC | CTR log-loss | CVR AUC | CVR log-loss |
|---|---|---|---|---|
| Click-conditional CVR | (N/A, no CTR head) | (N/A) | | |
| Shared-bottom CTR + CVR | | | | |
| ESMM | | | | |

   CVR AUC and log-loss are reported on **all impressions** (entire-space), not just clicks — that's the test of whether the model is sample-selection-bias corrected.
2. **Calibration curves.** For each model (where applicable), plot predicted CVR vs observed CVR in 10 – 20 bins on the test set. Report the **expected calibration error (ECE)** and the maximum deviation.
3. **Long-tail analysis.** Split the test set by item-impression-count (hot / warm / cold items, e.g., items with > 1000 impressions / 100 – 1000 / < 100). Report per-slice CVR AUC. The click-conditional baseline should regress most on cold items; ESMM should be closest to uniform across slices.

### Part E — analysis (one page)

Argue:

1. **Did the click-conditional baseline show the sample-selection-bias failure?** Compare its calibration to ESMM's. Expected: the click-conditional CVR over-estimates the probability of conversion on non-click-selected items.
2. **Did ESMM's entire-space training close the gap?** Report AUC lift and calibration lift of ESMM vs the baseline.
3. **Did shared-bottom CTR + CVR help?** Did it outperform the click-conditional baseline on CVR? Usually yes, though less than ESMM because the data-sparsity fix is partial.
4. **Which would you ship?** Argue with the evidence.

### Part F — deliverables

1. `model_cvr_baseline.py`, `model_shared_bottom.py`, `model_esmm.py`.
2. `train_all.py`.
3. `results.md` — the per-task table, calibration plots, long-tail breakdown, one-page analysis.
4. Calibration-curve plots (PNG or inline Markdown).
5. A `README.md`.

## Starter guidance

- **Numerical stability matters.** `pCTCVR = pCTR · pCVR` is often ≤ 1e-4. Compute in log-space: `log_p_ctcvr = logsigmoid(f_ctr) + logsigmoid(f_cvr)`. BCE on log-space is `-(y * log_p + (1 - y) * log1p(-exp(log_p).clamp(max=1 - 1e-7)))`.
- **Mask the CVR loss in shared-bottom carefully.** For shared-bottom, the CVR BCE is only computed on clicked rows. Ensure the gradient flow is correct: non-clicked rows should not contribute gradient to the CVR tower.
- **Report CVR AUC on all impressions, not just clicks.** This is the critical test. A CVR AUC reported only on clicked impressions is not comparable across models — the click-conditional baseline looks best there because it's trained on exactly that distribution.
- **Calibrate before deploying.** A high-AUC but miscalibrated CVR model will fail in production even if AUC looks good.
- **Try both `λ = 1` and `λ = 5` for ESMM.** The CVR tower can be slow to train with `λ = 1` because conversions are rare; boosting `λ` early helps.

## Acceptance criteria

- All three models train to completion.
- The per-task AUC + log-loss table is complete.
- CVR AUC is reported on **all test impressions** (entire-space), not click-conditional. This is the key metric.
- Calibration curves are produced for all models; ECE is reported.
- Long-tail analysis (by item-impression-count) is reported.
- The analysis explicitly answers all four Part E questions.
- ESMM beats the click-conditional baseline on CVR AUC and calibration. If it doesn't, something is wrong — document and debug.
- Reproducibility: pinned seeds, deterministic data splits.

## Stretch goals

- Compose **ESMM + MMoE** or **ESMM + PLE** as chapter 08 describes: replace the two independent sub-networks with a shared MMoE / PLE backbone. Compare to plain ESMM.
- Add **ESMM²** (Wen et al. SIGIR 2020) with an intermediate `add-to-cart` conditional task if the dataset supports it. Report whether the finer factorisation helps.
- Simulate **delayed conversions** by shifting some conversion labels past the training cutoff and measuring the bias on recent impressions. Discuss a mitigation strategy.
- Report **per-item CVR prediction** quality on items with very few historical clicks (< 10). This is where ESMM's shared-embedding benefit is most visible.
- Serving simulation: measure the forward-pass latency for a batch of 1000 candidates under ESMM vs the two baselines. ESMM has two towers but shares the embedding lookup; the overhead should be modest.
