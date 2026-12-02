# exercise-04: MMoE and PLE Multi-Task Ranking

**Estimated effort:** 3 hours

## Objective

Implement **shared-bottom**, **MMoE** (chapter 06), and **PLE** (chapter 07) multi-task ranking heads on top of the DCN v2 (or DLRM) backbone from exercises 01 – 02, and run an ablation that surfaces **negative transfer**. The output is a four-model comparison across three or more tasks, per-task metrics, and an analysis that identifies which architecture beats single-task baselines on which task and when PLE pays over MMoE.

The point of the exercise is to **observe the seesaw phenomenon** (chapter 07) directly, and to earn the vocabulary for diagnosing it in production.

## Prerequisites

- Chapters 06 (shared-bottom, MMoE, negative transfer) and 07 (PLE) of this module.
- A trained DCN v2 or DLRM backbone from exercises 01 – 02 (to be reused as the shared bottom).
- A dataset with **multiple engagement labels per impression**. Criteo has only one (click). Candidates:
  - **MovieLens-25M**: per-interaction rating (treat as regression or threshold to binary tasks) plus other derivable engagement signals.
  - **AliCCP** (Ali-CCP; Taobao's public CTR + CVR dataset) — directly has click and conversion labels.
  - **KuaiRand** or similar public multi-task datasets.
  - A synthetic Criteo variant where you *derive* three artificial tasks from the click label and dense features (e.g., `click`, `click AND dense_feature_above_median`, `click AND (another dense feature)`). This is the least realistic but easiest fallback.
- Python 3.10+, PyTorch 2.x, TorchRec.

## Problem statement

Build four multi-task ranking heads on top of a shared backbone (DCN v2 or DLRM), train each, and compare per-task AUC + log-loss against single-task baselines. Identify negative transfer and PLE's response to it.

## Requirements

### Part A — tasks and labels

1. Choose a dataset with **at least 3 tasks**. Document the task definitions, base rates, and sample sizes. Preferred: real multi-task datasets (AliCCP or KuaiRand). Fallback: synthetic tasks on Criteo.
2. If using synthetic tasks on Criteo, pick tasks with intentionally different correlations:
   - Task 1: `click`.
   - Task 2: `click AND (dense_feature_1 > median)` — strongly correlated with task 1.
   - Task 3: `click AND (dense_feature_2 > median)` — correlated differently, controlled negative-transfer variable.
3. Compute pairwise per-sample residual correlations between tasks; report in your analysis.

### Part B — architectures to implement

All four share the same **backbone** (the DCN v2 or DLRM feature-interaction output from exercise 02).

1. **Single-task baselines.** Train `T` separate models (one per task), each with the shared backbone + one task-specific head. These are the upper bound you need to clear.
2. **Shared-bottom.** One shared backbone + `T` task-specific heads. One training run, `T` BCE losses summed with static weights.
3. **MMoE.** The chapter-06 architecture: `E` experts (try `E = 4` and `E = 8`), `T` task-specific gates. Each gate reads the backbone output and routes over all experts. Each task has its own head on the gated expert combination.
4. **PLE.** The chapter-07 architecture: shared experts + per-task specific experts, with 2 CGC layers stacked. `M_t = 2` specific experts per task, `S = 2` – `4` shared experts.

### Part C — training protocol

1. One training run per architecture (plus `T` for single-task baselines).
2. Same training recipe for all: same optimiser, LR, batch size, number of epochs, seed.
3. Loss weights: start with equal weights, then tune for the multi-task runs. Report the final weights.
4. Save training logs and per-task metric curves.

### Part D — evaluation and diagnostics

1. Produce a per-task AUC + log-loss table:

| Task | Single-task baseline | Shared-bottom | MMoE (E=4) | MMoE (E=8) | PLE |
|---|---|---|---|---|---|
| Task 1 | | | | | |
| Task 2 | | | | | |
| Task 3 | | | | | |

2. Compute **per-task Δ-AUC vs single-task baseline** for each multi-task architecture. Negative deltas are negative transfer.
3. For MMoE, log and plot **gate entropy per task** over training. For PLE, log the shared vs specific expert utilisation.
4. Compute the pairwise **task-correlation metric**: cosine similarity between the gates `g_t` of two tasks for MMoE. Report the correlations for each task pair.

### Part E — analysis (one page)

Answer, with evidence:

1. **Is negative transfer observed?** On which tasks does shared-bottom regress below single-task? By how much?
2. **Does MMoE help?** On the tasks where shared-bottom regressed, does MMoE close the gap?
3. **Does PLE help where MMoE doesn't?** Identify a task (if any) where PLE beats MMoE and shared-bottom regresses below single-task. If none exists, note that — PLE's benefit is regime-dependent.
4. **Is the gate-collapse pattern observed?** If MMoE's gate-cosine-similarity across tasks is > 0.9 on your task set, MMoE has effectively collapsed to shared-bottom.

### Part F — deliverables

1. `model_shared_bottom.py`, `model_mmoe.py`, `model_ple.py` — one file per architecture.
2. `train_multitask.py` — trains all variants under the same recipe.
3. `results.md` — per-task metric tables, gate-utilisation plots, pairwise gate cosines, and the one-page analysis.
4. Per-task plots (AUC over training, gate entropy over training).
5. A `README.md`.

## Starter guidance

- **Measure the single-task baselines first.** Without them you cannot diagnose negative transfer — the whole point of the exercise.
- **Report Δ-AUC, not absolute AUC.** Three tasks with different base rates have very different absolute AUCs; deltas against the single-task baseline are the fair comparison.
- **Scale the loss weights to balance magnitudes.** A rare task (base rate 1 %) contributes less raw loss than a common one (base rate 10 %); without rescaling, the common task dominates.
- **Expect PLE not to dominate every time.** On strongly-correlated task sets, shared-bottom and MMoE are fine; PLE's marginal benefit shows up under weak correlation (which is the whole chapter-07 motivation). If your tasks are strongly correlated, note that explicitly.
- **Diagnose gate collapse.** The analysis is incomplete without the gate-cosine-similarity numbers. If MMoE's gates cosine ≥ 0.95, MMoE effectively ran as shared-bottom; this is a known and expected failure mode worth reporting.

## Acceptance criteria

- All four architectures (single-task, shared-bottom, MMoE with 2 `E` settings, PLE) train to completion.
- Per-task AUC table is complete with Δ-AUC vs single-task baseline.
- At least one task has Δ-AUC analysed: did MMoE help, did PLE help further, both or neither?
- Gate entropy and pairwise gate cosine are reported for MMoE.
- Shared vs specific expert utilisation is reported for PLE.
- The analysis explicitly addresses the four analysis questions in Part E.
- Reproducibility: the training is deterministic under the pinned seed; re-running produces the same AUC within ε = 0.002 per task.

## Stretch goals

- Add **uncertainty weighting** (Kendall et al. 2018) and compare against hand-tuned static weights.
- Add **GradNorm** (Chen et al. 2018) to the multi-task loss and compare.
- Use **4 or more tasks** and measure how MMoE and PLE scale (gate-collapse frequency vs number of tasks).
- Run on a **real multi-task dataset** (AliCCP or KuaiRand) if you haven't, and compare the ranking of architectures to your synthetic / Criteo-derived results. Is PLE's advantage larger on real data? (It usually is.)
- Measure **per-task serving latency** and verify the multi-task heads don't materially regress p99 compared to single-task.
