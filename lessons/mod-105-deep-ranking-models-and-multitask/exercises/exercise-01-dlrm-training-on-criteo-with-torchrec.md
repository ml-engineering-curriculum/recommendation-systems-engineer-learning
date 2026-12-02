# exercise-01: DLRM Training on Criteo with TorchRec

**Estimated effort:** 3 hours

## Objective

Train the baseline DLRM from chapter 02 on the Criteo dataset using **TorchRec** for embedding-table sharding and **FBGEMM-GPU** for fused embedding-bag kernels. The output is a working training pipeline, a trained DLRM model, and a benchmark report comparing AUC + log-loss against the MLPerf DLRM-v1 reference recipe.

The emphasis is on the *recipe*: correct TorchRec sharding, FBGEMM TBE enabled, SGD + Rowwise-Adagrad split optimisers, polynomial-decay learning-rate schedule, mixed precision. Not on beating the state-of-the-art AUC.

This exercise is the **baseline** that exercises 02 – 06 extend.

## Prerequisites

- Chapters 01 and 02 of this module (ranking contract, DLRM architecture, Criteo benchmark, TorchRec reference recipe).
- Chapter 09 of this module (TorchRec sharding, FBGEMM kernels) — the infra you will use.
- Python 3.10+, PyTorch 2.x, TorchRec, FBGEMM-GPU installed from a working wheel (CUDA-matching).
- One of: **Criteo Terabyte Click Logs** (~1 TB, the MLPerf reference), **Criteo Kaggle Display Advertising Challenge** (~11 GB, 7 days — the standard tractable subset), or Criteo 1 % sample (for CPU-only development).
- At least 1 GPU (any modern CUDA-capable card) with ≥ 16 GB HBM. 2–4 GPUs preferred so you exercise sharding across ranks.
- ≥ 32 GB CPU RAM for data loading and the host-side table copy.

## Problem statement

Build and train a DLRM model on Criteo with TorchRec. Report AUC and log-loss on a held-out split, plus a short perf note on steps/second, embedding-lookup fraction of the step time, and sharding plan. Do *not* add explicit-interaction variants (DCN v2, DeepFM, xDeepFM) or multi-task heads — those are exercises 02 – 05.

## Requirements

### Part A — data preparation

1. Download the Criteo Kaggle dataset (recommended; full Terabyte if you have budget). Expected format: 1 label (click), 13 dense features (I1 – I13), 26 sparse features (C1 – C26).
2. Build a preprocessing pipeline:
   - Dense features: `log(x + 1)` clipped; impute missing with a sentinel; optional per-feature standardisation.
   - Sparse features: convert hashed categorical strings to int64 ids using a stable hash (e.g., `hashlib.md5` or `xxhash`), modulo a per-feature vocab size `2^k` for `k ∈ [15, 26]` (reproduce the MLPerf choice: `2^26` on the largest feature, `2^20` on medium, smaller on small).
3. Chronological split: 80 % train, 10 % validation, 10 % test, respecting the daily file ordering.
4. Persist the processed data as Parquet / Arrow for fast loading (or stream directly from the raw files if memory permits).
5. Build a `torchrec.datasets.criteo` style `DataLoader` that yields `(dense_features, sparse_features, label)` batches.

### Part B — model + sharding

1. Use `torchrec.models.dlrm.DLRM` (the reference implementation) or re-implement using `EmbeddingBagCollection` + MLPs.
2. Configure the embedding bag collection with one `EmbeddingBagConfig` per sparse feature, using the per-feature vocab sizes from Part A, and a uniform embedding dim of **128**.
3. Configure the MLP shapes per the MLPerf reference:
   - Bottom MLP: `[13, 512, 256, 128]`.
   - Top MLP: `[D_interaction + 128, 1024, 1024, 512, 256, 1]`, where `D_interaction = 27 * 26 / 2 = 351` for Criteo (27 vectors = 1 dense + 26 sparse, choose 2).
4. Wrap the model in `DistributedModelParallel` with an `EmbeddingShardingPlanner`. Let the planner pick the sharding strategy; print the plan so you know which tables are TW / RW / DP.

### Part C — training recipe

1. Split optimiser:
   - Dense MLPs: SGD with momentum (or Adam — document your choice).
   - Embedding tables: `RowwiseAdagrad` via FBGEMM-GPU's fused embedding-bag-with-optimiser (TBE). Use `EmbeddingBagCollection` with `fused=True` or equivalent.
2. Mixed precision: FP16 / BF16 for MLPs, FP32 for embeddings. Use `torch.cuda.amp.autocast` on the dense forward.
3. Learning rate schedule: linear warmup to peak LR, then polynomial decay. Peak LR 24.0 (MLPerf reference; may need scaling with batch size).
4. Batch size: 2048 – 32768 per rank; larger if memory allows.
5. Loss: BCE on the single CTR target.
6. Train for enough epochs that validation AUC plateaus (~1 – 3 epochs on Criteo Kaggle).

### Part D — evaluation and perf

1. Evaluate on the test split and report:
   - **AUC** (sklearn `roc_auc_score`).
   - **Log-loss** (`log_loss` from sklearn).
   - Validation AUC curve over epochs (plot).
2. Profile one training step with `torch.profiler` and report:
   - Fraction of step time in **embedding-bag forward**.
   - Fraction of step time in **all-to-all**.
   - Fraction in **dense MLP forward / backward**.
   - Throughput in **samples/second per rank**.
3. Print the chosen sharding plan from the planner and reason briefly about why each table landed where it did.

### Part E — deliverables

1. `data.py`, `model.py`, `train.py`, `eval.py`, `profile.py` in the exercise directory.
2. A `results.md` reporting:
   - AUC, log-loss, training time, steps/s.
   - The chosen sharding plan (table name, strategy, assigned rank).
   - The profiler breakdown.
   - Hyperparameters pinned.
3. A `README.md` describing reproduction (`python train.py --config dlrm-criteo-kaggle.yaml`).
4. Trained model checkpoint (TorchRec sharded; include the resharded single-file version if feasible).

## Starter guidance

- **Use the TorchRec reference first.** `torchrec/github/examples/dlrm` has a working Criteo pipeline. Start from that; don't rebuild from scratch.
- **Verify FBGEMM TBE is enabled.** Print the embedding-bag module's class name — it should be `BatchedFusedEmbeddingBag` or similar; if it's plain `EmbeddingBag`, the fused kernel isn't in play and your embedding path will be 5 – 10× slower than target.
- **Pin a seed** for reproducibility. The sharding plan can vary slightly between runs if the planner is stochastic; pin the planner seed too.
- **Start on a smaller subset.** Criteo Kaggle's 7 days is already large; start with 1 day to iterate on the training loop before you commit to a full run.
- **Monitor embedding gradient norms.** Rare ids receive tiny gradients; a drop to zero across many rows means something is wrong (e.g., the optimiser state is not being updated or the gradients are being clipped).
- **Don't invent a new recipe.** The reference hyperparameters are the baseline. Tuning them is interesting but not the point of this exercise.

## Acceptance criteria

- All five deliverables shipped under the exercise directory.
- `AUC ≥ 0.790` on Criteo Kaggle test (MLPerf-v1-style, with the standard preprocessing). For Criteo Terabyte, target `AUC ≥ 0.8020`. (These are rough baselines; a stricter run with better hyperparameter tuning can hit the MLPerf target `AUC = 0.8025`.)
- Sharding plan printed and explained: at least one table is table-wise, one is row-wise or data-parallel, with a one-line rationale per choice.
- FBGEMM TBE verifiably in use: the profiler shows the fused embedding-bag kernel name, not an unfused sequence.
- Profiler breakdown reported: embedding-bag forward, all-to-all, dense forward/backward each as a percentage of step time. The embedding-bag + all-to-all should together dominate (typically 50 – 80 % of step time on a correctly-fused stack).
- The sharded checkpoint is restoreable: a short `restore.py` script that loads the checkpoint and reproduces the reported AUC within ε = 0.001.

## Stretch goals

- Replace the pairwise-dot interaction with a **DCN v2 cross-network** (chapter 05). This is a preview of exercise 02; report the AUC + log-loss delta.
- Try the **MLPerf DLRM-dcnv2** recipe target (AUC ≥ 0.80275) if you have the compute.
- Run the model across **2 nodes** and report the plan difference (TWRW should appear). Measure cross-node all-to-all cost and compare to intra-node.
- Add **INT8 serving-side** embedding quantisation via FBGEMM (`quantize_jagged_tensor`) and report the AUC delta.
- Add a basic **training-manifest** (model spec, hyperparameters, feature versions, data hashes) as chapter 06 of mod-103 recommends — this will plug into exercise 06.
- Compare against a **plain PyTorch** (no TorchRec, no FBGEMM) implementation and measure the throughput gap. Expect the FBGEMM path to be 3 – 10× faster.
