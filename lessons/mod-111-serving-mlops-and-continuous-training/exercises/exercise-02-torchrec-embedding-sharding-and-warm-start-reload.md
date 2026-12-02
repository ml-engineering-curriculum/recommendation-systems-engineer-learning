# exercise-02: TorchRec Embedding Sharding and Warm-Start Reload

**Estimated effort:** 4 hours

## Objective

Build an end-to-end working example of **TorchRec**-sharded embedding tables for a small DLRM-style ranker, then exercise the chapter-02 **warm-start reload** discipline: save the model's embedding state, modify the model (add a feature, change an embedding dim, change the sharding plan) and reload the compatible rows from the previous checkpoint.

The exercise is scaled down — a small catalog that fits on one or two GPUs — so the engineering mechanics are the lesson, not the compute.

## Prerequisites

- Chapter 02 of this module.
- A Linux box with PyTorch ≥ 2.1 and TorchRec installed. GPU optional for a single-rank shard plan, required for multi-rank.
- Familiarity with PyTorch distributed basics (`torch.distributed`, `torchrun`, `DistributedDataParallel`).
- Optional: NVIDIA Merlin HPS installed if you want to attempt the HPS conversion (stretch goal).

## Problem statement

You have a DLRM-shaped ranker with five sparse features:

| Feature | Vocab size | Embedding dim |
|---|---|---|
| `user_id` | 10 M | 64 |
| `item_id` | 5 M | 64 |
| `category` | 10 k | 16 |
| `country` | 250 | 8 |
| `device_type` | 10 | 4 |

Build the sharded embedding collection, train it for a short synthetic epoch, then exercise warm-start reload across two model-version changes.

## Requirements

### Part A — the baseline ranker

1. Define a PyTorch module `Ranker` composed of:
   - A TorchRec `EmbeddingBagCollection` with the five tables above.
   - A dense MLP (3 hidden layers, 256 → 128 → 64 units) that takes the concatenated pooled embeddings plus a small dense-feature vector (10 dims).
   - A single sigmoid output (binary click prediction).
2. Write a synthetic data loader that emits `KeyedJaggedTensor` batches of random (user, item, category, country, device) IDs plus random dense features and Bernoulli labels.
3. Train for 1 000 steps on a single node with 2 GPUs under `torchrun --nproc_per_node=2`. Use `DistributedModelParallel` with a `TableWise` plan picked by `EmbeddingShardingPlanner` from the topology.

### Part B — inspect and change the sharding plan

1. Print the planner's chosen plan. Confirm which table lives on which rank.
2. Force a `RowWise` plan for `user_id` and `item_id` via `ParameterConstraints`. Re-run the planner. Compare the before / after plans — document the communication pattern (TableWise avoids all-to-all; RowWise generates it).
3. Train again for 200 steps; confirm correctness (loss decreases) and that shards are indeed row-wise distributed (print row counts per rank per table).

### Part C — the warm-start reload

1. **Save** the trained model's embedding state via `torchrec.distributed.snapshot` (or the raw `state_dict` split per rank). Document the layout.
2. **Modify** the model. Pick two of the three changes below:
   - Add a sixth sparse table `creator_id` with 1 M rows × 32 dims.
   - Change `item_id` embedding dim from 64 to 128.
   - Change the sharding plan for `user_id` from `RowWise` to `TableRowWise`.
3. **Reload** via a warm-start routine:
   - Rows for unchanged tables are loaded unchanged.
   - Rows for `item_id` (dim 64 → 128) are **loaded into the first 64 dims**; the new 64 dims are zero-initialised.
   - The new table `creator_id` is initialised fresh.
4. Train for 200 more steps; show that the warm-started model converges faster than the same architecture cold-started from scratch.

### Part D — parity check

Write a correctness test that:

- Picks 100 random (feature, row_id) pairs the original model saw.
- Looks up the row via TorchRec's embedding API at the start of warm-start training.
- Asserts the value equals the corresponding value in the original checkpoint (within numerical tolerance).

A silent row-ID hashing mismatch between the old and new model is exactly the failure mode chapter 02 warns about; this test catches it.

### Part E — the write-up

In `WARM_START.md` (2–4 pages):

- Describe the sharding plan before and after the constraint change; include both plans as JSON.
- Describe which rows were preserved in warm-start and which were (zero / fresh) initialised.
- Report training-curve comparison: warm-start vs cold-start, loss vs steps.
- Name the invariants your exercise relied on — stable row-ID hashing, stable table names, dimension-compatible rows — and what would break warm-start if any of them changed.

## Starter guidance

- The TorchRec quickstart notebooks in the `pytorch/torchrec` repo are the right template.
- Keep vocab sizes small (10 M is manageable on two consumer GPUs in fp32; drop to fp16 if HBM is tight).
- For single-GPU hardware, use `--nproc_per_node=1` and a DataParallel + one rank; the sharding plan still works, just with trivial partitioning.
- `KeyedJaggedTensor` is the jagged-batch primitive; practice constructing one by hand once before relying on utilities.
- For Part C's "load first 64 dims," use `torch.nn.functional.pad` on the saved 64-dim tensor to produce a 128-dim tensor before assigning into the new module's embedding weight.

## Acceptance criteria

- Part A trains and loss decreases. The planner's chosen plan is printed and documented.
- Part B demonstrates both `TableWise` and `RowWise` plans; the communication pattern difference is explained.
- Part C shows warm-start reload with the two chosen changes; the warm-start loss curve starts lower than cold-start and converges faster.
- Part D's parity check passes (zero mismatches in the 100 sample rows for preserved tables).
- Part E's `WARM_START.md` explains the invariants and the failure modes.
- The repo is runnable on a fresh checkout with `torchrun ... train.py` and a single `make warm_start` target.

## Stretch goals

- **HPS conversion.** Take the warm-started checkpoint, convert it to NVIDIA Merlin HPS format, serve it from a local HPS instance, and demonstrate a round-trip lookup matches the PyTorch model's lookup.
- **Row-ID remap.** Add a hash-scheme change: the old model hashes `user_id` into 10 M rows via `hash(user_id) % 10_000_000`; the new model expands to 20 M rows. Write an explicit remap table (old_row → new_row) and demonstrate warm-start with the remap applied.
- **Three-rank sharding on CPU.** Run with `--nproc_per_node=3` on CPU (gloo backend) to test the all-to-all path without a GPU. Compare per-step wall-clock against the 2-GPU variant.
- **Sparse optimiser.** Swap `torch.optim.Adam` for a sparse optimiser (`torch.optim.SparseAdam` or `torchrec.optim.RowWiseAdagrad`); demonstrate that only touched rows receive optimiser-state updates and the optimiser-state memory grows with touched rows, not table size.
- **Shadow a real public dataset.** Replace the synthetic data loader with the Criteo 1 TB (or MovieLens-25M) data loader; compare the plan the planner picks against your synthetic baseline.
