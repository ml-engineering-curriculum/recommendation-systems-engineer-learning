# Embedding Tables at Scale — TorchRec Sharding and FBGEMM

## Motivation

Chapters 02–08 built the ranker's *logic* — architectures, interaction primitives, multi-task heads. This chapter and chapter 10 build the ranker's *infrastructure* — the embedding-table storage and lookup system that is the single largest engineering investment in a production deep ranker.

Three facts frame the chapter:

1. **Embedding tables dominate memory.** A production recsys has 10 – 10,000 sparse features. Vocabulary sizes range from 10³ (categories, locales) to 10⁹ (user and item ids, cross-ids). At 128-dim FP32 embeddings, a single 10⁹-row table costs 512 GB. A ranker with 20 such tables cannot fit in any single GPU's HBM, or even any single host's RAM. Sharding is not optional.
2. **Embedding lookups dominate compute (in training).** Each training step reads millions of rows from the embedding tables in an all-to-all gather. On modern GPUs, the embedding-lookup kernel is **memory-bandwidth-bound** — its throughput is set by HBM bandwidth, not FLOPs. Dense MLPs are a rounding error by comparison.
3. **TorchRec and FBGEMM are the open-source centre-of-mass.** PyTorch's `pytorch/torchrec` library implements sharded embedding bags, and Meta's `pytorch/FBGEMM` provides the fused CUDA kernels. HuggingFace, Meta, Pinterest, and TikTok build on this stack. NVIDIA's HugeCTR (chapter 10) is the GPU-vendor comparator.

This chapter builds the sharding vocabulary (table-wise, row-wise, column-wise, data-parallel, table-wise-row-wise), the FBGEMM-GPU kernels that make it fast, and the TorchRec planner that picks a plan automatically.

## Why a single GPU is not enough

Consider the Criteo-1TB DLRM baseline (chapter 02):

- 26 sparse features. Vocab sizes from `~10^4` (categories) to `~10^8` (near-user-id cardinality) after hashing. The MLPerf reference uses `2^20` = 1 M rows per feature for small ones, `2^26` ≈ 67 M for the largest.
- 128-dim embeddings at FP32: 512 bytes per row.
- Largest table: 67 M × 512 bytes ≈ 34 GB.
- All 26 tables: ~100 GB.

Even on an A100-80GB, you cannot fit 100 GB of embeddings alongside the model's activations and gradients. For a real Meta-scale ranker — thousands of features, user-id-scale vocabs — the embeddings are in the 1 – 100 TB range. The engineering problem is: *how do you partition these tables across tens of GPUs and keep training fast?*

TorchRec's answer: **model parallelism on the embedding tables, data parallelism on the dense MLPs, and a careful all-to-all between the two**.

## The TorchRec execution model

A TorchRec training step on `R` ranks (GPUs) proceeds in five stages:

```
1. Input distribution (dispatch)
   Each rank has a mini-batch slice. Sparse features are keyed by their global id;
   each rank sends each sparse lookup to the rank that owns the table shard.

2. Embedding lookup (per-rank, local)
   Each rank reads from its local table shards — rows for the ids routed to it.

3. Embedding all-to-all (collect)
   The looked-up vectors are gathered back to the owning rank (by sample) so that
   each rank has, for its own mini-batch slice, the embeddings for every sparse
   feature.

4. Dense forward + backward (data-parallel)
   The dense MLPs and interaction layers run data-parallel. Each rank has the
   complete input (local dense + fetched sparse embeddings) for its samples.

5. Sparse all-to-all + local update (scatter + optimiser)
   Sparse gradients are routed back to the owning rank for each table shard;
   the owning rank applies the embedding-table optimiser step locally.
```

The two all-to-all steps are the dominant bandwidth cost. Interconnect topology (NVLink, NVSwitch, InfiniBand) determines whether the step is HBM-bound or network-bound.

## The five sharding strategies

TorchRec's planner picks between five sharding strategies per table. Each has a different communication cost profile.

### Table-wise (TW)

The whole table lives on one rank. Lookups for that table go to that rank; gradients come back to that rank.

- **Pros.** Simplest. No intra-table all-to-all. Good when a table fits on one GPU.
- **Cons.** Does not scale beyond a single rank's HBM. Load-imbalanced if different tables have very different compute costs.
- **When.** For small-to-medium tables (≤ a few GB).

### Row-wise (RW)

The table is partitioned by rows across ranks. Rank `r` owns rows `[r × N/R, (r+1) × N/R)`. A lookup for id `x` goes to rank `floor(x × R / N)` (when ids are hashed uniformly).

- **Pros.** Scales to any number of rows. Each rank stores only `N/R` rows.
- **Cons.** Lookups are *scattered* across ranks for each sample's sparse feature. All-to-all required for both the forward (gather embeddings) and backward (scatter gradients).
- **When.** For very large tables that don't fit on one GPU.

### Column-wise (CW)

The table is partitioned by *columns* (embedding dimensions). Rank `r` owns dims `[r × d/R, (r+1) × d/R)`. A lookup fetches the same rows from every rank and concatenates the dims.

- **Pros.** Each rank handles the full row space; low all-to-all for the forward since each rank independently fetches. Useful when `d` is very large (e.g., 1024).
- **Cons.** `d` is usually small (32–256); CW doesn't help much at small `d`. Also adds a concatenation step.
- **When.** When `d` is unusually large or when combined with other strategies as a hybrid.

### Data-parallel (DP)

The whole table is replicated across every rank. Each rank has a full copy and performs local lookups; gradients are all-reduced after the backward pass.

- **Pros.** Zero all-to-all. Simplest and fastest at small scale.
- **Cons.** Costs `R × table-size` HBM in total (the whole table on every rank). Only feasible for very small tables.
- **When.** For tables < 1 GB that are frequently accessed.

### Table-wise-row-wise (TWRW)

A hybrid: each table is placed table-wise on a *subset* of ranks, then row-wise within that subset. This decouples the per-table sharding degree from the whole-cluster size.

- **Pros.** Balances load across tables (spread them across the cluster) without over-partitioning any single table.
- **Cons.** More complex planner decisions; slightly higher communication overhead.
- **When.** Multi-node clusters with many heterogeneous tables.

TorchRec's `EmbeddingShardingPlanner` can also mix strategies across tables in one model: one table TW, another RW, another TWRW. The planner picks based on (table size, access pattern, available HBM).

## The TorchRec reference recipe

A single-rank TorchRec DLRM boils down to:

```python
import torch
import torchrec
from torchrec.models.dlrm import DLRM
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.distributed.model_parallel import DistributedModelParallel
from torchrec.distributed.planner import EmbeddingShardingPlanner

# 1. Describe the embedding tables
eb_configs = [
    EmbeddingBagConfig(
        name=f"table_{k}",
        embedding_dim=128,
        num_embeddings=vocab_size,
        feature_names=[f"cat_{k}"],
    )
    for k, vocab_size in enumerate(sparse_vocab_sizes)
]

# 2. Build the collection (on meta device — no memory allocated)
ebc = EmbeddingBagCollection(tables=eb_configs, device=torch.device("meta"))

# 3. Build the DLRM
model = DLRM(
    embedding_bag_collection=ebc,
    dense_in_features=13,
    dense_arch_layer_sizes=[512, 256, 128],
    over_arch_layer_sizes=[1024, 1024, 512, 256, 1],
)

# 4. Let the planner shard it
planner = EmbeddingShardingPlanner(
    topology=torchrec.distributed.types.Topology(
        world_size=world_size,
        compute_device="cuda",
    ),
)
plan = planner.collective_plan(model, [sharder], pg)

# 5. Wrap for distributed model-parallel execution
model = DistributedModelParallel(
    module=model,
    plan=plan,
    sharders=[sharder],
)
```

Three details that make this distinct from vanilla DDP:

- **`device="meta"`**. The embedding tables are instantiated without memory. The planner computes the actual sharding, then TorchRec materialises each shard on its assigned rank. This is how you work with tables that are too large to fit on any single GPU.
- **`DistributedModelParallel`**. This is TorchRec's hybrid that applies model-parallelism on the embedding tables (via the plan) and data-parallelism on the dense parts (via DDP under the hood).
- **`collective_plan`**. The planner uses a cost model that estimates bandwidth, memory, and compute per candidate plan and picks the Pareto-best. The plan is deterministic given the model and topology.

## FBGEMM-GPU — what it buys

FBGEMM (`pytorch/FBGEMM`, specifically `fbgemm-gpu`) is Meta's library of fused CUDA kernels for embedding operations. Three kernels in particular matter for ranker training:

### Table-batched embedding (TBE)

TBE fuses many small embedding tables into one kernel launch. Without TBE, each table's lookup is a separate CUDA kernel — at 20+ tables, kernel-launch overhead dominates for small batches. TBE packs them into one launch with per-table pointer arithmetic internally.

- **Supported ops.** `forward` (embedding lookup + pooling), `backward` (sparse gradient write), `optimiser-step-fused` (apply SGD / AdaGrad / RowwiseAdagrad / Adam directly on the lookup result).
- **Impact.** 5 – 10× speedup on small-table workloads where kernel-launch overhead would otherwise dominate.

### Jagged tensor primitives

Variable-length sparse features (last-N clicks, bag of recently-viewed categories) are naturally jagged — one sample has 3 items in its history, another has 42. FBGEMM's jagged-tensor operations (`jagged_dense_elementwise_mul`, `jagged_to_padded_dense`, etc.) handle these without padding to a dense rectangle.

- **Why it matters.** A padded dense rectangle of (batch × max-length) would be 10 – 100× wasteful for typical history-feature distributions. Jagged primitives keep memory + compute proportional to the actual total length.

### Rowwise quantised lookups

For serving (and increasingly for training checkpoints), embedding rows can be stored in INT8 or INT4 with per-row scale + bias. FBGEMM's `quantize_jagged_tensor` and `dequantize_jagged_tensor` do the compression on the lookup path.

- **Impact.** 4× (INT8) or 8× (INT4) memory compression with modest accuracy loss. Commonly used for serving-time tables where the full-precision training checkpoint is too large.

### Optimiser-fused embedding-bag update

The embedding optimiser (SGD, RowwiseAdagrad) is fused directly into the backward kernel. Instead of writing sparse gradients, then reading them back into a separate optimiser-step kernel, FBGEMM applies the update in one pass.

- **Impact.** Halves the memory bandwidth cost of the embedding backward. Critical because that bandwidth is the training-step bottleneck.

## The embedding-table optimiser question

Chapter 02 flagged that DLRM uses SGD, not Adam, because Adam's `m` and `v` running-average state doubles the parameter memory of the biggest tables. The full taxonomy of embedding-table optimisers:

| Optimiser | Extra state per row | FBGEMM support | Notes |
|---|---|---|---|
| SGD | 0 | Yes | Classical; no state |
| Momentum | `d` floats | Yes | 2× table size — rarely used on large tables |
| Adagrad | `d` floats | Yes | Sum of squared gradients per element |
| **Rowwise Adagrad** | 1 float | Yes | Scalar per row; usual production choice |
| Adam / AdamW | `2d` floats | Yes but 3× size | 3× table size — only for small tables |
| Rowwise Adam | 2 floats | Yes | 2 scalars per row |
| LAMB | 3+ floats | Partial | Large-batch optimiser; meta's MLPerf submissions |

**Rowwise Adagrad** is the usual production choice for large tables: it gets most of the benefit of per-parameter adaptive learning rates with only one float of state per row, which is often a tolerable 25 % increase in table size. For small tables, Adam or AdamW is fine.

## Communication topology and all-to-all cost

The embedding all-to-all is where interconnect topology bites. Rough rules:

- **Within a node (NVLink / NVSwitch).** 600 GB/s bidirectional between GPUs on an A100 / H100 node. All-to-all between 8 GPUs completes in microseconds per step.
- **Between nodes (InfiniBand).** 200 – 400 Gb/s per NIC. All-to-all between racks is 10 – 100× slower than intra-node. A good plan keeps as much table-wise sharding as possible *within* a node and uses row-wise only when forced across nodes.
- **Collective libraries.** NCCL (NVIDIA) handles the primitives; TorchRec uses NCCL under the hood. The `all_to_all_single` op is the critical primitive; NCCL fuses contiguous messages into fewer large transfers.

A production diagnostic: measure the per-step **communication time** vs **compute time**. If communication > compute, revisit the sharding plan.

## Checkpointing a sharded ranker

A production-grade requirement: the ranker must checkpoint and restore across cluster-size changes (e.g., 16 → 32 GPUs). TorchRec provides two mechanisms:

- **Rank-local checkpoint files.** Each rank saves its shard to a file; on restore, the rank reads its shard. Fast to write but cluster-size-specific: you cannot restore a 16-rank checkpoint onto a 32-rank cluster directly.
- **Resharded checkpoints.** A separate tool reshards from the saved layout to the target layout at restore time. Slower (requires cross-rank data movement) but portable.

Checkpointing on large recsys is non-trivial: a 10 TB table state is slow to serialise. The production pattern is incremental checkpointing (only dirty rows since the last snapshot) plus periodic full snapshots.

## Common failure modes

- **Hot-rank bottleneck.** One table's row distribution is extremely non-uniform (power-law), so after row-wise sharding one rank owns 50 % of the lookups. Fix: hash-remix the ids before sharding, or use a specialised load-balancer that places hot rows on dedicated ranks.
- **All-to-all serialisation.** If sparse features are many but each small, kernel-launch overhead per feature can dominate. Fix: TBE (table-batched embedding) in FBGEMM.
- **Inconsistent vocab across ranks.** The planner assumes each table's vocab size is known and consistent. Dynamic vocabularies (rows added during training) break this and are chapter 10's subject.
- **Mixed-precision gradient mismatch.** Embedding gradients in FP16 can underflow for rows with small updates. Fix: embedding optimiser runs in FP32 (even when the dense MLPs are FP16); FBGEMM supports mixed-precision explicitly.
- **Cross-node bandwidth throttle.** A plan that places many hot tables across nodes burns IB bandwidth. Fix: planner cost model should know the topology; if it doesn't, pin manually.

## What this chapter has not covered

- **Collisionless / dynamic-vocabulary tables.** The TorchRec planner assumes fixed, pre-known vocab sizes. Rows are allocated up front, usually via hashing. Chapter 10 covers the alternative — ByteDance Monolith's dynamic allocation and NVIDIA HugeCTR's Hierarchical Parameter Server — for when hashing is too lossy.
- **Serving-time embedding storage.** Training uses sharded in-memory tables; serving uses a different stack (on-device cache + remote parameter server). mod-111 serving territory.
- **The training-pipeline-engineer peer.** Scale-out of the data pipeline, fault tolerance, elastic training — chapter 12.
- **The ai-infra-performance peer.** Deep kernel optimisation for embedding ops, fused layer kernels, memory layouts — chapter 12.

## Summary

- Production rankers' embedding tables dominate memory (10 – 100 GB on a small deployment, 1 – 100 TB on large ones) and dominate training compute (embedding lookups are HBM-bandwidth-bound).
- **TorchRec** is PyTorch's embedding-sharding library: it supports five strategies (table-wise, row-wise, column-wise, data-parallel, table-wise-row-wise) and a planner that picks per table.
- The training step has two all-to-all phases (dispatch sparse lookups to the owning rank; return results back to the owning rank), which are the main communication cost; intra-node interconnect (NVLink) is 10 – 100× faster than cross-node (IB).
- **FBGEMM-GPU** provides fused kernels: table-batched embedding (TBE), jagged-tensor ops, rowwise quantisation, and fused embedding-bag + optimiser updates. These are the kernels TorchRec dispatches.
- **Rowwise Adagrad** is the production-standard embedding optimiser: scalar-per-row adaptive learning rate, 25 % memory overhead, available in FBGEMM.
- Common failure modes: hot-rank imbalance from power-law vocabularies; kernel-launch overhead on many small tables (fix: TBE); cross-node bandwidth throttles; dynamic vocabularies the planner can't handle (chapter 10).

Chapter 10 handles the next axis: **collisionless embedding tables** (Monolith) and **hierarchical parameter servers** (HugeCTR HPS) for the dynamic-vocabulary regime where a fixed hashed table under-serves the long tail.
