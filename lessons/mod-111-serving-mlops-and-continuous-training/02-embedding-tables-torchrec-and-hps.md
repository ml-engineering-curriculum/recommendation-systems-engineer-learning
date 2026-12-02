# Embedding Tables: TorchRec Sharding, HugeCTR HPS, and Warm-Start Reload

## Motivation

In a production DLRM-family ranker, the dense MLP is often only a few million parameters; the *sparse* side — the embedding tables for user IDs, item IDs, category trees, context tokens, cross features — routinely runs **hundreds of billions of parameters** and **tens of terabytes** of state. Meta's TorchRec paper (Ivchenko et al. 2022) and the ByteDance Monolith paper (Liu et al. 2022) both open with this mismatch: the model's compute cost is dense, but its *memory* cost, *data-movement* cost, and *parameter-management* cost are sparse.

The engineering question is: how do you fit tables that don't fit on one GPU — don't fit on one host, don't fit on one rack — behind a ranker whose latency budget is 15 ms?

Three answers combine:

- **Sharding the tables themselves across workers.** TorchRec is the canonical PyTorch solution; TensorFlow's `tf.distribute.experimental.ParameterServer` and the SOK (SparseOperationsKit) library play similar roles for TF.
- **A hierarchical parameter server** (RAM → host-local SSD → distributed KV store → cold shard storage) so that *serving* can serve hot keys at GPU speeds without holding the whole table resident. NVIDIA Merlin HPS is the reference implementation.
- **Warm-start reload** so that a new model version inherits the prior version's embeddings instead of re-learning them from cold — turning a multi-hour re-convergence into a minute-long swap.

This chapter walks each in enough depth to let an engineer author the "how do we hold the embeddings in serving?" section of the stack standard.

## Why embedding tables are different from dense weights

Dense weights have three properties that sparse embedding tables do not:

- **They fit on a GPU.** A 1 B-parameter dense model is ~4 GB at fp32 — large but tractable. A 1 B-row embedding table at 64 dims and fp32 is 256 GB; a 100 B-row table is 25 TB.
- **Every forward pass touches every weight.** A dense matmul loads the entire weight tile into shared memory. An embedding lookup touches **one row per feature per example**: a sparsity ratio in the millions-to-one.
- **Updates are uniform.** Dense gradients update every weight every step. Embedding gradients update only the rows that appeared in the batch — the `user_id` of the 1 024 users in the batch, not all 500 M users.

Those three differences drive four optimisations that dense models do not need:

- **Row-wise sharding** across workers (sparse data-parallel is wasteful; data-parallel replicates the table; model-parallel on rows does not).
- **Fused gather kernels** so the lookup → pooling → interaction path is one kernel instead of many (this is where chapter 08's handoff to `ai-infra-performance-learning` lives — the fused kernels are their depth).
- **Sparse optimisers** (sparse Adam / Adagrad / rowwise-Adagrad) that only update the touched rows and store moments only for touched rows.
- **Caches** — host RAM caches of GPU-resident hot rows; distributed caches of host-RAM-resident hot rows; cold rows served from storage.

TorchRec is PyTorch's library that bundles the first three; HPS is NVIDIA Merlin's library that bundles the fourth at serving time.

## TorchRec: sharding the tables for training (and for serving)

TorchRec's design primitive is an **`EmbeddingBagCollection`** (or `EmbeddingCollection` for non-pooled) whose constituent tables are each tagged with a sharding plan. TorchRec's `EmbeddingShardingPlanner` ingests the per-table size, the per-table access frequency, and the hardware topology, and emits a plan that assigns each table to one of a small set of sharding strategies:

| Strategy | What it does | When to pick it |
|---|---|---|
| **TableWise** | one table lives on one rank | small tables, frequency-insensitive |
| **RowWise** | the table is partitioned across ranks by row index; a lookup goes to `rank = hash(row) % world_size` | large tables, lookups are small per-batch |
| **ColumnWise** | the table is partitioned by embedding *dimension* | wide-embedding tables where row partitioning causes communication imbalance |
| **TableRowWise** | combines: multiple tables live on each rank, sharded internally by row | medium-sized tables, balanced lookups |
| **DataParallel** | the table is replicated on every rank | small tables whose replication is cheaper than the all-to-all it would otherwise require |

The planner's job is a bin-packing problem — fit N tables across K ranks respecting (a) per-rank memory, (b) per-rank bandwidth, (c) per-table hot-row concentration. The TorchRec paper (OSDI 2022) describes the planner and the collectives it generates.

### The communication primitive — all-to-all

Row-wise sharding converts an embedding lookup into:

1. Per rank, determine which rows my local inputs need. For a batch of 1 024 examples × 8 sparse features, each rank owns ~1024 / world_size of each feature's rows (uniform hash).
2. **All-to-all**: exchange the row-request indices across ranks.
3. Local gather: each rank gathers its slice of each feature's rows.
4. **All-to-all**: exchange the gathered embeddings back so each rank has every example's embeddings for its slice of the batch.

This is the dominant cost of training a DLRM at scale — not GPU FLOPs, not optimiser state, but the two all-to-all exchanges per step. Which is why NVLink / NVSwitch (300+ GB/s intra-node) and InfiniBand / RoCE (400 Gb/s per NIC, inter-node) are the enabling hardware; and why TorchRec's planner tries to put the biggest-communication tables on nodes with the fattest interconnect.

### A sketched TorchRec training setup

```python
import torch
from torchrec import EmbeddingBagCollection, EmbeddingBagConfig, KeyedJaggedTensor
from torchrec.distributed import DistributedModelParallel
from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
from torchrec.distributed.planner.types import ParameterConstraints

tables = [
    EmbeddingBagConfig(name="user_id",    embedding_dim=64, num_embeddings=1_000_000_000, feature_names=["user_id"]),
    EmbeddingBagConfig(name="item_id",    embedding_dim=64, num_embeddings=100_000_000,   feature_names=["item_id"]),
    EmbeddingBagConfig(name="category",   embedding_dim=16, num_embeddings=10_000,        feature_names=["category"]),
    # ... more tables
]
ebc = EmbeddingBagCollection(tables=tables, device=torch.device("meta"))

topology = Topology(world_size=torch.distributed.get_world_size(), compute_device="cuda")
planner  = EmbeddingShardingPlanner(topology=topology)
plan     = planner.collective_plan(module=ebc, sharders=[...], pg=torch.distributed.group.WORLD)

model_sharded = DistributedModelParallel(ebc, plan=plan, device=torch.device("cuda"))
```

The `collective_plan` call is where every rank exchanges its view of the topology with every other rank and converges on a single plan — avoiding the "each rank has its own plan" bug class.

### Fused gather + pooling: `EmbeddingBag` vs `Embedding`

TorchRec distinguishes **pooled** embeddings (mean / sum across a sequence of rows per example — the embedding_bag semantics) from **sequence** embeddings (one row per step). Pooled uses `KeyedJaggedTensor` (a jagged-ragged layout that avoids padding); sequence uses `KeyedTensor`. The jagged layout is the right one for most sparse categorical features — padding a 95th-percentile-length sequence wastes memory and compute on every example.

The resulting kernel — `fbgemm_gpu`'s `batched_embedding_bag` — does gather → pool in one pass. The `ai-infra-performance-learning` peer owns this kernel's depth (the thread-per-row vs warp-per-row vs block-per-feature trade-offs); this track treats it as a reference.

### Sharding the serving model

TorchRec's sharding plan at serving time is not the training plan. At serving:

- World size is typically *smaller* than at training (fewer replicas, each with more rows).
- Lookup is bursty, not steady — the batch is 1 request × ~1 000 candidates, not 1 024 examples.
- The all-to-all is often skipped — one rank holds everything, or the sharded tables live behind a dedicated embedding-serving tier (HPS).

The standard pattern: **train sharded; serve from HPS.** The checkpoint from training is converted into HPS's format (see below); the serving ranker becomes a pure-dense model that queries HPS for embeddings.

## NVIDIA Merlin HugeCTR HPS: the hierarchical parameter server

HPS is a serving-time parameter server for embedding tables. Its central idea: embeddings follow a power-law access distribution; only a tiny fraction are *hot*; so instead of holding every row in GPU HBM, hold:

- **Top-N hottest rows in GPU HBM** — gathered at GPU speeds.
- **Next-N warm rows in host RAM** — fetched over PCIe when missed on HBM.
- **Cold rows in a distributed KV store** (Redis Cluster, Oracle Database, Hadoop Distributed File System via a HDFS adapter) — fetched over the network when missed on host RAM.

NVIDIA's HPS documentation names the three levels explicitly (GPU embedding cache → CPU memory cache → persistent volatile DB). The eviction policy is LFU-with-size; the refresh policy supports on-missing-fetch and periodic background prefetch.

The engineering trade:

| Row set | Latency | Capacity | Cost |
|---|---|---|---|
| GPU HBM cache | ~µs | 10s of GB per GPU | HBM $/GB is highest |
| Host RAM cache | ~10 µs | ~TB per host | DRAM $/GB is medium |
| Distributed KV | ~1 ms | ~100 TB cluster | NVMe / SSD $/GB is lowest |

For a 15 ms ranker budget with 3 ms allotted to embedding lookup (chapter 01), the cache hierarchy's steady-state latency is dominated by the HBM hit rate. If the HBM cache hits 95 % of lookups at µs-level and misses 5 % at ms-level, average lookup latency is ~50 µs — comfortably inside budget. If HBM hits only 70 %, average latency is ~300 µs — tolerable; if HBM hits 50 %, average latency is ~500 µs and the tail is unacceptable.

### Operational knobs

- **`gpucacheper`** (fraction of HBM given to the cache) — 10–50 % is typical; the rest holds the dense model and activations.
- **Cache capacity per table** — not every table benefits equally; a table where the top-1 M rows account for 90 % of lookups caches well, a uniform-access table does not.
- **Prefetch policy** — on a session start or a cold-user arrival, prefetch the candidate items' rows before the ranker's forward pass so the lookup is a hit.
- **Model loading** — HPS supports *parallel model loading* so a 1 TB table loads across many links; serving replicas come online in minutes, not hours.

### Checkpoint handoff from training

TorchRec writes checkpoints as sharded `.pt` files, one per rank; HPS consumes a different format (HDF5 / Parquet per table, plus a JSON config). The conversion is a batch job at promotion time — read the TorchRec sharded checkpoint, resolve rows to their canonical table-wide indices, write HPS-format tables to object storage, write the HPS config that tells the serving tier which table lives at which URI and which caching knobs apply.

The HPS config is a small JSON manifest; it becomes part of the release artefact alongside the dense-model binary (chapter 04) and the ANN index manifest (chapter 03 and mod-104 chapter 05).

## Warm-start reload: inheriting embeddings across versions

When the ranker is retrained — either a scheduled nightly refresh or a schema / architecture change — the question is: do the new embedding tables start from scratch, or do they inherit from the previous version?

**Cold start** means every embedding is re-initialised. The new model needs ~days of training to re-converge. Online metrics regress for the duration.

**Warm start** means the new model's embedding rows are initialised from the previous model's rows for the same `(table, row)` pair. The dense MLP is retrained from scratch (or warm-started too), but the sparse layer carries over. Training completes in hours instead of days; online metrics stay stable through the switch. Monolith (Liu et al. 2022) documents this as a core discipline for ByteDance's hourly retrain cadence.

### What makes warm-start work

- **Stable row-ID assignment.** The `user_id = 12345` row must mean the same user in `v2` as in `v1`. If the ID-space is remapped (e.g., migrated to a new hashing scheme), warm-start is impossible without an explicit remap table.
- **Compatible embedding dimension.** If `v1` was 64-dim and `v2` is 128-dim, warm-start requires either dimension-padding (zeros in the new slots; `v1` rows retain all their mass) or an explicit linear projection learned during warm-start training.
- **Stable table identity.** Adding a new table in `v2` means the new table starts cold. Removing a table is free. Splitting a table into two is a migration.
- **Checkpoint compatibility.** The training framework must support partial-load: "load these rows from the previous checkpoint; initialise the rest from the current init scheme."

### The warm-reload operational pattern

Warm-start is sometimes a continuous rather than a batch operation. Two rhythms that recur in production:

- **Nightly warm-retrain.** Training starts from yesterday's checkpoint, trains over the new day's data, publishes a new checkpoint. Serving warm-reloads the new sparse tables + new dense model. Downtime is the serving swap, not the training duration.
- **Streaming warm-update.** A continuously-training worker emits new embedding rows as Kafka messages; the serving HPS consumes the stream and overwrites its tables in-place. Dense weights update on a slower cadence. This is Monolith's shape; chapter 05 returns to it in detail.

The serving-side mechanics are the same either way:

```
new tables land in object storage
      │
      ▼
new HPS replica boots, parallel-loads tables
      │
      ▼
warm-up batch of representative requests
      │
      ▼
service-discovery points traffic at new replica
      │
      ▼
old replica drains, releases its tables
```

Chapter 06's canary and rollback pipeline wraps this flip with gates.

## Feature parity — the ranker must see the same embeddings at training as at serving

The mod-103 feature-parity contract applies to *every* feature, but embedding tables are the single largest and riskiest parity surface:

- A row ID that is hashed at training (bucketing a sparse-ID space into a fixed row count) must be hashed the same way at serving. A one-byte difference in the hashing scheme corrupts every lookup silently.
- An OOV / unknown-ID bucket must be reserved and used consistently. A system that uses "row 0 = OOV" at training but "row 0 = first real user" at serving will mis-recommend for every new user.
- An ID that was a Python int at training (CPython is 64-bit) must survive serialisation into whatever the serving ID type is. A 64-bit ID truncated to 32-bit silently rehashes 4 B IDs into 4 B rows that collide 2³² ways.

Parity tests (mod-103 chapter 06) must cover the embedding lookup end-to-end: given the raw serving request, assert that the row index computed at serving equals the row index that training would compute. This is a cheap test that catches extremely expensive bugs.

## What to NOT do

- **Do not data-parallel a 100 GB table.** You will OOM the workers and waste one copy of the table per rank.
- **Do not hold the full table in GPU HBM at serving.** HBM is for hot rows and for the dense model; the warm / cold tiers are what the HPS exists for.
- **Do not change the row-ID hashing scheme mid-release.** Warm-start breaks silently; serving parity breaks silently; the ranker keeps running at reduced quality.
- **Do not skip the checkpoint-format conversion test.** TorchRec → HPS conversions can round-trip zeros where there used to be learned vectors if a table's name changes; a small end-to-end "load then look up a sample of rows" test on every build catches the entire class.
- **Do not warm-reload without warm-up queries.** A fresh HPS cache misses every lookup; the first requests pay full host-RAM / KV latency. Pre-warm with a replay of recent queries.
- **Do not confuse "warm start" with "reusing the dense model."** The warm-start discipline is about *sparse-table inheritance*; the dense MLP is often reinitialised. Monolith's hot-feature-backfill contract (chapter 05) makes this split explicit.

## Summary

- Embedding tables are the dominant memory cost of a production ranker and the dominant engineering surface of serving.
- **TorchRec** shards the tables across training ranks (TableWise, RowWise, ColumnWise, TableRowWise, DataParallel); the planner decides the plan from topology + per-table stats; the all-to-all collectives dominate training cost.
- **HPS (NVIDIA Merlin)** is the serving-time hierarchical cache: GPU HBM for hot rows, host RAM for warm rows, a distributed KV store for cold rows. The HBM hit rate decides the lookup P99.
- **Warm-start reload** inherits embeddings across versions, avoiding days of re-convergence. It requires stable row-ID hashing, stable table identity, compatible dimensions, and partial-load checkpoint support.
- **Training-serving parity** on the embedding side is the single highest-value test surface — a hashing bug corrupts every lookup silently.
- The sharding, caching, and warm-start decisions are the serving-side section of the stack standard; the training-side section lives with the ranker (mod-105).

Chapter 03 picks up with the second expensive component: the ANN retrieval itself at billion-item scale, and the Vespa / FAISS / ScaNN / HNSW trade-offs that fit it inside the budget line.
