# Collisionless Embeddings — Monolith and HugeCTR HPS

## Motivation

Chapter 09 built the TorchRec embedding-table stack on the assumption that each sparse feature has a **fixed, known vocabulary size**. In practice the vocabulary is almost always oversized by hashing — a feature with up to 10⁸ unique ids is hashed into a table of 2²⁶ ≈ 67 M rows, and collisions (multiple ids mapping to the same row) are accepted as the price of a fixed, bounded table.

This chapter is about the two production alternatives:

1. **ByteDance Monolith** (Liu, Rangadurai, He, Malreddy, Gao, Liu, Chen, Lakshminarayanan, Mhaskar, Guo, Alam, Nagaraju, Pandey, *Monolith: Real Time Recommendation System With Collisionless Embedding Table*, arXiv:2209.07663 / DLRS 2022) — a dynamic, grow-on-demand embedding table that avoids hash collisions entirely.
2. **NVIDIA HugeCTR Hierarchical Parameter Server (HPS)** — a tiered memory system (GPU HBM → host RAM → SSD / NVMe) that lets a single server serve an embedding table orders of magnitude larger than fits on HBM, with LRU-cached hot rows.

Both are responses to the same production regime: **billion-user, trillion-feature** tables where fixed-vocabulary hashing loses precision on the long tail and where even sharded HBM storage is cost-prohibitive. A level-40 engineer picks between them (or picks the right combination) based on the training-vs-serving topology, the hardware available, and the collision-tolerance of the application.

This chapter explains the collision problem concretely, builds Monolith's core data structure, builds HPS's tiered-cache architecture, and names the strategy choice.

## The collision problem, concretely

A fixed-size hashed embedding table maps a potentially unbounded id space `|U|` into a bounded table size `N`. For a hash function `h: U → [0, N)`, the expected number of collisions grows roughly as `|U|² / (2N)` (birthday-paradox). Three concrete regimes:

- `|U| < √(2N)`: collisions are rare. The table is effectively a direct-mapped identity. This is the regime for small-vocabulary features (locale, device model).
- `|U| ≈ N`: each row is shared by a few ids on average. Collisions are common. Quality depends on whether colliding ids happen to be *semantically* similar (then sharing the embedding is fine) or dissimilar (then both ids' representations suffer).
- `|U| >> N`: heavy collisions. Each row is a mixture of many ids' gradients. Long-tail ids are drowned out by hot-head ids that map to the same row.

Three symptoms of excessive collisions in practice:

- **Long-tail accuracy drop.** AUC on rare user or item slices regresses despite the overall AUC being fine.
- **Cold-start instability.** A newly-added item with id `x` inherits the embedding of whatever id `h^{-1}(h(x))` was already using the row. Prediction quality is random at first.
- **Hash-function brittleness.** Changing the hash function (e.g. during a library upgrade) scrambles the entire table. All downstream caches, embedding-store snapshots, and serving caches must be rebuilt.

Monolith and HPS solve the first and second symptoms by eliminating the fixed-size assumption. The third symptom is a pipeline-versioning concern that mod-103 chapter 07 covers.

## ByteDance Monolith — the collisionless embedding table

Liu et al. 2022 ship Monolith at TikTok / Douyin. Three claims:

1. **Collisionless.** Each id gets its own embedding row. The table is not hashed into a fixed size; it is an open hash table that grows on demand.
2. **Online learning.** The table supports streaming updates: new ids are added as they arrive, and their embeddings are initialised and trained in-stream. This matches the surface's freshness requirements — a new video on TikTok becomes rankable within seconds.
3. **Real-time.** The training pipeline is tightly coupled to the serving pipeline — the online-training process writes updates back to the serving embedding store with sub-minute latency.

The level-40 engineer should know Monolith's design even if they don't ship Monolith specifically, because it's the architectural template for every dynamic-vocabulary / online-learning deep ranker in 2026.

### The Cuckoo HashMap primitive

Monolith's core data structure is a **concurrent Cuckoo HashMap** (Pagh & Rodler, *Cuckoo Hashing*, Journal of Algorithms 2004). The map stores `id -> embedding vector`; lookups are `O(1)` expected and worst-case bounded.

Why Cuckoo hashing specifically:

- **No chaining.** Open-addressed. Each id has two candidate slots; a collision at one slot pushes the existing occupant to its other slot. Guarantees `O(1)` lookups with no pointer chasing.
- **Concurrent-friendly.** Lookups can happen lock-free; inserts need per-slot locks only. Scales to high lookup rates at inference.
- **Sized-bounded.** The table grows by a power-of-two factor when the load exceeds a threshold.

Monolith extends the vanilla Cuckoo hash in three ways:

- **Per-id auxiliary state.** Alongside the embedding, each entry stores a last-access timestamp and an occurrence count. The paper uses these for the online learning + eviction policy below.
- **Separation of training and serving states.** Training updates write to a shadow copy; the serving map is a lagging, immutable snapshot that is rotated on a cadence.
- **Shard-aware placement.** The whole map is sharded across machines by `id`, so lookups and writes are node-local after routing.

### Feature filtering: why not every id gets an embedding

Collisionless does *not* mean "every id ever observed gets a row forever". That would be unbounded storage. Monolith's filtering policy:

- **ID filtering.** An id is added to the table only after it has been *observed enough times* — e.g., clicked by at least 2 different users. This filters out one-off noise ids (bot traffic, misspellings, scanned-but-abandoned sessions).
- **ID expiration.** An id is evicted from the table if it has not been accessed for a surface-dependent TTL (e.g., 30 days for user ids, 7 days for item ids). Expired embeddings are compressed to disk or dropped entirely.

The filtering and expiration policy together bound the table size at a *dynamic* but *effectively stable* capacity. The capacity is set by the natural timescale of the surface's engagement distribution, not by a fixed hash-table size chosen a year ago.

### Online learning in Monolith

Monolith trains continuously: the production ranker's training job is always running, consuming events from Kafka and producing embedding updates. Two implementation details:

- **Stale-reads tolerated.** Training reads the current (possibly slightly stale) embedding, computes a gradient, and writes it back. Concurrency conflicts are rare because the training rate is bounded by the event rate.
- **Serving refresh cadence.** The serving map is refreshed on a 30-second to 5-minute cadence, depending on the surface's freshness tolerance. Short cadences let new items become rankable faster; long cadences reduce serving-side churn.

A subtle design decision: **sync training and inference are coupled but not identical**. The training process reads the latest embeddings; the inference process reads the snapshot. This decouples write and read QPS requirements — writes can tolerate occasional lock contention; reads cannot.

### Fault tolerance: snapshots and recovery

Monolith checkpoints the table periodically (minutes to hours, surface-dependent) and streams a write-ahead log of every embedding update. On failure recovery, replay the WAL from the latest snapshot. The paper reports snapshot sizes in the TB range and WAL rates in the MB/s range — tractable but demanding storage infrastructure.

A dual implication: Monolith's fault tolerance requires a storage system comparable to a transactional database (at least in the WAL semantics). This is not a small infrastructure add.

## NVIDIA HugeCTR — training architecture

**HugeCTR** (`NVIDIA-Merlin/HugeCTR`) is NVIDIA's open-source deep-ranker library, optimised for GPU training with a focus on the embedding-table bottleneck. For training, HugeCTR shards embeddings across GPUs similarly to TorchRec — the sharding strategies and all-to-all operations have the same shape. HugeCTR's distinguishing feature is its **Hierarchical Parameter Server (HPS)**, which is primarily a serving-time architecture (though it also helps in training when the active-row set exceeds HBM capacity).

HPS is described in NVIDIA's engineering blog posts and in the HugeCTR 4+ documentation. It targets the "my embedding table is 10 TB but my GPU HBM is 80 GB" regime by tiering storage across three memory classes.

## The HugeCTR Hierarchical Parameter Server

### Three tiers

```
Tier 1  GPU HBM           Fast, small    (10 – 100 GB per GPU)
Tier 2  Host RAM          Medium, medium (TB per host)
Tier 3  SSD / NVMe / Redis Slow, large    (10 – 100 TB per host, or distributed)
```

Hot rows live in Tier 1. Warm rows live in Tier 2. Cold rows live in Tier 3. An LRU-cache policy promotes rows upward on access and evicts rows downward when the upper tier is full.

### Lookup path

For a lookup of id `x`:

1. **GPU cache lookup.** Check the GPU-side hash table for `x`. On hit, return the embedding directly.
2. **Host cache lookup.** On miss, check host RAM. On hit, copy the row to the GPU cache (promotion) and return.
3. **Persistent-store lookup.** On miss, read from the SSD / Redis / distributed KV store. Copy to host cache; copy hot rows to GPU cache.

Each tier miss costs latency: GPU hit is ~1 µs; host-RAM hit is ~10 µs; SSD / Redis miss is ~1 ms. The cache hit-ratio curve must stay above 99 % at Tier 1 for the system to meet latency SLOs.

### Backing stores

HPS supports several backing stores for Tier 3:

- **Local RocksDB.** Per-host; for single-host deployments.
- **Redis cluster.** Distributed in-memory; low latency but memory-bounded.
- **HDFS / S3 for cold snapshots.** Not on the hot path; used for restore.

The choice is topology-dependent. Multi-host serving usually uses Redis for warm storage and S3 for cold snapshots.

### Pre-loading and warming

A cold-start (restarting a server) with HPS costs the time to re-fill the caches. HugeCTR supports:

- **Pre-loading from a snapshot.** Load the hot rows into Tier 1/2 at startup from a pre-computed hot-key list.
- **Shadow-warmup.** Route a fraction of real traffic to a shadow instance to populate caches before promoting it to live.

Operational discipline matters: a bad hot-key list can leave the cache cold under real traffic, blowing latency SLOs. The hot-key list is a surface-specific artifact that must be refreshed on a cadence.

## Monolith vs HugeCTR HPS — the strategy choice

The two systems solve overlapping but distinct problems:

| Dimension | Monolith | HugeCTR HPS |
|---|---|---|
| Primary problem | Collisions on the long tail + online learning | Embedding table larger than HBM |
| Hashing | None (collisionless) | Fixed-vocabulary (hashed) by default |
| Dynamic vocab | Yes (grow + evict) | No (fixed size) |
| Online learning | First-class | Add-on (WAL + warm-restart) |
| Tiered storage | Partial (hot/cold eviction) | First-class (three tiers) |
| GPU vs CPU | CPU-centric for tables; GPUs for training | GPU-centric |
| Open source | Partially (research code + some infra) | Yes (`NVIDIA-Merlin/HugeCTR`) |
| Primary user | ByteDance / TikTok | NVIDIA + NVIDIA customers |
| Production maturity | Yes at ByteDance | Yes at multiple NVIDIA customers |

A **level-40 engineer's decision tree** for choosing a strategy on a new ranker:

1. **Will the table ever exceed total GPU HBM at serving?** If no, TorchRec + FBGEMM (chapter 09) with hashed tables is enough. If yes, go to 2.
2. **Is long-tail precision critical?** If AUC on cold-start items or long-tail users is a business-critical metric, you want collisionless. Monolith (or a Monolith-pattern reimplementation) is the choice.
3. **Is online learning required?** TikTok-scale surfaces with sub-minute freshness need Monolith's architecture. Batch-trained surfaces (daily retraining) do not.
4. **Is NVIDIA-stack procurement the constraint?** If the deployment is on NVIDIA hardware with vendor support contracts, HugeCTR HPS is the supported path. It solves the "table larger than HBM" problem *with* hashing but can be extended with dynamic vocabularies.

In 2026, most non-TikTok-scale shops use **TorchRec + hashed tables (chapter 09) + HugeCTR HPS for serving** when the serving-side table doesn't fit in HBM. Monolith remains the reference for the collisionless + online-learning combination, and its patterns show up in reimplementations across the industry (several open-source efforts are variants: `tensorflow/recommenders-addons`, Facebook's `cowclip`, and others).

## A minimum collisionless table in PyTorch

For pedagogical purposes, a non-production-grade collisionless table that embeds Monolith's core idea:

```python
import torch
import torch.nn as nn


class CollisionlessEmbedding(nn.Module):
    """
    A dynamic, grow-on-insert embedding table. Not thread-safe, not sharded,
    not fault-tolerant — this is the shape, not the system.
    """

    def __init__(self, emb_dim, init_capacity=1024, growth_factor=2.0, min_occurrences=2):
        super().__init__()
        self.emb_dim = emb_dim
        self.growth_factor = growth_factor
        self.min_occurrences = min_occurrences
        # id -> row index
        self.id_to_row = {}
        # Pending ids with fewer than min_occurrences observations
        self.pending_counts = {}
        # Embeddings stored as a parameter (dynamically resized)
        self.rows = nn.Parameter(torch.zeros(init_capacity, emb_dim))
        self.next_row = 0

    def _maybe_insert(self, id_int):
        if id_int in self.id_to_row:
            return self.id_to_row[id_int]
        self.pending_counts[id_int] = self.pending_counts.get(id_int, 0) + 1
        if self.pending_counts[id_int] < self.min_occurrences:
            return None
        # Promote to table
        if self.next_row == self.rows.shape[0]:
            new_cap = int(self.rows.shape[0] * self.growth_factor)
            new_rows = torch.zeros(new_cap, self.emb_dim, device=self.rows.device)
            new_rows[: self.rows.shape[0]] = self.rows.data
            self.rows = nn.Parameter(new_rows)
        row_idx = self.next_row
        self.next_row += 1
        self.id_to_row[id_int] = row_idx
        del self.pending_counts[id_int]
        nn.init.normal_(self.rows.data[row_idx], mean=0, std=0.01)
        return row_idx

    def forward(self, ids):
        # ids: (B,) long tensor
        row_indices = []
        for i in ids.tolist():
            idx = self._maybe_insert(i)
            row_indices.append(idx if idx is not None else -1)
        mask = torch.tensor([idx != -1 for idx in row_indices], device=self.rows.device)
        row_indices = torch.tensor(
            [idx if idx != -1 else 0 for idx in row_indices], device=self.rows.device
        )
        embs = self.rows[row_indices]
        embs = embs * mask.unsqueeze(-1).float()      # zero-out for filtered ids
        return embs
```

What this toy loses compared to real Monolith:

- No concurrency control (real Monolith is lock-free on reads, per-slot locked on writes).
- No eviction / TTL (real Monolith evicts old rows).
- No sharding (real Monolith is distributed across hosts).
- No optimiser state per row (real Monolith supports RowwiseAdagrad or similar).
- No fault tolerance (real Monolith writes a WAL).

Still, the shape is right: insert on `>= min_occurrences`, grow dynamically, filter by occurrence count.

## Serving considerations

Serving a collisionless embedding table at low latency is harder than serving a fixed-size table:

- **Lookup indirection.** Serving must look up `id -> row` first (hash-table lookup), then read the row. Fixed-size hashed tables skip the first step.
- **Cache coherence.** As the table grows and shrinks, serving caches must invalidate. Monolith's serving-map-rotation is one solution; a strictly consistent approach would require a distributed cache-invalidation protocol.
- **Memory fragmentation.** Repeated grow/shrink can fragment the table. Monolith handles this via periodic compaction (rebuild the table from scratch during a snapshot rotation).

HPS does not have these specific problems because its fixed-size assumption remains in effect. It has its own: cache miss cost on cold rows, snapshot-restoration time, tier-3 I/O bandwidth under bursty traffic.

## Common failure modes

- **Over-aggressive id filtering.** `min_occurrences = 5` on a long-tail-heavy surface may filter out the entire long tail. Fix: measure the filtered id distribution and adjust.
- **Under-aggressive TTL.** A 90-day TTL on user ids retains most users but balloons the table. Fix: balance TTL against cold-start cost.
- **Snapshot I/O saturation.** Rotating a TB-scale snapshot every 5 minutes can saturate storage bandwidth. Fix: differential snapshots (only changed rows) plus periodic full snapshots.
- **Cache miss burst (HPS).** A sudden surge of cold ids blows Tier-1 miss rate. Fix: pre-load broader hot-key lists; shadow-warm new servers.
- **Hash function change (hashed tables).** Upgrading the hash function silently rebuckets every id. Fix: pin the hash function version in the mod-103 feature definition; never change without a coordinated retrain.

## What this chapter has not covered

- **Serving-time embedding compression** (INT8/INT4 quantisation at the row level). FBGEMM (chapter 09) supports it; mod-111 integrates it into the serving pipeline.
- **Cross-datacentre embedding replication.** A separate operational problem; multi-region deployments need their own replication strategy.
- **Federated embeddings / on-device embeddings.** Mobile-recsys territory; a different problem.

## Summary

- **Fixed-size hashed embedding tables** (the chapter-09 default) accept collisions as the price of bounded size. Collisions hurt long-tail accuracy and make the system brittle to hash-function changes.
- **ByteDance Monolith** is the production reference for **collisionless + online-learning** embedding tables. Its core data structure is a concurrent Cuckoo HashMap with per-id auxiliary state, id filtering (`min_occurrences`), TTL-based expiration, and a write-ahead log for fault tolerance.
- Monolith powers TikTok / Douyin's ranker. Its pattern is reimplemented across the industry when long-tail precision + online learning are required.
- **NVIDIA HugeCTR HPS** is the production reference for **tiered-storage** embedding tables (GPU HBM → host RAM → SSD / Redis). It assumes fixed vocabularies but handles the "table larger than HBM" regime cleanly.
- **Strategy choice**: use TorchRec hashed tables if HBM is enough; add HugeCTR HPS if the table exceeds HBM; add Monolith-pattern dynamic vocabularies if long-tail precision and online learning are business-critical.
- Common failure modes concern filtering/TTL tuning, snapshot I/O, cache-miss bursts, and hash-function version drift.

Chapter 11 switches from infrastructure back to patterns: how the architectures and infra from chapters 02–10 compose in the public tech-blog deployed rankers at Airbnb, DoorDash, Instacart, LinkedIn, and Spotify.
