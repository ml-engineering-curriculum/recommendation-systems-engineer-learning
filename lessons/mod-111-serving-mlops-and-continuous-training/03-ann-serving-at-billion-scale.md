# ANN Serving at Billion-Item Scale

## Motivation

mod-104 chapter 04 named the ANN libraries (FAISS, ScaNN, HNSW, Annoy) and their recall / latency / memory frontiers at the hundred-million scale. mod-104 chapter 05 named the production lifecycle (embedding store, manifest, hot-swap, freshness patterns).

This chapter is specifically about **the billion-item regime** — catalogs where no single machine holds the index and where the ANN layer is a *distributed system* rather than a library call. It also widens the lens from the four library primitives to a **search platform** (Vespa) that packages ANN + lexical BM25 + filtering + ranking into one serving stack.

The Recommendation Systems Engineer picks one of three postures at this scale:

- **Platform** (Vespa, Elasticsearch, OpenSearch, or a managed vector DB) — buy the distributed-system engineering as a dependency.
- **Library + in-house serving** (FAISS or ScaNN behind a sharded gRPC fleet) — build the distributed-system engineering yourself.
- **Hybrid** (a platform for lexical + metadata filtering + fallback; a library-based ANN tier for the dense retriever's performance-critical path) — the common shape at mature orgs.

This chapter names what changes at a billion items, how each library / platform handles the scale, and the trade axes.

## What changes at a billion items

Two orders of magnitude up from the chapter-05 100 M example, three things stop being true:

### The index doesn't fit on one host

A 64-dim fp32 embedding is 256 B per vector; one billion vectors is 256 GB of raw embeddings. After an IVFPQ with `m = 16, nbits = 8` you are at ~20 GB — fits on one host. After an HNSW at `M = 32` you are closer to 400 GB — needs sharding. A full-precision reorder tier (keep original vectors for the top-K from a quantised search) adds another 256 GB on top.

The shape of *your* index depends on the recall / memory / latency choice (mod-104 chapter 04). At billion scale, IVFPQ is the compact-memory choice; HNSW is the latency-floor choice; the trade decides whether you shard or fit on one big host.

### The build is a distributed job

Building an IVFPQ at 1 B vectors means training the coarse quantiser on a representative sample (10–100 M vectors typically), then assigning each of 1 B vectors to its coarse cell in parallel. FAISS supports this via `faiss.index_factory` on a sample followed by a sharded `add` step; alternative tooling (Spark + FAISS partition shards) is common in-house. The build takes hours, not minutes.

An HNSW at 1 B is harder to build — HNSW's graph construction is inherently sequential (each insert reads the current graph). Partitioned HNSW ("multi-shard HNSW") builds in parallel, one shard per worker, then serves fan-out-merge at query time (DiskANN and SPANN are academic variants of the same idea).

### The serving tier is a distributed system

At 1 B, the serving tier is not one process; it is a shard fleet + a gatherer / scatter tier + a cache tier + a freshness tier. That means every part of the mod-104 chapter 05 lifecycle multiplies out:

- Manifest → one manifest per shard, with a parent manifest describing the shard topology.
- Hot-swap → coordinated across shards; partial reloads are a correctness hazard.
- Monitoring → per-shard recall sweep plus a cluster-aggregate recall sweep.
- Rebuild → a cluster-wide job orchestration, not a one-host batch.

## Vespa: the search-platform shape

Vespa (Yahoo → Verizon Media → standalone Vespa.ai) is a distributed search platform. For recsys, it packages what you would otherwise build:

- **Distributed inverted index** for lexical / filter queries (BM25, structured filters).
- **HNSW-based ANN** for dense retrieval, with per-schema parameters and in-place updates.
- **Hybrid retrieval** — a single query can match on BM25 *and* kNN, score them with a learned combiner expressed in the Vespa ranking DSL.
- **Automatic sharding** — content is distributed across nodes by document ID; the platform handles rebalancing on node add / remove.
- **Streaming updates** — writes go through a distribution layer; the HNSW graph supports concurrent inserts.
- **Phased ranking** — a first-phase ranker (cheap, applied to every candidate) narrows to a second-phase ranker (full model, applied to the top-K). This is a Vespa-side implementation of the mod-105 two-stage rank.

Vespa trade-offs at a billion items:

- **Operational simplicity.** One platform owns the index, the lexical retriever, the filter engine, and a chunk of the ranker. The team does not run three services.
- **Concurrent streaming updates.** Pattern B from mod-104 chapter 05 (incremental HNSW) is built in; soft-delete + periodic rebuild is still required but is abstracted by the platform.
- **Memory profile.** HNSW's memory footprint is high — expect ~tens of bytes per edge, M × 2 edges per node on the base layer. Vespa stores the raw vectors in addition for exact reorder / re-rank; a 1 B × 64-dim vector store at fp32 is 256 GB per replica.
- **Rigidity.** Changing the embedding family or the quantisation scheme means a catalog-wide re-indexing (Vespa supports it, but the switch is still a planned event).
- **Latency.** Vespa's ANN is typically faster than a naive sharded FAISS gatherer because the gather + merge is inside one process; you avoid the Python / gRPC / serialisation overhead.

Vespa is the default answer for "we need lexical + dense retrieval + ranking + filtering on a single catalog, we don't want to build the distributed infra ourselves."

## FAISS GPU + sharded CPU: the library-based shape

The Johnson, Douze, Jégou (2017) FAISS paper is about billion-scale ANN; it is the reference for this shape. Three serving topologies:

### Sharded CPU IVFPQ (the default)

The 1 B-item catalog is partitioned into **S shards** by `hash(item_id) mod S`. Each shard is a FAISS IVFPQ index served from its own process. A gatherer / aggregator pod fans the query to every shard, each shard returns its local top-K, the gatherer merges to the global top-K.

- **Per-shard memory.** 1 B / S items × compact IVFPQ overhead (~20 B per vector at `m = 16, nbits = 8`). At S = 20 shards, each holds 50 M items × 20 B = 1 GB; comfortably fits in a container with mmap headroom.
- **Per-shard latency.** IVF search of 50 M vectors at `nprobe = 16` is ~sub-ms on a modern CPU; latency floor dominated by gather fan-out rather than per-shard compute.
- **Gather tail.** With S = 20 shards each at P99 of 2 ms, the fan-out P99 is ~5–8 ms (Dean & Barroso's tail compounding; chapter 01 references this). Hedging on slow shards (fire the request twice to replicas, take the first response) is the standard mitigation.
- **Rebalance cost.** A new shard means a catalog-wide reassignment and a full rebuild; keep S large enough from day one to tolerate 2–3× catalog growth.

### GPU IVFPQ for batch workloads

FAISS's `GpuIndexIVFPQ` runs the IVF search on the GPU. At serving time the GPU is interesting when:

- **Batched queries.** Offline eval replay over 10 k users at a time; mod-110 counterfactual-eval pipelines. Here the GPU's parallelism is the win.
- **Co-located with the ranker GPU.** Avoiding a round-trip to a separate CPU retrieval tier.
- **Very large indices.** GPU HBM is 40–96 GB on modern inference GPUs; a 50 GB IVFPQ fits.

GPU is *not* interesting for single-query consumer traffic: p99 of a single query on GPU is often *worse* than CPU because the kernel launch and scheduling overhead dominate when the query batch is one.

### Partitioned HNSW for maximum recall at low latency

If recall must be very high (≥ 98 % recall@100) and memory is affordable, partitioned HNSW is the frontier. Each shard holds a full-precision HNSW (M = 32, efSearch = 128+); gather + merge over S shards. Billion-scale production deployments of partitioned HNSW are the shape behind the SPANN paper (Chen et al. NeurIPS 2021) — a mixed memory + disk approach that keeps the graph in RAM and the postings on NVMe — and behind DiskANN (Jayaram Subramanya et al. NeurIPS 2019). Both are frontier research with reference implementations; Milvus's DiskANN integration is the production path.

## ScaNN at scale

ScaNN (Guo, Sun et al. ICML 2020) uses *anisotropic* quantisation — a quantisation loss that preferentially preserves distances along directions the dot-product is sensitive to. Benchmarks on `ann-benchmarks` put ScaNN among the fastest at 90–95 % recall; at matched recall it uses less memory than HNSW.

ScaNN at billion scale is deployed inside Google (the paper's authors' setting — YouTube and Google Research recsys at Google-catalog scales). Outside Google, the open-source ScaNN library is used behind in-house sharded serving tiers in the same shape as FAISS (shard by hash, fan-out-merge).

Operational differences from FAISS:

- **Build time.** ScaNN's build is CPU-parallel but not GPU-accelerated; expect hours at 100 M scale, half a day at 1 B.
- **Memory.** Comparable to FAISS IVFPQ at matched recall; often slightly smaller.
- **Updates.** ScaNN is a batch-build library; incremental add is not first-class. Use the delta-index pattern (mod-104 chapter 05 Pattern A) with a separate HNSW or `IndexFlatIP` delta.

Pick ScaNN when (a) you have the data to measure its recall advantage on your embeddings, (b) you can tolerate batch rebuilds, and (c) memory is tight.

## HNSW at scale — the "always get recall" path

HNSW (Malkov, Yashunin 2018) is the recall / latency frontier at the cost of memory. At billion scale:

- **Memory cost.** M × 2 edges × ~8 B per edge × 1 B nodes + raw vectors = hundreds of GB. Partition to fit.
- **Insert cost.** Each insert touches the graph; parallel build is per-shard rather than global.
- **Soft-delete trap.** Deletions are tombstones; periodic rebuild is mandatory. mod-104 chapter 05 covered this.
- **Streaming freshness.** HNSW is the one of the four ANN library primitives that handles incremental add well, which is why Vespa and most vector databases wrap it.

Pick HNSW (sharded; or via Vespa / Qdrant / Weaviate / Milvus) when (a) recall has to be high and (b) you need streaming freshness without a delta tier.

## The trade-off table at billion scale

| Dimension | Vespa (HNSW inside) | FAISS sharded IVFPQ | FAISS GPU | ScaNN | Partitioned HNSW |
|---|---|---|---|---|---|
| Recall@100 at matched latency | High | Medium | High (batch) | Highest at matched memory | Highest |
| Memory per item | High | Low | Low | Low | High |
| Build time | Streaming + background rebuild | Hours, parallelisable | Minutes on GPU | Hours, CPU-parallel | Hours per shard, serial within |
| Update cost | Streaming | Batch rebuild + delta tier | Batch rebuild + delta tier | Batch rebuild + delta tier | Streaming per shard |
| Latency P99 (single query) | Low | Low | Poor | Low | Lowest |
| Latency P99 (batch) | Medium | Medium | Lowest | Medium | Medium |
| Operational complexity | Single platform | Sharded fleet + gatherer | GPU scheduling | Build orchestration | Sharded fleet + rebuild discipline |
| Hybrid lexical support | Native | Needs a separate BM25 service | Needs a separate BM25 service | Needs a separate BM25 service | Needs a separate BM25 service |

This is a *qualitative* table — the actual numbers for a surface are measured on the surface's own data (mod-104 exercise 03 extended to billion scale). The table's shape is what the level-40 engineer uses to open the conversation with a product team: "here are the postures, here is what each costs, here is what each unlocks."

## The gatherer tier — an operational primer

Sharded library-based serving always needs a gatherer. Patterns worth naming:

- **Scatter-gather with partial-result tolerance.** Fan out to every shard; wait for a timeout; merge whatever has returned. If 1 of 20 shards is slow, return the top-K from the remaining 19. Chapter 01 names the tail-of-tails problem; this is its mitigation.
- **Hedged requests on slow shards.** If a shard's P95 is exceeded, fire a backup request to a replica; take the first response. Dean & Barroso's canonical pattern.
- **Shard-level health checks.** Every gatherer maintains per-shard latency / error histograms. A shard whose P99 is 5× the cluster median is quarantined until it recovers.
- **Shard-level autoscaling.** QPS per shard is approximately `global_qps / shard_count`; autoscale replicas per shard, not globally. Hot shards (a few high-traffic item IDs) are the common asymmetry.
- **Request ID propagation.** The gatherer propagates a request ID into every shard's logs; a cross-shard incident is traceable by the request ID, not by separate per-shard timestamps.

## Freshness at billion scale — the patterns multiply

mod-104 chapter 05 named three freshness patterns (delta + merge, incremental graph, content-fresh fallback). At billion scale:

- **Delta + merge** is per-shard: each shard owns its slice of newly-created items (items whose hash falls in that shard's partition). The gatherer merges the shard's primary + the shard's delta inside the per-shard query, then merges across shards. Two-level merge.
- **Incremental graph** is per-shard: each shard runs its own HNSW with streaming inserts. Delete-tombstone discipline is per-shard.
- **Content-fresh fallback** is cluster-wide: a small side retriever that reads the metadata store directly, independent of the ANN topology.

The failure modes at scale: shard imbalance (one shard's delta grows 10× the others because a hot creator posts there), cross-shard deletion staleness (an item soft-deleted on its home shard still appears in another shard if `hash(item_id) % S` differs for a reshuffled ID), rebuild windows that exceed the SLO.

## Monitoring at scale

Everything mod-104 chapter 05 named, times the shard count:

- Per-shard p99 + aggregate gather p99 + the gatherer's wait-for-last-shard p99.
- Per-shard recall sweep + a global recall sweep that uses a frozen cross-shard query set.
- Per-shard age-of-newest + per-shard delta size + per-shard new-item recall.
- Per-shard CPU / GPU / RAM utilisation.

A single "mean P99 across shards" is a lie — the point of shard-level monitoring is to catch the *one* shard whose P99 is spiking without averaging it away.

## Choosing: a working algorithm

A decision rubric the level-40 engineer uses:

1. **Is a platform acceptable?** If the team can live with the platform's constraints (ranking DSL, rebuild rhythm, operational idioms), prefer the platform (Vespa for lexical + dense + filter; Qdrant / Milvus / Weaviate for dense-only + metadata filter). The engineering cost of building distributed ANN infra from scratch is measured in person-years.
2. **Is recall the dominant quality axis?** If the surface loses revenue per missed candidate, the recall / memory trade favours HNSW (sharded or Vespa). ANN memory cost is often a fraction of total serving cost.
3. **Is memory the dominant cost?** Compact IVFPQ (FAISS or ScaNN) wins. The lower recall is bought for lower memory; verify the product is OK with the trade through mod-110 online eval.
4. **Is freshness latency a product requirement?** Vespa or HNSW with streaming inserts; the batch-rebuild libraries (ScaNN, IVFPQ-only) need the delta-tier pattern.
5. **Is the ranker on GPU?** GPU-co-located retrieval (FAISS GPU) saves a hop for batch workloads; for per-request serving, keep retrieval on CPU.
6. **Does the surface need hybrid lexical + semantic?** Vespa is the lowest-cost; alternative platforms (Elasticsearch, OpenSearch) support it; building it from two services is possible but more operational surface.

## What to NOT do

- **Do not pick HNSW at billion scale without a memory budget.** Full-precision HNSW is hundreds of GB per replica; sharding is mandatory and the shard count drives operational cost.
- **Do not wire a sharded ANN fleet without hedged requests or partial-result tolerance.** The slowest shard decides your P99 by default; this is the single most common recsys tail-latency incident.
- **Do not run the ANN on the same hardware as the ranker's MLP.** Isolation helps; a ranker GPU OOM that takes out retrieval is twice the incident of a ranker GPU OOM alone.
- **Do not rely on a platform's `kNN` demo results.** Elasticsearch's and OpenSearch's native kNN implementations trail specialised libraries at high recall; measure against your embeddings, not against the vendor's benchmark.
- **Do not keep S small to "save ops cost."** Resharding at catalog growth is a project; S large enough from day one costs nothing per-shard but headroom.
- **Do not forget the content-fresh fallback.** At any scale, the rule-based side retriever is the floor; at billion scale it is also the recall insurance when a rebuild is late.

## Summary

- At a billion items the ANN layer is a distributed system, not a library call. Build / serve / freshen / monitor all multiply by the shard count.
- **Vespa** is the search-platform shape — ANN + BM25 + filter + rank in one service, streaming updates, single ops surface.
- **FAISS sharded IVFPQ** is the library-based compact-memory shape; FAISS GPU is for batch workloads; **partitioned HNSW** is the recall-first shape.
- **ScaNN** is the recall / memory frontier at matched latency; batch build, no streaming native.
- The gatherer tier is first-class: hedged requests, partial-result tolerance, per-shard health, per-shard autoscale.
- Freshness patterns from mod-104 chapter 05 multiply out per shard; shard imbalance is the common failure.
- Choice is a rubric — platform vs library, recall vs memory, batch vs streaming, hybrid or dense-only — and the output pins into the stack standard.

Chapter 04 moves to the model side of serving: Triton, TorchServe, TF-Serving, ONNX Runtime, and `torch.export` + AOTInductor — the inference-server choices that fit the chapter-01 ranker budget.
