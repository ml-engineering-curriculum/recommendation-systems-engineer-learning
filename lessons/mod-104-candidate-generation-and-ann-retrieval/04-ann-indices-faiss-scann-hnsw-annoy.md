# ANN Indices — FAISS, ScaNN, HNSW, Annoy

## Motivation

The two-tower trained in chapters 02–03 produces, for every item in the catalog, a `d`-dimensional embedding. Serving retrieval is a *top-K nearest-neighbour* query under inner product (or cosine) between the online user embedding and the catalog embeddings. Exact k-NN is `O(|catalog| × d)` per query — at `|catalog|` of 10⁸ and `d = 64` this is ~6 GB of multiply-adds per request, which is impossible in a 5–15 ms retrieval budget.

Approximate nearest-neighbour (ANN) search trades a small loss in recall for several orders of magnitude of latency and memory savings. A level-40 engineer chooses between ANN libraries not by "which is fastest on `sift-1M`" but by **which trade-off profile fits the surface**. The four libraries that dominate production:

- **FAISS** (Facebook / Meta). Johnson, Douze & Jégou, *Billion-scale similarity search with GPUs*, IEEE TBD 2019. The swiss-army knife — supports flat, IVF, PQ, IVFPQ, HNSW, OPQ, GPU variants. The *de facto* reference implementation for research + production.
- **ScaNN** (Google). Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*, ICML 2020. Specialises in anisotropic quantisation that preserves inner products better than isotropic PQ for inner-product search. Dominant on the Google-stack and the public `ann-benchmarks` leaderboards for CPU inner-product tasks.
- **HNSW** (Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs*, IEEE TPAMI 2018). The reference *graph-based* ANN. Implemented in `hnswlib`, embedded in FAISS as `IndexHNSWFlat`, and the backbone of most vector databases (Qdrant, Milvus, Weaviate, Vespa, Elasticsearch / OpenSearch kNN).
- **Annoy** (Spotify, open-source). Erik Bernhardsson's library of random projection forests. Popular on the Python side for its simplicity and memory-mapped persistence; slower recall-vs-latency frontier than the above.

This chapter walks each index family algorithmically, then names the trade-off axes a level-40 engineer composes on. Chapter 05 is the operational side — how you build, serve, and refresh the indices in production.

## The problem, formally

Given:

- A corpus `V = {v_1, ..., v_N} ⊂ R^d`.
- A query `q ∈ R^d`.
- A similarity function — inner product `⟨q, v_i⟩`, or (for L2-normalised vectors) cosine `cos(q, v_i) = ⟨q, v_i⟩`, or Euclidean `||q − v_i||`.

Return `top-K` items maximising similarity (or minimising distance).

Three measures matter.

- **Recall@K.** Fraction of the true top-K returned by the approximate index. The ANN frontier is drawn as a recall-vs-QPS curve at fixed `K`.
- **Latency (p50, p95, p99).** Query time. Sublinear in `N` for all the methods below.
- **Memory.** Bytes per vector in the index. With 100 M vectors at `d = 64`, the raw embeddings are 25 GB in float32; quantised indices compress this to 2–6 GB.

Secondary axes: index-build time, GPU-vs-CPU, streaming-update support, exact-match vs recall-loss on duplicates. Every library has a different frontier on each.

## Inverted File (IVF): coarse + fine two-step

### Algorithm

The Inverted File index (Sivic & Zisserman, *Video Google: A Text Retrieval Approach to Object Matching in Videos*, ICCV 2003, adapted to ANN by Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI 2011) is two-step:

1. **Coarse quantiser.** Run `k`-means on a sample of the corpus with `nlist` centroids (typical `nlist = sqrt(N)`: 1,024 at 1 M; ~16,000 at 100 M). Each centroid defines a cell / Voronoi region.
2. **Assignment.** Every vector in the corpus is assigned to its nearest centroid. The index stores an inverted list per centroid — the vectors that fall in its cell.
3. **Query.** Find the `nprobe` nearest centroids to the query (coarse step). Scan the vectors in those cells exactly (fine step). Return top-K.

Trade-off is the `nprobe` dial — the number of cells probed:

- `nprobe = 1`: fastest, worst recall.
- `nprobe = nlist`: equivalent to exact search.
- `nprobe = 8–32`: typical production sweet spot at 90–95 % recall.

### FAISS `IndexIVFFlat`

```python
import faiss

d = 64
nlist = 4096
quantizer = faiss.IndexFlatIP(d)   # inner product as the coarse metric
index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
index.train(corpus_sample)         # learn the coarse centroids
index.add(corpus)                  # assign every vector to a cell
index.nprobe = 16                  # query parameter

D, I = index.search(queries, k=100)
```

Memory: the full corpus is still stored (one vector per item). Compute: `O(nprobe × N / nlist × d)` dot-products per query — roughly `O(sqrt(N) × d)` at the default `nprobe ≈ sqrt(nlist)`.

### When IVFFlat is the right choice

- When the corpus is small-to-medium (10 M vectors or so) and you can afford full-precision storage.
- When you need the *exact* vector back from the index (no quantisation loss).
- As a baseline to compare quantised variants against.

## Product Quantisation (PQ): compressing the vectors

### Algorithm

Product quantisation (Jégou, Douze & Schmid, *Product Quantization for Nearest Neighbor Search*, IEEE TPAMI 2011) compresses each `d`-dim vector to a code of `m` bytes, where `m` is a small integer (typical `m = 8`, `16`, `32`).

1. **Split each vector** into `m` sub-vectors of `d/m` dimensions each.
2. **Learn a codebook** per sub-space: run `k`-means with `256` centroids on the training sample of each sub-space's vectors.
3. **Encode each vector** as `m` bytes, where each byte is the index of the nearest centroid in the corresponding sub-space.
4. **Query** by pre-computing a `m × 256` distance / inner-product table between the query and every sub-space centroid; then the approximate score between query and a stored code is a sum of table lookups — `m` lookups per vector, no float multiplies.

With `d = 64`, `m = 16`, a vector is stored in 16 bytes — a 16× compression over `float32`. Memory: `N × m` bytes plus the codebooks. Compute per query: `m × 256 × d/m = 256 × d` ops for the table, then `m` table lookups per scored vector.

### FAISS `IndexPQ` and `IndexIVFPQ`

Pure PQ (`IndexPQ`) is rarely used — the scan is still linear in `N`. The dominant variant is **IVFPQ** — IVF for the coarse step, PQ for the fine step.

```python
index = faiss.IndexIVFPQ(quantizer, d, nlist, m=16, nbits=8,
                         metric=faiss.METRIC_INNER_PRODUCT)
index.train(corpus_sample)
index.add(corpus)
index.nprobe = 16
```

IVFPQ is the canonical **billion-scale** index: a 100 M-vector corpus at `d = 64`, `m = 16` fits in ~2 GB of RAM including codebooks and inverted lists, searchable at ~0.1 – 1 ms per query on a single CPU core at 90–95 % recall.

### OPQ — Optimised PQ

Learning a *rotation* of the embedding space before running PQ can dramatically improve recall (Ge, He, Ke & Sun, *Optimized Product Quantization*, IEEE TPAMI 2014). FAISS exposes this via `IndexPreTransform` with an `OPQMatrix` pretransform. For two-tower embeddings this often buys 2–5 points of recall at the same bit budget.

### When IVFPQ is the right choice

- Billion-scale corpora where full-precision storage is prohibitive.
- Throughput-first serving — the table-lookup scoring is extremely cache-friendly.
- When a few points of recall are acceptable to trade for an order of magnitude of memory savings.

### What you give up

- Recall loss (the quantisation error). At typical bit budgets, 1–5 points below `IVFFlat`.
- The stored vectors are *lossy codes*, not the original. You cannot pull the exact item vector back out of the index for downstream re-scoring; if you need the exact vector (common), you store the originals in a parallel columnar store.

## HNSW — Hierarchical Navigable Small World graphs

### Algorithm

HNSW (Malkov & Yashunin, IEEE TPAMI 2018) represents the corpus as a *multi-level graph*:

- Level 0 contains every vector. Each vector has edges to a small number (`M`, typical 16–64) of its nearest neighbours.
- Level 1, 2, ... each contains a geometrically decreasing random subset of vectors, built with the same `M`-NN edge rule.
- A greedy search descends levels: start at an entry point in the top level; greedily move to the neighbour closest to the query; drop one level and repeat; return the final level-0 set.

Search cost is `O(log N × efSearch)` where `efSearch` is the breadth of the greedy search at each level — the tuning knob analogous to IVF's `nprobe`.

### `hnswlib` and FAISS `IndexHNSWFlat`

```python
import hnswlib
index = hnswlib.Index(space="ip", dim=d)
index.init_index(max_elements=N, ef_construction=200, M=32)
index.add_items(corpus, ids=item_ids)
index.set_ef(64)                 # efSearch for queries
labels, dists = index.knn_query(queries, k=100)
```

Memory: typically `(d × 4 + M × 4 × average_levels) × N` bytes — at `d = 64`, `M = 32`, average level ~1.1, the overhead is about `128 + 140 = ~270` bytes per vector, or 27 GB for 100 M vectors. This is HNSW's main cost: it stores the original vectors *and* substantial graph structure.

### When HNSW is the right choice

- When you need very high recall at low latency and can afford memory — HNSW's recall-vs-QPS frontier dominates IVFPQ at the high-recall end on most benchmarks.
- When updates must be incremental — HNSW supports *add* operations without a full rebuild (though *delete* is only soft-delete; see chapter 05 for the implications).
- When the query distribution has heavy skew — HNSW handles this better than IVF, which depends on the coarse quantiser's cells being roughly balanced.

### What you give up

- Memory. HNSW is the most memory-hungry of the four methods per unit recall.
- Determinism. Build time and query time depend on the construction order and the random graph seeding.

## ScaNN — Anisotropic Quantisation

### Algorithm

ScaNN (Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization*, ICML 2020) refines PQ with a crucial insight for *inner-product* search: standard PQ minimises the `L2` quantisation error, which weights errors in *every* direction equally. For inner-product search, errors *parallel to* a query vector matter more than errors *perpendicular to* it. ScaNN's **anisotropic** quantisation loss preserves inner products preferentially:

```
L(v, v̂) = h_∥(v − v̂, v) + h_⊥(v − v̂, v)
```

where `h_∥` and `h_⊥` weight the parallel and perpendicular components of the quantisation error differently, and the weighting is tuned. In practice ScaNN composes anisotropic quantisation with a tree-based partitioning (its own coarse step).

### Google ScaNN API

```python
import scann

searcher = (
    scann.scann_ops_pybind.builder(corpus, num_neighbors=100, distance_measure="dot_product")
    .tree(num_leaves=2000, num_leaves_to_search=100, training_sample_size=250_000)
    .score_ah(2, anisotropic_quantization_threshold=0.2)   # anisotropic AH
    .reorder(100)
    .build()
)
neighbors, distances = searcher.search_batched(queries)
```

Three composable blocks:

- `tree(...)` — the coarse partitioning (analogous to IVF).
- `score_ah(...)` — asymmetric hashing with the anisotropic loss (ScaNN's PQ).
- `reorder(k)` — re-rank the top-k with the full-precision score, which recovers much of the quantisation loss at small extra cost.

### When ScaNN is the right choice

- CPU-only inner-product search at high recall. ScaNN is the current leader on `ann-benchmarks` for CPU inner-product on million-scale corpora.
- When your embeddings are trained with an inner-product loss (which is the two-tower default from chapter 02).
- When you are already on the Google stack (TensorFlow, TFRS) — ScaNN integrates with `tfrs.layers.factorized_top_k.ScaNN`.

### What you give up

- No GPU variant (as of this writing). If serving is on GPU-attached accelerators, FAISS is the default.
- Slightly more complex build-time configuration than FAISS defaults.

## Annoy — random projection forests

### Algorithm

Annoy (Spotify, open-source) builds `n_trees` independent random-projection trees. Each tree:

- Pick two random vectors; split the corpus by which of the two is closer.
- Recurse on each half until the leaf size is below a threshold.

A query descends each tree, collects the leaves it falls into, and scores exactly the union. Recall is tuned via `n_trees` (more trees → more leaves scored → higher recall).

```python
from annoy import AnnoyIndex
t = AnnoyIndex(d, "dot")
for i, v in enumerate(corpus):
    t.add_item(i, v)
t.build(n_trees=50)
t.save("index.ann")
labels = t.get_nns_by_vector(query, 100, search_k=2000)
```

### When Annoy is the right choice

- When you need a *mmap-friendly*, immutable, file-backed index that loads in O(1). Annoy's on-disk layout is designed for cold-start on container launch with mmap.
- When the corpus is small enough (< 10 M vectors) that its lower recall-vs-latency frontier is not a problem.
- When operational simplicity matters more than frontier performance — Annoy has fewer knobs than FAISS or ScaNN.

### What you give up

- Frontier performance. HNSW dominates Annoy on recall-vs-QPS at every scale `ann-benchmarks` reports.
- Updates. Annoy indices are immutable — you rebuild and swap. Chapter 05's replay-and-reindex playbook assumes exactly this pattern for many surfaces.

## Choosing: the four-axis trade-off

A level-40 engineer picks the index family and index parameters by writing a four-axis table for the surface:

| Axis | What to optimise for | Index family suggestion |
|---|---|---|
| **Recall** at serving latency budget | High recall (≥ 95 %) at tight latency | HNSW or ScaNN |
| **Memory** per vector | Minimise RAM | IVFPQ (FAISS) |
| **Update cost** — items added daily / hourly | Incremental insert | HNSW (incremental-add) |
| **Rebuild cadence** | Daily rebuild acceptable | IVFPQ or Annoy (both rebuilds-swap) |

Composite indices are common. FAISS's `IndexIVFPQ` and `IndexHNSWSQ` composites — IVF for the coarse step, PQ or scalar-quantisation for the fine step; HNSW on PQ codes for a graph-over-compressed-corpus index — let you tune every axis.

### Three realistic surface profiles

- **Large static catalog, stable embeddings** (Amazon-style product retrieval at 100 M items, model refresh weekly): IVFPQ (FAISS), rebuilt weekly in a GPU training cluster, served from CPU with `nprobe = 16`. ~2 GB RAM per replica; 95 %+ recall at ~1 ms per query.
- **Smaller fast-moving catalog, hourly item insertions** (TikTok / short-video style): HNSW, incremental inserts from the fresh-item stream, full rebuild nightly to compact and remove soft-deleted items. Higher RAM but tolerable at 10–50 M item scale.
- **Smallest hottest subset** (home-page editorial pool of 100 K items, embeddings updated every few minutes): HNSW in RAM, rebuilt in-memory on each embedding refresh; or `IndexFlatIP` since 100 K vectors fit in a flat-exact index under 1 ms.

Chapter 05 is the operational depth — build cadence, GPU vs CPU, freshness and the replay-and-reindex playbook.

## GPU vs CPU

FAISS ships the only mature GPU ANN library. `faiss-gpu` supports `IndexFlat`, `IndexIVFFlat`, `IndexIVFPQ` on CUDA, with dramatic (10–100×) speedups on batched queries. Trade-offs:

- **Training set construction and nightly rebuilds** are the natural GPU use — build an index of 100 M vectors in minutes rather than hours.
- **Serving** on GPU is only worth it if (a) your serving stack already has GPUs, (b) queries are batched (which sacrifices tail latency for throughput), and (c) the memory footprint fits GPU RAM.
- **CPU** is the serving default. Latency per query is already in the millisecond range; throughput scales horizontally across replicas; no GPU scheduler to manage.

ScaNN is CPU-only; HNSW implementations are CPU-only in the mainstream libraries; Annoy is CPU-only.

## The `ann-benchmarks` discipline

Aumüller, Bernhardsson & Faithfull, *ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms*, *Information Systems* 2020 (and the `ann-benchmarks.com` site), is the shared frontier the community reports to. It runs every library on standard datasets (SIFT, GloVe, NYTimes, DEEP, GIST) and produces recall-vs-QPS plots. The frontier is instructive, but:

- The datasets are *not* recsys embeddings. They are image / text features or random projections; the spatial structure differs.
- The metric is wall-clock QPS on one machine, not p99 latency under concurrent load.
- Build time, memory, and update cost are reported in separate plots.

A level-40 engineer reads `ann-benchmarks` to narrow the candidate libraries and then *always* runs an in-house sweep on their own embeddings. Exercise 03 is exactly that sweep.

## What the chapter has not covered

- The **operational** side — how you build, deploy, refresh, and monitor these indices in production. Chapter 05.
- **Hybrid** retrieval that combines ANN with a lexical retriever. Chapter 07.
- **Streaming updates** vs rebuild-and-swap in detail. Chapter 05.
- The **vector database** layer on top of raw ANN libraries — Milvus, Qdrant, Weaviate, Vespa. Chapter 07.

## Summary

- Four ANN libraries dominate production: **FAISS** (the general-purpose reference, only GPU option), **ScaNN** (anisotropic quantisation, CPU-only leader for inner-product), **HNSW** (`hnswlib` or FAISS's `IndexHNSWFlat`, graph-based high-recall, high-memory), **Annoy** (random projection forests, mmap-friendly, trailing frontier).
- Four index-family blueprints: **IVFFlat** (coarse + exact fine; small-medium corpora), **IVFPQ** (billion-scale compression), **HNSW** (high recall / low latency at memory cost), **ScaNN composites** (anisotropic PQ with tree partition and re-ranking).
- Four trade-off axes to pin before picking: **recall vs latency**, **recall vs memory**, **recall vs update cost**, **rebuild cadence**. Composite indices let you shape each axis.
- GPU (FAISS only) is the default for bulk builds; CPU is the default for serving unless the stack already has GPUs with headroom.
- `ann-benchmarks` narrows the field; your own sweep (exercise 03) picks the parameters. Chapter 05 operationalises the sweep into a production index.
