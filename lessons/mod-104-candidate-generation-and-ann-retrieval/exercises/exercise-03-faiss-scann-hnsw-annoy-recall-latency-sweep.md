# exercise-03: FAISS / ScaNN / HNSW / Annoy — Recall-vs-Latency Sweep

**Estimated effort:** 3 hours

## Objective

Run the chapter-04 and chapter-05 sweep: take the item embeddings produced by exercise 01 (or 02's best variant), build the same corpus under each of the four ANN libraries at multiple parameter settings, and produce a recall-vs-QPS (and recall-vs-memory) frontier plot that the stack standard (chapter 09) will use to pin the operating point.

The exercise is the discipline a level-40 engineer carries forward: *always measure the frontier on your own data; `ann-benchmarks` narrows the field but your embeddings will differ in distribution from SIFT / GloVe*.

## Prerequisites

- Exercise 01 (or 02) — a materialised `item_embeddings.parquet` file with ≥ 100 K vectors.
- Chapter 04 (ANN indices) and chapter 05 (operating ANN) of this module.
- Python 3.10+, installed: `faiss-cpu` (or `faiss-gpu`), `scann`, `hnswlib`, `annoy`, `numpy`, `pandas`, `matplotlib`.
- A machine with ≥ 16 GB RAM. GPU optional.

## Problem statement

Given the item embeddings from exercise 01, produce a frontier comparison of the four ANN libraries at several parameter settings each, plus an exact baseline. Deliver a plot and a recommendation that pin the index family and parameters for the stack standard.

## Requirements

### Part A — the test harness

A single Python package `annsweep/` with:

1. `loader.py` — load the embeddings and L2-normalise them. Build a fixed held-out set of ~10,000 *query* vectors (either held-out user embeddings from exercise 01 or a random split of item embeddings used to query the rest — document which).
2. `ground_truth.py` — compute exact top-100 for every query via brute-force `faiss.IndexFlatIP`. Cache to disk. This is the reference against which recall is measured.
3. For each library, a thin builder/searcher wrapper:
   - `faiss_builder.py` — `IndexFlatIP`, `IndexIVFFlat`, `IndexIVFPQ`, `IndexHNSWFlat`. Expose `nlist`, `nprobe`, `m`, `nbits`, `efSearch`.
   - `scann_builder.py` — ScaNN with `tree(num_leaves)`, `score_ah(m, nbits, anisotropic_quantization_threshold)`, `reorder(k)`.
   - `hnswlib_builder.py` — `hnswlib.Index` with `M`, `ef_construction`, `efSearch`.
   - `annoy_builder.py` — `AnnoyIndex` with `n_trees`, `search_k`.
4. `sweep.py` — orchestrator. For each library × parameter combination in a config file, build the index, run queries, compute recall@100 against ground truth, measure p50/p95/p99 latency per query, record memory footprint.

### Part B — the sweep configuration

The config must cover at minimum:

- **Exact baseline.** `faiss.IndexFlatIP`. One operating point.
- **FAISS IVFFlat.** `nlist ∈ {sqrt(N)/2, sqrt(N), 2·sqrt(N)}`, for each `nprobe ∈ {1, 4, 8, 16, 32, 64}`.
- **FAISS IVFPQ.** `nlist` at `sqrt(N)`; `m ∈ {d/2, d/4, d/8}` with `nbits = 8`; `nprobe ∈ {1, 4, 8, 16, 32, 64}`.
- **FAISS HNSW.** `M ∈ {16, 32, 64}`, `efConstruction = 200`, `efSearch ∈ {16, 32, 64, 128, 256, 512}`.
- **ScaNN.** `num_leaves = sqrt(N)` to `2·sqrt(N)`, `score_ah` with `anisotropic_quantization_threshold ∈ {0.0, 0.2}`, `reorder ∈ {0, 100}`, `num_leaves_to_search` swept similarly to `nprobe`.
- **HNSWlib.** Same as FAISS HNSW for parity — this exposes any FAISS wrapper overhead.
- **Annoy.** `n_trees ∈ {20, 50, 100}`, `search_k ∈ {−1 (= n_trees · K), 2000, 10000}`.

At least 25 total operating points across the libraries.

### Part C — the deliverables

1. `results.parquet` with one row per operating point: `library`, `parameters`, `recall@100`, `latency_p50`, `latency_p95`, `latency_p99`, `memory_bytes`, `build_time_s`.
2. **Frontier plot:** recall@100 on the x-axis, QPS (1/latency_p99) on the y-axis, one series per library. Log-y is typical.
3. **Memory plot:** recall@100 on x-axis, memory_bytes on y-axis (log-y), one series per library.
4. **Build-time plot:** recall@100 on x-axis, build_time_s on y-axis.
5. `recommendation.md`: for a target latency budget (e.g., p99 ≤ 2 ms) and a target recall@100 (e.g., ≥ 0.92), name the library and parameters that satisfy both with minimum memory. Pin these into a chapter-09-style one-page summary.
6. `README.md` describing how to reproduce.

## Starter guidance

- **Normalise before building.** With L2-normalised vectors, inner-product and cosine are identical. Pick `METRIC_INNER_PRODUCT` and stick with it across libraries.
- **Pre-compute ground truth once.** The exact baseline is expensive on 1 M+ vectors; cache the ground-truth top-100 to disk and reuse across all operating points.
- **Measure latency with warm caches.** The first query after index load pays mmap page-fault latency; include a warm-up pass of 1,000 queries before measurement.
- **Multi-threading policy.** For a fair comparison, measure *single-threaded* QPS per library. FAISS, ScaNN, and HNSW parallelise differently; a single-thread number isolates algorithmic efficiency from thread scaling.
- **Memory measurement.** Use `psutil` RSS delta before/after build; serialise the index to disk and read file size as a secondary measure.
- **Record the manifest.** Each operating point's entry should include enough to reproduce the build from the embeddings.

## Acceptance criteria

- All four libraries build on the same corpus with the same metric, and all return recall@100 values validated against the same ground truth.
- At least 25 operating points swept.
- Frontier plot shows the expected qualitative shape: HNSW and ScaNN dominate at high-recall / low-latency; FAISS IVFPQ dominates at low-memory / medium-recall; FAISS flat is the recall ceiling and latency floor; Annoy is competitive at small corpora but trails HNSW.
- `recommendation.md` names a specific library and parameters meeting a stated latency+recall target with the smallest memory footprint. The recommendation is defensible in a design review.
- Build-time plot includes every library and parameter combination.
- The code is runnable on a fresh checkout with `make sweep` — reproducibility matters more than cleverness.

## Stretch goals

- **GPU sweep.** Add `faiss-gpu` operating points for `GpuIndexFlatIP` and `GpuIndexIVFPQ` on the same corpus; report QPS speedup over the CPU counterpart.
- **Filter sweep.** Add an attribute (e.g., item category) and sweep filter-first vs filter-last vs over-fetch-and-filter on each library; compare recall for queries with a 5 %-selective filter.
- **Streaming updates.** For HNSW and Annoy, simulate incremental adds of 10 % of the corpus after build; re-measure recall and latency; discuss the soft-delete and graph-degradation tradeoffs.
- **Query-side anisotropy.** Build a ScaNN with and without `anisotropic_quantization_threshold = 0.2`; report the recall lift at matched latency; recover a crude version of the Guo et al. 2020 ICML result.
- **Open-source your recommendation.** Open a PR against the chapter-09 draft section 5 with the measured operating point filled in for your dataset.
