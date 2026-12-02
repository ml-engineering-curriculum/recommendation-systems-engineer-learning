# exercise-03: Vespa or FAISS Sharded ANN Serving

**Estimated effort:** 4 hours

## Objective

Stand up a **sharded ANN serving tier** for a ~10 M-item corpus using one of the two canonical shapes from chapter 03 — **Vespa** (platform) or **sharded FAISS IVFPQ behind a gRPC gatherer** (library) — and measure the end-to-end latency / recall / freshness behaviour under realistic patterns: fan-out gather, slow-shard tail, delta-index freshness, and hot-swap reload.

The exercise is *comparative*: you choose one shape to build, but you measure and write up what the other would have cost and what it would have unlocked.

## Prerequisites

- Chapter 03 of this module.
- mod-104 chapters 04 and 05.
- Exercise mod-104 / exercise-03 (recall-vs-latency sweep) is a useful warm-up but not required.
- Docker + docker-compose, or a local Kubernetes cluster (minikube / kind).
- Python 3.10+, FAISS (for library path), the Vespa CLI (for platform path).
- 10 M embedding vectors (either the output of a mod-104 exercise or a sampled public dataset — see starter guidance).

## Problem statement

You own the retrieval tier for a 10 M-item catalog. The chapter-01 budget line for candidate generation is **8 ms P99**. Build a sharded serving tier that serves top-100 queries within that budget at ≥ 90 % recall@100.

Produce:

- The running serving tier.
- Measurements of latency, recall, freshness, and hot-swap behaviour.
- A comparative analysis vs the alternative shape.

## Requirements

### Part A — the index build

1. **Generate or load embeddings.** 10 M vectors of dim 64, L2-normalised. If you cannot acquire a public dataset, synthesise from a mixture of Gaussians (10 clusters around random centres with sigma 0.3) so that nearest-neighbour recall is non-trivial.
2. **Choose your shape:**
   - **Path A (platform):** Vespa. Build a schema with an `attribute` tensor<float>(x[64]) and an HNSW index (`index: { hnsw { max-links-per-node: 32 neighbors-to-explore-at-insert: 200 } }`). Use the Vespa Docker image (`vespaengine/vespa`).
   - **Path B (library):** FAISS sharded IVFPQ behind a gRPC gatherer. Shard by `hash(item_id) % S` with S = 4. Each shard is a FAISS `IndexIVFPQ(nlist=512, m=16, nbits=8)` served from its own Python gRPC process. A gatherer process fans out the query to all shards.
3. Document the build config (parameters, build time, resulting memory footprint).

### Part B — serving + measurement

1. Deploy the sharded fleet with docker-compose (or K8s). Four shards for Path B; one Vespa content-node cluster for Path A.
2. Write a client that issues 10 000 query embeddings; measure p50 / p95 / p99 latency per request.
3. Compute recall@100 against an exact ground-truth from `faiss.IndexFlatIP` on the full 10 M corpus.
4. Report the following table:

| Metric | Value |
|---|---|
| p50 latency | |
| p95 latency | |
| p99 latency | |
| Recall@100 | |
| Memory per replica | |
| Build time | |
| Index + manifest artefact size | |

### Part C — slow-shard tail experiment

1. Inject latency on one shard — a `time.sleep(10 ms)` in the gRPC handler (Path B) or a Vespa content node pinned to a throttled CPU (Path A).
2. Re-measure p99 latency; show the tail compounds (chapter 01's slowest-of-S problem).
3. Implement one of:
   - **Hedged requests** (Path B) — if a shard does not respond within P95, fire a backup; take the first.
   - **Partial-result tolerance** (both paths) — if 1 of 4 shards misses a timeout, return top-100 from the 3 that did.
4. Re-measure p99 with the mitigation in place; compare.

### Part D — freshness experiment

1. Insert 10 k new items with `created_at = now()`. These are the "fresh" items.
2. Measure, for a frozen set of 100 queries:
   - **Baseline:** recall@100 before any update.
   - **No-update:** recall@100 immediately after insert (fresh items should be missed).
   - **With-update:** recall@100 after your freshness mechanism (Pattern A delta on Path B; Vespa's streaming insert on Path A) has propagated.
3. For Path A, measure the propagation latency (write → visible in query) under a streaming insert rate.
4. For Path B, document the delta-index growth and the merge cadence.

### Part E — hot-swap experiment

1. Produce a `v2` embedding set — the same 10 M items re-encoded with a different random seed (simulating a model-version change).
2. Build a `v2` index.
3. Hot-swap:
   - **Path A:** rebuild the Vespa schema's content; monitor the swap.
   - **Path B:** blue-green — bring up a parallel gatherer + shard fleet on `v2`; cut over service-discovery; drain `v1`.
4. Measure:
   - Swap wall-clock time.
   - P99 latency spike during the swap window.
   - The "warm-up cost" — p99 of the first 1 000 queries after swap vs steady-state p99.

### Part F — the write-up `ANN_SERVING.md`

In 3–5 pages:

- Describe the shape you chose and the shape you did not. For each row in the Part B table, predict what the alternative shape would have scored and justify.
- Analyse the Part C slow-shard mitigation — which trade did it make (quality / cost / complexity)?
- Analyse the Part D freshness trade — Pattern A vs streaming insert; name the operational burden each incurs.
- Analyse the Part E hot-swap cost and what the production runbook would do differently (warm-up queries, gradual traffic shift, etc.).
- Recommend an operating point that would pin into the stack standard (chapter 03 + mod-104 chapter 09).

## Starter guidance

- **Vespa quickstart:** the official Vespa `getting-started` repo. Use the `docker run` quickstart for a single-node cluster; a 4-node content cluster requires compose.
- **FAISS sharding:** FAISS does not ship a gatherer; you write one as a thin Python gRPC server per shard plus one gatherer. Use `grpc.aio.server()` to keep concurrency simple.
- **Data generation:** `numpy.random.Generator.normal` with cluster centres gives a corpus where HNSW / IVF both work; avoid a uniform distribution (too easy) or a one-cluster distribution (too hard).
- **Ground truth caching:** don't recompute every run; cache the exact top-100 to disk once.
- **Measurement hygiene:** warm-up 1 000 queries before measurement; measure single-threaded on the client to isolate serving-side latency from client-side threading; record the container's resource limits alongside the numbers.
- Pick **one** path (A or B) for your primary build; the alternative only requires reading enough to predict its numbers for Part F.

## Acceptance criteria

- The serving tier is reproducible via a single `make serve` target (brings up the containers; runs a smoke test).
- Part B's table is filled in with measured numbers.
- Part C's tail experiment shows the expected compounding and the mitigation's effect.
- Part D's freshness experiment shows the before / after recall gap and the propagation behaviour.
- Part E's hot-swap experiment reports swap wall-clock, P99 spike, and warm-up cost.
- Part F's write-up explains the trade and recommends an operating point.

## Stretch goals

- **Scale up to 100 M items.** Spin up more shards; compare per-shard latency and memory to the 10 M case.
- **Hybrid lexical + semantic (Path A).** Add a text field to the Vespa schema; query with a combined `userQuery()` + nearest-neighbour; measure recall improvement at equal latency.
- **GPU IVFPQ (Path B).** Add a `faiss-gpu` instance alongside the CPU shards; compare single-query vs batch-query latency.
- **Filter-first vs filter-last** — add an attribute filter (e.g., country or category); measure the latency / recall trade with the filter applied before vs after the ANN search.
- **Observability.** Instrument the serving tier with OpenTelemetry; emit per-shard and gatherer spans; draw a trace of a slow-shard incident. Match this to exercise-01's instrumentation plan.
- **Capacity sweep.** For your chosen shape, measure p99 at 100 QPS, 1 000 QPS, 10 000 QPS. Draw the capacity curve; find the knee.
