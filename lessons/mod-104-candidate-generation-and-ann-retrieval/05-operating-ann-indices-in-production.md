# Operating ANN Indices in Production

## Motivation

Chapter 04 was about *which* index family to pick. This chapter is about *what the production lifecycle of that index looks like*. The algorithmic recall-vs-latency frontier is one plot; the operational concerns — build cadence, freshness, GPU-vs-CPU serving, monitoring, hot-swap, replay-and-reindex — form the production envelope that ultimately decides whether the retriever ships.

A production ANN index is not a single artefact. It is:

- An **embedding store** (source of truth: item embeddings on object storage, versioned).
- A **built index artefact** (versioned, loadable in O(seconds)).
- A **serving replica fleet** that loads the artefact and answers `top-K` queries.
- A **freshness pipeline** that injects new items between full rebuilds.
- A **replay-and-reindex** runbook for model-change rollouts.
- A **monitoring and alerting** surface that watches recall, latency, drift, and freshness.

This chapter walks each of those and names the standard patterns.

## The embedding store — source of truth

Item embeddings are the output of the two-tower from chapters 02–03. The store is a *columnar* table keyed by `item_id`:

```
item_id | model_version | embedding (float32[d]) | materialised_at
```

Three disciplines:

- **Versioning.** Every embedding row carries the `model_version` that produced it. A mixed-version index (some items encoded by `v1`, some by `v2`) is a latent bug — the dot-product is only meaningful between embeddings from the *same* model. Chapter 09's replay-and-reindex playbook treats model-version change as an atomic rebuild.
- **Materialisation cadence.** Embeddings are a mod-103 *slowly-changing* feature. The default is a daily (or nightly) batch job that runs the current item-tower over every active item in the catalog and writes the result to the embedding table on the lake (Iceberg / Delta / Hudi). For fast-moving catalogs, a streaming item-encoder can emit per-item embedding updates on the Kafka topic — mod-103 chapter 04 pipeline, but with the item-tower as the Flink operator.
- **Backup / repro.** The embedding store is the thing you *keep*; the index artefact is the thing you *rebuild*. If every item embedding is on the lake under a stable version, any index can be rebuilt from scratch.

## The built-index artefact

The ANN library (FAISS / ScaNN / HNSW / Annoy) builds a compact binary artefact from the embedding store. Conventions:

- **One artefact per (surface, model_version, embedding_date).** The naming scheme `surface=home_feed/model=v2.1.3/date=2026-12-02/index.faiss` is a good default; it lets the serving fleet discover and roll back artefacts without database coordination.
- **Bundle an `index.json` manifest** next to the binary:
    ```json
    {
      "model_version": "v2.1.3",
      "num_vectors": 97_340_112,
      "dim": 64,
      "index_family": "IndexIVFPQ",
      "nlist": 16384,
      "m": 16,
      "nprobe_default": 16,
      "metric": "INNER_PRODUCT",
      "built_at": "2026-12-02T03:14:00Z",
      "training_sample": "s3://.../emb/v2.1.3/sample_10M.parquet",
      "recall_at_100_measured": 0.945,
      "p99_latency_ms_measured": 1.3
    }
    ```
    The serving fleet reads this manifest before loading the binary; alerting reads it to check `recall_at_100_measured` has not regressed.
- **Immutable builds.** Once built, the artefact is content-addressable. Hot-swap at serving time means loading a new artefact next to the live one and switching the pointer; never mutate an in-flight index.

## Serving topology

A typical serving replica loads one artefact and answers queries from a single tenant. Patterns that recur:

### CPU sharded fleet (the default)

- One pod / container per index. Load the artefact into mmap'd memory; serve queries over gRPC or HTTP.
- Scale horizontally: more replicas → more throughput, same latency.
- Autoscaling driven by query QPS and queue depth. Pod startup time is dominated by index load time — HNSW / IVFPQ with mmap is seconds; building from scratch would be minutes to hours.

### Sharded-by-partition fleet (billion-scale)

When a single artefact doesn't fit in one replica's memory (or when hot shards would be oversubscribed), the catalog is partitioned by `hash(item_id) mod S`. Each shard is a separate FAISS / HNSW index served from its own replica fleet. A **gatherer** pod fans out the query to every shard, merges the top-K, and returns top-K overall.

- The gatherer's cost is one query per shard per request. At `S = 10` shards you pay a 10× query-side fan-out but each shard scans ~1/10 the vectors.
- Shard rebalancing on catalog growth is a known pain point; keep `S` large enough from day one to avoid resharding for 2–3× growth.

### GPU co-located fleet (specialised)

FAISS supports `GpuIndexIVFPQ` and `GpuIndexIVFFlat`. GPU serving is useful when:

- Queries are batched (e.g., scoring 10,000 users' retrievals in a batch recommendation job; feeding a downstream mod-110 offline-eval replay).
- The index and training pipeline already run on GPU and co-locating saves round-trips.
- Latency is tolerant of GPU scheduling variability — expect p99 to be worse than CPU on single queries, even if p50 is better.

Most consumer-facing per-request retrieval runs on CPU. GPU retrieval shines for offline / batch.

## Freshness: inserting new items between rebuilds

The hardest part of operating an ANN index is *freshness*. A static index loaded at 03:00 UTC doesn't know about an item created at 14:00 UTC the same day — and on many surfaces (short-video, news, e-commerce) that item *must* be retrievable.

Three canonical patterns.

### Pattern A — Delta index with periodic merge

A primary index is rebuilt daily (or weekly). A *delta* index — small, in-memory, HNSW or `IndexFlatIP` — accumulates items encoded during the day. Queries fan out to both:

```
query ─┬─> primary IVFPQ   (100 M items) ─┐
       └─> delta HNSW      (10 K items)   ├─> merge top-K
                                          ─┘
```

Each night the delta is folded into the next primary rebuild. This is the dominant pattern for fast-moving consumer surfaces — a small tax on query latency (the delta scan) for near-real-time freshness.

### Pattern B — Incremental-add on a graph index

HNSW supports *incremental add* without rebuild. A streaming item-encoder pipes new item embeddings into the live index. Delete is only *soft-delete* (mark the entry; skip it in results); periodically rebuild to garbage-collect.

- Pro: single index, no fan-out.
- Con: graph degradation over time if the item distribution drifts; soft-deletes bloat the index; graph quality after many inserts can be worse than a fresh build.
- Common in vector-database serving (Qdrant, Milvus, Weaviate) because the library abstracts the rebuild cadence.

### Pattern C — Content-fresh fallback

A rule-based retriever that fetches "items published in the last N hours" directly from the metadata store, bypassing the ANN entirely. Merged into the fan-in. This is less a freshness strategy than an insurance policy — it guarantees fresh items *exist* in the candidate set even if the delta index is lagging.

Most production surfaces use **A + C**: the delta pattern for ML-ranked freshness, the content-fresh fallback as a floor.

## Replay-and-reindex: the model-change runbook

When the two-tower model is retrained and a new version of the item embeddings is produced, **every item embedding changes**. The dot-product between an old-model user embedding and a new-model item embedding is undefined. The transition must be atomic.

The canonical runbook (what chapter 09's stack standard names explicitly):

1. **Re-encode the catalog offline.** Run the new item tower over every active item; land `(item_id, embedding_v_new)` to the embedding store.
2. **Build the new index artefact.** Train the IVF coarse quantiser on a sample; build the index; write the artefact.
3. **Validate on logged queries.** Replay a sample of yesterday's queries against the new index; compute recall@K against the logged top-K from the old index (as a smoke test, not a regression gate) and compute recall@K against a *fresh ground-truth* set — positives from today the old model didn't see — to verify the new index retrieves them.
4. **Deploy the user tower.** The user-tower change must be deployed in lock-step; user embeddings from the old tower paired with item embeddings from the new tower will produce meaningless scores.
5. **Flip the serving fleet.** Blue-green: bring up a parallel fleet loaded with the new index + new user-tower; cut over DNS / service-discovery; drain old pods.
6. **Monitor the critical metrics.** Recall@K, candidate-distribution shift (top-K items compared between old and new), p99 latency, and the downstream ranker's loss / AUC / AUPRC. A silent regression in candidate distribution is the common failure — the ranker's loss looks fine but exposure fairness or coverage collapses.
7. **Rollback contract.** Keep the previous artefact + user-tower warm for at least the SLO rollback window (typically 24–72 hours). Rollback is `flip the pointer back`; it must be minutes, not hours.

The parallel to the mod-111 continuous-training module: mod-111 is about *training* a new model continuously; this runbook is about *deploying* the new index. The two modules' handoff is at step 1 (re-encode) and step 4 (deploy user tower).

## Monitoring the ANN index

Four metric classes to instrument.

### Serving-time

- **p50 / p95 / p99 query latency** per shard and aggregate.
- **QPS** per replica and aggregate; saturation at the autoscaler's threshold.
- **top-K distribution.** A histogram of `item_id` appearances in `top-K` across sampled queries. Sudden shifts (one `item_id` suddenly shows up in 50 % of top-Ks) indicate an encoding bug or a runaway promotion.

### Recall / quality

- **Online recall-at-K.** A periodically-sampled *exact* search over a frozen subset of the corpus; compare to the ANN top-K; emit recall as a gauge. This catches silent index corruption or parameter drift.
- **Offline recall sweep.** Run exercise-03-style sweep on each new build before promotion; store `recall_at_100_measured` in the index manifest.
- **Candidate-set drift.** Compare today's candidate distribution to yesterday's on a frozen query set; alert on Jensen-Shannon divergence above a threshold.

### Freshness

- **Age-of-newest-embedding.** The timestamp difference between the most-recent item-tower output and the serving replica's loaded artefact's `built_at`.
- **Delta-index size.** Number of items in the delta; alert if growth outpaces the primary rebuild cadence.
- **New-item recall.** Of items created in the last 24 hours, what fraction appear in any user's top-K retrievals within an hour of their creation.

### Resource

- RAM per pod, peak during index load; p99 of load time.
- Index file size; growth over time.
- CPU utilisation; GPU utilisation if applicable.

## Tuning the serving-time parameters

Each ANN library exposes a *search-time* knob analogous to IVF's `nprobe`:

| Library | Serving knob | Build knob |
|---|---|---|
| FAISS IVF* | `index.nprobe` | `nlist` |
| FAISS HNSW | `index.hnsw.efSearch` | `M`, `efConstruction` |
| ScaNN | `num_leaves_to_search`, `reorder(k)` | `num_leaves`, `score_ah(bits)` |
| hnswlib | `set_ef(efSearch)` | `M`, `ef_construction` |
| Annoy | `search_k` | `n_trees` |

The sweep (exercise 03) measures recall-vs-latency as a function of the serving knob for each build. The **operating point** is picked at the lowest search knob whose recall is above the surface SLA. Running the index at `nprobe = 128` when `nprobe = 16` already gives you 95 % recall is wasted latency.

### Sanity rule: the serving knob is not a hyperparameter to tune

Pick the operating point *once* per build, from the sweep, then keep it fixed. Rolling the knob under live traffic to "chase" quality regressions is a leading indicator of a bad model deploy — which should be a rollback, not a runtime tune.

## Hot-swap at serving time

The reload pattern:

```
state: loaded_index_v2.0
       |
       ├── new artefact lands on object storage (v2.1)
       │
       ▼
new pod boots → mmap v2.1 → warm-up queries → health check passes
                                                    │
                                                    ▼
                               service-discovery points traffic to new pod
                                                    │
                                                    ▼
                            old pod drains, releases v2.0 memory
```

Load time is dominated by mmap page-fault latency; a 2 GB IVFPQ index is seconds. A 27 GB HNSW index is tens of seconds to minutes depending on storage throughput.

Two patterns that go wrong:

- **Loading the new artefact *inside* the live pod.** Doubles memory at load time; risks OOM. Prefer blue-green with separate pods.
- **Switching the pointer without warm-up.** The first queries after a cold load pay page-fault latency; p99 spikes for 30–60 s. Warm-up with a replay of a few hundred logged queries before enabling.

## Streaming update caveats — the HNSW soft-delete trap

Pattern B (incremental HNSW inserts) is operationally seductive. The trap: HNSW's delete is only *soft-delete*. Deleted entries remain as "tombstones" that:

- Still occupy memory.
- Are visited during graph descent (wasted compute).
- Can degrade graph connectivity around high-churn regions.

If your catalog has significant churn (items removed, discontinued, blocked), the HNSW graph needs periodic full rebuilds anyway — usually once the deleted-fraction exceeds 10–20 %. The nightly rebuild from the embedding store (not from the graph itself) is the fix. Monitor `num_deleted / num_vectors` and rebuild on breach.

## Cost budgeting

A back-of-envelope for a 100 M-item retrieval service:

- **Embedding store (lake, versioned).** 100 M × 64 × 4 bytes = 25 GB per model version. Multiple versions × duration retained × compression (Parquet + Zstd) = typically 10–50 GB on object storage. Cheap.
- **Index artefact (IVFPQ).** ~2 GB per model version. Multiple versions kept in object storage for rollback.
- **Serving fleet RAM.** 2 GB per replica × replicas-for-QPS. A single replica handles 1–10 k QPS for an IVFPQ at p99 < 5 ms on a modest CPU; multiply out by target QPS and headroom.
- **Rebuild compute.** Nightly job to encode 100 M items with the item-tower (GPU-batch job: ~minutes to ~hours depending on tower size + hardware) + ANN build (CPU-bound; IVFPQ is minutes at 100 M; HNSW is hours).

Compare against the serving cost of the downstream ranker and the feature store; retrieval is almost always *cheaper* than the fine-rank stage. The engineering cost is in correctness, not compute.

## What to NOT do

- **Do not trust an untested rebuild.** Every index must ship with a measured recall value in its manifest; alerting checks this on promotion.
- **Do not mix model versions in one index.** If any item has an embedding from a different model than its neighbours, the dot-product is meaningless. The rebuild is atomic at the model-version level.
- **Do not ship a user-tower change without an index rebuild.** Even a seemingly "backwards-compatible" architecture change (e.g., different normalisation) breaks the dot-product semantics.
- **Do not tune `nprobe` / `efSearch` under live traffic to patch over quality regressions.** Rollback instead.
- **Do not forget the content-fresh fallback.** The ML retriever will have blind spots for newly-created items. The rule-based retriever is the floor.

## Summary

- Production ANN serving is a lifecycle, not an artefact. Six surfaces: embedding store (source of truth), built artefact (versioned, manifested), serving fleet (sharded CPU, sometimes GPU batch), freshness pipeline (delta + fallback), replay-and-reindex runbook (atomic model-version cutover), monitoring (latency / recall / freshness / resource).
- **Replay-and-reindex** is the one runbook the stack standard must name explicitly — re-encode the catalog with the new model, rebuild the index, validate on logged queries, deploy user-tower and index together, blue-green flip, monitor downstream, and retain rollback for the SLO window.
- **Freshness** is the standard pattern A (delta + nightly merge) + pattern C (content-fresh rule-based fallback). Pattern B (incremental HNSW) is operationally seductive but requires discipline around soft-delete.
- **Monitoring** covers latency, recall (periodic exact-sample sweep), freshness (age-of-newest-embedding, delta size, new-item recall), and resource (RAM, load time).
- **Tuning** the serving-time knob (`nprobe`, `efSearch`, `num_leaves_to_search`, `search_k`) once per build from the sweep; not a live-traffic tune.
- **Hot-swap** via blue-green with warm-up; never mutate an in-flight index.
- **Cost** is typically dwarfed by downstream rank cost; the engineering investment is correctness, not compute.

Exercise 03 runs the sweep that produces the manifest; exercise 04 extends serving to hybrid lexical + semantic retrieval; the stack standard in chapter 09 names the final operating point.
