# The Latency Budget for a Recsys Surface

## Motivation

A recsys surface is a cascade: feature fetch → candidate generation (ANN retrieval) → ranker inference → reranker / business-rule layer → response. Every stage spends a share of a single P99 budget that the product owner sets — typically somewhere between **10 ms** (ads auctions, exchange-side bidders, keyboard autocomplete) and **50 ms** (home feed, search, short-video feed) on the serving side, with another 100–500 ms available downstream for page rendering and transport.

The level-40 Recommendation Systems Engineer owns that budget. If every stage's owner "takes 15 ms" by default, the stage count blows the surface SLO before anything is measured. The budget is a *contract*: each stage declares a P99, each stage has instrumentation that proves it, and each stage's SLO is what ranking-algorithm decisions, model-size decisions, and index-parameter decisions are measured against.

This module opens with the budget because every other chapter — TorchRec sharding (chapter 02), ANN topology (chapter 03), inference server choice (chapter 04), continuous-training cadence (chapter 05), the release gate (chapter 06) — makes sense only as a response to a specific budget line.

## Why P99, and why "serving-side"

Three choices are worth making explicit up front.

### P99, not mean, not P50

The user experience of a feed is dominated by its *worst* retrievals, not its *average*. A P50 of 12 ms with a P99 of 400 ms is a product that buffers every tenth scroll. P99 is the budget variable; P50 is a diagnostic. P99.9 matters for ads auctions (exchange-side bidders that time-out drop bids silently) but is usually overkill for a feed — reserve it for stages whose downstream *consumer* also measures P99.9.

### Serving-side, not end-to-end

Serving-side means "from receipt of the request at the recsys gateway to emission of the response." It excludes the client → gateway network and client-side rendering, both of which belong to other owners (frontend, mobile SRE, CDN). This separation keeps the budget negotiable with those owners rather than silently absorbing their jitter.

### The ranker budget *is* the model budget

Rankers are the one stage whose latency is model-shape. Every architecture decision — number of embedding tables, number of dense MLP layers, number of cross features, sequence length for the user-history encoder, number of tasks for multi-task heads — has a direct latency implication. A ranker that cannot fit its stage of the budget *is a different ranker*, and a model that cannot fit budget is a model that will not ship. This is why the budget lives upstream of training in a level-40 program.

## A worked budget for a 50 ms feed surface

Assume a social-feed surface with a serving-side SLO of **P99 ≤ 50 ms**. A representative decomposition — the one every engineer should be able to sketch on a whiteboard:

| Stage | P99 budget | What spends it |
|---|---|---|
| Ingress + auth + routing | 2 ms | gateway, authz, header parsing |
| Feature fetch (user side) | 6 ms | online store round-trip (DynamoDB / Redis / Cassandra / Aerospike); real-time feature compute; mod-103 chapter 05 |
| Candidate generation (ANN + rule-based side retrievers, in parallel) | 8 ms | ANN gather + merge; chapter 03 |
| Item-side feature fetch for candidates | 6 ms | batched read of per-item features for ~1 000 candidates; often fused with scoring |
| Ranker inference | 15 ms | DLRM-family model; embedding lookup + MLP + interaction; chapter 02 + 04 |
| Reranker / diversity / business rules | 6 ms | rule engine, MMR / DPP, exploration bandit (mod-108) |
| Response assembly + egress | 2 ms | serialisation, log emission, cross-cutting policy enforcement |
| **Serialised sum** | **45 ms** | |
| **Headroom** | **5 ms** | GC pauses, autoscaler cold-pods, tail-of-tail jitter |

Three things to notice.

**Parallelism counts against the walking-sum.** Candidate generation and user-side feature fetch can start concurrently — the user embedding is one of the features. If both overlap, you pay the *max* of the two, not the sum. The budget table above assumes they are serialised (feature fetch feeds the user embedding into the ANN); if the ANN uses an in-request-cached embedding, the table changes.

**Dependencies push the critical path.** The ranker depends on both candidate generation (for the item list) and feature fetch (for both sides' features). The ranker is almost always on the critical path. Changes to the critical path are negotiated across teams; changes off the critical path cost nothing to the surface SLO even if they add real latency.

**Headroom is not slack to fill.** The headroom line absorbs GC pauses, page-fault latency on a cold replica, autoscaler-induced tail, kernel scheduling jitter, and the occasional network blip. An ops-stable surface runs with 5–10 ms of headroom. A surface with zero headroom pages the on-call on every release.

## The 10 ms case — ads and exchange bidders

Ads auction stacks run against external deadlines: an exchange's RTB spec typically caps bidder response at **100 ms** end-to-end, often with a 50 ms soft cap, which compresses the serving-side budget to **10–20 ms**. In that regime:

- The ANN recall / latency frontier (chapter 03) is pushed hard — IVFPQ with aggressive `nprobe` or a ScaNN at small `num_leaves_to_search`, not HNSW at `efSearch = 256`.
- The ranker is either a much smaller model, an LR / GBDT fallback, or a distilled student of the main ranker.
- Feature fetch co-locates with serving (in-process stores) — a 2 ms Redis round-trip is a quarter of the budget.
- Candidate set is narrower — a few hundred candidates rather than a few thousand.

The engineering trade is explicit: at 10 ms you buy lower latency with worse recall, a smaller model, less exploration, and less diversity. The product owner must agree to that trade; "faster *and* higher quality" is not an engineering deliverable, it is a budget violation that will surface later.

## Decomposing a stage's own budget

Each stage's owner further decomposes. For the ranker at 15 ms:

| Sub-stage | P99 | What spends it |
|---|---|---|
| Request + batch assembly | 1 ms | collate candidates, pack features into tensors |
| Embedding lookup | 3 ms | sparse gather across sharded tables; chapter 02 |
| Dense forward pass | 8 ms | MLP + feature interaction + heads |
| Post-processing | 1 ms | calibration, normalisation, per-task scaling |
| Transport out of inference server | 2 ms | serialise logits, hand back to caller |

The decomposition is the ranker owner's *internal* contract. The surface owner sees only the 15 ms line; the ranker owner has eight budget lines internally and can trade among them. This is the shape of cost-ownership that mod-101 chapter 04 introduces and mod-113 generalises.

## Tail latency, concurrency, and the *fan-out = fan-in* pitfall

Three operational realities a level-40 engineer must name:

### Tails compound under fan-out

If a request fans out to **N** downstream calls and waits for all of them, the slowest call dominates. With N = 10 and each call P99 of 5 ms, the aggregate P99 of the *slowest-of-ten* is often ~15–25 ms, not 5 ms. The classic Dean & Barroso treatment (*The Tail at Scale*, CACM 2013) names the pattern and the standard mitigations — hedged / backup requests, partial-result tolerance, tied requests, selective replication.

The ANN gather in chapter 03 is the recsys instance: fan out to **S** shards, wait for all, merge. S shards mean a slowest-of-S problem. The counter-measures (hedged on slow shards; partial-result tolerance that returns top-K even if 1 of 10 shards is missing) are design decisions, not bug-fixes.

### Throughput and latency trade

A GPU inference server is throughput-optimal when batches are large and latency-optimal when batches are small. The ranker's effective P99 is driven more by the *batching policy* (chapter 04) than by raw model FLOPs. A 15 ms P99 budget for a ranker at batch size 64 means dynamic-batching window ≤ ~5–8 ms, not 50 ms "for throughput."

### Fan-out ≠ concurrency ≠ parallelism

A stage that issues 1 000 feature-fetch RPCs across 20 connections is fan-out 1 000 with concurrency 20. The latency floor is 1 000 / 20 = 50 fetches per connection serialised → rounds-of-RTT latency, not one-RTT latency. This is the single most common "feature fetch is slow" diagnosis: engineers measure the connection RTT, not the connection-depth-adjusted RTT.

## The SLO triangle — latency, cost, and quality

Every budget is three-dimensional. Pick two:

- **Latency + quality** → cost rises (more replicas, larger GPUs, more aggressive caches, hotter indices).
- **Latency + cost** → quality falls (smaller model, lower-recall ANN, less diversity re-rank).
- **Quality + cost** → latency rises (deeper model at the batch-throughput-optimal window; slower retrieval with more candidates).

A level-40 engineer's job is to make the trade explicit and to measure where the surface sits on each axis. The bandit / exploration work (mod-108) and the off-policy evaluation work (mod-107) feed quality measurements; the MLPerf DLRM comparator (chapter 07 of this module) grounds the cost / latency axis against a cross-vendor floor.

## Instrumenting the budget

Four classes of telemetry the budget demands:

1. **Per-stage P50 / P95 / P99 histograms.** Not means. Not averages-of-means. Open-source choices: OpenTelemetry traces with the sum-of-span-durations rolled into histograms, Prometheus histograms, or a vendor APM (Datadog, Dynatrace, Honeycomb). Trace-level fan-out should be preserved — a trace that collapses the N=10 shard gather into one span loses the tail-of-tails diagnostic.
2. **Critical-path annotation.** Each span carries a "critical-path" flag; the aggregator reports the serialised critical-path sum alongside the wall-clock request time. The two should agree within noise; drift means the dependency graph the engineer *believes* is not the graph *in production*.
3. **SLO burn-rate alerts.** Google SRE's *Site Reliability Engineering* book names the pattern: alert on the *rate* of SLO error-budget consumption, not on a static P99 threshold. A P99 breach on three consecutive minutes is a different page than a slow drift over three days.
4. **Cost per 1 000 requests.** Instrumented at the cluster-autoscaler level: GPU-seconds, CPU-seconds, RAM-GB-hours, egress-bytes per 1 000 serving requests. Without this, latency wins at any cost look identical to latency wins at reasonable cost.

## Latency budget vs capacity plan

The budget answers "how slow can one request be?" The capacity plan answers "how many requests per second can we serve?" Both live in the same document because they constrain each other:

- A model at 15 ms per-request on a shared GPU batches poorly; you buy more GPUs, not a smaller model.
- An ANN shard that holds a 50 GB index can serve 10 k QPS on CPU; raising QPS to 50 k means five replicas or a smaller index (chapter 03).
- A feature store with P99 6 ms at 100 k QPS may be P99 40 ms at 500 k QPS; the capacity floor pushes the latency ceiling.

A capacity / cost / latency table is the level-40 artefact. It is a single document, versioned alongside the stack standards (mod-104 chapter 09, mod-105's equivalent). Mod-113 names it at the program-leadership level; this module is where you write it for serving.

## What to NOT do

- **Do not budget by mean.** Means are debuggable, not SLO-bounding.
- **Do not add stages without reclaiming budget.** A new reranker that "only takes 4 ms" is not free — it is a 4 ms reduction in every other stage's budget unless the parent SLO was renegotiated.
- **Do not confuse P99 of a stage with P99 of the request.** The request P99 is bounded by the max of the critical-path stages' P99s *of the same requests*, not the sum of each stage's independently-measured P99.
- **Do not ship without instrumentation.** A stage with no histogram is a stage with no budget; it absorbs whatever is left and finger-points on incidents.
- **Do not let headroom go to zero.** Headroom absorbs tail; a zero-headroom surface pages on every release.

## Summary

- The serving-side latency budget — P99 at the gateway-to-response layer — is the core contract a level-40 engineer owns for a recsys surface.
- A 50 ms budget decomposes into ingress, feature fetch, candidate generation, feature fetch for candidates, ranker, reranker, egress, and a few milliseconds of headroom; a 10 ms ads-auction budget compresses every line and forces smaller models, aggressive ANN settings, and in-process stores.
- Parallelism and critical-path dependencies, not the serialised stage sum, decide the request P99. The ranker is almost always on the critical path.
- Tail latency compounds under fan-out; shard-gather stages must plan for slowest-of-S and use hedged / partial-result patterns.
- The budget is three-dimensional: trading latency, cost, and quality is explicit, not implicit.
- Instrumentation — per-stage histograms, critical-path annotation, SLO burn-rate alerts, cost per 1 000 requests — is the budget's enforcement layer.
- The latency budget and the capacity plan live in the same document.

Chapter 02 picks up with the single most expensive component of ranker latency: the embedding tables, and the sharding / cache-hierarchy patterns (TorchRec, HugeCTR HPS) that make them fit the budget.
