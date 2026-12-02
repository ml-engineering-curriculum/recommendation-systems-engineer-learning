# Authoring the Retrieval-Stack Standard

## Motivation

Chapters 01–08 built the pieces. This chapter is about the **artefact a level-40 engineer produces**: a written retrieval-stack standard that the organisation adopts. The standard is the point where the many decisions covered in previous chapters — encoder family, loss, negatives strategy, ANN library and index parameters, freshness strategy, hybrid lexical fan-in, replay-and-reindex playbook — are collapsed into a durable document that other engineers build to.

This chapter's output is not a model or an index. It is a *document*. The chapter walks the sections that document contains, with pointers back to the chapters that argue each decision.

A level-40 engineer owns this standard. It is the retrieval equivalent of mod-103 chapter 08's feature datasheet: the artefact that converts individual research/engineering decisions into organisational policy. It survives team turnover.

## Why the standard matters

Four forces push the retrieval stack toward entropy if it is not written down:

- **Multiple surfaces, multiple teams.** A medium-large recommendations org has 3–10 retrievers across home, search, related-items, notifications, ads. Each team will reinvent the stack if there is no reference.
- **Cross-cutting infra.** The ANN cluster (chapter 05), the hybrid platform (chapter 07), and the embedding store (chapter 05) are shared services. Different conventions across teams cause conflicting demands on the platform peer (mod-103 chapter 09).
- **Rollout risk.** The replay-and-reindex runbook (chapter 05) is the single most consequential operational procedure the retrieval team owns. Teams that don't have a written runbook execute it badly under time pressure.
- **Audit requirements.** Fairness and governance (mod-112) and online experimentation (mod-110) read the retrieval provenance log. Teams whose fan-in composition isn't documented can't answer regulators or auditors when asked.

A written standard is not bureaucracy; it is the only way the retrieval infra scales past one or two engineers.

## The standard's sections

Every production recsys team should have a document with (at least) these ten sections. The level-40 engineer *authors* it — then iterates with the ranker owners, the ML platform peer (mod-103 chapter 09), and governance.

### 1. Scope and surfaces

Which surfaces the standard applies to:

- Primary surfaces (home feed, search, related-items, email digest, notifications).
- Out-of-scope surfaces (ads, which often have their own retrieval stack; exploration-bandit stages, which have their own retrieval; rule-only surfaces).
- Per-surface summary row: expected QPS, latency budget, catalog size, candidate-set size target, freshness class.

### 2. Encoder family — two-tower, graph, or both

From chapter 02 (two-tower) and chapter 06 (graph):

- **Default:** two-tower is the organisation-wide default.
- **When graph:** the explicit criteria for adopting a graph retriever — item-features-weak, dense-neighbourhood, side-info-poor cold-start. Chapter 06's test.
- **Architecture pin:** embedding dimension `d` (e.g., 64), L2-norm (yes), temperature `τ` (e.g., 0.1), tower depth and width (e.g., user: 3-layer MLP with [256, 128, 64]; item: 2-layer MLP with [128, 64]).
- **Framework pin:** TFRS, PyTorch native, or framework-agnostic (e.g., a shared embedding library).
- **Open-source references:** cite chapter 02's TFRS skeleton and the paper references the org will anchor on.

### 3. Loss and negatives strategy

From chapter 03:

- **Loss:** sampled softmax (vs margin vs BPR). Default: sampled softmax with Yi et al. 2019 sampling-bias correction.
- **In-batch negatives:** batch size, `remove_accidental_hits`, correction applied.
- **Mixed negatives:** proportion of batch replaced by mixed negatives (e.g., 20 %), proposal distribution (e.g., `p^0.75` power-of-popularity), correction applied.
- **Hard negatives:** source (online vs offline), cadence of offline refresh (e.g., weekly), ratio to easy negatives (e.g., 1:5), freshness guard (invalidate on new checkpoint promotion).
- **Positive construction:** deduplication against user history, positive-pair weighting (if used, e.g., Airbnb's booked-vs-rejected).

### 4. Feature inputs

From mod-103 (feature stores) and this module's chapters 02, 06, 08:

- **User-side features.** The row-by-row list from the mod-103 feature hierarchy that the user tower consumes. Explicit pin of the feature-service version.
- **Item-side features.** Same for the item tower. Content embeddings (NLP, CV) pinned to the upstream peer's version.
- **Context features.** Which request-time features are in the tower input.
- **Sequence features.** If sequence modelling is used (mod-106 territory), the sequence length cap and the encoder.

### 5. ANN library and index parameters

From chapters 04 and 05:

- **Library:** FAISS, ScaNN, HNSW (hnswlib), Annoy, or a vector-database backend (chapter 07 options).
- **Index family and parameters:** e.g., `IndexIVFPQ(nlist=16384, m=16, nbits=8)` with `nprobe=16` at serving.
- **Composite indices:** if used (e.g., HNSW-over-PQ), specify.
- **Memory budget:** per-replica RAM target.
- **Build cadence:** daily, hourly, event-driven.
- **GPU vs CPU:** at build time and serving time.
- **Manifest convention:** the index manifest fields (chapter 05).
- **Shard scheme:** `S = ...`, re-sharding policy.

### 6. Freshness strategy

From chapter 05:

- **Pattern:** A (delta + nightly merge), B (incremental HNSW), C (content-fresh fallback), or A+C composition.
- **Delta index parameters** if pattern A: size budget, merge trigger.
- **Streaming-encoder cadence** if applicable.
- **Age-of-newest-embedding SLO:** e.g., p95 < 1 h; p99 < 4 h.
- **New-item recall SLO:** e.g., 90 % of new items appear in some user's top-K within 2 h of creation.

### 7. Hybrid lexical fan-in

From chapter 07:

- **Platform:** Vespa, Elasticsearch / OpenSearch kNN, Qdrant, Milvus, Weaviate, or raw library + bespoke fan-in.
- **Lexical retriever:** BM25 defaults (`k1`, `b`); or learned-sparse (SPLADE, uniCOIL) if adopted.
- **Composition rule:** RRF (with `k = 60` default) is the org default; learned-combiner is a per-surface upgrade; quota-based is the fallback.
- **Rule-based side retrievers:** trending, recent-interactions, editorial — which exist, their quotas.
- **Filter-first vs filter-last:** policy for policy filters (chapter 07).
- **Provenance logging schema:** `(request_id, retriever_source, item_id, rank)` into the audit log.

### 8. Multi-interest and diversity

From chapter 08:

- **Multi-interest:** adopted or not. If adopted: `K` (fixed or adaptive), encoder (routing vs self-attentive), training score (max-over-K), serving fan-out budget.
- **Diversity:** applied at retrieval (per-interest fan-in) or at rerank (MMR, DPP, or taxonomy quotas in a downstream module). The *one place* diversity is applied, with the parameter pins.
- **Interest-head monitoring:** head-utilisation balance and set-overlap monitoring.

### 9. The replay-and-reindex runbook

From chapter 05:

A step-by-step document, not a prose description:

1. Pre-flight checks. Embedding-store version readiness. Compute capacity.
2. Re-encode the catalog with the new model. Pin the item-tower version. Emit to a versioned embedding store path.
3. Build the new index artefact. Validate on a held-out ground-truth sample. Write the manifest.
4. Replay logged queries. Compute recall@K deltas vs the previous index. Alert on regressions beyond the threshold.
5. Deploy the user tower and the index together to a blue-green replica fleet.
6. Warm the new fleet with replayed queries before cutting traffic.
7. Flip the traffic pointer. Monitor latency, recall, candidate-distribution shift, downstream ranker loss for the SLO window.
8. Rollback contract: how long the previous artefact + user-tower remain warm; the command to flip back.
9. Retire the previous artefact after the retention window.

Every surface runs through this runbook on every retrieval model change. The checklist exists so a tired engineer on-call at 2 AM can execute it correctly.

### 10. Observability and SLOs

From chapter 05 and mod-110:

- **Latency SLOs:** p50, p95, p99 per surface.
- **Recall SLOs:** recall@K on the periodic offline sweep; recall-at-the-ranker-boundary from the mod-110 online eval.
- **Freshness SLOs:** age-of-newest-embedding, delta index size, new-item recall.
- **Quality SLOs:** candidate-distribution drift threshold, top-K Jensen-Shannon divergence threshold.
- **Alerts:** who gets paged, with runbook links.
- **Audit log fields:** per-item retrieval provenance (chapter 07).
- **Dashboards:** canonical retrieval dashboard URLs.

## The document's hygiene

- **Versioning.** The standard carries a `v1.0`, `v1.1`, etc. version. Decisions change over time; the version lets consumers pin against a specific snapshot.
- **Review cadence.** Quarterly review by the authoring engineer with ranker-owner, platform-peer, and governance.
- **Deviation log.** When a surface deviates (e.g., ads retrieval uses a different negatives strategy), the deviation and its justification are recorded on the surface's row in section 1. A deviation without a written justification is a bug.
- **Links out.** The standard references and does not restate the primary source material: chapter numbers in this repo; paper citations; mod-103 feature-hierarchy document; mod-110 experimentation framework.

## The relationships to other level-40 standards

A level-40 Recommendation Systems Engineer authors several standards in addition to this one. The ones this document directly interfaces with:

- **Feature-hierarchy standard** (mod-103 chapter 01 exercise 01 artefact + chapter 08 datasheets). This standard reads the feature hierarchy as an input in section 4.
- **Recsys model card** (mod-103 chapter 08). The retrieval model's card is authored by the retrieval owner; it cites this standard.
- **Online-experimentation protocol** (mod-110). Experiments are run under the SLOs section 10 pins.
- **Responsible-recsys / fairness standard** (mod-112). Fairness constraints and auditing rules read the provenance log section 7 defines.
- **Serving / MLOps release checklist** (mod-111). The replay-and-reindex runbook (section 9) is referenced by the continuous-training release checklist.

The retrieval stack standard is the retrieval-side column in the organisation-wide recsys policy matrix. The staff-scope module (mod-113) is where multiple such columns compose into a staff-level program.

## The one-page summary

A good retrieval standard has a one-page summary that fits on a slide:

```
Retrieval Stack Standard  v1.2

Encoder:   two-tower, d=64, L2-norm, τ=0.1
Loss:      Yi et al. sampled softmax; +20% mixed-uniform; +5% online-hard;
           weekly offline-hard refresh
ANN:       FAISS IVFPQ(nlist=16384, m=16), nprobe=16; p99 <4 ms
Freshness: delta HNSW (A+C), newest-emb p95 <1 h, new-item recall p99 ≥90 %
Hybrid:    Elasticsearch kNN + BM25; RRF with k=60
Fan-in:    dense 800 / lexical 400 / trending 100 / recent 200
           dedup → 1 500 candidates
Multi-int: ComiRec-SA K=4 for premium users; single-vector otherwise
Diversity: applied at retrieval via per-interest fan-in; MMR off at this stage
Reindex:   quarterly model; weekly re-encode; replay-and-reindex runbook v2
SLO:       retrieval p99 ≤ 8 ms; recall@100 ≥ 0.92 on offline sweep
Audit:     (request_id, retriever_source, item_id, rank) to recsys.audit.retrieval
```

Everything below that one-page summary is backup. The one-page summary is the artefact newcomers to the team actually read.

## What this chapter has NOT covered

- The **how** of each decision — chapters 01–08 already did that.
- The **specific numbers** your org should pick — the standard is a decision document; the numbers are surface-specific. Exercise 01–04 produce the data you need to pick them.
- The **organisational process** of adopting a standard — reviews, approvals, versioning in a wiki / repo. That is a mod-113 concern.

## Summary

- The retrieval-stack standard is the artefact a level-40 engineer *produces*. It is a document that pins the many retrieval decisions in one place.
- Ten sections: scope and surfaces, encoder family, loss and negatives, feature inputs, ANN library and parameters, freshness strategy, hybrid lexical fan-in, multi-interest / diversity, replay-and-reindex runbook, observability and SLOs.
- Hygiene: versioned, quarterly reviewed, deviation log, link-out to source material.
- Interfaces with the mod-103 feature hierarchy and model card, mod-110 experimentation protocol, mod-111 release checklist, mod-112 fairness standard.
- A good standard ships with a one-page summary that fits on a slide — the page newcomers actually read.
- The standard is not bureaucracy; it is the only way retrieval infra scales past one or two engineers.

The level-40 engineer leaves this document behind when they move roles. That is the point of the module.
