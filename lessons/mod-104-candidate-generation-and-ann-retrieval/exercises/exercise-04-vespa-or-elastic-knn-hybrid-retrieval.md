# exercise-04: Vespa or Elasticsearch kNN — Hybrid Lexical + Semantic Retrieval

**Estimated effort:** 3 hours

## Objective

Build a hybrid retrieval stack on one of the chapter-07 platforms — either **Vespa** or **Elasticsearch / OpenSearch with kNN** — and compare three fan-in composition rules on a mixed-intent query workload. The output is a running local stack, a hybrid query API, three evaluation runs (dense-only, lexical-only, hybrid), and a defended choice of composition rule.

The exercise forces you to feel the two sides of the chapter-07 argument: BM25 complements dense retrieval on exact-match / long-tail / cold-start, and the fan-in composition rule materially changes recall vs precision.

## Prerequisites

- Chapter 07 (hybrid lexical + semantic retrieval) of this module.
- Exercise 01 — a trained item tower and the item embeddings.
- Docker + docker-compose.
- One of the two platforms chosen upfront: **Vespa** (recommended if the surface will need unified ranking expressions), **Elasticsearch 8.x** (recommended if the org already runs Elastic or OpenSearch).
- A dataset with *both* interaction data (from exercise 01) and item text — titles, descriptions, tags. Amazon Reviews 2023 is strongest; MovieLens-25M is marginal (title-only); a Yelp Open Dataset subset works.

## Problem statement

Stand up the chosen hybrid platform locally. Index the same corpus with both a BM25 lexical field and a dense-vector field using the exercise-01 item embeddings. Implement three hybrid queries: BM25-only, dense-only, and RRF-fused. Evaluate all three on a labelled or logged query workload. Compare and recommend.

## Requirements

### Part A — the local stack

#### Vespa branch

1. `docker-compose.yml` with one Vespa node.
2. An application package under `app/` containing:
   - `services.xml`
   - `schemas/item.sd` defining fields: `item_id` (attribute), `title` (indexed, bm25), `description` (indexed, bm25), `category` (attribute), `embedding` (tensor<float>(x[64])).
   - `search/query-profiles/default.xml` with ranking profiles: `bm25_only`, `vector_only`, `hybrid_rrf`.
3. A feed script `feed.py` that reads the catalog (title, description, category) and the embeddings and POSTs to Vespa via the document API.

#### Elasticsearch branch

1. `docker-compose.yml` with a single-node Elasticsearch 8.x (and Kibana if useful).
2. An index template `templates/item.json` declaring mappings: `title` (`text`), `description` (`text`), `category` (`keyword`), `embedding` (`dense_vector` with `dims=64`, `similarity="dot_product"`, `index=true`).
3. A feed script that bulk-indexes documents with text + embedding.
4. Three stored query templates: `bm25.json`, `knn.json`, `hybrid_rrf.json` (using Elasticsearch's native `rrf` operator).

### Part B — the queries

For both branches, produce three API clients:

1. `search_bm25(query_text, filters, k) -> List[item_id]`.
2. `search_dense(user_embedding, filters, k) -> List[item_id]`.
3. `search_hybrid_rrf(query_text, user_embedding, filters, k) -> List[item_id]` — using the platform's native RRF.

Each client must honour a filter predicate (e.g., `category == books`) and a top-K return.

### Part C — the evaluation

1. **Build a query workload.** Pick ~500 test queries with ground-truth positives. Three sources:
   - **Logged workload.** User histories from exercise 01: use the user's last-5-items as the "query" (concatenate titles for BM25; use the user embedding for dense); the held-out positive is the ground truth.
   - **Mixed-intent synthetic workload.** For each of the following intent categories, author 20 queries by hand or script:
     - Exact-match queries (e.g., "The Hitchhiker's Guide to the Galaxy").
     - Semantic queries (e.g., "cozy mystery novels for winter nights").
     - Long-tail queries (specific authors / categories with few training interactions).
2. **Run all three search clients** on the workload. Record top-20 per query.
3. **Compute recall@10 and recall@20** per intent category for each of the three clients plus a fourth: a hand-implemented RRF over the BM25 and dense client outputs (to verify the platform's native RRF behaves as expected).
4. Report the results as a table per intent category:

   | Intent | BM25-only | Dense-only | Platform RRF | Hand-rolled RRF |
   |---|---|---|---|---|
   | Exact-match | ... | ... | ... | ... |
   | Semantic | ... | ... | ... | ... |
   | Long-tail | ... | ... | ... | ... |
   | Logged | ... | ... | ... | ... |

### Part D — the defended choice

`recommendation.md`: for the (hypothetical or real) surface, pick one of the three production compositions:

- **RRF-only** (default).
- **Weighted-sum with explicit normalisation** (specify the normalisation and `α`).
- **Learned combiner** (sketch the features and training set; not required to train).

Defend the choice with the evaluation results. Include a one-paragraph discussion of the filter-first vs filter-last decision for the chosen platform, and the ingestion-parity invariant (the lexical and dense indices must see the same catalog).

### Part E — deliverables

- `docker-compose.yml`, `app/` (for Vespa) or `templates/` (for Elasticsearch).
- `feed.py`.
- `clients/` with the three search clients and the hand-rolled RRF.
- `eval/` with the workload builder, the evaluator, and `results.md`.
- `recommendation.md`.
- `README.md` with the reproduction steps.

## Starter guidance

- **Pick one platform upfront.** Running both means half the depth. The chapter covers both; pick based on which the org already runs.
- **Use the platform's tutorial as the skeleton.** Vespa's quickstart and Elasticsearch's dense-vector tutorial both ship with working single-node Docker setups; start from them and extend.
- **Verify ingestion parity.** Before running any evaluation, count the documents in the dense index and the BM25 index. They must match. A missing document in one is a silent recall killer.
- **Hand-roll RRF as a check.** The platform's native RRF should match your hand-rolled computation on the same ranked lists; if not, something is wrong (often a tokeniser / analyzer mismatch).
- **Score on intent categories, not aggregate.** The aggregate number hides the whole point of the exercise — different retrievers win on different intent slices.
- **Keep queries fast.** The platform defaults are usually fine; if latency balloons during evaluation, either reduce the workload size or profile a representative query with the platform's explain-mode.

## Acceptance criteria

- One of the two platforms running locally; a single `make up` brings it up and `make down` tears it down.
- 500+ queries evaluated across ≥ 3 intent categories plus the logged workload.
- Four result columns (BM25, dense, platform RRF, hand-rolled RRF) in the recall table; the hand-rolled and platform RRF match within a small numerical tolerance.
- `recommendation.md` picks a composition rule with a defended justification; mentions filter-first vs filter-last; mentions the ingestion-parity invariant.
- The code is runnable on a fresh checkout. Ingest + eval reproduces in under 20 minutes on commodity hardware.

## Stretch goals

- **Learned combiner.** Train a small gradient-boosted model on (`query_id`, `item_id`, `rank_bm25`, `rank_dense`, `retriever_provenance`) → `is_positive` using logged interactions. Compare against RRF on the eval workload.
- **Filter-first vs filter-last sweep.** On the chosen platform, run both policies on the filtered-query subset of the workload and report recall + latency deltas.
- **Second platform.** After finishing the chosen branch, implement the minimal version of the other and compare by the recall numbers on the same workload. Document the ergonomic differences.
- **Learned-sparse variant.** Replace BM25 with a SPLADE-style sparse vector (if the platform supports sparse vectors — Qdrant / Milvus / Elasticsearch ≥ 8.11). Measure recall uplift at the same latency.
- **Explainability demo.** For five hand-picked queries from each intent category, produce a *why this item was retrieved* explanation using the lexical field (highlighted tokens) and the dense field (nearest-neighbours justification).
