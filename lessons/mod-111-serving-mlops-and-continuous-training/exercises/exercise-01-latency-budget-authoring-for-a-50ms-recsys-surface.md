# exercise-01: Latency Budget Authoring for a 50 ms Recsys Surface

**Estimated effort:** 2 hours

## Objective

Author a **publishable latency budget** for a hypothetical 50 ms P99 recsys surface, grounded in chapter 01's framework. Produce the artefact a level-40 engineer would hand a product owner and a cross-team on-call rotation: a one-page budget table, a dependency graph showing the critical path, an instrumentation plan, and a "what we will not promise" section explaining the three-way trade among latency, cost, and quality.

The exercise is intentionally not a code exercise. The deliverable is a *document* that a cross-functional audience can read and sign off on; it is the surface-SLO contract the module's remaining exercises refine against.

## Prerequisites

- Chapter 01 of this module.
- Familiarity with the mod-101 cascade (feature fetch → candidate generation → ranker → reranker).
- A rough sense of a surface you can anchor the exercise on (your own project's, a public industry blog post, or the fictional surface described in the problem statement).

## Problem statement

You are the level-40 Recommendation Systems Engineer on a social-feed surface serving ~500 k requests per second globally at peak. The product owner has announced a **P99 ≤ 50 ms serving-side** SLO. The surface already runs:

- A feature-fetch tier backed by DynamoDB + a per-pod cache.
- A candidate-generation tier with two retrievers — a two-tower ANN (sharded FAISS IVFPQ) plus a rule-based side retriever.
- A DLRM-family ranker served on Triton with TensorRT.
- An MMR-based reranker.
- Per-request logging and a shadow pipeline that captures impressions.

Your task: author the latency budget and surrounding governance document.

## Requirements

### Part A — the budget table

Produce a table similar to the chapter-01 example, filled in for *your* chosen surface. Rows should include at minimum:

1. Ingress / auth / routing.
2. User-side feature fetch.
3. Candidate generation (specify whether ANN and side retrievers run in parallel).
4. Item-side feature fetch for candidates.
5. Ranker inference (break the ranker into pre-process, embedding lookup, forward, post-process).
6. Reranker / diversity / business rules.
7. Response assembly + egress.
8. **Headroom.**

Each row must have:

- A declared P99 budget in milliseconds.
- A one-sentence explanation of what spends it (which component, which upstream dependency).
- An owner — the team or rotation accountable for that line.

### Part B — the dependency graph

Draw (ASCII or diagram) the dependency graph for a single request, showing:

- Which stages run in parallel.
- Which stages are on the critical path.
- Where the request waits for a fan-out to complete (specifically the ANN gather).

Annotate each node with its budget line from Part A. Compute both the serialised sum and the critical-path sum; explain the difference.

### Part C — the instrumentation plan

Name the four telemetry classes the budget demands (per-stage P50/P95/P99 histograms, critical-path annotation, SLO burn-rate alerts, cost per 1 000 requests). For each:

- Which tool emits it (OpenTelemetry, Prometheus, Datadog, custom — pick one).
- Which metric name / schema.
- Which threshold / alert rule fires.
- Who gets paged.

### Part D — the three-way trade statement

In one page or less, write what the budget is **not** promising. Example questions to answer:

- What quality costs is the surface paying to hit 50 ms? Name at least two (ANN `nprobe` capped, ranker size capped, user-history window truncated, diversity re-rank limited, etc.).
- What cost increases would buy the next 5 ms of headroom or the next 1 % recall improvement?
- Under what conditions would the budget be renegotiated (new product requirement, new hardware, new serving stack)?

### Part E — the two alternate budgets

Produce two alternate budget tables alongside the main one:

- **The 10 ms variant** — compressed for an ads-exchange-style deadline. Name every row that must shrink and what quality / cost cost it incurs.
- **The 100 ms variant** — relaxed for a surface with more tolerant latency. Name the quality improvements and cost savings the relaxation unlocks.

The point is to show the level-40 engineer *can* reason about budgets as a function of the product constraint, not just fill one in.

## Starter guidance

- Use the chapter-01 example table as a *reference*, not a cut-and-paste. Your surface differs.
- Numbers should be defensible from public industry references (Meta, Google, Pinterest, Airbnb, Twitter engineering blogs) or from measurement; where you are guessing, say so.
- A reviewer should be able to read the document in 10 minutes and know what they would say "no" to.
- The instrumentation plan is where the budget becomes enforceable; a budget without instrumentation is a wish list.

## Acceptance criteria

- Part A's table sums to 50 ms along the critical path, with ≥ 5 ms headroom.
- Part B's dependency graph correctly distinguishes parallel from serial stages and identifies the critical path.
- Part C's instrumentation plan names concrete metric names, thresholds, and ownership — not "we will add alerts."
- Part D's trade statement is specific — "we cap ANN `nprobe` at 32, which costs ~2 % recall@100 vs the reasonable ceiling" is specific; "we trade some quality for latency" is not.
- Part E's alternate budgets show substantive reasoning, not just row-wise multiplication.
- The document is < 4 pages and could be signed off by a product owner without a translator.

## Stretch goals

- **Add a capacity table** alongside the budget — for the chosen QPS at the chosen latency on the chosen hardware, name the replica count per stage, the daily GPU-hours, the RAM footprint, and the cost per 1 000 requests. The capacity table is the complement to the latency table (chapter 01 mentions it; chapter 02 + 03 will refine it).
- **Author the SLO policy document** — not just the alert rule, but the escalation path: who is paged on SLO breach, who approves the error budget's "spend," how a release that violates SLO is handled.
- **Draft the cross-peer contracts** — mod-101 chapter 04's shape, specialised for this surface. Specifically the contract with the feature-fetch tier (mod-103) and the ANN serving tier (mod-104 chapter 05).
- **Prototype one instrumentation piece** — write the actual OpenTelemetry-span annotation code for the critical-path flag; show that the sum-of-flagged-spans equals wall-clock request time in a trace.
- **Publish it** — open a draft PR against a mock "stack standard" document in your repo; have a peer review it as if they were the product owner.
