# exercise-01: Multi-Team Recsys Roadmap Authoring

**Estimated effort:** 2 hours

## Objective

Author a quarterly multi-team recsys roadmap for a real or hypothesised stack, applying chapter 02's three shapes: team-shape (A / B / C), roadmap-shape (product / technical / risk / research / non-goals), and dependency-shape (named artefacts and deadlines on every edge).

The deliverable is the kind of document another level-40 engineer would recognise as a shippable artefact — one page summary of the roadmap plus a one-page dependency graph — not a theoretical essay.

## Prerequisites

- Chapter 02 of this module.
- mod-101 chapter 01 (role scope) and chapter 04 (cross-peer hand-off contracts).
- mod-111 chapter 06 (release gates) for launch-gate vocabulary.
- mod-112 chapter 09 (regulated verticals) for risk-milestone vocabulary.

## Problem statement

Pick one of the following scenarios (or describe your own with equivalent scope):

- **Scenario A — mid-size consumer streaming.** Two recsys surfaces (home feed, search); roughly 50 engineers in the recsys + platform org; one jurisdiction (EU, bound by DSA Articles 27 and 38); classical two-tower-plus-ranker stack with no generative-recsys commitment yet.
- **Scenario B — commerce marketplace.** Three surfaces (home feed, product-detail "more like this" rail, search); roughly 30 engineers; two jurisdictions (US + EU); an active vendor-pitch pressure to pilot generative retrieval.
- **Scenario C — professional-network platform with a regulated vertical.** Three surfaces including one with employment-matching (NYC LL 144 applies); roughly 40 engineers; active FCRA-adjacent "skill-match" recommendations that counsel wants clarified.

Author the Q+1 (next quarter) roadmap for the chosen scenario.

## Requirements

### Part A — team-shape decision

Write one page naming:

1. The team-shape you have inherited (A, B, or C from chapter 02) or would propose if starting from scratch.
2. The specific failure mode you expect to manage for the chosen shape, with at least one concrete leading indicator you will watch.
3. The one re-org *you would not do this quarter*, with the reason. (Chapter 02: evolve team-shape rarely.)

### Part B — the quarterly roadmap document

Produce a roadmap in the template from chapter 02:

- **Product milestones** (2 – 4) with named owner, launch gate, and dependencies. Launch gates must be quantitative where possible (e.g., offline NDCG ≥ +X, A/B window and bands, group-disaggregated metric floors).
- **Technical milestones** (2 – 4) enabling the product milestones.
- **Risk milestones** (at least 2) — regulatory and operational. Each with a specific deadline (date or named trigger) and an owner.
- **Research track** (1 – 2 line items) decoupled from the quarter's commitments; each stating what evidence would move it to the ship track.
- **Explicit non-goals** (at least 3). Named, so the roadmap can refuse "just one more thing" with a template rejection.

### Part C — the dependency graph

Produce a text or diagram rendering of the dependency graph:

- Every edge from a technical or risk milestone to a product milestone annotated with: the artefact that crosses the edge (a feature, an API, a dataset, a dashboard — *not* "progress"), the target date, and the risk of slip.
- No cycles. A cycle is a team-shape smell.
- No dependencies without an artefact. "We'll coordinate" is not an artefact.

### Part D — the risk-milestone track

For each risk milestone, write one paragraph naming:

1. The specific regulation or operational risk it addresses (DSA Article 27 refresh, LL 144 annual audit, COPPA detection-rule update, a specific operational control, etc.). mod-112 chapter 09 is the inventory.
2. The current state (if a refresh) or the baseline (if first-time).
3. The engineering artefact that will exist at the end of the quarter.
4. The peer owner (`ai-risk-engineer`, `ai-privacy-engineer`, counsel) and the handshake.

### Part E — reflection

A half-page reflection answering:

- Which single decision in the roadmap do you expect to be the most-debated at the quarterly roadmap-review meeting (chapter 02)? What is the evidence you will cite?
- Which milestone's dependency is most at risk of slipping and why?
- Which explicit non-goal was the hardest to commit to in writing?

## Starter guidance

- **Scope first.** Before writing milestones, write a one-paragraph scope statement — which surfaces, which teams, how many engineers, which jurisdictions. A roadmap without a scope statement drifts.
- **Launch gates are quantitative.** "Ship v4 of the ranker" is not a milestone; "Ship v4 of the ranker, launch-gate: offline NDCG ≥ +0.5 % with A/B primary CTR in a ±0.3 % band and exposure-parity ratio ≥ 0.80" is.
- **Explicit non-goals are the distinguishing artefact.** A first-time staff roadmap often has thin non-goals. Write at least three. The non-goals are where the quarter's focus is defended.
- **Keep the document short.** The *summary* fits on one page; the *dependency graph* fits on one page; the risk-milestone paragraphs fit on one page. If the roadmap document is longer than four pages total, re-scope.

## Acceptance criteria

- The deliverable has five sections (team-shape, roadmap, dependency graph, risk-milestone paragraphs, reflection), each matching the requirements above.
- Every product milestone has a *quantitative* launch gate.
- Every dependency-graph edge has a named artefact and a target date.
- At least two risk milestones are present, each with a specific regulation or operational control and a named peer owner.
- At least three explicit non-goals are named.
- The reflection answers all three prompts in Part E with specific claims, not generic statements.

## Stretch goals

- **Compare two team-shapes.** Write a short appendix (half a page) laying out how the roadmap would differ under team-shape A vs. B (or A vs. C) for the same scenario. Name the trade-off.
- **Two-quarter view.** Extend the roadmap to a Q+1 and Q+2 view. The Q+2 view is directional — technical milestones named but less-committed launch gates. This is the first move toward a six-month roadmap that principal-level framing (chapter 09) can read.
- **Dependency-graph animation.** If you have tooling (`mermaid`, `graphviz`, or a drawing tool), produce a visual dependency graph as a stretch deliverable. The visual version is often what the exec briefing (chapter 05 Audience 5) uses.
- **Simulate a review.** Walk the roadmap with a peer (or role-play) and note which milestones took the most pushback. Attach the notes.
- **Decision-journal entry.** Write a chapter-07-template decision-journal entry for the single highest-stakes call on the roadmap. Attach to the deliverable.
