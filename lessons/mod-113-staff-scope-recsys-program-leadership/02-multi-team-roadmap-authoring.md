# The Multi-Team Recsys Roadmap — Team-Shape, Roadmap-Shape, Dependency-Shape

## Motivation

A recsys product that serves a non-trivial surface does not fit in a single team. Even a narrow surface — one feed, one search result, one notification queue — requires feature-store work, candidate-generation work, ranking work, serving work, experimentation work, and governance work in parallel. On a mature product company, that is anywhere from four to eight engineering teams, plus product management, plus a data-science or analytics counterpart, plus legal / risk partners.

The level-40 staff engineer's job is to make all of that *coherent*. Coherent means three things:

- **Team-shape** — the teams are sliced in a way that makes ownership obvious and handoffs small.
- **Roadmap-shape** — the per-quarter roadmap of each team adds up to product milestones the exec and the governance board recognise.
- **Dependency-shape** — the dependency graph between teams is explicit, acknowledged, and has fewer sharp edges than the alternative shapes you could have chosen.

Get any of the three wrong and the roadmap drifts. "Our Q3 was a wash — the ranker team was blocked on the feature-store team the whole quarter" is almost always a *team-shape* failure first, a *dependency-shape* failure second, and only occasionally the technical failure it looks like at standup.

## Team-shape — how to slice the recsys org

Three team-shapes recur in the industry. None is universally right; each has a failure mode that only becomes obvious after you have lived with the shape for a year.

### Shape A — slice by stage

The most common shape. One team per stage of the cascade:

- **Feature-store team.** Owns the online + offline parity plumbing, the event schema, the feature-value backfill, the point-in-time join. Depth in mod-103.
- **Candidate-generation team.** Owns the retrieval stack — two-tower, graph, ANN index, cold-start retrieval. Depth in mod-104.
- **Ranking team.** Owns the deep ranker and the multi-task heads. Depth in mod-105, mod-106.
- **Reranking + policy team.** Owns the responsible-recsys rerankers (mod-112 chapter 04, 05), the bandits / exploration policy (mod-108), the business-rule filters.
- **Experimentation + metrics team.** Owns the A/B platform, the launch gate, the holdout infra, the counterfactual estimators (mod-107, mod-110).
- **Serving / MLOps team.** Owns the inference server, the ANN serving infra, the continuous-training pipeline, the release gates (mod-111).

Pros:

- Ownership is obvious. "Ranker went down" has one on-call.
- Each team's roadmap is legible to the engineering director.
- Hiring maps cleanly to specialisations.

Failure mode:

- **The ranker team becomes a bottleneck.** Every product request lands on them. The feature-store team ships infrastructure the ranker team does not need yet; the experimentation team ships platform the ranker team does not have time to adopt. Watch the queue of PRs waiting on the ranker team as the leading indicator.
- **The reranker team becomes a dumping ground.** Any constraint that cannot be absorbed upstream — a legal filter, a diversity requirement, a business rule — lands in the reranker. The reranker becomes an untestable pile of policies.

### Shape B — slice by surface

Each team owns a surface end-to-end:

- **Home feed team.** Owns everything for the home feed — retrieval, ranking, reranking, experimentation — against the feature store and serving stack the platform teams provide.
- **Search team.** Owns search's version of the same stack.
- **Notification team.** Owns the notification ranker and the targeting policy.
- **Platform team.** Owns the feature store, ANN serving, experimentation infra, continuous-training platform — the horizontal that all surface teams depend on.

Pros:

- Surface-level velocity. The home-feed team ships without waiting on the search team.
- Product-manager alignment is obvious — one PM per team.
- Engineering context is rich — the team sees the full stack for their surface.

Failure mode:

- **Duplication.** Three surfaces end up with three slightly-different two-tower implementations, three slightly-different experimentation harnesses, three slightly-different reranker frameworks. The staff engineer's job is to harmonise this *before* the duplication ossifies.
- **Platform under-investment.** The platform team is everyone's blocker but no one's priority; headcount flows to the surface teams because their roadmaps are legible to product, and the platform team under-invests until a surface outage forces the issue.

### Shape C — slice by model family

Rarer, usually seen on companies with a clear vertical-product decomposition:

- **Content recsys team.** Owns the content-ranking model family (video, audio, text).
- **Commerce recsys team.** Owns the commerce ranker (products, listings).
- **Ads recsys team.** Owns the ads ranker and the auction interactions.
- **Platform team** as above.

Pros:

- Follows the business-objective split. Content ranking optimises engagement; commerce ranking optimises purchase; ads ranking optimises revenue-per-impression subject to quality constraints. Separate teams can tune separate objectives.

Failure mode:

- **The feed is a composition of all three.** When the home feed shows content, commerce, and ads interleaved, no single team owns the end-user experience. The staff engineer either becomes the integrator or spins up a "feed integration" team to own the mixer.

### How to pick

Rough heuristics, acknowledging all three shapes exist in production at scale:

- **If the product is one surface and one objective** (e.g., a single-feed consumer app) — shape A (stage slice) is usually the lowest-friction start.
- **If the product has several surfaces that each merit their own full stack** — shape B (surface slice) scales better; name the platform team early and resource it against the surface teams' demands.
- **If the product has strong vertical objectives** (content vs commerce vs ads) with distinct economics — shape C (model-family slice) is natural; plan for an integration team.

You will rarely get to pick from scratch. The more common move is to inherit a shape and *evolve* it — splitting the ranker team (shape A) into two surface-specialised ranker teams (shape B), say — rather than re-org from zero. Pattern-match to the shape you have, name the failure mode in advance, and plan the next re-org only when the failure mode has started costing quarters.

## Roadmap-shape — what a staff-engineer roadmap looks like

The roadmap artefact for the staff engineer is *not* a per-team Jira roadmap. That exists; it is the engineering-manager artefact. The staff-engineer roadmap is one level up: the quarter's product milestones, the technical investments that enable them, and the sequencing constraints that force the ordering.

A concrete template:

```
# Q3 2026 Recsys Roadmap

## Product milestones (what ships to users)
- M1. Home-feed ranker v4 with multi-task CTR + dwell + diversity heads
  - Owner: ranking team
  - Launch gate: offline NDCG ≥ +0.5%, A/B CTR ±0.3% band,
                 exposure-parity ratio ≥ 0.80 across head/tail groups
  - Dependencies: feature store M-A, platform M-B
- M2. Search cold-start recipe using LLM-embedding bootstrap
  - Owner: search team
  - Launch gate: offline recall@50 ≥ +2% on cold users, A/B session-search
                 depth ±0.2 band
  - Dependencies: ML platform M-C (embedding batch job)

## Technical milestones (investments that enable the product milestones)
- M-A. Feature-store online/offline parity for engagement-count features
- M-B. ANN serving: migrate home feed from FAISS (self-hosted) to the
       chosen production ANN system (pending the chapter-03 build-vs-adopt call)
- M-C. Batch embedding pipeline for LLM-bootstrapped item embeddings

## Risk milestones (what the risk register says we must ship)
- R-1. EU DSA Article 27 parameter-disclosure refresh (annual)
- R-2. NYC LL 144 bias audit for the employment-matching surface
       (deadline: calendar annual)
- R-3. COPPA detection-rule update for the children surface

## Research track (decoupled from the roadmap, feeds build-vs-adopt)
- Investigate: generative-retrieval (TIGER-style) on the long-tail surface;
  monitor two more independent reproductions before scoping a ship

## Explicit non-goals for the quarter
- No retraining of the base two-tower; retrieval team is on serving work.
- No new reranker (the reranking team is absorbing M-B's ANN cutover).
```

Four things to call out:

1. **The product milestones have *launch gates on them*, not just descriptions.** The staff engineer is on the hook for whether the milestone shipped safely, which requires a concrete "safely" definition up front.
2. **The technical milestones are explicit and named.** "Feature-store parity" is not a line item the ranker team gets to assume; it is a milestone with an owner and a date.
3. **The risk milestones are first-class.** The DSA / LL 144 / COPPA work does not get "done when there is time." It is on the roadmap with the same weight as a product milestone.
4. **The non-goals are stated.** The absence of non-goals is the single most common reason a quarter's roadmap silently grows by 30 %. Naming what *will not* happen is as much a staff-engineer deliverable as naming what will.

## Dependency-shape — making the graph explicit

The quarterly roadmap implicitly defines a dependency graph: milestone M1 depends on M-A and M-B; M2 depends on M-C. The staff engineer's job is to make that graph explicit so the sequencing is defensible.

The canonical visualisation is a simple directed graph with four annotations per edge:

- The **source** milestone.
- The **sink** milestone.
- The **artefact** that crosses the edge (a feature, an API, a dataset, a dashboard — never "progress").
- The **deadline** by which the artefact needs to arrive.

A text rendering, for the Q3 example:

```
M-A  (feature parity) ──[parity-signed-off: Aug 15]──▶ M1  (ranker v4)
M-B  (ANN serving)    ──[migration-complete: Sep 1]──▶ M1
M-C  (embedding job)  ──[batch-landed: Jul 20]────────▶ M2
```

Three principles for keeping the graph honest:

- **No "we'll figure out the handoff later."** If the edge has no artefact, the dependency is not real work; it is hope.
- **No cycles.** A cycle between two teams' milestones is a re-org smell. Either the slice is wrong or one team should subsume the other's milestone.
- **The dependency graph is reviewed every two weeks.** Not at a once-a-quarter planning meeting; every two weeks, because deadlines slip and the graph is the single artefact that says what-is-now-at-risk.

The staff engineer owns the graph. The engineering managers own staffing to it.

## The three recurring anti-patterns

Three failure modes show up on nearly every recsys roadmap. Name them in advance so the review catches them:

1. **The ranker is everything, and the ranker owns everything.** Every milestone has the ranking team on it. The staff engineer's correction is to push work to adjacent teams — a reranker change is a reranking-team milestone, a metric change is an experimentation-team milestone, a backfill change is a feature-store milestone — even when the ranking team is where the loudest voice sits.
2. **Platform investments are permanently on the roadmap but never in the quarter.** "Migrate from X to Y" is on page 3 of every quarterly roadmap and never ships. The correction is to *scope the migration small enough that it fits in a quarter and has a launch gate*, or to name it as a two-quarter commitment with a specific milestone shippable after the first.
3. **Regulatory work waits for the regulator.** DSA / LL 144 / COPPA / FCRA work gets "scoped when the deadline becomes real." The correction is to put the annual-cadence regulatory work on the roadmap on a fixed quarter — pick Q4 for DSA transparency refresh, pick a specific month for the LL 144 audit — so it has a roadmap slot rather than a crisis slot.

## The quarterly roadmap-review cadence

The staff engineer runs (or co-runs with the engineering director) a quarterly roadmap-review meeting. Three artefacts come out of it:

1. **The approved roadmap** — committed product, technical, and risk milestones.
2. **The dependency graph** — the artefact-and-deadline annotation on every edge.
3. **The explicit non-goals list** — what will not be done this quarter, so a request for "just one more thing" has an obvious rejection template.

The review itself takes around two hours, usually structured as: (a) the staff engineer walks the roadmap, 30 min; (b) each team's lead names the dependencies they are concerned about, 45 min; (c) the risk-register owner names the quarter's regulatory milestones, 15 min; (d) explicit non-goals are negotiated, 30 min. The absence of the "non-goals negotiation" is the single most common cause of a roadmap that does not survive contact with reality.

## Example — a quarter-level decomposition for a two-surface company

A mid-size commerce company runs two recsys surfaces — the home feed and the product-detail "more like this" rail — on shape B (surface slice) with a shared platform team. Their Q3 might decompose as:

- **Platform team** — ANN migration from a self-hosted FAISS to one chosen production system (chapter 03 is the memo that authorised it); feature-store streaming-source parity for the engagement-count feature family.
- **Home-feed team** — ranker v4 adding a dwell-time head; calibrated-recommendation reranker (mod-112 chapter 05); LL 144 bias audit deliverables if the home feed contains employer listings.
- **Product-detail rail team** — cold-start recipe v2 (LLM-embedding bootstrap, mod-112 chapter 06 recipe 3); A/B of the dense-vs-sparse retrieval blend.
- **Experimentation team** — launch gate v2 (adding exposure-parity check to the existing NDCG / A/B gates); counterfactual-evaluator refresh.
- **Risk / governance partner** — DSA Article 27 refresh; EU AI Act Annex III assessment if the company's cross-border operations trip the threshold.

The staff engineer's roadmap document is the one-page summary of the above, with the dependency graph attached and the non-goals ("no reranker changes on the rail this quarter; no new objective heads on the home feed") stated.

## Exercise

Exercise 01 of this module asks you to author a multi-team recsys roadmap for a real or hypothesised stack, including all three shapes (team, roadmap, dependency), the risk-milestone track, and the explicit non-goals. The output is a roadmap document that another staff engineer would recognise as a shippable artefact.

## Summary

- Three recurring team-shapes: by stage (A), by surface (B), by model family (C). Each has a failure mode worth naming in advance.
- The roadmap artefact at staff scope has *product*, *technical*, *risk*, and *research-track* lanes, plus *explicit non-goals*. Launch gates are on the milestones.
- The dependency graph is a first-class artefact, reviewed every two weeks, with an artefact-and-deadline annotation on every edge.
- The three recurring anti-patterns are the ranker-owns-everything shape, the never-shipped-platform-migration, and the regulatory-work-waits-for-the-regulator shape.
- Chapter 03 picks up the single largest decision on the roadmap: the build-vs-adopt call on the training stack, the retrieval stack, and the generative-vs-classical trajectory.
