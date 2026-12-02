# exercise-03: Cross Peer Handoff Contract Authoring

**Estimated effort:** 2 hours

## Objective

Author one full cross-peer hand-off contract between the Recommendation Systems Engineer and a named peer role, following the template in chapter 04. The output is a document the two teams could sign today and operate against tomorrow.

## Prerequisites

- Chapter 04 of this module.
- Chapters 01 and 02 (so the stack the contract references is concrete).
- One real peer context — either a team you work with or a public reference you are standing in for.

## Steps

1. **Pick a peer.** One of: `ai-data-engineer` (event-schema contract), `training-pipeline-engineer` (TorchRec cluster contract), `ai-infra-performance` (serving-kernel contract), `ai-infra-mlops` (release-pipeline contract), `nlp-engineer` + `computer-vision-engineer` (content-feature contract), `fine-tuning-engineer` (LLM-side post-training contract), `ai-risk-engineer` + `ai-privacy-engineer` (governance-evidence contract), or `ai-infra-ml-platform` (feature-platform contract). Pick the one that is most load-bearing for your chosen surface in exercise 02.
2. **Write the contract against the template.** Fill in every section of the template from chapter 04:
   - **Scope** — what is in and out.
   - **Interface** — the schema, API, or artefact format, with versioning rules.
   - **Invariants** — the must-holds the consumer writes code against. Be specific — "point-in-time correctness for feature X" is not enough; name the lookup semantics.
   - **SLOs and monitoring** — numeric thresholds, dashboards, and alerts.
   - **Versioning + deprecation** — how changes are proposed, announced, rolled out; minimum notice for breaking changes.
   - **Escalation** — on-call ownership per failure mode; P1 / P2 / P3 criteria.
   - **Review cadence** — when the contract is revisited.
3. **Write three failure-mode playbook entries.** For each of the three most likely contract violations (e.g. schema change ships without notice, feature freshness drops below SLO, kernel upgrade fails shadow numerics), describe:
   - How it would be detected.
   - Who is paged.
   - The rollback / mitigation procedure.
   - The follow-up artefact (post-incident review, contract amendment).
4. **Pressure-test the contract.** Walk through at least two realistic scenarios in writing — for example, "the peer needs to re-dimension their embedding; what happens to the ranker's training set, offline eval, and canary?" — and confirm the contract covers each.
5. **Name the open questions.** Any ambiguity you could not resolve is captured as a `<!-- needs-research: ... -->` marker rather than invented.

## Acceptance criteria

- A single markdown document in the contract template of chapter 04.
- Every template section has concrete content, not placeholders.
- Interface is specific — schema, API, or artefact shape is named.
- At least three SLOs are numeric.
- At least three failure-mode playbook entries are written.
- At least two walk-through scenarios are documented.
- All speculative or unknowable details are annotated with `<!-- needs-research: ... -->` rather than invented.

## Stretch goals

- Review your contract with a real peer (or simulate it with a mentor) and iterate against their objections.
- Write a second contract against a different peer and reconcile the two for overlaps (e.g. feature-store contract vs event-schema contract will share invariants).
- Add a *dual-ownership appendix* describing which invariants are co-owned (for example, when the `training-pipeline-engineer` and `recommendation-systems-engineer` jointly own the TorchRec interface).
