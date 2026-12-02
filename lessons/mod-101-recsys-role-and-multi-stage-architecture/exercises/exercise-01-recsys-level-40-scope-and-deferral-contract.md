# exercise-01: Recsys Level 40 Scope And Deferral Contract

**Estimated effort:** 2 hours

## Objective

Write your own one-page scope-and-deferral contract for a Recommendation Systems Engineer at level 40 on a real stack you know (or on a stack you are using as a learning stand-in). The contract makes explicit:

- What this role *owns*.
- What it *defers down* to a senior ML engineer (level 30) or lower.
- What it *defers sideways* to level-40 peers (`computer-vision-engineer`, `staff-ml-engineer`, `senior-agentic-ai-engineer`, `ai-infra-senior-architect`, `ai-infra-team-lead`) and lower-level peers (`ai-data-engineer`, `training-pipeline-engineer`, `ai-infra-performance`, `ai-infra-mlops`, `ai-infra-ml-platform`, `nlp-engineer`, `fine-tuning-engineer`, `ai-risk-engineer`, `ai-privacy-engineer`).
- What it *defers up* to a principal ML engineer (level 50).

The goal is a document a hiring manager could hand to a new senior engineer as the first paragraph of an onboarding doc.

## Prerequisites

- Chapter 01 of this module.
- Enough familiarity with one real recsys stack (your employer's, one documented in the industry references of chapter 03, or a public reference implementation such as NVIDIA Merlin or TorchRec) to list its stages concretely.

## Steps

1. **Pick a target stack.** Name the platform, the specific surface (feed, search, discovery shelf, email, push), and the catalog size and latency budget at best estimate. If the stack is a public reference, say which published description you are anchoring on.
2. **List the level-40 owns.** Five to ten bullets, each phrased as a *decision* this role makes — for example, "picks the shape of the retrieval stage" rather than "trains the retrieval model." Reference chapter 01 to anchor altitude.
3. **List the level-30 defers (down).** Two to five bullets naming work a senior ML engineer owns. Phrase each as a hand-off: what the level-40 engineer specifies, and what the senior engineer executes against that spec.
4. **List the level-40 peer defers (sideways).** For each of the level-40 peer roles in the module (CV, staff ML, agentic, infra architect, team lead), name a concrete decision the peer owns.
5. **List the lower-level peer defers.** For each of `ai-data-engineer`, `training-pipeline-engineer`, `ai-infra-performance`, `ai-infra-mlops`, `ai-infra-ml-platform`, `nlp-engineer`, `fine-tuning-engineer`, `ai-risk-engineer`, `ai-privacy-engineer`, name one decision the peer owns and one artefact your stack consumes.
6. **List the level-50 defers (up).** One or two bullets for principal-ML decisions — multi-year platform strategy, cross-org architectural direction.
7. **Red-pen pass.** Read the contract back as if you were a hiring manager. Delete anything vague ("owns quality") in favour of specific decisions ("owns the fine-ranker multi-task weighting across CTR, dwell, satisfaction"). Any remaining `<!-- needs-research: ... -->` marker is fine; invented details are not.

## Acceptance criteria

- A single markdown file (checkpoint on disk; this exercise has no code).
- Names a specific stack and surface.
- Enumerates at least five level-40 owns, at least three level-30 defers, at least one defer for each named level-40 peer, at least one defer for each named lower-level peer, and at least one level-50 defer-up.
- Every bullet is phrased as a *decision* or a *hand-off*, not as a vague area.
- Any ambiguous claim is annotated with `<!-- needs-research: ... -->` rather than invented.

## Stretch goals

- Compare your contract to the deferral table in the module's [CURRICULUM.md](../../../CURRICULUM.md) and flag any deltas.
- Interview one real level-40 (or equivalent) engineer and reconcile their scope with your draft.
- Extend the contract with a *failure-mode* appendix — for each major deferral, what goes wrong when the owning role is absent or under-levelled.
