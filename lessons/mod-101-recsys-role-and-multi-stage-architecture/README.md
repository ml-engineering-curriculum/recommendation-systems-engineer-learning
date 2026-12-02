# mod-101-recsys-role-and-multi-stage-architecture: The Recommendation Systems Engineer Role and the Multi-Stage Recsys Architecture at Staff Altitude

**Estimated effort:** 10 hours

This module anchors the Recommendation Systems Engineer role at level 40 and introduces the canonical multi-stage recsys architecture that every subsequent module builds against. It is the orientation module for the track — mod-102 through mod-113 assume you have internalised the vocabulary, the cross-peer contracts, and the business-metric framing introduced here.

## Learning objectives

- Position the role on the level ladder — what a Recommendation Systems Engineer at level 40 owns that a `senior-ml-engineer` (level 30) does not, and how the role coordinates with `computer-vision-engineer` (peer, level 40), `staff-ml-engineer` (level 40), `senior-agentic-ai-engineer` (level 40), `ai-infra-senior-architect` (level 40), and `ai-infra-team-lead` (level 40).
- Diagram the canonical multi-stage recsys architecture end-to-end — event logging → feature store → candidate generation (retrieval) → coarse ranking → fine ranking → reranking (diversity, exposure fairness, calibration, business rules) → policy / serving — using Covington YouTube DNN, Netflix TMIS architecture, Pinterest PinSage, LinkedIn feed, Monolith (ByteDance), Airbnb search ranking, DoorDash, Instacart, and Spotify as the comparative references.
- Author the hand-off contracts to every peer the recsys stack depends on — `ai-data-engineer` (event schema), `training-pipeline-engineer` (TorchRec cluster), `ai-infra-performance` (serving kernels), `ai-infra-mlops` (release pipeline), `nlp-engineer` + `computer-vision-engineer` (content features), `fine-tuning-engineer` (LLM-side post-training), `ai-risk-engineer` + `ai-privacy-engineer` (governance evidence).
- Map the business-metric contract (CTR vs dwell vs retention vs revenue vs satisfaction vs fairness vs diversity) the ranker trades against, distinguishing short-run proxies (clicks) from long-run north stars (DAU / MAU retention, LTV, creator-side equity).
- Set the paper-reading and industry-tech-blog cadence that mod-113 operationalises — RecSys / KDD / WWW / SIGIR / CIKM / NeurIPS; Netflix / Spotify / LinkedIn / Pinterest / Meta / Google / ByteDance / Airbnb / Instacart / DoorDash engineering blogs.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Recommendation Systems Engineer at Level 40 — What You Own, What You Defer](01-the-role-at-level-40.md) | Level ladder, level-40 ownership, deferrals down / sideways / up, peer-at-level coordination. |
| 02 | [The Canonical Multi-Stage Recommendation Architecture](02-the-multi-stage-architecture.md) | Event logging → feature store → candidate generation → coarse ranking → fine ranking → reranking → policy / serving. Per-stage jobs, cardinalities, training labels, cadences. |
| 03 | [Canonical Industry References — How Real Stacks Instantiate the Cascade](03-canonical-industry-references.md) | Covington YouTube DNN, Netflix TMIS, PinSage, LinkedIn feed, Monolith (ByteDance), Airbnb, DoorDash, Instacart, Spotify — mapped onto the canonical cascade. |
| 04 | [Cross-Peer Hand-off Contracts](04-cross-peer-handoff-contracts.md) | Contract shape for the eight peers the recsys stack depends on; template for a signable document. |
| 05 | [The Business-Metric Contract — Short-Run Proxies vs Long-Run North Stars](05-business-metric-contract.md) | CTR / dwell / retention / revenue / satisfaction / fairness / diversity, plus supply-side equity on two-sided platforms. |
| 06 | [The Paper- and Blog-Reading Cadence](06-paper-and-blog-reading-cadence.md) | Weekly + quarterly cadence; venue map; failure modes; feeds mod-113. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Recsys Level 40 Scope And Deferral Contract](exercises/exercise-01-recsys-level-40-scope-and-deferral-contract.md) | 2 h |
| 02 | [Multi Stage Recsys Architecture Diagram For One Surface](exercises/exercise-02-multi-stage-recsys-architecture-diagram-for-one-surface.md) | 2 h |
| 03 | [Cross Peer Handoff Contract Authoring](exercises/exercise-03-cross-peer-handoff-contract-authoring.md) | 2 h |
| 04 | [Business Metric Contract And North Star Selection](exercises/exercise-04-business-metric-contract-and-north-star-selection.md) | 1 h |
| 05 | [Industry Blog Paper Reading Rotation](exercises/exercise-05-industry-blog-paper-reading-rotation.md) | 2 h |

## Structure

- `01-…md` … `06-…md`: lecture chapters.
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: external references.

## What comes next

- **mod-102 — Recsys Classical Foundations.** Neighborhood CF, matrix factorization, Factorization Machines, Neural CF. The vocabulary from this module anchors where the classical models sit in the cascade.
- **mod-113 — Staff-Scope Recsys Program Leadership.** Operationalises the paper- and blog-reading cadence and the business-metric contract introduced here at program scope.
