# The Recommendation Systems Engineer at Level 40 — What You Own, What You Defer

## Motivation

The title *Recommendation Systems Engineer* is attached to very different scopes at different companies. At some orgs it means "the person who trains the ranker"; at others it means "the person who owns the entire feed from event logging through serving and experimentation." This module anchors the staff-altitude version of the role — **level 40 in our ladder, ML Engineering family** — so the rest of the curriculum (mod-102 through mod-113) has a consistent subject.

If you cannot answer the following in one paragraph, start here:

- Which decisions are yours to make, and which are peer or higher-level decisions that you *consume* rather than own?
- When a cross-team dispute lands on your desk, which deferral is *down* to a senior ML engineer, which is *sideways* to a peer, and which is *up* to a principal?
- When you join a company, which existing roles are you duplicating, and which are you complementing?

## Core concept: the level ladder

The ML Engineering family uses a four-tier ladder. We only need the altitudes adjacent to this role:

| Level | Canonical role | Primary scope |
|---|---|---|
| 20 | `ml-engineer` | One model, PyTorch / sklearn / packaging fundamentals |
| 30 | `senior-ml-engineer` | **One team, one model in production** — training loop, model packaging, single-model reliability, team-scope A/B |
| 40 | **`recommendation-systems-engineer`** (this role) | **One recsys stack, multi-team**, candidate generation → ranking → reranking → serving, full business-metric contract, cross-peer hand-off contracts |
| 50 | `principal-ml-engineer` | Org- and industry-wide ML technical direction, multi-year platform strategy, board-level framing |

The role sits at the same altitude as the other level-40 specialists in the ML Engineering family — `staff-ml-engineer`, `computer-vision-engineer`, `robotics-ml-engineer` — and alongside level-40 peers from adjacent families you will routinely coordinate with: `senior-agentic-ai-engineer`, `ai-infra-senior-architect`, `ai-infra-team-lead`. See [CURRICULUM.md](../../CURRICULUM.md) for the complete map; the short version is that these are all IC-staff altitude in their respective families, and you negotiate across them as peers.

## What a level-40 Recommendation Systems Engineer owns that a level-30 Senior ML Engineer does not

A senior ML engineer can train an excellent ranker. That is necessary but not sufficient for this role. The level-40 additions are:

1. **Multi-stage composition.** You own the shape of the pipeline — how many stages, what each stage is trained against, what each stage filters out and at what cost. Covington et al.'s *Deep Neural Networks for YouTube Recommendations* (RecSys 2016) established the "deep candidate generation + deep ranking" split that most modern consumer stacks still echo (see `03-canonical-industry-references.md`); deciding where a given surface sits on that spectrum is a level-40 call.
2. **Cross-peer contracts.** You do not build the feature store, the training cluster, the MLOps pipeline, the serving kernels, or the governance evidence. You define the contracts that bind those peers to the stack — event schema, training job, release pipeline, serving SLO, governance evidence. This chapter is scoped only to name those peers; `04-cross-peer-handoff-contracts.md` goes deep.
3. **Business-metric contract.** CTR, dwell, retention, revenue, satisfaction, fairness, diversity are in tension. You make the trade-off explicit, defend it to product and leadership, and translate it into offline + online metrics the team can run against. `05-business-metric-contract-and-north-stars.md` is the whole chapter.
4. **Experimentation discipline.** You own the pre-A/B offline launch gate, the A/B design, and the escalation path when a metric moves against the contract — including the long-horizon metrics that A/B tests cannot resolve directly (retention, LTV, creator-side equity). Depth lives in mod-107 and mod-110; the altitude call is yours.
5. **Paper- and blog-reading cadence.** The recsys literature is one of the most active in applied ML — RecSys, KDD, WWW, SIGIR, CIKM, plus the Netflix / Spotify / LinkedIn / Pinterest / Meta / Google / ByteDance / Airbnb / Instacart / DoorDash engineering blogs. You set the team's cadence so build-vs-adopt decisions reflect the current state of the art. `06-paper-and-blog-reading-cadence.md` turns this into a program.

The common theme: a senior ML engineer owns *a model in production*; a recommendation systems engineer owns *a stack that delivers recommendations as a product*.

## What a level-40 Recommendation Systems Engineer does *not* own

Equally important — level-40 scope is bounded by what the adjacent roles own. You consume their work; you do not reproduce it.

- **Not model-family innovation outside recsys.** A principal ML engineer or domain specialist drives generic architectural research. You pick, specialise, and compose.
- **Not deep platform engineering.** Feature-store internals (`ai-infra-ml-platform`), MLOps pipeline internals (`ai-infra-mlops`), distributed-training platform internals (`training-pipeline-engineer`), GPU kernel work (`ai-infra-performance`), and deep infra-architecture (`ai-infra-senior-architect`) all live with peers.
- **Not deep governance.** You produce the evidence (`mod-112`); `ai-risk-engineer`, `ai-privacy-engineer`, and `ai-infra-security` own the engineering craft of governance, privacy, and security at program scope.
- **Not legal interpretation.** You consume counsel's read of DSA Art. 27 / 38, EU AI Act Annex III, NYC LL 144, COPPA, FCRA, GDPR Art. 22, CCPA. You translate legal requirements into ranking, logging, and evaluation constraints.
- **Not people management.** The engineering-manager counterpart at level 40 is `ai-infra-team-lead`. This role is the IC-staff path.

## Coordinating at level 40

At your own altitude you work *with* rather than *under* the following peers:

- **`staff-ml-engineer` (level 40, generalist counterpart in the same family).** Owns multi-team ML programs that are not recsys-shaped — forecasting, pricing, fraud, risk. Shares language with you on cross-team ML scope; you are the recsys specialist.
- **`computer-vision-engineer` (peer, level 40, same family).** Owns deep CV depth (backbones, detection, segmentation, VLM, generative vision). When image or video features enter the ranker, you consume their embeddings and feature contracts; you do not re-train backbones. The hand-off contract is in `04-cross-peer-handoff-contracts.md`.
- **`senior-agentic-ai-engineer` (peer, level 40, AI Engineering family).** Owns agent-driven / conversational-commerce surfaces that sit *above* the recsys stack. When a chat or agent surface is the UX, the recsys stack is one tool the agent calls. You negotiate the API; they orchestrate the loop. Depth lives in mod-109.
- **`ai-infra-senior-architect` (peer, level 40, AI Infra family).** Owns cross-service infra architecture — service mesh, storage, deployment topology. When your serving budget forces infra changes, the design conversation is with them.
- **`ai-infra-team-lead` (peer, level 40, AI Infra family).** Engineering-manager counterpart for AI Infra. Your collaboration here is on headcount, hiring, and roadmap trade-offs, not on technical design.

The deferral habit matters: at level 40, you *invite* the right peer into a conversation early. A late peer is a design-review veto; an early peer is a co-author.

## Summary

- Level-40 Recommendation Systems Engineer owns the recsys *stack*, not a model — multi-stage composition, cross-peer contracts, business-metric contract, experimentation discipline, and the team's reading cadence.
- Level-30 Senior ML Engineer owns one-model-in-production reliability; level-50 Principal ML Engineer owns multi-year, cross-org strategy.
- You coordinate as a peer with other level-40 specialists — `staff-ml-engineer`, `computer-vision-engineer`, `senior-agentic-ai-engineer`, `ai-infra-senior-architect`, `ai-infra-team-lead` — and defer deep craft (platform, performance, governance, privacy, security) to peers in other families.
- Exercise 01 asks you to write your own version of this scope-and-deferral contract for a real stack you know.
