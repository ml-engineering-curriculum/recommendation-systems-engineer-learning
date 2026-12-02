# Staff-Scope Recsys Program Leadership at Level 40

## Motivation

mod-101 through mod-112 built up the technical discipline of the role: the multi-stage architecture (mod-101), the classical foundations (mod-102), the feature store (mod-103), candidate generation and ANN retrieval (mod-104), deep ranking and multi-task (mod-105), sequential and session recsys (mod-106), learning-to-rank and counterfactual evaluation (mod-107), bandits and RL (mod-108), the LLM-era generative recsys (mod-109), evaluation and online experimentation (mod-110), serving and MLOps (mod-111), and fairness / diversity / responsible recsys (mod-112). At that point a level-40 Recommendation Systems Engineer can own a stack end-to-end as an individual contributor.

This module is the **staff-scope reframing**. The engineering chapters stay the same; what changes is the altitude at which you operate. You are no longer the single owner shipping the ranker. You are the engineer who sets the roadmap for *four to eight* teams whose combined output is the recsys product, defends the build-vs-adopt call on the entire stack, briefs five distinct audiences in their own language, operates a portfolio risk register across surfaces, and compounds organisational learning through reviews and a decision journal — all while keeping the IC craft current enough to spot a bad trade-off in a design review.

If mod-101 chapter 01 answered "what does a level-40 recsys engineer own," this module answers "how does that ownership *scale* when the work no longer fits into one engineer's head and one team's sprint plan."

## Who this module is for

Three concrete reader profiles:

- **The level-40 engineer whose scope just doubled.** A reorg, a merger, a new vertical, or a promotion means the stack you shipped as a single team is now four teams and the next level up is asking you to make the roadmap coherent. This module is the field manual.
- **The level-30 engineer tracking the ladder.** You have shipped a ranker end-to-end, mod-101 – mod-112 feels familiar, and the skills gap to the next level is less about new models and more about program leadership. The mentorship chapter (08) names the specific artefacts the promotion committee will look for.
- **The engineering manager with technical depth (`ai-infra-team-lead` peer path at level 40).** You will not write the ranker, but you are asked to review the roadmap and the risk register. This module is the shared language with your IC-staff counterpart.

Not the target reader:

- Level-50 principals and board-level program framing — that is `principal-ml-engineer-learning` (level 50) depth, which this module links out to in chapter 09 but does not re-teach.
- Managers who do not touch recsys — `ai-infra-team-lead-learning` (level 40 peer, EM path) is the better entry.

## The five workstreams

Where mod-112 identified four engineering workstreams at the responsible-recsys scope (measurement, reranker, launch-gate, audit artefact), this module identifies five *program-leadership* workstreams. Each owns a chapter:

1. **Multi-team roadmap authoring + build-vs-adopt defence** (chapters 02, 03). The roadmap commits several teams' quarters to a technical direction; the build-vs-adopt call commits several years of maintenance cost to a framework, a retrieval system, and a generative-vs-classical trajectory. Both are reversible only at high cost.
2. **Organisational reading cadence** (chapter 04). mod-101 chapter 06 set the per-engineer weekly cadence; at staff scope you run the *team's* cadence — a monthly digest, a quarterly deep read, an annual best-paper tour — so build-vs-adopt calls stay informed without eating sprint time.
3. **Cross-audience briefings** (chapter 05). The same technical reality gets translated five times — to product partners (business impact), to infra (resource asks), to legal / regulators (regulatory posture), to the governance board (portfolio risk), and to the exec (roadmap and ROI). Each audience has a vocabulary; the staff engineer is the translator.
4. **Portfolio risk register** (chapter 06). mod-112 built per-surface audit artefacts. The staff engineer aggregates those into a *live portfolio* register across every recsys surface the company operates, with inherent / residual / control-defeated scoring aligned to `ai-risk-engineer-learning` framing.
5. **Learning and progression of the organisation** (chapters 07, 08). Post-launch and post-failure reviews, a decision journal, and a mentorship + promotion rubric for the L25-L30 engineers coming up through the ranks. Without this workstream the organisation re-learns the same lessons; with it, lessons compound.

## What this module is not

Three near-misses worth naming up front:

- **It is not an engineering-management manual.** People management — one-on-ones, performance reviews, hiring loops, PIP authorship — is `ai-infra-team-lead-learning` (level 40 peer). This module touches mentorship (chapter 08) only as an IC-staff concern: how the IC engineer evaluates engineering artefacts for promotion packets, not how the EM runs the calibration meeting.
- **It is not a strategy / principal-level framing.** Multi-year platform direction, industry-wide architecture debates, and board-level framing are `principal-ml-engineer-learning` (level 50). This module stays at the program scope — weeks to a year or two — and defers the five-year horizon to the principal track.
- **It is not a re-teach of the engineering modules.** Every chapter below assumes you can defend the technical content of mod-101 through mod-112 in a design review. Chapter 03 for example does not re-teach TorchRec vs. TFRS internals (mod-105, mod-111 did that); it walks you through how you defend the *organisational* call to standardise on one of them.

## Chapter map

| # | Chapter | What it covers |
|---|---|---|
| 01 | *(this)* Staff-Scope Recsys Program Leadership at Level 40 | Reader profile, the five workstreams, the chapter map. |
| 02 | [The Multi-Team Recsys Roadmap — Team-Shape, Roadmap-Shape, Dependency-Shape](02-multi-team-roadmap-authoring.md) | How to decompose a recsys product into teams; how to sequence a four- to eight-team quarterly roadmap; how to make the dependency graph explicit. |
| 03 | [Build-vs-Adopt — the Training Stack, the Retrieval Stack, and the Generative Trajectory](03-build-vs-adopt-defence.md) | TorchRec vs. TFRS vs. Merlin vs. Monolith-style in-house; FAISS vs. ScaNN vs. HNSW vs. Vespa; the generative-vs-classical trajectory; how to write a defensible build-vs-adopt memo. |
| 04 | [The Organisational Reading Cadence — Monthly Digest, Quarterly Deep-Read, Annual Best-Paper Tour](04-organisational-reading-cadence.md) | Scaling the mod-101 per-engineer cadence to a team; the rotation and on-call model; the artefacts each cadence produces. |
| 05 | [Cross-Audience Briefings — Product, Infra, Legal, Governance Board, Exec](05-cross-audience-briefings.md) | The five audience templates; what each audience cares about; what rhetorical mistakes to avoid. |
| 06 | [The Portfolio Recsys Risk Register — Live, Across Surfaces, with Inherent / Residual / Control-Defeated Scoring](06-portfolio-recsys-risk-register.md) | How to aggregate per-surface audit artefacts (mod-112 chapter 09) into a portfolio register; alignment to `ai-risk-engineer-learning` scoring. |
| 07 | [Learning Reviews + the Decision Journal](07-learning-reviews-and-decision-journal.md) | Post-launch reviews, post-failure reviews (recsys-shaped post-mortems), and the staff engineer's decision journal. |
| 08 | [Mentorship + Promotion Rubric for L25-L30 Recsys / ML Engineers](08-mentorship-and-promotion-rubric.md) | Observable skill ladders, artefact-based evaluation, the promotion-committee pack template. |
| 09 | [Boundaries — Principal ML Engineer (L50) and the Engineering-Manager Path (L40 peer)](09-boundaries-principal-and-em.md) | What `principal-ml-engineer-learning` (L50) owns upward; what `ai-infra-team-lead-learning` (L40 peer) owns on the EM path; the handshake between the three. |

## How to read the module

Chapters 02 and 03 compose: the roadmap is the vehicle; the build-vs-adopt call is the biggest single decision on it. Read them together.

Chapter 04 (reading cadence) is a prerequisite for chapters 02 and 03 in practice — a build-vs-adopt call that is not grounded in a current read of the literature and the deployed-ranker blogs is not defensible. In the printed order chapter 04 lands after 02-03 because the operational pattern (monthly / quarterly / annual) is clearest once you have seen it feed a specific roadmap decision.

Chapter 05 (briefings) is read-every-quarter material. The five templates are the vehicle for making the chapters 02, 03, 06 artefacts land with the people who make the funding and compliance calls.

Chapter 06 (risk register) extends mod-112 chapter 09 (regulated verticals) from one-surface-at-a-time to a portfolio view. If mod-112 is not fresh, re-skim its chapter 09 before starting.

Chapters 07 and 08 are the compounding workstream — the one that distinguishes a staff engineer who ships once from one whose organisation keeps shipping after they move on. Both are short; both should be re-read when a review (good or bad) actually happens.

Chapter 09 draws the boundaries so you do not accidentally pick up work that belongs to `principal-ml-engineer-learning` (up) or `ai-infra-team-lead-learning` (sideways on the EM path).

## Summary

- mod-113 is the staff-scope reframing of the recsys engineer role. Technical depth is unchanged from mod-101 – mod-112; the altitude at which decisions are made is the new subject.
- Five workstreams: roadmap + build-vs-adopt (chapters 02, 03), organisational reading cadence (chapter 04), cross-audience briefings (chapter 05), portfolio risk register (chapter 06), learning and progression (chapters 07, 08).
- The module boundary is upward to `principal-ml-engineer-learning` (level 50) for industry-wide framing, and sideways to `ai-infra-team-lead-learning` (level 40 peer) for the engineering-management path (chapter 09).
- Each chapter produces an artefact — a roadmap, a build-vs-adopt memo, a monthly digest, a briefing deck, a risk-register entry, a learning-review doc, a decision-journal entry, a promotion pack — that a hiring committee or a regulator would recognise as staff-scope evidence.

Chapter 02 opens with the first workstream — authoring a multi-team recsys roadmap.
