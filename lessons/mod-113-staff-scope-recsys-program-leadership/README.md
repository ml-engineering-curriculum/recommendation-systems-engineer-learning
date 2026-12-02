# mod-113-staff-scope-recsys-program-leadership: Staff-Scope Recsys Program Leadership and Communication

**Estimated effort:** 12 hours

## Learning objectives

- Author a multi-team recsys roadmap — team-shape / roadmap-shape / dependency-shape — and defend the build-vs-adopt call on the stack (TorchRec vs. TFRS vs. NVIDIA Merlin vs. an in-house Monolith-style), the retrieval stack (FAISS vs. ScaNN vs. HNSW vs. Vespa), and the generative-vs-classical trajectory
- Operate the organisation's paper-reading + industry-blog cadence — RecSys / KDD / WWW / SIGIR / CIKM / NeurIPS + Netflix / Spotify / LinkedIn / Pinterest / Meta / Google / ByteDance / Airbnb / Instacart / DoorDash engineering blogs — with a monthly digest, a quarterly deep-read, and an annual best-paper tour
- Deliver cross-audience briefings — product partners (business impact), infra (serving + feature-store resource asks), legal / regulator (DSA / EU AI Act / NYC LL 144 / COPPA / FCRA posture), governance board (portfolio-scope recsys-risk register), exec (roadmap + ROI)
- Operate a portfolio-scope recsys-risk register — live across surfaces, with each item scored for inherent + residual + control-defeated risk, aligned to `ai-risk-engineer` (peer, level 25) framing
- Run post-launch + post-failure learning reviews + a decision journal — so the organisation compounds recsys-engineering learning rather than relitigating it
- Operate a mentorship + promotion rubric for L25-L30 recsys / ML engineers — observable skill ladders, artefact-based evaluation, promotion-committee pack template
- Link out — principal-level / industry-wide / board-level framing is `principal-ml-engineer-learning` (level 50); engineering-manager path is `ai-infra-team-lead-learning` (peer, level 40)

## Chapter index

| # | Chapter | What it covers |
|---|---|---|
| 01 | [Staff-Scope Recsys Program Leadership at Level 40](01-staff-scope-at-level-40.md) | Reader profile, the five workstreams, the chapter map. |
| 02 | [The Multi-Team Recsys Roadmap — Team-Shape, Roadmap-Shape, Dependency-Shape](02-multi-team-roadmap-authoring.md) | Three team-shapes and their failure modes; the quarterly roadmap artefact (product / technical / risk / research / non-goals); the dependency graph with artefact-and-deadline annotations. |
| 03 | [Build-vs-Adopt — the Training Stack, the Retrieval Stack, and the Generative Trajectory](03-build-vs-adopt-defence.md) | TorchRec vs. TFRS vs. Merlin vs. Monolith-style; FAISS vs. ScaNN vs. HNSW vs. Vespa; research-track / hybrid / generative-as-retrieval trajectory shapes; the eight-section memo template and nine evaluation dimensions. |
| 04 | [The Organisational Reading Cadence — Monthly Digest, Quarterly Deep-Read, Annual Best-Paper Tour](04-organisational-reading-cadence.md) | Scaling the mod-101 per-engineer cadence to a team; the rotation and ownership model; the three-layer artefact outputs; the regulatory track. |
| 05 | [Cross-Audience Briefings — Product, Infra, Legal, Governance Board, Exec](05-cross-audience-briefings.md) | Five audience templates (one page / 2–3 pages / 3–5 pages / 10–15 slides / 5–8 slides); vocabulary, failure modes, and consistency rules. |
| 06 | [The Portfolio Recsys Risk Register — Live, Across Surfaces, with Inherent / Residual / Control-Defeated Scoring](06-portfolio-recsys-risk-register.md) | The 14-field item schema; the four item-generators (regulatory, responsible-recsys, operational, ethical / policy); the three-score convention aligned to `ai-risk-engineer-learning`. |
| 07 | [Learning Reviews + the Decision Journal](07-learning-reviews-and-decision-journal.md) | Post-launch reviews (predicted-vs-observed), recsys-shaped post-failure reviews, and the staff-engineer-owned decision journal with follow-up schedule. |
| 08 | [Mentorship + Promotion Rubric for L25-L30 Recsys / ML Engineers](08-mentorship-and-promotion-rubric.md) | Observable skill ladders for L25 and L30; artefact-based evaluation; three mentorship practices (quarterly conversation, scoped project, packet pre-read); promotion-committee pack template. |
| 09 | [Boundaries — Principal ML Engineer (L50) and the Engineering-Manager Path (L40 peer)](09-boundaries-principal-and-em.md) | What `principal-ml-engineer-learning` (L50) owns upward; what `ai-infra-team-lead-learning` (L40 peer) owns sideways on the EM path; the three-role model and the handshake cadence. |

## Structure

- `01-…md` … `09-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts aligned with the chapters.
- `labs/`: long-form hands-on labs (scaffold only; populated separately).
- `quizzes/`: knowledge checks (scaffold only; populated separately).
- `resources.md`: external references cited by the chapters.

## Exercises

| # | Exercise | Anchored in |
|---|---|---|
| 01 | [Multi-Team Recsys Roadmap Authoring](exercises/exercise-01-multi-team-recsys-roadmap-authoring.md) | ch 02 |
| 02 | [Build-vs-Adopt Defence for the Stack](exercises/exercise-02-build-vs-adopt-defence-for-the-stack.md) | ch 03 |
| 03 | [Paper-Reading Rotation Operation Plan](exercises/exercise-03-paper-reading-rotation-operation-plan.md) | ch 04 |
| 04 | [Cross-Audience Briefing Templates](exercises/exercise-04-cross-audience-briefing-templates.md) | ch 05 |
| 05 | [Portfolio Recsys Risk Register Authoring](exercises/exercise-05-portfolio-recsys-risk-register-authoring.md) | ch 06 |

Chapters 07, 08, and 09 do not have dedicated exercises. The learning-review, decision-journal, mentorship, and boundary practices are expected to be applied *across* the other exercises — each exercise stretch goal invites a chapter-07-template decision-journal entry attached to its deliverable.

## Prerequisites

- **mod-101** — the role and multi-stage architecture at level 40. Chapter 01 of this module extends mod-101 chapter 01 to the staff-scope reframing.
- **mod-110** — evaluation + online experimentation, for the A/B-attested metric discipline that the briefings (chapter 05) and learning reviews (chapter 07) depend on.
- **mod-111** — serving + MLOps, for the launch-gate vocabulary used in roadmap milestones (chapter 02) and the failure-review material (chapter 07).
- **mod-112** — fairness / diversity / responsible recsys, for the obligation-to-engineering-artefact map (chapter 06 risk register) and the chapter-09 boundary to peer tracks.
- Comfort with chapters across mod-101 through mod-111 — this module does not re-teach the engineering; it operates at the altitude where decisions over several of them are made simultaneously.

## Peer tracks referenced

- `ai-risk-engineer-learning` (level 25) — the depth that chapter 06's risk-register scoring convention borrows; the peer owner for packaging audit evidence and model-cards.
- `ai-privacy-engineer-learning` (level 25) — the depth behind register entries tagged `privacy`.
- `ai-infra-security` (level 25) — the depth behind register entries tagged `operational` with a security dimension.
- `ai-infra-team-lead-learning` (level 40 peer, EM path) — the engineering-manager counterpart at the same altitude; chapter 09 draws the boundary.
- `principal-ml-engineer-learning` (level 50) — the continuation upward; chapter 09 draws the boundary.

## What this module is not

- It is not an engineering-management manual. People management lives in `ai-infra-team-lead-learning`.
- It is not a principal-level / multi-year strategy track. Industry-wide and board-level framing lives in `principal-ml-engineer-learning`.
- It is not a re-teach of mod-101 – mod-112. The technical depth is assumed; the altitude at which the decisions are made is the new subject.
