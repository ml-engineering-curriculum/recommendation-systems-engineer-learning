# Mentorship + Promotion Rubric for L25-L30 Recsys / ML Engineers

## Motivation

The staff engineer compounds leverage through the engineers around them. A level-40 engineer who personally ships one more ranker in a year adds one ranker's worth of value. The same engineer who develops three L25 engineers into L30s, and one L30 into an L35-track staff candidate, multiplies the team's output by more than the ratio for the rest of their tenure.

This chapter is the IC-staff scope on mentorship — not the engineering-management scope. The EM counterpart (`ai-infra-team-lead-learning`, level 40 peer) owns one-on-ones, performance reviews, compensation, and the HR-visible promotion mechanics. The staff engineer owns the *engineering evidence* side: the skill ladder that describes what each level looks like in artefacts, the mentorship touches that make the skill ladder visible, and the promotion packet that translates artefacts into a hiring-committee-readable case.

The chapter has four sections:

1. The observable skill ladder for L25 – L30 recsys engineers (the altitudes immediately below this role).
2. The artefact-based evaluation — what engineering artefacts count as evidence for each level.
3. The mentorship practices the staff engineer runs.
4. The promotion-committee pack template.

## The observable skill ladder

The level ladder from mod-101 chapter 01 names four altitudes for the ML Engineering family. The two immediately below this role are:

- **L25 — `ml-engineer` / early-career recsys engineer.** Primary scope: one model, PyTorch / sklearn / packaging fundamentals; deep familiarity with one or two mod-101 – mod-112 chapters; shipping bounded tasks under direction.
- **L30 — `senior-ml-engineer` / recsys engineer.** Primary scope: one team, one model in production; owns the training loop, model packaging, and single-model reliability; team-scope A/B discipline.

The staff engineer who grows L25s to L30s and L30s to L35 / L40-track candidates needs an observable rubric. "Observable" is the keyword — the rubric is grounded in artefacts a hiring committee can read, not in subjective "operates at level X" judgements.

### L25 — the recsys-shaped checklist

An L25 engineer, to be ready for L30 promotion, has shipped artefacts that demonstrate the following observable skills. Not all, but a solid majority:

- **Model-training loop.** Trained a recsys model from scratch (or significantly modified an existing training loop) against logged data; owned the data loading, loss, metrics, checkpointing; can speak to the trade-offs in the training recipe.
- **Offline evaluation.** Produced an offline evaluation report for a candidate model, grounded in the metric contract (mod-101 chapter 05), with at least one group-disaggregated metric (mod-112 chapter 03).
- **One stage of the cascade.** Deep in at least one of retrieval, ranking, or reranking; can defend a design decision in that stage.
- **Documented debugging.** Wrote at least one documented debugging write-up for a recsys-specific failure (mod-107 position-bias artefact, mod-103 feature parity drift, mod-111 ANN staleness, etc.).
- **One engineering-blog-quality internal post.** A team-wiki post or internal document that another engineer references later.
- **One teaching moment.** Explained a mod-101 – mod-111 concept in code review or a team meeting, in a way the reviewer or attendee remembers.

### L30 — the recsys-shaped checklist

An L30 engineer, to be ready for a L35 / L40-track staff conversation, has shipped artefacts across a wider set:

- **A model in production.** Owned the lifecycle of one production recsys model — training, launch, monitoring, retraining, deprecation. Can speak to its business-metric impact.
- **A launch gate contribution.** Added at least one dimension to the launch gate (a new offline check, a new guardrail metric, a new counterfactual estimator — mod-107, mod-110).
- **A cross-team contract.** Negotiated at least one explicit contract with an adjacent team — a feature-store schema change, a serving SLO adjustment, a reranker interface — with the handoff written down.
- **A post-launch review.** Authored at least one post-launch review (chapter 07) whose section 5 contained a lesson that changed the team's practice.
- **A mentoring touch.** Mentored an L25 engineer on at least one scoped task; the L25's resulting artefact exists and is cited in their own packet.
- **A design-review voice.** Attended at least one design review for an adjacent team's work and offered recsys-specific feedback that was incorporated.
- **A monthly-digest contribution.** Authored at least one monthly digest (chapter 04 Layer 1).

### L40 — the staff-track observables

(Included for completeness and for mentors building a mental model; L30 → L40 is not a "promotion" in most orgs' sense, it is a role scope change, but the observables are useful.) Chapter 01 of this module and chapter 01 of mod-101 are the full description; the artefacts a committee reads are:

- A multi-team recsys roadmap (chapter 02 artefact).
- A build-vs-adopt memo (chapter 03 artefact).
- Cross-audience briefings (chapter 05) delivered to each of the five audiences at least once.
- A portfolio recsys risk register (chapter 06 artefact).
- A decision journal with at least one year's accumulation (chapter 07).
- A shipped generation of L25s into L30s (chapter 08 — this chapter's recursion).

## Artefact-based evaluation

The promotion committee reads artefacts. The staff engineer's mentorship work is partly about making sure those artefacts exist and are legible.

For each observable above, name the specific artefact and the archive location:

| Observable | Artefact | Where it lives |
|---|---|---|
| Model-training loop | PR + training-run report | Internal ML repo + experiment tracker |
| Offline evaluation | Evaluation report | Team wiki, tagged by model and surface |
| One cascade stage | Design-doc or PR series | Design-doc archive |
| Documented debugging | Write-up | Debugging-archive / `post-launch` folder |
| Internal blog post | Wiki page | Team wiki |
| Teaching moment | Meeting notes or doc | Team-notes archive |
| Model in production | Production-ownership entry | Service catalogue |
| Launch gate contribution | PR + decision-journal entry | Launch-gate repo + chapter-07 journal |
| Cross-team contract | Contract doc | Cross-team-contract archive |
| Post-launch review | Review doc | Chapter 07 archive |
| Mentoring touch | Mentee artefact + mentor-of-record note | Both archives |
| Design-review voice | Review-comment thread | Design-review tool |
| Monthly digest | Digest page | Chapter 04 archive |

The staff engineer's job is to make sure these archives *exist* and are searchable. If "the team wiki" is a search for a page that may or may not be indexed, promotion packets are harder to build.

## The mentorship practices

Three low-cost, high-leverage practices:

### Practice 1 — the quarterly review conversation

The staff engineer has a one-hour conversation with each L25 / L30 engineer in their orbit once a quarter. The conversation covers:

- **The artefact inventory.** What did the engineer ship this quarter? Is it in the archive, tagged, searchable? If not, make it so by end of week.
- **The skill ladder.** What one skill on the L25 or L30 checklist would be the next natural addition? What would a shippable artefact for that skill look like?
- **The feedback.** One thing working well, one thing to work on. Named, specific.
- **The resources.** Which mod-101 – mod-112 chapter, which paper from the monthly digest, which internal post is the right read.

This conversation is not the EM's one-on-one. It is the IC-staff mentoring touch, distinct and additive. Many orgs do not have it; introducing it is a staff-engineer contribution.

### Practice 2 — the scoped project

Once a year, each L25 / L30 in the staff engineer's orbit gets a *scoped project* that is calibrated to the next observable on their ladder. For an L25 who has not yet produced a group-disaggregated evaluation, the scoped project is "produce the group-disaggregated evaluation for our Q3 ranker launch, co-authored with the responsible-recsys owner." For an L30 who has not yet authored a monthly digest, the scoped project is "author the digest for the next month in the rotation."

The project is small — two to six weeks of partial attention — but it is observable. It produces an artefact. The staff engineer is the mentor-of-record on it, not the EM.

### Practice 3 — the artefact pre-read

When an L25 or L30 is approaching a performance review or a promotion packet, the staff engineer reads a draft of the packet a month before submission. The read is for:

- Does the packet reference the artefacts in the archive, with searchable titles?
- Does each observable on the ladder have at least one named artefact?
- Does the narrative connect the artefacts to the level criteria in the org's framework?

The staff engineer is not the author of the packet (the engineer is) and not the approver (the EM and the committee are). The pre-read is editorial; its payoff is that packets reach the committee in the shape the committee can read.

## The promotion-committee pack template

For the staff engineer who contributes to or chairs the committee (varies by org), the pack template is:

```
# Promotion Committee Pack — <Engineer Name> — <Target Level>

## 1. Summary
Two paragraphs. The engineer, their scope, the case for the promotion.

## 2. The observables met
A table mapping each observable on the target-level checklist to the
engineer's shipped artefact. Each row has a link.

## 3. Business impact
A paragraph on the measurable business or product impact of the
engineer's work, in A/B-attested or launch-review-attested units.

## 4. Cross-team contributions
The explicit cross-team contracts, mentorships, and design-review
contributions. Each named; each with a peer who can speak to it.

## 5. Growth areas
One or two growth areas the engineer is working on, with the plan.
A pack with no growth areas reads as unserious to a committee.

## 6. Risks and failure modes
What the committee should watch for post-promotion. The pack is
not a rubber stamp.

## 7. Peer feedback
Named peers, their sign-off, their one-line comment.

## 8. Committee ask
The level, the effective date, any specific commitments from the
promotion (e.g., stretch assignment).
```

Three structural rules:

- **Observables, not adjectives.** "Technical leadership" is an adjective. "Owned the launch of the v4 home-feed ranker, authored two decision-journal entries on the cascade-redesign decision, mentored two L25s to L30 observables — artefacts linked" is observables. Committees read observables.
- **Links, not quotes.** Every claim has a link to the archive. A pack whose claims are not followable is a pack the committee discounts.
- **A failure mode.** Section 6 exists on purpose. The honest naming of failure modes earns the committee's trust and makes approvals more durable.

## Common failure modes in the mentorship workstream

Three practical pitfalls to watch for:

1. **The staff engineer becomes the bottleneck.** Every L25 / L30 wants the staff engineer's time on every design review. The correction is to establish a second-tier mentor cadence — senior L30s mentoring L25s, with the staff engineer reviewing the second-tier mentors quarterly rather than every mentee individually.
2. **Artefact-production becomes a game.** Engineers write the digest or author the design-doc to satisfy the rubric, not because the work demands it. The correction is to scope the rubric to artefacts that are *naturally generated by the role*, not extra homework. The chapter-04 digest is only a promotion artefact because it is also a running operational need.
3. **Mentorship over-replaces management.** The staff engineer who tries to run promotion from the IC side without the EM's weight stresses the relationship. The IC-staff mentoring is *advisory input* to the EM; the EM owns the calibration and the HR-visible process.

## Boundary to `ai-infra-team-lead-learning`

The engineering-manager counterpart at level 40 (`ai-infra-team-lead-learning`) owns:

- One-on-ones.
- Performance reviews at the HR process level.
- Compensation discussions.
- Calibration meetings.
- Hiring loops end-to-end.
- PIP authorship.

The IC-staff role in this module owns:

- The skill ladder (as a technical artefact).
- Mentorship touches (quarterly conversation, scoped projects, artefact pre-reads).
- Promotion-packet editorial input.
- The committee-side view when the staff engineer sits on committees.

The two roles are explicitly complementary. A staff engineer who tries to carry the full EM workload will either burn out or step on the EM's authority; an EM who tries to carry the IC-staff artefact work will either produce less deep artefacts or lose technical currency. The handshake: the staff engineer and the EM meet biweekly, the staff engineer brings artefact observations, the EM brings people observations, both sides act on the overlap.

## Example — a quarter's mentorship activity

A staff engineer in a four-team recsys org with ten L25 / L30 engineers across those teams might ship, in a given quarter:

- 10 × 1-hour quarterly review conversations.
- 2 – 3 scoped projects initiated or completed, each with a named mentee.
- 1 – 2 promotion-packet pre-reads.
- 1 committee seat on the biannual promotion cycle.
- 1 monthly-digest rotation slot (as a contributor, not every month).
- 1 – 2 design-review deep-reads to model the practice for the L30s.

Total time cost: roughly 15 – 25 hours per quarter. Payoff: a measurable developmental pipeline a year later.

## Exercise

There is no exercise paired specifically to this chapter. The observables, templates, and practices here are expected to be applied in-situ by the reader; the module's exercise set (01 – 05) covers roadmap, build-vs-adopt, reading cadence, briefings, risk register, which are the artefacts a mentorship conversation most often uses as reference material.

## Summary

- The staff engineer owns the IC-staff side of mentorship: skill ladder, artefact-based evaluation, mentorship practices, promotion-packet editorial. The EM (`ai-infra-team-lead`) owns the HR process side.
- The observable skill ladder for L25 and L30 is artefact-based — model training, offline evaluation, cascade stage, debugging write-up, internal post, teaching moment (L25); production model, launch-gate contribution, cross-team contract, post-launch review, mentoring touch, design-review voice, digest contribution (L30).
- Three mentorship practices run quarterly: the one-hour review conversation, the once-a-year scoped project, the month-before-packet pre-read.
- The promotion-committee pack is observables-and-links, not adjectives-and-narrative; a named growth area and failure mode are structural requirements.
- Chapter 09 is next — the boundaries upward to `principal-ml-engineer-learning` (L50) and sideways to `ai-infra-team-lead-learning` (L40 peer).
