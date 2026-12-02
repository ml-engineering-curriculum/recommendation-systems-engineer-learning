# Boundaries — Principal ML Engineer (L50) and the Engineering-Manager Path (L40 peer)

## Motivation

The level-40 Recommendation Systems Engineer is at the top of the IC-staff altitude for the recsys track. Two directly adjacent roles exist:

- **Up**: `principal-ml-engineer-learning` (level 50) — the industry-wide, multi-year, board-level ML technical direction.
- **Sideways on the EM path**: `ai-infra-team-lead-learning` (level 40 peer, EM path) — the engineering-manager counterpart at the same altitude.

The boundaries matter for two reasons. First, a staff engineer who accidentally picks up L50 scope sheds detail at the altitude where detail is where they earn their keep. Second, a staff engineer who accidentally picks up EM scope either steps on the EM's authority (bad for the team) or dilutes their own IC time (bad for the stack).

This chapter names what belongs on each side of the boundary, how the handshake works, and the typical escalation / deferral patterns.

## Boundary upward — `principal-ml-engineer-learning` (level 50)

### What a principal owns

The level-50 Principal ML Engineer (track: `principal-ml-engineer-learning`) owns the altitude above this module:

- **Multi-year platform strategy.** The three-to-five-year arc of what the ML platform looks like, what frameworks and systems it bets on, and what the industry-wide trajectory of the field implies. Where this module's chapter 03 writes a build-vs-adopt memo for the current cycle, the principal frames the next-two-cycles direction.
- **Industry-wide positioning.** Representing the company externally — conference keynotes, standards bodies, academic collaborations, public technical posts. The principal is the public face of the company's technical point of view.
- **Cross-track strategic direction.** When the question is "should the company's ML investment shift from recsys to generative or vice versa, what is the five-year hiring plan, what is the data-platform direction that serves all three," the principal is the person framing it. The staff engineers on each track are the inputs.
- **Board-level risk and strategic framing.** The audit committee of the board, the risk committee at the board level, strategic conversations at the CTO / CEO altitude. The staff engineer's governance-board brief (chapter 05 Audience 4, chapter 06 register) is the input to the principal's board framing.
- **Industry-wide collaborations.** Standards bodies, academic partnerships, cross-company working groups.

The principal is typically one per company (sometimes two or three in very large orgs). The staff engineer is *not* the principal in waiting; the principal role is a distinct scope and not everyone who is a strong level-40 maps to it.

### What the staff engineer hands off up

- The annual roadmap and build-vs-adopt memos (chapters 02, 03), as input to the principal's multi-year framing.
- The portfolio risk register (chapter 06), as input to the principal's board-level framing.
- The decision-journal highlights (chapter 07) over the past year, as input to the principal's industry-trend reading.
- Technical content for external talks or papers the principal is giving; the staff engineer is often the co-author or the "the engineer on the slide."
- Named questions where the staff engineer wants the principal's altitude — "we are at a decision between shape 2 and shape 3 of the generative-vs-classical trajectory; here is the memo; your read?"

### What the staff engineer should *not* pick up from the principal's workload

- Multi-year platform strategy beyond the next two cycles. The staff engineer writes the next cycle's memo; the next-two-cycles framing is explicitly the principal's altitude.
- Board-level framing. The staff engineer briefs the governance board on the register (chapter 05 Audience 4); the principal briefs the full board on strategic direction. They are different artefacts.
- External representation at industry conferences as the company's ML voice. The staff engineer may give talks about specific recsys work; the "where our ML is going in three years" keynote is the principal.
- Cross-track investment-balance decisions. The principal frames; the staff engineer argues for the recsys track's share.

### How the handshake works

A typical healthy staff-to-principal cadence:

- **Weekly or biweekly sync, 30 minutes.** The staff engineer brings the week's open decisions; the principal brings the cross-track context. The staff engineer learns the altitude; the principal learns the ground truth of the recsys stack.
- **Co-authored board briefs.** The staff engineer writes the recsys section; the principal frames it alongside the other tracks. One artefact, two authors.
- **Named escalation paths.** When a decision needs a principal's altitude ("we are considering abandoning two-tower retrieval on the long-tail surface"), the staff engineer surfaces it with a memo and an ask, not as a surprise.

When the principal role is unfilled (common in smaller orgs), the staff engineer is *acting* in the principal scope for that track. That is survivable for a quarter or two; past that, the staff engineer's own scope erodes. The right move is to escalate the unfilled-principal problem to the CTO as a staffing conversation — not to permanently absorb the altitude.

## Boundary sideways — `ai-infra-team-lead-learning` (level 40 peer, EM path)

### What the engineering manager owns

The level-40 EM counterpart (track: `ai-infra-team-lead-learning`) owns the people side of the same altitude:

- **People management.** One-on-ones, career conversations, performance reviews at the HR level, compensation, PIP authorship, exit interviews. The relationship with each engineer's professional growth sits here, not with the IC-staff.
- **Hiring loops.** The pipeline, the interview-panel composition, the offer process, the onboarding plan. The staff engineer participates (interview panels, calibrations) but does not own.
- **Headcount and budget.** Negotiating next-quarter headcount with the engineering director, allocating the budget across teams, approving travel / training / tooling costs.
- **Team process.** Sprint cadence, planning rituals, incident-response rota, on-call rotation design. Agile / Scrum / Kanban process-tier decisions.
- **Calibration meetings.** The meeting where the team's engineers are placed in the org's performance distribution against peers. The EM represents the team; the staff engineer provides technical input but is not the voter.
- **Day-to-day unblocking at the people level.** A difficult cross-team interpersonal situation, a report-to-report conflict, a report's personal / family situation affecting work.

### What the staff engineer hands off sideways

- Technical-performance observations on each engineer the EM manages. Specific: "engineer-A owned the launch of v4; the decision-journal entry is strong, the post-launch review is weak; I would work on the latter this quarter."
- Artefact evaluations for promotion packets (chapter 08 pre-reads).
- Design-review feedback the EM can feed into one-on-ones ("engineer-B's design-doc was good but under-cites the mod-107 prior work; worth a conversation").
- Candidate-interview feedback from loops the staff engineer participates in.
- Cross-team dependency pain the staff engineer observes (so the EM can bring it up with the peer EM).

### What the staff engineer should *not* pick up from the EM's workload

- Running the one-on-ones.
- Compensation conversations.
- Authoring the PIP.
- Owning the calibration meeting's outcome.
- The hiring process end-to-end.
- Day-to-day team-process rituals.

The staff engineer who carries any of these is either filling a gap (acceptable short-term) or diluting their own IC-staff output (not acceptable sustained). If the gap is sustained, it is a staffing conversation with the engineering director.

### How the handshake works

A typical healthy staff-EM cadence for a shared team (or set of teams):

- **Weekly or biweekly sync, 30 minutes.** The staff engineer brings technical artefact observations; the EM brings people observations. Both sides act on the overlap.
- **Co-review of the roadmap.** Chapter 02's roadmap is a joint artefact. The staff engineer writes the technical substance; the EM reviews for feasibility given headcount and priorities.
- **Co-review of the risk register.** Chapter 06's register is engineering-authored, but the EM weighs in on resourcing the controls. "Who on my team can own this control" is an EM conversation.
- **Shared promotion-committee input.** The staff engineer brings artefact pre-reads (chapter 08); the EM brings process ownership. Both go into the packet.
- **Named conflict-resolution path.** When the staff engineer and the EM disagree — on whether to resource a given control, on a promotion recommendation, on a team-shape re-org — the disagreement is surfaced to the engineering director, not litigated in front of the team.

## The three-role model, as a shared mental model

For any given team or set of teams in the recsys org:

- **IC-staff / staff engineer (this role)** — technical scope, roadmap authorship, build-vs-adopt memos, risk register, artefact-based mentorship.
- **EM (`ai-infra-team-lead-learning`)** — people, process, hiring, calibration.
- **Principal (`principal-ml-engineer-learning`)** — multi-year platform direction, industry-wide positioning, board-level framing.

The three roles are additive and non-overlapping in the healthy case. The staff engineer who partners well with both the EM and the principal:

- Accelerates the EM's technical-evidence intake for performance reviews.
- Produces the ground-truth input the principal frames as multi-year direction.
- Earns the latitude to drive technical-direction calls on the recsys stack without re-litigating each one.

The three-role model also gives the staff engineer a clear growth question: which of the two adjacent paths is the one to grow toward over the next 2 – 3 years? The IC-staff path continues toward principal (deeper technical scope, more cross-track framing); the EM path continues toward engineering director. The chapter does not prescribe one; it names that the decision is in the engineer's hands and that each path has its own continuation curriculum (`principal-ml-engineer-learning` up, `ai-infra-team-lead-learning` sideways).

## Example — a cross-role week

A week in the life of a staff recsys engineer, with the boundaries visible:

- **Monday.** Weekly sync with the EM (people / process). Weekly sync with the principal (altitude).
- **Tuesday.** Roadmap authorship (chapter 02) — own work. Mid-afternoon: deep review of a design-doc from an L30 engineer — mentorship touch (chapter 08).
- **Wednesday.** Product-partner briefing (chapter 05 Audience 1). Mid-afternoon: review of the risk register's weekly updates (chapter 06).
- **Thursday.** Build-vs-adopt memo deep-work (chapter 03). Reading time (chapter 04 Layer 2 memo preparation).
- **Friday.** Afternoon: monthly digest review pass (chapter 04 Layer 1). End-of-day: decision-journal entry on the week's calls (chapter 07).

The EM and principal never show up on the week's artefact list because their weeks look different. The staff engineer's week is the artefact list. If a week has no artefact production, that is a signal — either the altitude has slipped (doing other peers' work) or the scope has drifted.

## When the boundaries are unclear

Three practical shapes of boundary ambiguity to expect:

- **No principal in the org.** Common in mid-size companies. The staff engineer sometimes carries altitude up; the sustainable move is to name the gap in the governance-board brief ("this is a question we would normally escalate to a principal; absent one, I am proposing...") and let the engineering director decide to fill the gap or acknowledge the extended scope.
- **No dedicated EM for the team.** Rare at scale, common in startups. The staff engineer may partially cover; the drift risk is highest here. Named limits ("I will cover one-on-ones for the next quarter while the EM slot is open") make the drift reversible.
- **Multiple staff engineers on the same recsys stack.** Rare at mid-size, common at very large. The split is usually by surface or by stage (chapter 02 team-shape A vs B). The co-staff-engineer boundary is typically negotiated once in writing — who owns which surface / stage, who leads the quarterly roadmap-review, who owns the register — and revisited at each promotion / scope event.

## Linking out

Natural continuations if this track's altitude is no longer the right one for the reader:

- **`principal-ml-engineer-learning` (level 50).** The multi-year, cross-track, industry-wide scope. The natural next IC altitude after level 40.
- **`ai-infra-team-lead-learning` (level 40 peer, EM path).** The engineering-manager counterpart. The natural sideways move if the reader's leverage is through people rather than artefacts.

Neither path is "the promotion"; both are scope shifts with their own curricula.

## Summary

- The level-40 Recommendation Systems Engineer sits between a level-50 Principal ML Engineer (up) and a level-40 Engineering Manager (`ai-infra-team-lead-learning`, sideways on the EM path).
- Boundary up: principal owns multi-year platform strategy, industry-wide positioning, board-level framing. Staff engineer supplies the memos, roadmaps, and risk register as input and co-authors some artefacts.
- Boundary sideways: EM owns people, process, hiring, calibration. Staff engineer supplies artefact-based input for performance reviews and promotion packets.
- The three roles are additive; the staff engineer partners with both. Carrying either adjacent role sustained is a staffing conversation, not a scope expansion.
- Natural continuation curricula: `principal-ml-engineer-learning` (up) and `ai-infra-team-lead-learning` (sideways EM path).

Module close. The exercises (01 – 05) ask you to produce the five artefacts this module is organised around — roadmap, build-vs-adopt memo, reading-cadence operation plan, cross-audience briefings, risk register — for a stack of your choice.
