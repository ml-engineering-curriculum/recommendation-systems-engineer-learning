# exercise-04: Cross-Audience Briefing Templates

**Estimated effort:** 2 hours

## Objective

Produce the five audience-specific briefings from chapter 05 — product partner, infra, legal / regulator, governance board, exec — for *one* underlying event (a quarter's worth of recsys activity, or a specific launch, or a specific risk-register update). The deliverable is five short briefings from the same source material, demonstrating the translation discipline chapter 05 requires.

The emphasis is on translation and consistency: the same metrics, the same risks, the same decisions, framed five ways.

## Prerequisites

- Chapter 05 of this module.
- Chapter 02 (the roadmap behind the briefings) and chapter 06 (the risk register behind the governance briefing) are the source material.
- mod-110 (evaluation + online experimentation) for A/B-attested-metrics discipline.
- mod-112 chapter 09 (regulated verticals) for the legal / regulator briefing's vocabulary.

## Problem statement

Pick one underlying event to brief about. Three good shapes:

- **A quarterly recap + next-quarter preview.** The most common staff-engineer briefing shape; aligns naturally to all five audiences.
- **A specific launch + its result.** A single home-feed ranker v4 launch (or equivalent), with A/B results, and the staff-engineer's read on next steps.
- **A specific risk-register event.** A newly surfaced register item (DSA Article 27 refresh now overdue, or an LL 144 bias-audit result requiring a decision), briefed across all five audiences to drive the right response.

Use your real stack if you have one, or one of exercise-01's scenarios (A, B, C).

## Requirements

### Part A — the source-of-truth sheet

Before writing the five briefings, produce a one-page "source of truth" sheet listing:

1. The event being briefed, in two or three sentences.
2. All the metrics you will cite, each with a single numerical value and its measurement context (A/B window, offline split, exposure parity across groups G0 and G1, etc.).
3. All the risks you will cite, each with a chapter-06-schema entry (inherent / residual / control-defeated).
4. All the decisions being requested, listed once each.
5. Any peer-track sign-offs that gate the release (chapter 09's handshakes from mod-112).

This sheet is the single source; every audience briefing cites from it.

### Part B — the five briefings

For each audience, produce the briefing as described in chapter 05:

#### Briefing 1 — product partner (one page, ~5 min walkthrough)

Follow chapter 05's Audience 1 template exactly. Primary metric in business units; trade-offs visible to the PM; risks visible to the PM; what happens if the decision slips.

#### Briefing 2 — infra counterpart (2 – 3 pages)

Follow chapter 05's Audience 2 template. Engineering-native vocabulary (QPS, p50/p95/p99 latency, GPU-hours, embedding-table size, index size). Specific resource ask with a date; failure mode if the ask is not met; reversibility if the pilot fails.

#### Briefing 3 — legal / regulator (3 – 5 pages)

Follow chapter 05's Audience 3 template. Regulation-precise vocabulary (named Articles / Sections / Rules). Obligation-to-artefact map (mod-112 chapter 09). Named gaps with dates and owners. Explicit note of which claims are engineering statements versus legal statements counsel owns.

#### Briefing 4 — governance board (10 – 15 slides)

Follow chapter 05's Audience 4 template. Portfolio heat map; register movement since last quarter; deep dive on the 2 – 3 items requiring a decision; peer-track alignment. The slides can be text-only (markdown slide delineators) if you don't want to build a visual deck.

#### Briefing 5 — exec (5 – 8 slides)

Follow chapter 05's Audience 5 template. Business outcomes; strategic bet state; 12-month and 2 – 3 year horizons; blockers from leadership; one risk-snapshot slide; asks repeated.

### Part C — the consistency audit

A half-page audit in which you cross-check the five briefings against the source-of-truth sheet:

1. For each metric cited anywhere, is it the same value and same measurement in all briefings that cite it?
2. For each risk cited, does it have consistent scoring across briefings?
3. For each decision requested, is it stated consistently?
4. If any inconsistency exists, is it *intentional* (per-audience precision tradeoff) or *accidental* (bug)? Name each explicitly.

The audit is what distinguishes a staff briefing set from five parallel reports. A missed consistency item is the single most common trust-eroding mistake chapter 05 warns about.

### Part D — reflection

A half-page reflection answering:

- Which audience was hardest to write for, and why (vocabulary? decision clarity? asks?)?
- Which audience's briefing most changed the framing of the underlying event compared to how you would have described it to a peer engineer?
- Which audience is the one your current role undersupplies — i.e., which briefing is least practised in your organisation today?

## Starter guidance

- **Write the source-of-truth sheet first.** The temptation is to start with the exec slide ("the shortest one"). Resist. Every briefing depends on the same facts; freeze them first.
- **Write the five briefings in this order: infra → product → legal → governance → exec.** Infra is the most engineering-native (closest to your default mental model). Product forces the first translation. Legal forces the regulation-precise discipline. Governance forces the register discipline. Exec forces the ruthless ROI framing. In that order you exercise each translation separately.
- **Lead each briefing with the decision.** If your draft does not have a decision in the first paragraph / first slide, rewrite the opening.
- **End each briefing with the cost of deferral.** Audience-specific: for product, user-visible impact; for infra, which milestone slips; for legal, regulatory window; for governance, next quarter's risk shift; for exec, strategic cost.
- **Don't fabricate.** If you don't know an A/B result, don't invent one — say "A/B result pending, target ±0.3 % CTR, decision 2026-12-15." The honesty is what makes the artefact defensible.

## Acceptance criteria

- The source-of-truth sheet lists the event, the metrics (with context), the risks (with scoring), the decisions, and the peer sign-offs.
- All five briefings are present, each matching its chapter-05 template (length, structure, vocabulary).
- Each briefing *leads with a decision* in the first paragraph / slide.
- Each briefing *ends with the cost of deferral* appropriate to its audience.
- The consistency audit cross-checks metrics, risks, and decisions across the five briefings.
- The reflection answers all three prompts in Part D.

## Stretch goals

- **Role-play the delivery.** Walk the governance-board or exec briefing with a trusted colleague (or role-play solo). Note the questions they ask. Attach the notes.
- **Add a crisis-shape briefing.** Write a sixth briefing in the shape of an emergency to the governance board + legal + exec (a single document, all three audiences at once). This is the shape a real incident briefing takes; it's worth drafting the template before you need it.
- **Translate once more — to the engineering team itself.** Add a seventh, internal-engineering briefing: 1 – 2 pages, no translation, direct peer-to-peer. The contrast against the exec slide clarifies how much framing work the staff engineer does.
- **Record the briefings orally.** Record yourself walking each briefing in 5 – 10 minutes. Listen back. The vocabulary mismatches that survive a written review often become obvious when spoken aloud.
- **Attach a feedback form.** Append a one-paragraph post-briefing feedback form for each audience, so when you deliver the real version you can track whether the audience got the decision asked of them.
