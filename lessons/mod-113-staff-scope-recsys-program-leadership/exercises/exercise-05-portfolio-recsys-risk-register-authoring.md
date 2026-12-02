# exercise-05: Portfolio Recsys Risk Register Authoring

**Estimated effort:** 2 hours

## Objective

Author a portfolio recsys risk register for a real or hypothesised recsys product, applying chapter 06's schema, the three-score convention (inherent / residual / control-defeated), and the four item generators (regulatory, responsible-recsys, operational, ethical / policy). The deliverable is a register fragment — ten entries across at least three surfaces — plus a portfolio heat map and the first governance-board briefing that would walk it.

The emphasis is on *coverage breadth and scoring honesty*, not on authoring every possible entry.

## Prerequisites

- Chapter 06 of this module.
- mod-112, especially chapter 09 (regulated verticals) and chapter 10 (peer-track boundaries).
- Chapter 05 of this module (the briefing format the register feeds).
- Chapter 07 of this module (the learning-review and decision-journal practice that keeps the register live).

## Problem statement

Pick one of:

- Your current product (preferred), with the surfaces you know in detail.
- One of exercise-01's scenarios (A, B, C).

Author the register fragment for the product.

## Requirements

### Part A — the surface inventory

A one-page inventory naming:

1. Each recsys surface the product operates (home feed, search, product-detail rail, notifications, ads, email, etc.).
2. For each surface: the primary engagement metric, the owning team, the regulatory jurisdictions that apply.
3. The peer-track owners you will name on register entries: the AI risk engineer counterpart (if one exists), the AI privacy engineer counterpart, the AI infra security counterpart, counsel.

### Part B — the register fragment

Author *ten* register entries using the chapter 06 schema. The entries must distribute across the four generators and across at least three surfaces. A suggested distribution for ten entries:

- **4 regulatory entries.** At least one each for DSA Article 27, EU AI Act (Annex III or Article 11 technical file), and one US-specific regulation (NYC LL 144 if employment-matching is in scope, or COPPA if children are, or FCRA if financial offers are). The fourth can be GDPR Article 22, CCPA + CPRA, or sector-specific.
- **3 responsible-recsys entries.** One exposure-fairness, one calibration-or-diversity, one debiasing or privacy-plumbing. Grounded in mod-112 chapters 02 – 08.
- **2 operational entries.** ANN index staleness, feature-store online/offline parity failure, continuous-training silent failure, embedding-table drift, or an equivalent.
- **1 ethical / policy entry.** A forward-looking item that is not yet binding regulation (political-content personalisation, LLM-rationale defamation risk, auction-ranker feedback loop, data-sharing risk with a partner, or similar).

For each entry:

- Fill every field of chapter 06's schema (item_id, title, surface, category, regulation, stakeholder, description, inherent_risk, controls, residual_risk, control_defeated, monitoring, owner, peer_owner, status, last_reviewed, next_review, decisions, evidence). If a field is unknown, write "unknown"; do not guess.
- Include the specific regulation reference (Article / Section / Rule) in the `description` where relevant.
- Name at least one concrete control per entry.
- Score all three risks on a four-point scale (`low` / `medium` / `high` / `critical`); document your reasoning in the entry's `description` when the score is non-obvious.

### Part C — the portfolio heat map

Produce the two heat maps from chapter 06:

- **Heat map 1 — residual-vs-inherent.** 4×4 grid with item IDs plotted in cells. Text rendering is fine.
- **Heat map 2 — control-defeated-vs-residual.** Same format. Explicitly intended to surface items whose controls work but whose failure would be catastrophic.

Attach a half-paragraph read of the maps: "the portfolio clusters in <cells>; the critical / control-defeated items requiring attention are X, Y, Z."

### Part D — the governance-board briefing

Using chapter 05 Audience 4's template, draft a 10 – 15 slide governance-board briefing on the register. Specifically:

- Slide 1 — one decision requested of the board (pick one of your ten entries whose residual-risk recommendation is "accept with monitoring" or a similar decision requiring the board's sign-off).
- Slide 2 — the register at a glance (counts by surface, by category, by inherent-risk bucket).
- Slides 3 – 5 — movement since last quarter. For an exercise you can simulate this: three items that moved up, two that moved down, one closed, one new.
- Slides 6 – 10 — deep dive on the 2 – 3 items requiring decision.
- Slide 11 — the heat map from Part C.
- Slide 12 — portfolio trajectory (simulate four quarters of history if needed).
- Slide 13 — peer-track alignment.
- Slide 14 — asks of the board, repeated.

Slides can be text-only (markdown slide separators); the discipline is the structure, not the design.

### Part E — the running-update plan

A half-page document naming:

1. Who owns the "running update" discipline (chapter 06's first cadence layer) for each entry.
2. The specific trigger that updates each entry (a control ships, a test fails, a regulation changes).
3. The quarterly review meeting cadence — when, who attends, what the pre-read is.
4. The annual re-baseline date and what the deliverable looks like.

## Starter guidance

- **Describe the risk, not the solution.** The `description` field is the risk. If you find yourself writing "we should do X," that belongs in `controls`, not `description`.
- **Score honestly.** Inherent risk is almost always `high` or `critical` for regulated entries — that is the point of the inherent score. Residual risk reflects what the controls actually buy, not what you wish they bought.
- **Control-defeated is the staff-scope score.** If you find most entries have `control_defeated` equal to or close to `inherent_risk`, you are describing controls that would catastrophically fail silently. That is the signal to invest in monitoring, not to rewrite the scores.
- **Don't invent regulations.** Cite real Articles / Sections / Rules. If a regulation does not apply to your surface, do not fabricate one; prefer an operational or ethical entry instead.
- **Name the peer owner by role.** Even if the peer does not exist in your org today, name the role (`ai-risk-engineer`, `ai-privacy-engineer`, etc.) so the register is portable when the role is hired.

## Acceptance criteria

- The surface inventory names at least three surfaces with their metrics, teams, and jurisdictions.
- The register fragment has exactly ten entries, every field of the schema populated (no missing fields; "unknown" is allowed for genuinely unknown).
- The ten entries distribute across the four generators as described (4 regulatory, 3 responsible-recsys, 2 operational, 1 ethical / policy) and across at least three surfaces.
- Each entry has a specific control, a specific monitoring mechanism, and a named peer owner.
- Both heat maps are produced with the ten entries plotted; a half-paragraph read of the maps is attached.
- The governance-board briefing follows the 14-slide chapter-05 template with at least one named decision for the board.
- The running-update plan names owners, triggers, meeting cadence, and annual re-baseline.

## Stretch goals

- **Extend the register.** Author 20 entries total (chapter 06 cites "~40 for a mature consumer product across 4 – 10 surfaces" as the shape). Twenty is the first number at which heat-map patterns start to emerge.
- **Simulate a year of updates.** Walk the register forward four quarters, making plausible movements (controls shipped, items closed, items identified, incidents happened). Attach the quarterly-trajectory slide.
- **Draft the three post-failure reviews.** For three entries where `control_defeated` is `high` or `critical`, draft the chapter-07-template post-failure review for the hypothesised failure. These become the monitoring-system test cases.
- **Cross-reference to the three-signature checklist.** For each regulatory entry, name the three signatures (engineering, peer-track, counsel) per mod-112 chapter 10. If the chain is incomplete, that is a register-maintenance task to add.
- **Decision-journal entry.** Write a chapter-07-template decision-journal entry on the one register item whose residual-risk score was the hardest to defend.
