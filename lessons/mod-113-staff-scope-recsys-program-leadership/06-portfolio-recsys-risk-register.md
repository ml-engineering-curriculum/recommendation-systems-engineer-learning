# The Portfolio Recsys Risk Register — Live, Across Surfaces, with Inherent / Residual / Control-Defeated Scoring

## Motivation

mod-112 chapter 09 built the per-surface audit artefact — the DSA parameter disclosure, the EU AI Act Article 11 technical file, the NYC LL 144 bias-audit report, the FCRA attribution-explanation service. Each is a point-in-time document for one surface against one regulation. At staff scope the question is: across *every* recsys surface the company operates — home feed, search, notifications, product-detail rails, ads auction, recommendation emails — what is the *live* state of recsys-risk exposure, and how do we govern the whole portfolio as one?

That artefact is the **portfolio recsys risk register**. It is:

- **Portfolio-scope.** Every surface, every regulation, every known risk from the five stakeholder classes of mod-112.
- **Live.** Updated on an owned cadence (at least quarterly, in practice a running document). Not a point-in-time report.
- **Scored three ways** per item — inherent, residual, and control-defeated — so the governance board can see both what the mitigation bought and what the mitigation's own failure would expose.
- **Aligned to `ai-risk-engineer-learning` framing.** The peer track (level 25) owns the depth of risk-engineering methodology (NIST AI RMF, ISO/IEC 42001, impossibility-result derivations). This register borrows their scoring convention so the governance board does not have to translate between tracks.

This chapter is the register's template, scoring convention, and update cadence. The chapter's exercise asks you to populate the register for a real portfolio.

## The three risk scores

Every item in the register gets three scores, each on a `low / medium / high / critical` four-point scale (adjust to your org's existing framework, but keep three scores per item).

- **Inherent risk.** The exposure *if no control were in place.* "If the ranker made no fairness-aware reranker pass at all, how bad is the DSA-exposure situation?" This score usually does not change once the surface and regulation are identified; it is the starting point.
- **Residual risk.** The exposure *with the current controls in place and operating as designed.* "Given that the reranker runs, the bias-audit pipeline runs annually, the DP-SGD budget is honoured, what is the remaining exposure?" This score moves as controls are added, upgraded, or deprecated.
- **Control-defeated risk.** The exposure *if the controls fail silently.* "Given that the reranker is in place, what happens if a config change turns it off for 48 hours before monitoring notices?" This is the audit question that most distinguishes a staff-scope register from a point-in-time report: a mitigation whose failure is catastrophic deserves additional safeguards (redundancy, hard-fail gates, real-time monitoring) even if the residual-risk score is low.

The three-score framing comes from standard enterprise risk-management practice (inherent + residual is the common pair; control-defeated is the staff-scope extension that forces monitoring and failure-mode thinking). `ai-risk-engineer-learning` (peer, level 25) owns the depth; this module uses the convention and names the handoff.

## The item schema

Every register entry has the following fields:

```
item_id:          REC-YYYY-NNN                # stable id, year + sequence
title:            One-line description
surface:          home-feed | search | ...    # which surface(s) this covers
category:         fairness | privacy | regulatory | safety | quality |
                  operational | ethical | governance
regulation:       DSA-27 | DSA-38 | AIA-Art11 | LL-144 | COPPA | FCRA |
                  GDPR-22 | internal-policy | — (none)
stakeholder:      user | provider | protected-group | regulator |
                  governance | internal
description:      1–2 paragraphs of what the risk is, how it manifests,
                  and what evidence tells us about it
inherent_risk:    low | medium | high | critical
controls:         [list of controls in place, each with owner]
residual_risk:    low | medium | high | critical
control_defeated: low | medium | high | critical
monitoring:       how we detect that a control has failed
owner:            engineering owner (named)
peer_owner:       ai-risk-engineer / ai-privacy-engineer /
                  ai-infra-security / legal
status:           open | mitigated | monitoring | accepted | retired
last_reviewed:    YYYY-MM-DD
next_review:      YYYY-MM-DD
decisions:        [links to board decisions, chapter 05 governance briefings]
evidence:         [links to audit artefacts, dashboards, test runs]
```

Every field is mandatory. If a field is unknown, state "unknown" rather than guessing. An entry with four or more "unknown" fields is a staffing signal.

## The item-generation inventory

Where do register entries come from? Four generators:

1. **Regulations that bind the surface.** mod-112 chapter 09 inventoried DSA 27, DSA 38, EU AI Act Annex III + Articles 9 / 11 / 14, NYC LL 144, COPPA, GDPR Article 22, FCRA. Each binding regulation generates at least one register entry per applicable surface.
2. **Responsible-recsys engineering surfaces** from mod-112 chapters 02 – 08. Exposure fairness (chapter 02), group fairness (chapter 03), diversity (chapter 04), calibration (chapter 05), cold-start (chapter 06), debiasing (chapter 07), privacy plumbing (chapter 08). Each is at least one entry per surface where the control matters.
3. **Operational and quality risks** specific to recsys at scale. ANN index staleness, embedding-table drift, feature-store online/offline parity failures, continuous-training-pipeline silent-failure modes (mod-111). Many of these are not "regulatory" but they are the risks that caused last quarter's outage.
4. **Ethical and policy risks** that are not yet binding regulation. "Our personalisation on the political-content surface could trip the next political-advertising regulation"; "the LLM-rationale service could generate output that is defamatory"; "the auction-and-ranker interaction could create feedback loops that concentrate attention on a small set of providers." These are the risks the governance board most values the register for: early surfacing before a regulator or a news cycle surfaces them.

A healthy register for a mature consumer product has typically 40 – 100 live entries across 4 – 10 surfaces. Smaller numbers are fine for smaller products; larger numbers are fine for complex multi-regulator postures.

## Example entry

An abbreviated example:

```
item_id:            REC-2026-012
title:              EU DSA Article 27 parameter disclosure out of date
surface:            home-feed, search, product-detail-rail
category:           regulatory
regulation:         DSA-27
stakeholder:        regulator, user (as beneficiary of transparency)
description:        DSA Article 27 requires the main parameters of the
                    recommender system and any options for users to modify them
                    to be set out in plain and intelligible language in the
                    terms and conditions. Our current T&Cs reference the
                    recommender generically; the detail section has not been
                    refreshed since the home-feed ranker upgrade in Q2.
inherent_risk:      high
controls:
  - Annual T&C refresh in Q4 (owner: legal counsel)
  - Engineering parameter inventory (mod-112 ch 09 artefact,
    owner: staff recsys engineer)
residual_risk:      medium
control_defeated:   high (if Q4 refresh slips, we are materially non-compliant)
monitoring:         Calendar ticket + regulatory-tracker review each month
                    (chapter 04 regulatory track)
owner:              Staff recsys engineer
peer_owner:         ai-risk-engineer (packaging), legal (language)
status:             open
last_reviewed:      2026-09-15
next_review:        2026-12-01 (pre Q4 refresh)
decisions:          [link to Q3 governance-board brief]
evidence:           [link to current parameter inventory doc]
```

Three things the entry does well that the chapter asks you to replicate:

- The *description* names the specific Article and what the obligation requires. Not "DSA compliance" generically.
- *Inherent risk* is `high` and *residual risk* is `medium` because the annual refresh is a real control but not continuous. *Control-defeated* is `high` because a slipped refresh is itself the failure mode.
- The *monitoring* line names the specific mechanism (calendar ticket + chapter 04 regulatory track) rather than a vague "we'll watch this."

## The portfolio heat map

A single-page visualisation of the register, used as the lead slide for the governance-board briefing (chapter 05, Audience 4):

```
                 Inherent risk →
               low    medium   high    critical
Residual  ┌────────┬────────┬────────┬────────┐
risk      │        │        │        │        │
critical  │        │        │        │ ← item │  <- items here are
          │        │        │        │   ids  │     critical-after-
          ├────────┼────────┼────────┼────────┤     controls; demand
high      │        │        │        │        │     escalation
          │        │        │        │        │
          ├────────┼────────┼────────┼────────┤
medium    │        │        │ ← most │        │
          │        │        │  items │        │
          ├────────┼────────┼────────┼────────┤
low       │  item  │  item  │        │        │
          │  ids   │  ids   │        │        │
          └────────┴────────┴────────┴────────┘
```

The expected pattern for a healthy portfolio is: most items in the medium-residual / high-inherent cell (big risks, mitigated reasonably well); very few in the high-residual / high-inherent cell (big risks, poorly mitigated); nothing in the critical-residual column without a decision slip attached.

A separate control-defeated heat map lives on slide 2 of the governance brief: it is often the more revealing picture. An item whose residual risk is `low` but whose control-defeated risk is `critical` is a monitoring problem — the control works but its failure is catastrophic and silent, which is exactly the shape of an incident.

## Cadence

A live register has three rhythms:

1. **Running update.** Any time a control changes (reranker added, dashboard built, policy approved, incident happens), the owning engineer edits the entry the same day. Latency from "change happens" to "register reflects change" should be measured in days, not quarters.
2. **Quarterly review.** Before each governance-board briefing (chapter 05 Audience 4). The staff engineer walks the register with the peer-track owners (`ai-risk-engineer`, `ai-privacy-engineer`, `ai-infra-security`), updates scores, and decides which items get a decision slot in the board briefing.
3. **Annual re-baseline.** Alongside the annual best-paper tour (chapter 04 Layer 3). Re-score every item fresh; retired items get archived with an evidence link; new items get added for the previous year's additions.

Gaps between the running update and the quarterly review are a leading indicator. If entries get updated only right before the quarterly review, the register has decayed into a report; the running-update rhythm is where the staff engineer earns the title "lives the register."

## Linking to peer tracks

The register is a shared artefact. Peer tracks own adjacent depth:

- **`ai-risk-engineer-learning` (level 25).** Owns the methodology (NIST AI RMF Govern / Map / Measure / Manage; ISO/IEC 42001), the impossibility-result derivations (chapter 03 of mod-112 cites them; `ai-risk-engineer-learning` derives them), the model-card / system-card publication plumbing. The recsys register borrows the scoring convention; the peer track owns the audit-evidence packaging.
- **`ai-privacy-engineer-learning` (level 25).** Owns the DP-SGD depth, the federated-learning protocols, the PET vendor selection, the DPIA authorship. Any register entry tagged `privacy` has a peer-owner from this track.
- **`ai-infra-security` (level 25).** Owns the threat model for the serving and training stacks. Any register entry tagged `operational` with a security dimension has a peer-owner from this track.
- **Legal counsel.** Owns the regulatory interpretation. Any register entry tagged `regulatory` has counsel as a reviewer, not the engineering owner.

The handshake: engineering owns the fact of the risk and the engineering controls; the peer track owns the governance packaging; counsel owns the regulatory determination. The register reflects all three columns.

## The three failure modes to avoid

1. **The register is a snapshot.** Updated only before board briefings; decays between them. Fix: running-update rhythm is a team norm, not a staff-engineer-only chore. Any engineer changing a control updates the entry same-day.
2. **The register is a compliance checklist.** Every entry is `regulatory`; none are `ethical` / `operational` / `quality`. Fix: the four generators above produce a mix; a register that is 100 % regulatory is missing the forward-looking items the governance board most values.
3. **The register is unreadable by the governance board.** Too many entries, no heat map, no trajectory. Fix: the governance brief (chapter 05 Audience 4) walks the two or three items that moved, not the register entry by entry. The board reviews the register itself out of session.

## Example portfolio (sketch)

A mid-size consumer product with four recsys surfaces might carry a register of roughly this shape (numbers are illustrative; no company is being described):

- Home feed: ~15 entries (regulatory: DSA 27, 38, GDPR 22; responsible: exposure fairness, calibration, diversity; operational: ANN index staleness, feature-store parity; ethical: political-content personalisation; etc.).
- Search: ~10 entries (overlapping regulatory; search-specific operational: index freshness, query-rewrite drift; responsible: cold-start, group fairness on under-represented queries).
- Product-detail rail: ~8 entries (cold-start, embedding-drift, provider fairness, LLM-rationale-generation risk).
- Notifications: ~7 entries (COPPA for children, user-rights plumbing, notification-fatigue quality risk, delivery-time-of-day fairness).

Total: ~40 entries, 4 surfaces, 10 – 15 named engineering owners, 3 – 5 named peer-owners, 1 counsel contact.

The shape matters more than the count. A register with 200 entries across 4 surfaces is almost certainly over-specified (many entries should be merged or retired). A register with 8 entries across 4 surfaces is almost certainly under-specified. The right number is the one that produces a tractable quarterly review and a defensible governance-board briefing.

## Exercise

Exercise 05 of this module asks you to author ten register entries for a real or hypothesised portfolio, including the three scores, the controls, the peer owners, and the monitoring. The artefact is the register fragment — enough that the chapter-05 governance-board brief could cite it.

## Summary

- The portfolio recsys risk register is a single, live artefact covering every surface the company operates, with inherent / residual / control-defeated scoring per entry.
- The item schema is fixed (14 fields); the four generators are regulations, responsible-recsys controls, operational risks, and forward-looking ethical / policy risks.
- Cadence is three-layered: running updates (same day as control changes), quarterly review (before governance-board brief), annual re-baseline (alongside the best-paper tour).
- The register aligns to `ai-risk-engineer-learning` (peer, L25) framing; privacy items align to `ai-privacy-engineer-learning`; operational / security items align to `ai-infra-security`; regulatory items have counsel as reviewer.
- Chapter 07 is next — the learning-review and decision-journal practice that keeps the register (and the roadmap) from decaying between reviews.
