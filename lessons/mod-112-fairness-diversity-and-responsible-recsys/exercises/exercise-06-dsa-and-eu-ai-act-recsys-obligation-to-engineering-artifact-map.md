# exercise-06: DSA and EU AI Act Recsys Obligation-to-Engineering-Artefact Map

**Estimated effort:** 2 hours

## Objective

Produce a documented obligation-to-engineering-artefact map for a fictional but realistic EU-serving recsys surface subject to both the Digital Services Act (Articles 27 and 38) and the EU AI Act (Annex III employment-matching, high-risk). The deliverable is a structured document that an `ai-risk-engineer-learning` peer or legal counsel could use as the input to the next compliance step.

This exercise is primarily a *documentation and structured-thinking* exercise, not a coding exercise. The level-40 engineer produces exactly this kind of artefact.

## Prerequisites

- Chapter 09 of this module (regulatory specifics).
- Chapters 02, 03, 07, 08 for the engineering artefacts the map cross-references.
- Access to the EU AI Act text ([EUR-Lex 32024R1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)) and the DSA text ([EUR-Lex 32022R2065](https://eur-lex.europa.eu/eli/reg/2022/2065/oj)). Read the relevant articles directly.

## Scenario

Imagine a fictional product: *Carellel*, a job-matching platform. Users create candidate profiles; employers post job listings; the recommender ranks candidates for employers and jobs for candidates. Key facts:

- The platform has 60M EU users (above the 45M VLOP threshold → DSA Articles 24 – 48 apply including Article 38).
- The employer-side recommender ranks candidates and substantially assists the hiring decision (EU AI Act Annex III(4) employment → high-risk).
- The candidate-side recommender shows users which jobs to apply to (Annex III applicability more debatable; the exercise addresses both readings).
- The recsys uses: engagement history, declared preferences, inferred skills (from profile text), demographic self-reports (optional, for diversity reporting), and geographic signals.

## Problem statement

Write the obligation-to-engineering-artefact map as a structured document. The document must cover:

1. **A regulation-mapping section**: which DSA articles and which EU AI Act articles apply to each of the two recommender surfaces (employer-side, candidate-side). Cite article numbers.
2. **An artefact inventory**: for each obligation, name the engineering artefact that satisfies it (referring to chapters 02 – 08 of this module).
3. **A gap analysis**: for each artefact, is it a greenfield build, an extension of an existing recsys component, or a pure documentation artefact? For each, who owns it (recsys engineer, risk engineer, privacy engineer, counsel)?
4. **A sequencing plan**: which artefacts are prerequisites for which others; a critical-path estimate.

## Requirements

### Part A — regulation-mapping section

For each regulation and each of the two surfaces (employer-side, candidate-side), produce a table:

| Surface | Regulation | Article | Obligation summary | Scope rationale |
|---|---|---|---|---|

Minimum coverage:

- DSA Art. 14 (terms and conditions clarity, as background to Art. 27).
- DSA Art. 27 (recommender-system transparency).
- DSA Art. 34 (risk assessment for VLOPs, which composes with Art. 27 recsys scope).
- DSA Art. 38 (non-profiling option, VLOPs only).
- EU AI Act Art. 9 (risk management).
- EU AI Act Art. 10 (data governance including bias examination).
- EU AI Act Art. 11 (technical documentation).
- EU AI Act Art. 12 (record-keeping).
- EU AI Act Art. 13 (transparency to deployers).
- EU AI Act Art. 14 (human oversight).
- EU AI Act Art. 15 (accuracy, robustness, cybersecurity).
- EU AI Act Art. 72 (post-market monitoring).

The "Scope rationale" column is important: for each obligation, name whether it applies with certainty, applies conditional on an interpretation (e.g., Annex III(4) applicability of the candidate-side recommender), or does not apply. For ambiguous ones, document the engineering-defensible reading.

### Part B — artefact inventory

For each unique obligation from Part A, write an artefact entry:

```
## artefact: <short name>

**Regulation(s) satisfied**: <bullet list>
**Engineering source**: <chapter / existing component / new build>
**Owner**: <role>
**Contents summary**: <1 – 3 sentences>
**Dependencies**: <bullet list of other artefacts this depends on>
```

At minimum, the inventory should include:

- Parameter-disclosure document (DSA 27, EU AI Act 13).
- Non-profiling reranker and user-preference plumbing (DSA 38).
- Group-disaggregated metric report (EU AI Act 10, 15, 72).
- Technical-documentation file (EU AI Act 11).
- Audit log of events (EU AI Act 12).
- Human-oversight UI + operator playbook (EU AI Act 14).
- Post-market monitoring dashboard + alerting + corrective-action playbook (EU AI Act 72).
- Risk register linked to the recsys (EU AI Act 9).

### Part C — gap analysis

For each artefact, a row in:

| Artefact | Status | Lift | Owner | Source chapter / component |
|---|---|---|---|---|

- **Status**: greenfield build / extension / documentation-only.
- **Lift**: small / medium / large (narrative calibrated).
- **Owner**: this engineer / ai-risk-engineer / ai-privacy-engineer / counsel.

### Part D — sequencing plan

A narrative section with an ordered list of workstreams, each with:

- A short name.
- The artefacts it produces.
- Prerequisites.
- Estimated critical-path position.

Example starting shape:

```
Workstream 1: Measurement foundation
  Artefacts: group-disaggregated metric report, parameter inventory
  Prerequisites: feature-store firewall between audit attribute and training features (chapter 03)
  Critical path position: first — downstream artefacts (technical doc, non-profiling UI) depend on this
...
```

### Part E — cover letter

A 1 – 2 paragraph **cover letter** at the top of the document, addressed to a hypothetical counsel + risk-engineering peer reviewer, that (a) names the two surfaces, (b) names the regulations in scope, (c) summarises the state of readiness, (d) names the three biggest known gaps.

## Starter guidance

- **Read the article text directly.** Don't rely on summaries. The DSA and AI Act articles are short; reading them is a 1 – 2 hour task that will be the best-invested time of this exercise.
- **Be specific on the Annex III(4) applicability question.** The regulation names "AI systems intended to be used for recruitment or selection of natural persons." The employer-side recommender clearly falls under this. The candidate-side recommender is debatable because it is advising the candidate, not the employer. Write out both readings and name which your map is based on.
- **Reuse artefacts aggressively.** The group-disaggregated metric report satisfies multiple obligations (Art 10, 15, 72 and NYC LL 144 if also in scope). Don't duplicate.
- **Separate what engineering owns from what counsel owns.** The engineer writes the artefact's content; counsel writes the legal opinion. The map's "Owner" column should respect this.

## Acceptance criteria

- Document present at `exercises/exercise-06/your-work/obligation-artefact-map.md`.
- All five parts (A – E) present.
- Part A's regulation table cites specific article numbers (not just "DSA" or "AI Act").
- Part B's artefact inventory has at least 10 artefacts.
- Part C's gap analysis is calibrated (not every artefact is "small lift" or every artefact is "large lift").
- Part D's sequencing names prerequisites correctly (measurement foundation before technical-documentation file, etc.).
- Cover letter is addressed to a specific audience and names known gaps.

## Stretch goals

- Add a parallel mapping for **NYC LL 144** on the employer-side surface (note: NYC LL 144 applies when the position is NYC-located or the candidate is NYC-resident). Document the intersection with the EU AI Act Annex III(4) obligations.
- Add an **FCRA pre-adverse-action** section if the platform is also used for background-check-adjacent decisions. Flag that this expands the scope substantially.
- Write a **1-page parameter-disclosure draft** (chapter 09 artefact) and attach as an appendix. 1 page of plain-language disclosure is often the hardest-to-write part.
- Draft a **non-profiling-reranker spec** (DSA Art 38): what ranking rule, what degraded feature set, what persistent-preference storage, what user-facing UI copy.
- Draft a **model card** following the chapter-09 contents list. Composes with `ai-risk-engineer-learning`.
