# Authoring the Online Experimentation Standard

## Motivation

Chapters 01 – 04 covered the offline-evaluation discipline. Chapters 05 – 07 covered the online-experimentation discipline. Each chapter named practices and failure modes individually. This chapter is where they fuse into a single artefact the engineer owns for their organisation: the **Online Experimentation Standard document**.

The standard is the written contract that governs how the organisation ships recsys candidates:

- How offline metric reports are formatted.
- When the pre-A/B offline gate (mod-107 chapter 10) must be run and what thresholds must be met.
- How A/B experiments are designed (unit of randomisation, power analysis, MDE).
- How A/B results are read (SRM check, novelty/primacy handling, HTE slicing, sequential testing).
- What the ship / no-ship criteria are.

Without a standard, every launch becomes an ad-hoc negotiation between ML engineers, product managers, and data scientists about what "statistically significant" means, which slices count, and whether a +0.3 % win is worth shipping. With a standard, the launch decision is a deterministic read against pre-agreed thresholds. Mature organisations (Microsoft, Netflix, Airbnb, LinkedIn, Meta, Google) all have variants of this document; the level-40 engineer should be able to author one for a team that doesn't yet have one, or extend an existing one.

The chapter walks through the sections of a working standard, with example thresholds and the rationale for each. The goal is not to prescribe one standard but to give the engineer the shape and vocabulary to author their own.

## The sections of the standard

### Section 1 — scope and audience

The standard opens by declaring:

- **Which surfaces it governs.** Every A/B on the home_feed ranker, the search ranker, and the notification ranker, say. Non-recsys A/Bs (pricing experiments, UI chrome experiments) may have a separate standard.
- **Which engineering functions are bound by it.** ML engineers proposing candidates, data scientists reading experiments, product managers approving launches.
- **The owner.** Usually a staff / principal recsys engineer or a dedicated experimentation data-science lead. Someone with escalation authority when a launch proposal doesn't fit.
- **The review cadence.** Quarterly or semi-annually; the standard is a living document.

### Section 2 — the offline-evaluation slate (chapters 01 – 04)

This section anchors the slate from chapter 01 and the reproducibility rules from chapter 03:

- **Metrics reported for every candidate**, with exact formulas and K values. Example: `NDCG@10`, `HR@10`, `Recall@500` for the retrieval stage, `logloss` for CTR heads, `calibrated-NDCG@10` for revenue-weighted rankers.
- **Dataset and split.** Named split protocol (leave-one-last-out per user, global time cutoff), min-interactions filter, serving-eligibility filter.
- **CI discipline.** Wilson intervals for rates, paired bootstrap (1000 samples minimum) for ranking and calibration metrics.
- **Slice dimensions.** User-activity tier, item-popularity tier, temporal slice, protected sub-groups.
- **Seed and ablation discipline.** ≥ 3 seeds reported, ablation table with per-change deltas, matched hyperparameter budgets per the Dacrema standard (chapter 03).
- **Benchmark framework reference.** "Candidate benchmarks are run through RecBole with configured baselines" or "Launch proposal attaches an Elliot config output" (chapter 04).

Example text:

> *Every candidate retrieval model reports Recall@500, Recall@100, and HR@10 with full-catalogue scoring (sampled evaluation is prohibited unless accompanied by a Krichene-Rendle bias correction and explicit flag). Every candidate ranker reports NDCG@10, HR@10, and logloss. All metrics are reported with paired-bootstrap 95 % CIs vs. the current production model. Slice tables (user-activity tier × 4, item-popularity tier × 3, temporal slice × 2) are required for the top-line metric. Candidates are trained with ≥ 3 seeds and the mean ± std is reported. An ablation table decomposing the candidate into independent changes is required.*

### Section 3 — the pre-A/B offline gate (mod-107 chapter 10)

This section wires in the mod-107 gate directly:

- **When the gate must run.** Every candidate ranker promoted to A/B must have passed the six-check offline gate (training-health, propensity-current, SNIPS/DR estimate, variance/support, fully-observed validation, safety).
- **Thresholds for each check.** Lifted from mod-107 chapter 10 and locally parametrised. Example: `SNIPS lift CI lower bound > 0 %`, `ESS/N > 0.1`, `support violation < 1 %`, `fully-observed validation within 90 days`.
- **Gate output as artefact.** The mod-107 release-checklist skeleton is mandatory in the A/B launch proposal.
- **Debug paths for gate failures.** Named recoveries from chapter 10 (shrink the candidate toward production for low ESS; re-estimate propensities for cross-method disagreement).

Example text:

> *A candidate must clear the pre-A/B offline gate before A/B traffic is allocated. The gate output (the six-check checklist with raw numbers) is attached to the launch proposal. Candidates that fail any check are returned to the team for debug before re-submission; no exceptions. The gate owner is \[name/role\]; escalation to \[staff/principal\] for disputed reads.*

### Section 4 — A/B design (chapter 05)

Named requirements for every A/B:

- **Unit of randomisation.** User ID (default). Device, session, request only with written justification from the experiment owner.
- **Power and MDE.** Pre-A/B compute from historical variance and expected effect. `MDE ≤ 0.5 × expected_effect`. Target power 80 %, significance 0.05 two-sided.
- **Traffic allocation.** 5 – 20 % per arm as standard range; larger for small-effect experiments; smaller when risk is high.
- **Duration.** Minimum 14 days for recsys ranking experiments; longer for feature-level changes that affect user habits. Explicit novelty/primacy mitigation statement.
- **Marketplace / network surfaces.** Cluster-randomisation or switchback design (chapter 07). User-level A/B explicitly prohibited for designated surfaces (names the surfaces).
- **Pre-registration.** Launch proposal declares the primary metric, secondary metrics, slice dimensions, MDE, and planned duration *before* traffic is allocated. Changes to any of these during the experiment require a written amendment.

Example text:

> *All recsys A/Bs randomise at the user level by default. The pre-A/B proposal must include: (a) the primary metric and its expected effect size (from offline-gate SNIPS), (b) the historical variance of the metric on the 4-week pre-period, (c) the MDE computation for the planned traffic and duration, (d) the planned duration (minimum 14 days), (e) the slice table dimensions to be reported. Marketplace surfaces \[list\] require switchback or cluster designs; user-level A/B is not valid on those surfaces.*

### Section 5 — A/B monitoring (chapter 05 & 06)

Daily or continuous monitoring protocol:

- **SRM check at every analysis.** Chi-square p-value threshold `p < 0.0005`. SRM-firing experiments are not reportable; the cause is debugged before any metric read.
- **Harm-stopping metrics.** A named set of "guardrail" metrics (crashes, latency, revenue, legal/content violations) that trigger automatic kill if degraded by more than a threshold. These are monitored continuously; crossing the threshold is a stop regardless of primary-metric read.
- **Sequential-testing discipline.** Either (a) fixed-horizon design — results read only at the planned endpoint — or (b) always-valid sequential p-values with an approved library (lists the library). Peeking at a fixed-horizon test is prohibited.
- **CUPED default.** If pre-period data exists and `ρ ≥ 0.3`, CUPED-adjusted top-line is the default read. Raw metric is reported alongside.

### Section 6 — A/B analysis and reporting (chapter 05 & 06)

Per-experiment analysis format:

- **The standard report layout.** Named sections: (1) design summary, (2) SRM diagnostic, (3) top-line primary metric with CI (CUPED-adjusted), (4) secondary metrics with CIs, (5) guardrail metrics with CIs, (6) HTE slice table, (7) novelty/primacy check (rolling-window or user-cohort-day plot), (8) ship/no-ship recommendation with justification.
- **CI mandatory.** Every number reports a 95 % CI. Point-estimate-only reports are rejected.
- **HTE slice table.** Same slice dimensions as offline (user tier × item tier × platform × country). Bonferroni-corrected slice p-values.
- **Recommendation.** Ship / no-ship / extend / iterate, with explicit threshold referencing the pre-registered expected effect.

Example text:

> *The A/B analysis report follows template `experiment_report.md` (ref: internal doc). CIs on every metric at 95 %; CUPED is default when `ρ ≥ 0.3`; HTE slice table includes the four named dimensions; the final recommendation is one of \{ship, no-ship, extend, iterate\} with cited pre-registered threshold.*

### Section 7 — ship / no-ship criteria

The threshold rules that govern the launch decision:

- **Primary metric.** Must be positive with 95 % CI excluding zero, AND above a pre-registered business-significance threshold (e.g., +0.5 % relative for the specific surface's primary metric).
- **Secondary metrics.** None of the secondary metrics regress with CI excluding zero by more than a stated threshold (e.g., no secondary regression of `> −0.5 %`).
- **Guardrails.** All guardrail metrics within thresholds (no significant regression on crashes, latency p95, revenue, or policy-violation rates).
- **HTE.** No critical sub-segment regressed with CI excluding zero by more than a stated threshold (e.g., new-user segment regression `> −1 %` is a blocker).
- **Novelty/primacy stable.** The rolling-window metric has stabilised in the last 7 days of the experiment (not still trending).

Any failure of these criteria defaults to no-ship, with the option for senior approval on a case-by-case basis with explicit documented justification. The standard names the approver.

### Section 8 — post-ship monitoring and rollback

- **Post-ship monitoring window.** Named duration (e.g., 30 days) during which the shipped model's metrics are monitored in production vs. the pre-A/B baseline.
- **Automated rollback triggers.** If guardrail metrics degrade by more than a threshold post-ship, rollback is automatic with no human in the loop. The thresholds are stricter than the in-experiment thresholds because post-ship there's no control arm.
- **Retrospective analysis.** After the monitoring window, a short writeup compares predicted (SNIPS / A/B estimate) vs. actual (post-ship metric) effect and feeds the delta back into gate calibration (mod-107 chapter 10 phase 3).

### Section 9 — exceptions and escalation

Launches that don't fit the standard — emergency fixes, exploration-mode experiments (chapter 08 of mod-108's bandits), policy-driven launches, platform-wide changes — need an exceptions process:

- **Named exception types.** Emergency, exploratory, policy, strategic.
- **Approval chain.** Who signs off on each exception type.
- **Documentation.** Even exception launches produce a short writeup for post-hoc audit.

### Section 10 — appendix

- **Formulas.** Wilson CI, paired-bootstrap, CUPED `θ`, cluster-ATE variance.
- **Checklist templates.** mod-107 ch. 10 six-check skeleton; mod-110 A/B report skeleton.
- **Library versions.** The specific versions of `scipy.stats`, `statsmodels`, the always-valid-inference library.
- **References.** The primary papers for each chapter in this module.

## Wiring the two gates

The standard composes the pre-A/B offline gate (mod-107 chapter 10) with the A/B readout (chapters 05 – 07). The composition is explicit:

```
+----------------------+       +----------------------+       +---------------+
|  candidate ranker    |       |   pre-A/B offline    |       |  A/B design   |
|  (offline-trained)   |  -->  |   gate (mod-107/10)  |  -->  |  (mod-110/05) |
+----------------------+       +----------------------+       +-------+-------+
                                                                      |
                                                                      v
+----------------------+       +----------------------+       +---------------+
|   ship / no-ship     |  <--  |  A/B analysis /      |  <--  |  A/B readout  |
|   decision           |       |  HTE / guardrails    |       |  (mod-110/06) |
+----------+-----------+       +----------------------+       +---------------+
           |
           v
+----------------------+
|   post-ship monitor  |
|   (mod-110/09 + 111) |
+----------------------+
```

Each arrow is a documented hand-off in the standard. The launch-proposal document template has sections corresponding to each box.

## What makes a good standard

- **Thresholds are specific.** "Primary metric significant" is too soft; "primary metric CI lower bound > +0.5 %" is enforceable. Every threshold has a number.
- **Defaults are opinionated.** A good standard says "user-level randomisation unless written justification". A standard that says "pick an appropriate randomisation unit" is giving no guidance.
- **Templates are concrete.** Checklist, pre-registration template, analysis-report template are attached to the standard. Launch proposals are rejected if they don't follow the templates.
- **Exceptions are documented.** No standard can cover everything; an explicit exceptions process is a sign of maturity.
- **The standard changes.** Quarterly review; name the owner; log the changes. A static standard from 2 years ago is often out of date with observed A/B outcomes.

## What makes a bad standard

- **"Statistically significant" without specifying the test.** p < 0.05 fixed-horizon? CI excluding zero? Always-valid p-value? Different tests give different decisions.
- **No SRM check.** Experiments that would have been rejected by SRM get shipped; the standard is incomplete.
- **Post-ship monitoring absent.** A/B is treated as the final word; drift and regression after ship aren't caught.
- **Thresholds tied to point estimates, not CIs.** "Primary metric +0.5 %" with no CI invites noise-driven launches.
- **Single top-line metric, no slicing.** Top-line parity hides sub-group regressions; the standard is one Goodhart event away from a growth incident.

## Case example — a concrete standard for a feed-ranker team

To make the sections concrete, here's an abbreviated standard a small-to-medium feed-ranker team might ship:

```
# Recsys A/B Experimentation Standard
# Team: Home Feed Ranker. Owner: @senior-recsys-lead.
# Version: 2026-Q4. Next review: 2027-Q1.

## 1. Scope
Governs all A/B experiments on the home_feed ranker, the search_ranker,
and related ranking candidates.

## 2. Offline slate
Primary: NDCG@10 (candidate scoring). Secondary: HR@10, Recall@500 (retrieval).
Calibration: logloss on CTR head. CIs: Wilson for HR; paired bootstrap B=1000 for NDCG, logloss.
Slices: user_tier × 4 (new/light/medium/heavy), item_tier × 3 (head/torso/tail),
         temporal × 2 (first 7 days, last 7 days), platform × 3 (ios/android/web).
Seeds: ≥ 3. Ablation: required.
Framework: RecBole for matched-baseline run; Elliot for formal readout.

## 3. Pre-A/B offline gate
Six-check gate (mod-107 ch. 10) with thresholds:
  val NDCG@10 lift > +0.5 %, CI excluding 0.
  propensity θ_k age < 56 days.
  SNIPS lift CI lower bound > 0 %.
  DR agrees with SNIPS within +/- 1 % absolute.
  ESS/N > 0.1. support violation < 1 %. max importance weight < 100.
  KuaiRec-equiv validation DR error < 5 %.
  safety: no sub-group regression; latency < +5 ms p99; model card updated.
Output: release checklist attached to A/B proposal.

## 4. A/B design
Unit: user ID.
Traffic: 10 % / 10 % default (adjust up/down with justification).
Duration: 14 days minimum. Novelty mitigation: 2-day ramp + rolling-window read.
Power: MDE ≤ 0.5 × expected-effect; pre-A/B compute required.
Pre-registration: primary metric, secondary metrics, slices, MDE, duration
  declared in launch-proposal.md before traffic allocation.

## 5. A/B monitoring
Daily: SRM chi-square p < 0.0005 blocks reads.
Guardrails: crash rate, p95 latency, policy-violation rate.
  Automatic kill at: crash +0.1 %, latency +10 ms, policy violation +0.5 %.
Sequential: fixed-horizon (no peeking). Harm-kill always allowed.

## 6. A/B analysis
CUPED default when ρ ≥ 0.3 on pre-period sessions.
Report template: analysis_report_v3.md.
HTE slices: same as offline. Bonferroni corrected on slice p-values.

## 7. Ship criteria
Primary: CUPED-adjusted NDCG-weighted-engagement metric,
  CI lower bound > +0.3 % relative.
Secondary: no regression > -0.5 % with CI excluding 0.
Guardrails: all within thresholds.
HTE: no critical sub-group (new users, premium users, under-18 users)
  regressed > -1 % with CI excluding 0.

## 8. Post-ship monitor
30-day window; automatic rollback on guardrail cross.
Retrospective (predicted vs. actual effect) feeds back into gate calibration.

## 9. Exceptions
Emergency fix: VP-eng approval.
Exploratory (mod-108 bandit arm): pre-registered as exploration, limited duration.
Policy-driven: legal + VP-product approval.

## 10. Appendix
[formulas, templates, library versions, references]
```

This fits on one page and covers every chapter in this module. Teams iterating on this format discover their own idiosyncrasies (which metrics matter, which slices are business-critical) and refine; the structure persists.

## How this composes across the role

- **With mod-107 chapter 10:** that chapter owns the offline gate itself; this chapter embeds it as section 3.
- **With mod-108 (bandits):** exploratory bandits are an exception type (section 9); the standard governs how bandit-arm launches move to permanent rollouts.
- **With mod-111 (serving, MLOps, continuous training):** post-ship monitoring (section 8) and continuous-training promotion gates are mod-111's operational territory; the standard sets the discipline that mod-111 automates.
- **With mod-112 (fairness, diversity, responsibility):** sub-group regression thresholds in sections 6 and 7 come from mod-112's definitions of protected segments.
- **With mod-113 (staff-scope program leadership):** mod-113 covers how to roll out this standard across multiple surfaces at an organisation level — what does the composite org-wide standard look like, and how are per-surface customisations managed.

## Pitfalls specific to this chapter

- **Writing the standard once and not revisiting.** A standard that doesn't evolve with observed A/B outcomes drifts from reality. Quarterly review, named owner, change log.
- **Confusing the standard with the tools.** The standard is the policy; the experiment platform, the SRM detector, the CUPED library are the tools. Tools without standard = each team invents their own policy; standard without tools = policy with no teeth.
- **Making the standard too long.** A 40-page document is not read. A one-page document plus appendices is. If the core policy doesn't fit on 2 pages, something is wrong.
- **Forgetting the exceptions process.** Every standard will be broken sometimes (emergency, exploration, strategic). Pretending otherwise causes the standard to be worked around invisibly; an explicit exceptions path preserves the audit trail.
- **Ignoring the gate-A/B divergence feedback loop.** Section 8's retrospective is how the offline gate (mod-107/10) and the A/B (mod-110) stay calibrated to each other over time. Skipping this means the gate drifts silently.

## Summary

- The online-experimentation standard is a team-owned document that composes offline-slate discipline (chapters 01 – 04), the pre-A/B offline gate (mod-107 chapter 10), and A/B design/monitoring/analysis/shipping discipline (chapters 05 – 07) into a single launch policy.
- Standard sections: scope, offline slate, pre-A/B gate, A/B design, A/B monitoring, A/B analysis, ship/no-ship criteria, post-ship monitor, exceptions, appendix.
- Good standards have specific numeric thresholds, opinionated defaults, concrete templates, a documented exceptions process, and a review cadence.
- The standard wires the offline gate and the online A/B together as named handoffs; the retrospective analysis closes the loop by comparing predicted vs. actual effect.
- A level-40 engineer should be able to draft a 1 – 2 page standard for their team by composing this chapter's sections.
- Mature organisations have variants of this document; small teams can benefit from authoring one even at smaller scale, and the practice generalises as the team grows.

Chapter 09 is the module's closing boundary chapter: what methodology-of-methodology depth lives at the `model-evaluation-engineer-learning` (peer, level 30) track, and what agent-loop evaluation territory belongs to `ai-eval-engineer-learning` (peer, level 30). The recsys engineer consumes those tracks' depth rather than re-owning it.
