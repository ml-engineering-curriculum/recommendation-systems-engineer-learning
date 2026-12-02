# Feature Datasheets and Their Wiring to Recsys Model Cards

## Motivation

A ranker is a function of features. A feature is a human decision — what to measure, how, over which window, with which smoothing, excluding what, representing which users. That decision has downstream consequences on fairness, exposure, systemic risk, and regulatory exposure (EU DSA Art. 27 / 38, EU AI Act Annex III, NYC LL 144). *Model cards* document those consequences at the model level; *datasheets* document them at the input level.

Gebru et al., *Datasheets for Datasets* (ACM Communications, 2021; arXiv 2018) is the canonical reference for dataset datasheets. The analogous **feature datasheet** is the per-feature document that names its motivation, source, transform, intended use, and known failure modes. Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019) is the canonical reference for model cards; the recsys adaptations live in the responsible-recsys module (mod-112).

A level-40 Recommendation Systems Engineer authors a feature datasheet for every top-N feature the ranker reads. The datasheet is a one-pager next to the feature definition — close enough that it is updated when the feature changes, visible enough that a ranker owner, a privacy reviewer, or an incident commander can read it in two minutes.

## The feature datasheet template

Adapted from Gebru et al. Section 3, tailored to a recsys feature:

```markdown
# Feature datasheet: <feature_view>:<feature_name> (v<semver>)

## Motivation
- **Why does this feature exist?** The one-sentence business / modelling reason.
- **Who proposed it?** Author, team, date.
- **What ranker / surface uses it?** Downstream consumers.

## Composition
- **Entity.** user / item / context / interaction.
- **Source.** Table or Kafka topic, with the event-schema version.
- **Transform.** Prose + code pointer. Window size, smoothing constants, hash salts, bucket boundaries.
- **Type.** float32 / int64 / categorical hash of width N / embedding of dimension D.
- **Expected distribution.** Range, median, percentiles on reference data.

## Collection and processing
- **Collection method.** How the underlying events are produced (client SDK, server-side telemetry, CDC).
- **Sampling.** Is the feature computed on 100% of events or a sample? If sampled, what is the sampling rate and the imputation shape?
- **Freshness class.** static / slowly-changing / real-time; SLA from chapter 01.
- **Pipeline.** Spark job id / Flink job id. Owning team.

## Uses
- **Intended uses.** Ranking models this feature is designed for.
- **Out-of-scope uses.** Where the feature is **not** suited — e.g., "this feature is biased toward power users and should not be used in cold-start ranking."
- **Deprecation plan.** If this feature is deprecated, what replaces it; the migration window.

## Known biases and limitations
- **Representation.** Which user segments are over- / under-represented. (Chapter 01's cold-start category typically shows here.)
- **Measurement bias.** What systematic distortions the transform introduces. (A smoothed CTR with prior `p=0.05` biases toward 0.05 for cold items — note this.)
- **Interaction with the label.** Any refractory period or label-leak defence (chapter 06, section 2).
- **Known failure modes.** When the feature is wrong. ("Returns the prior for items < 100 impressions; do not treat the prior as a trained estimate.")

## Privacy and compliance
- **PII content.** Does the feature embed PII? Direct (names, emails) or inferred (location, household composition)?
- **Consent flags.** Which consent category applies — personalisation / ads / content filtering.
- **Regulatory flags.** DSA Art. 27 transparency requirements, EU AI Act Annex III if the use case is in scope, NYC LL 144 if an in-scope employment surface, GDPR Art. 22 automated-decision considerations, COPPA if minors are in scope.

## Lineage and ownership
- **Upstream dependencies.** Source tables, upstream models, external APIs.
- **Downstream consumers.** Models / feature services that read it.
- **Owner.** Team alias responsible for the pipeline and the SLA.
- **On-call rotation.** Where pages land.

## Audit and SLOs
- **Freshness SLO.** Numeric, from chapter 02.
- **Parity audit.** Mismatch-rate threshold from chapter 07.
- **Distribution monitor.** KS / chi-square thresholds for drift alerting.

## Change history
- Table of versions, dates, authors, and a one-line summary of what changed.
```

Each field is a few sentences, not pages. The entire datasheet fits on one printable side.

## A concrete example

A filled-in datasheet for the running example feature `user_engagement_30d:u_ctr_30d`:

```markdown
# Feature datasheet: user_engagement_30d:u_ctr_30d (v1.2.0)

## Motivation
- **Why:** Historical surface-level CTR captures a user's overall engagement propensity;
  a 30-day window balances recency with signal stability.
- **Author:** Joshua Ferguson, recsys-ranking, 2026-10-14.
- **Downstream:** fine-rank `ranker_v42`, coarse-rank `coarse_v8`.

## Composition
- **Entity:** user.
- **Source:** `lake.recsys.events` (event schema v3.1); filtered to `surface=home_feed`.
- **Transform:** Laplace-smoothed CTR with prior `p=0.05`, pseudo-impressions `k=10`,
  window `[event_date-30, event_date-1]`. Code: `recsys-features/spark/user_ctr.py`.
- **Type:** float32.
- **Expected distribution:** median 0.045, p99 0.18, floor 0.0 (prior-anchored), cap 1.0.

## Collection and processing
- **Collection:** server-side impression + click logging with ULID event ids.
- **Sampling:** 100%.
- **Freshness class:** slowly-changing (daily partition landing by 03:00 UTC).
- **Pipeline:** Airflow DAG `user_daily_features`, owner `recsys-features-platform`.

## Uses
- **Intended:** fine-rank CTR head, coarse-rank score.
- **Out-of-scope:** Cold-start users (< 10 impressions in the window) — the prior dominates;
  use the `u_cold_start` flag instead in that regime.
- **Deprecation:** None planned; superseded by `u_ctr_30d_v2` with hierarchical smoothing
  if the fairness audit (mod-112) flags per-cohort bias.

## Known biases and limitations
- **Representation:** Power users (> 100 daily impressions) dominate the top of the tail.
- **Measurement bias:** Prior-anchored for sparse users; do not treat as a trained posterior
  below 100 impressions.
- **Label interaction:** 30-day refractory period is implicit — the window ends `event_date-1`
  so same-day label leak is impossible.
- **Failure modes:** Empty value for users not in the user-master table (new signups
  before the next materialisation).

## Privacy and compliance
- **PII:** None (derived aggregate).
- **Consent flags:** `consent.personalisation=true` required; filtered upstream in the
  Spark pipeline.
- **Regulatory:** EU DSA Art. 27 transparency — parameter type "historical engagement";
  disclosed in the explainer surface.

## Lineage and ownership
- **Upstream:** `lake.recsys.events` (ai-data-engineer); user-master dim table.
- **Downstream:** `ranker_v42`, `coarse_v8`.
- **Owner:** `recsys-features-platform`.
- **On-call:** PagerDuty rotation `recsys-features-oncall`.

## Audit and SLOs
- **Freshness:** 24 h, measured by synthetic probe; p99 lag < 2 h past 03:00 UTC.
- **Parity audit:** mismatch rate < 0.1%, p99 |served − recomputed| < 0.005.
- **Distribution monitor:** KS statistic vs. reference < 0.05, chi-square p > 0.01.

## Change history
| Version | Date       | Author  | Change |
|---------|------------|---------|--------|
| 1.0.0   | 2025-07-02 | J.F.    | Initial. |
| 1.1.0   | 2026-03-14 | J.F.    | Prior raised from 0.03 to 0.05 after offline eval. |
| 1.2.0   | 2026-10-14 | J.F.    | Pseudo-impression count `k=5 → 10` to stabilise cold-user segment. |
```

The datasheet is checked into the feature-store repo alongside the Python definition. The URL is in the feature view's `tags["datasheet"]`.

## Wiring the datasheets into the recsys model card

A **model card** (Mitchell et al., FAT* 2019) documents a trained model. For a recsys ranker, the model card includes — among much else — the list of features the ranker reads. The level-40 practice is:

- Each feature entry in the model card **links** to the feature datasheet.
- The model card's "evaluation data" and "ethical considerations" sections aggregate flags from the linked feature datasheets — e.g., if three features carry `representation: power-user-biased`, the model card inherits a note on under-representation of occasional users.
- Deprecating a feature in its datasheet triggers a model-card update on every consumer model.

This gives the model card *provenance* without re-deriving it per model. The responsible-recsys module (mod-112) operationalises the model card itself, including the regulatory-evidence shape, the fairness-audit section, and the deployment-decision gates.

## When to author a datasheet

- **At feature proposal.** A new feature does not land without a datasheet. The RFC that introduces the feature *is* the first draft of the datasheet.
- **At version bump.** Every `semver` bump updates the datasheet's change-history row.
- **At deprecation.** The deprecation plan goes into the datasheet; consumers are notified via the model-card wiring above.
- **At audit finding.** A parity-audit miss or a fairness-audit finding is recorded in the "known biases and limitations" section once resolved — so future reviewers see the historical state.

A feature datasheet that is not updated for a year is a smell. Either the feature is stable and the one-year timestamp is proof of that (acceptable but worth checking), or the feature changed and the datasheet drifted (not acceptable).

## Datasheets as the governance interface

The audit extracts that mod-112 produces for a given regulation — DSA Art. 27 recommender-system transparency, Art. 38 systemic-risk documentation, AI Act Annex III impact assessment where applicable — are *compositions* of model-card fields and feature-datasheet fields. If the datasheets are complete and current, the regulatory evidence is a report-generation task, not a six-week discovery exercise.

This is the leverage. A level-40 engineer who authors feature datasheets as they build features turns the quarterly audit cycle from a reactive burn into a routine extract. A level-40 engineer who defers the datasheets does the same work later under time pressure.

## Summary

- A feature datasheet is the per-feature document adapted from Gebru et al. (2021): motivation, composition, collection, uses, known biases, privacy, lineage, audit SLOs, change history.
- Each field is a few sentences. The entire datasheet fits on a printable page. It lives next to the feature definition and is checked in alongside the code.
- A feature does not land without a datasheet; every version bump updates the change history.
- The ranker's **model card** (Mitchell et al., 2019) links to the feature datasheets; biases flagged at the feature level inherit to the model-card level; deprecations ripple.
- The datasheets are the **governance interface** — the regulatory-evidence extracts the responsible-recsys module (mod-112) ships are compositions of datasheet + model-card fields.
- Authoring datasheets as features are built turns the audit cycle from reactive to routine; deferring them is self-sabotage at review time.
