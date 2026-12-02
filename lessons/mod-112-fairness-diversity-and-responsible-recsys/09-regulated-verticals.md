# Regulated Verticals — DSA, EU AI Act, NYC LL 144, FCRA

## Motivation

Chapters 02 – 08 built engineering tools: exposure-fairness measurement, group-fairness measurement, diversification rerankers, calibrated rerankers, cold-start recipes, debiasing, privacy plumbing. This chapter is the capstone. It walks the four regulatory frameworks that today bind production recsys *concretely* — not as "ethics" but as statutory text — and maps each obligation to the engineering artefact from the earlier chapters that satisfies it.

The organising claim: each regulation fully specifies *what* must be true (publication of parameters, non-profiling option, bias audit, adverse-action explanation). This module teaches *how* to make it true with engineering artefacts the engineer can ship, test, and defend. Legal counsel owns the opinion that the artefacts satisfy the regulation; engineering owns the artefacts.

Three structural notes before the chapter proper:

1. **Jurisdiction and effect matter.** EU DSA binds Very Large Online Platforms serving EU users; it does not automatically bind a US-only product. EU AI Act Annex III bins some recsys surfaces as "high-risk" and binds providers / deployers placing those surfaces on the EU market; NYC LL 144 binds employment-matching tools used for NYC-located jobs or NYC-resident candidates; FCRA binds US consumer-reporting and credit-decision surfaces. Counsel maps your surface to its binding regulations; engineering builds the artefacts.
2. **This chapter is correct as of the dates named; regulations change.** The EU AI Act entered into force August 2024; obligations phase in through 2027. The DSA entered into force November 2022; VLOP designations followed. NYC LL 144 took effect July 2023. FCRA has been in effect since 1970 but with rolling CFPB and FTC guidance. Check the current text before shipping.
3. **This chapter is engineering, not legal advice.** The statutory interpretations here are the *working engineering interpretations* a level-40 engineer defends against counsel. Counsel owns the authoritative reading; engineering owns the translation.

## EU Digital Services Act Articles 27 and 38

The Digital Services Act (Regulation (EU) 2022/2065) binds "online platforms" — intermediaries that host user-provided content — with heightened obligations for Very Large Online Platforms (VLOPs; designated by the European Commission; threshold is 45M+ EU users). Two articles bear directly on recsys engineering.

### Article 27 — transparency of recommender systems

Article 27(1) requires platforms using recommender systems to "set out in their terms and conditions, in plain and intelligible language, the main parameters used in their recommender systems, as well as any options for the recipients of the service to modify or influence those main parameters." Article 27(2) specifies the main parameters include at least "the criteria which are most significant in determining the information suggested" and "the reasons for the relative importance of those parameters."

Engineering artefact: a **recommender-parameters disclosure document**. In practice this is a plain-language description of the ranker's main inputs, published in the product's Terms or Help section, kept in sync with the actual ranker via a CI-enforced check between the disclosure and a machine-readable ranker metadata file.

The disclosure document typically names:

- Major feature families used (engagement history, declared preferences, content metadata, geographic, device).
- Major policy stages (retrieval, ranking, diversification reranker, calibration reranker, safety-policy reranker).
- The user-exposed knobs (opt-outs, declared preferences, blocklists, personalization-off toggle).
- Non-features — what the ranker explicitly does not use (race, religion, protected attributes).

Composition with earlier chapters: the disclosure is a sibling of the model card / system card artefact. `ai-risk-engineer-learning` level 25 owns the governance-evidence packaging; this module owns the recsys-specific parameter inventory.

### Article 38 — non-profiling option (VLOPs)

Article 38 requires VLOPs that use profiling-based recommender systems to offer "at least one option for each of their recommender systems which is not based on profiling." Profiling is defined in GDPR Article 4(4) and refers to automated processing to evaluate personal aspects; a popularity-sort or chronological-sort or publisher-subscription-based sort is non-profiling.

Engineering artefact: a **non-profiling reranker / ranker**. Two common shapes:

- **Chronological feed**: items sorted by recency, no per-user signal.
- **Popularity ranking with calibration against a non-personal target**: items sorted by global popularity or by a quality-score; chapter 05's calibration machinery with a global target instead of the per-user target.

The engineering plumbing: the ranker's front-door service reads a `non_profiling_mode` user preference and routes between the personalized ranker and the non-profiling ranker. The feature pipeline for the non-profiling mode uses a reduced feature set (chapter 08's degradation path extended with "all per-user features removed").

Commonly missed point: the non-profiling option must be "easily accessible" and *the user's choice must be rememberable*. Engineering plumbing for persistent preference storage and respect across sessions is part of the compliance.

## EU AI Act Annex III — high-risk recsys surfaces

The EU AI Act (Regulation (EU) 2024/1689) classifies AI systems into risk tiers. Annex III enumerates high-risk AI systems; several Annex III categories apply to recommender systems when the ranking *is* the decision:

- **Annex III, 3 — Education and vocational training.** AI systems used to determine access or admission, assign students, or evaluate learning outcomes. Recsys that rank educational programs *as the admission decision* fall here.
- **Annex III, 4 — Employment, workers management and access to self-employment.** Includes AI systems used for recruitment, selection, promotion, work allocation. Employment-matching recommenders — job-recommendation-as-ranking — fall here.
- **Annex III, 5 — Access to and enjoyment of essential private services and essential public services.** Includes AI systems used to evaluate creditworthiness or establish credit scores, dispatch emergency services, evaluate eligibility for public benefits. Credit-offer-ranking recsys may fall here depending on how it's used.

A recommender that is *not* the decision — a social feed, a product-browsing surface, a music discovery carousel — is typically outside Annex III scope. The engineer's job is to identify which category applies and either (a) demonstrate that the recommender does not meet the definition, or (b) build the Annex III artefacts if it does.

Key high-risk obligations the engineer carries (Articles 8 – 17 of the Act):

- **Article 9 — Risk management system.** A documented process for identifying, evaluating, mitigating AI-system risks across the lifecycle. Composed with `ai-risk-engineer-learning` level 25.
- **Article 10 — Data and data governance.** Data-quality requirements including bias examination, representativeness checks. Composed with chapters 02, 03, 07 of this module.
- **Article 11 — Technical documentation.** A technical file including training-data description, model architecture, performance metrics, group-disaggregated performance (chapters 02, 03), post-market monitoring plan.
- **Article 12 — Record-keeping.** Automatic logging of events over the system's lifetime (feature-level events, retraining events, deployment events). Engineering: observability + audit log.
- **Article 13 — Transparency and provision of information to deployers.** Instructions for use including performance characteristics and known limitations. Engineering: documentation sibling of the disclosure document.
- **Article 14 — Human oversight.** A documented human-oversight capability (ability to intervene, override, interpret the output). Engineering: operator UI and intervention plumbing.
- **Article 15 — Accuracy, robustness and cybersecurity.** Specified performance levels; robustness against drift, adversarial inputs, and failure modes. Engineering: continuous evaluation (chapter 10 of mod-107 extended) + security hardening.
- **Article 72 — Post-market monitoring.** Ongoing monitoring of the system's performance and risk profile after deployment, with corrective-action plumbing when thresholds are breached.

Mapping to artefacts:

| Act article | Artefact | Chapter |
|---|---|---|
| 9 (risk management) | Risk register linked to model cards | `ai-risk-engineer-learning` + chapter 10 of this module |
| 10 (data governance) | Group-disaggregated data quality report + bias examination | chapters 02, 03, 07 |
| 11 (technical doc) | Technical file: training-data desc, architecture, metrics (incl. group-disaggregated), monitoring plan | chapters 02, 03, 08; `ai-risk-engineer-learning` |
| 12 (record-keeping) | Audit log: feature events, retrain events, deployment events | mod-111 of this track + `ai-risk-engineer-learning` |
| 13 (transparency) | Instructions-for-use doc | Composed with DSA Art 27 disclosure |
| 14 (human oversight) | Operator intervention UI + policy | Deployer-side, this module names handoff |
| 15 (accuracy / robustness) | Continuous-eval gate (mod-107 chapter 10 extended) | mod-107 ch 10 + chapters 02, 03 |
| 72 (post-market monitoring) | Observability dashboard + alerting + corrective-action playbook | mod-111 of this track + chapter 10 of this module |

## NYC Local Law 144 — automated employment decision tools

New York City Local Law 144 of 2021 (effective July 5, 2023) applies to any "automated employment decision tool" (AEDT) used to substantially assist employment decisions for a position in NYC or for an NYC-resident candidate. Employment-matching recommenders — including "which candidates to show the employer" rankings and "which jobs to show the candidate" rankings — fall under the AEDT definition.

Four engineering obligations:

1. **Independent bias audit, annually.** An independent auditor computes impact ratios for selection rates across race/ethnicity and sex categories (and intersections). "Independent" has a specific statutory meaning: the auditor is not employed by, consulting for, or financially connected to the AEDT user.
2. **Publication of the audit results.** Results, the date of the audit, and the data categories used must be published on the employer's or AEDT vendor's publicly accessible website.
3. **Notice to candidates.** Candidates must receive notice that an AEDT will be used at least 10 business days before use. The notice must include the job qualifications and characteristics the AEDT assesses.
4. **Opt-out mechanism**. Candidates must be offered an alternative selection process.

Impact-ratio computation is the key technical deliverable:

```
impact_ratio(group_g vs group_reference)
    = selection_rate(group_g) / selection_rate(group_reference)
```

Selection rate is the fraction of group-g candidates the tool selects, where "selects" is defined by the specific AEDT use (top-K passed to the employer, scored above a threshold, etc.). The law adopts the EEOC four-fifths rule: an impact ratio below 0.80 suggests disparate impact and triggers additional scrutiny.

Composition with earlier chapters: the audit metric is exactly chapter 03's demographic-parity-on-selection, computed on the specified attributes. The missing-attribute-imputation question (how to compute race / ethnicity when self-reporting is incomplete) is explicitly addressed in the law: BISG imputation is permitted when self-reports are below a threshold, with specific documentation requirements.

Engineering artefacts:

- A **selection-rate measurement pipeline** runnable on a logged slice of audited decisions, with group disaggregation on race × sex intersections.
- A **BISG imputation module** (or integration with a BISG library) applied when self-reports are below threshold.
- The **audit report**: a dated PDF (typically) with impact ratios per group pair, sample sizes, imputation methodology, and the auditor's statement of independence.
- The **candidate-notice template** and the delivery plumbing (email / portal) that satisfies the 10-business-day requirement.
- The **opt-out alternative process** — a non-AEDT selection path the candidate can elect.

## FCRA — Fair Credit Reporting Act

The Fair Credit Reporting Act (US, 15 USC § 1681 et seq.) governs consumer reporting agencies and users of consumer reports. For recsys specifically, FCRA applies when the recommender's output is used to make a credit decision, insurance underwriting decision, or employment decision based on a consumer report.

The engineering obligations that bite recsys:

1. **Permissible purpose**. The consumer report (credit-report-shaped data) can only be used for enumerated permissible purposes (credit transaction initiated by consumer, employment with consumer's authorization, insurance underwriting with consumer's authorization). The recommender's feature-store must enforce this at access time.
2. **Adverse-action notice**. When a recommender's output leads to a denial, less-favorable terms, or an equivalent adverse action for the consumer, FCRA § 615 requires an adverse-action notice naming the consumer reporting agency, informing the consumer of their right to a free copy of the report, and (critically for AI-based decisions) naming the principal reasons for the adverse action. "Principal reasons" plumbing is the engineering challenge — the recommender must produce an interpretable attribution of the decision.
3. **Dispute and correction plumbing**. Consumers have the right to dispute information in their consumer report; the recommender's input pipeline must respect corrections applied to the underlying data.
4. **Model risk management**. The CFPB and the Federal Reserve Board's SR 11-7 guidance (bank model-risk management; applies when the lender is a federally-regulated bank) add model-validation requirements that the recommender's development and monitoring pipeline must satisfy.

Composition with earlier chapters:

- Adverse-action principal reasons compose with the *interpretability* of the ranker. For a GBM-shaped ranker, SHAP-based feature attribution is the common recipe. For a deep-ranker, integrated gradients or an attention-based attribution. The engineering plumbing: when the ranker produces a top-K that contains the consumer's adverse outcome (loan denial, worse terms), a separate explanation service generates the principal-reasons attribution and routes it into the adverse-action notice.
- The permissible-purpose enforcement is a feature-store access-control extension of chapter 08's privacy plumbing.

Engineering artefacts:

- A **permissible-purpose check** in the feature-store access layer: every read of consumer-report data by the recommender's training or serving pipeline must be tagged with the permissible purpose and audit-logged.
- A **principal-reasons explanation service**: given a consumer and an adverse outcome, produces a ranked attribution of the ranker's features for that decision, templated into the adverse-action notice.
- A **dispute-handling pipeline**: when the consumer disputes data in their report, the recommender's input pipeline reflects the correction on next re-scoring.

## Putting it together — an obligation-to-artefact map

The pattern across the four regulations: engineering artefacts cluster.

| Artefact | DSA | EU AI Act | NYC LL 144 | FCRA |
|---|---|---|---|---|
| Parameter-disclosure doc | Art 27 | Art 13 | — | — |
| Non-profiling option | Art 38 (VLOP) | — | Opt-out (§ 20-871) | — |
| Group-disaggregated metrics | — | Art 10, 11, 72 | Impact ratios | — |
| Audit report | — | Art 17 (conformity assessment) | Annual audit | — |
| Audit log of events | — | Art 12 | — | — |
| Interpretability / attribution | — | Art 13 | — | Adverse-action principal reasons |
| Human-oversight UI | — | Art 14 | — | — |
| Permissible-purpose access control | — | — | — | § 1681b |
| User-notice plumbing | Art 27 | Art 13 | 10-biz-day notice | § 615 adverse-action notice |
| Erasure / dispute plumbing | GDPR Art 17 (via DSA composability) | — | — | § 1681i dispute |

A single surface subject to multiple regulations (an EU employment-matching tool used for an EU candidate, hosted on a VLOP) builds the *union* of the artefacts. The engineering economy is in reusing the pieces: the group-disaggregated metrics satisfy both EU AI Act Article 10 and NYC LL 144's impact-ratio requirement; the parameter-disclosure doc satisfies both DSA Article 27 and EU AI Act Article 13 (with slightly different content requirements).

Exercise 06 of this module builds the obligation-to-artefact map for a worked DSA / EU AI Act surface; exercise 07 builds the NYC LL 144 bias-audit pipeline.

## Boundary — what this chapter does not cover

- **Legal interpretation of the regulations**. Counsel owns the authoritative reading. This chapter's working interpretations are engineering-defensible, not legal-opinion-grade.
- **Deep risk-management-system structure** (EU AI Act Article 9 end-to-end, NIST AI RMF composition) is `ai-risk-engineer-learning` level 25.
- **Model-card / system-card authorship depth** is `ai-risk-engineer-learning`.
- **Jurisdiction-by-jurisdiction compliance variations** (Colorado AI Act, state-level US employment-AI laws, Canada's AIDA, Brazil's LGPD-AI, UK's pro-innovation framework). Counsel maps the surface's jurisdictions; this chapter names the four that are most actively enforced today.

## Summary

- Four regulations today concretely bind production recsys: EU DSA (transparency + non-profiling for VLOPs), EU AI Act (high-risk Annex III: education, employment, essential services), NYC LL 144 (bias audit for employment-matching), FCRA (US credit).
- Each regulation specifies *what* must be true; the engineering artefacts from chapters 02 – 08 specify *how* to make it true. The chapter maps the obligations to artefacts in a table.
- Artefacts cluster: group-disaggregated metrics satisfy both EU AI Act Article 10 and NYC LL 144; the parameter-disclosure doc satisfies both DSA Article 27 and EU AI Act Article 13. Reuse is the economy.
- Engineering carries the artefacts; counsel carries the opinion; chapter 10 of this module draws the boundary to the risk-engineering and privacy-engineering peer tracks.
- Exercises 06 and 07 build the DSA/EU AI Act obligation-to-artefact map and the NYC LL 144 bias-audit pipeline respectively.

Chapter 10 closes the module by naming the peer-track handoffs.
