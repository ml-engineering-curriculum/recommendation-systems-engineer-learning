# Boundaries to Peer Tracks — Risk Engineer, Privacy Engineer, Legal Counsel

## Motivation

This module taught the recsys-specific shape of responsible-recsys engineering: exposure fairness, group fairness, diversification rerankers, calibration, cold-start, debiasing, privacy plumbing, regulated verticals. Every chapter named a point where deeper machinery lives outside this track. This capstone names those boundaries explicitly, so the level-40 engineer knows (a) what to hand off to which peer, (b) what documentation accompanies the handoff, and (c) what the handshake back looks like.

Four peers show up repeatedly. Two are engineering peer tracks at level 25 (one level down from this module, specialising in the governance / privacy depth); one is legal counsel; one is the staff-scope reframing of this module itself at mod-113.

## Peer 1 — `ai-risk-engineer-learning` (level 25)

What the AI risk engineer owns:

- **NIST AI RMF composition.** The four core functions (Govern / Map / Measure / Manage) across the AI system lifecycle. This module *produces* measurement artefacts (chapters 02, 03, 07) that feed the Measure function; the AI risk engineer *packages* them into the RMF-compliant evidence file.
- **EU AI Act Article 9 risk-management-system depth.** This module names Article 9 as an obligation; the AI risk engineer builds the end-to-end risk register, the periodic review cadence, the escalation plumbing, and the corrective-action playbook.
- **Model-card and system-card authorship.** This module writes the recsys-specific technical content; the AI risk engineer owns the model-card template, the governance-review process, and the publication plumbing.
- **Impossibility-result derivations.** Chapter 03 of this module *uses* the Chouldechova / Kleinberg incompatibility; the AI risk engineer *derives* it, teaches the proof, and reasons about the metric-choice trade-off at the theorem level.
- **Deep-governance-evidence packaging.** The audit report, the compliance filing, the regulator-facing attestation. The AI risk engineer owns the scaffolding; this module provides the recsys-specific content.
- **ISO/IEC 42001 and related standards.** The AI management-system standard; adjacent to NIST AI RMF; the AI risk engineer owns the compliance path.

What this engineer hands off:

- Group-disaggregated metric reports (chapter 03) + exposure-fairness reports (chapter 02) + popularity / long-tail dashboards (chapter 07), as structured measurement artefacts.
- The parameter-disclosure document content (chapter 09 / DSA Article 27).
- The recsys-specific sections of the model card (data sources, feature families, evaluation metrics including group-disaggregated, known limitations).
- The post-market-monitoring observability events the risk engineer's monitoring plan consumes.

What comes back:

- A packaged RMF / AI Act / NIST evidence file that counsel reviews.
- The governance-review timeline (quarterly / annual depending on vertical).
- The corrective-action playbook when the monitoring triggers.
- The externally-published model card / transparency note.

The handshake is: this engineer writes the recsys-truthful content; the AI risk engineer re-frames it for the governance audience; counsel reads the final artefact. Three roles, one artefact.

## Peer 2 — `ai-privacy-engineer-learning` (level 25)

What the AI privacy engineer owns:

- **Differential-privacy depth.** Moments accountant, Renyi DP, Gaussian DP, zCDP; local vs central DP; the accounting-tightness trade-offs. This module *applies* DP-SGD as a recipe; the privacy engineer *derives* the budget, picks the accountant, and validates the privacy guarantee end-to-end.
- **Federated-learning protocols.** Secure aggregation (Bonawitz et al. CCS 2017 and successors), FedAvg variants, server-side vs on-device gradient aggregation, the Flower / FedML / TF Federated / PySyft ecosystem.
- **PET vendor selection.** Homomorphic encryption providers (OpenFHE, Zama, PALISADE, SEAL), trusted-execution-environment platforms (Intel SGX, AMD SEV, AWS Nitro Enclaves), multi-party-computation frameworks. Procurement, benchmarking, threat-model review.
- **Privacy-impact-assessment (PIA / DPIA) authorship.** GDPR Article 35 requires a DPIA for high-risk processing; the privacy engineer scopes the assessment, runs it, and co-authors with counsel.
- **GDPR Article 25 "data protection by design" architecture.** The architectural pattern of minimising data collection, retention, and processing at the system level.

What this engineer hands off:

- The feature-store schema (which features touch which per-user data).
- The user-rights flag plumbing (chapter 08: `article_22_objection`, `erasure_requested`, `coppa_subject`, etc.).
- The training-pipeline description (what data goes in, how it is used).
- The DP training recipe's engineering details (which model class is DP-trained, with which `(ε, δ)`, under which accountant), for the privacy engineer to validate.

What comes back:

- The validated `(ε, δ)` guarantee and the accountant's attestation.
- The DPIA document.
- The secure-aggregation architecture (if federated).
- The vendor-selection memo (if PETs are in use).
- Threat-model documentation.

The handshake is: this engineer specifies the recsys's data flows and the model's training behavior; the privacy engineer wraps those in formal privacy guarantees and PET architecture; counsel signs off.

## Peer 3 — legal counsel

What counsel owns:

- **Regulatory interpretation.** Which regulations bind which surface in which jurisdiction. Chapter 09 named the four actively-enforced regulations today; counsel owns both the application to this specific product and the tracking of new regulations (Colorado AI Act, state employment-AI laws, the UK's framework, etc.).
- **Legal basis for data processing.** GDPR Article 6 (lawful bases) and Article 9 (special-category data) determinations.
- **Consent flow authorship.** The specific language of the consent notice, the opt-out flow's wording, the T&C disclosure.
- **Audit-independence determinations.** For NYC LL 144 and equivalents, counsel confirms the auditor meets the statutory independence definition.
- **Contract review.** Vendor data-processing agreements, EU AI Act provider-vs-deployer allocation of obligations.
- **Adverse-action-notice content.** For FCRA and equivalents, counsel approves the explanation language and the notice format.

What this engineer hands off:

- The engineering artefacts named throughout the module.
- The ranker's parameter inventory (what features, what stages, what rerankers).
- A plain-language explanation of how each regulatory obligation is operationalised.

What comes back:

- The opinion that the artefacts satisfy the regulations.
- The consent and notice language.
- The vendor contracts.
- The jurisdictional mapping (which law applies to which surface).

Non-overlap: counsel does *not* own the engineering artefacts. The engineer is responsible for the correctness of the measurement, the completeness of the audit log, the robustness of the user-rights plumbing. Counsel reads the artefact; engineering writes it.

## Peer 4 — mod-113, staff-scope recsys program leadership

mod-113 of this track is the staff-scope reframing. Where this module teaches the engineering artefacts, mod-113 teaches:

- **Cross-team prioritisation.** When the responsible-recsys work spans platform (feature store), modeling (ranker), serving (reranker), observability (dashboards), legal, and risk engineering, the staff engineer sequences it.
- **Program milestones.** DSA-compliance-ready-by-date, EU-AI-Act-high-risk-attestation-by-date, NYC-LL-144-first-audit-by-date. Each is a milestone across multiple teams.
- **Multi-stage escalation.** When the measurement finds a gap, the staff engineer sequences the response — reranker first (chapter 04), then training-time correction (chapter 07), then architectural changes.
- **Vendor and partner coordination.** External auditors, PET vendors, foundation-model providers (for the LLM-embedding bootstrap of chapter 06).

A level-40 engineer who carries this module's work typically ships the first version of each artefact; the staff engineer in mod-113 scope orchestrates the second and third versions and the cross-team program.

## The three handshakes, as a check

Before a candidate recsys model ships to a regulated vertical:

```
chapter-09 regulation → chapter-09 artefact → peer-track packaging → counsel review
```

- **DSA Article 27 disclosure:** this module writes the parameter inventory (chapter 09), `ai-risk-engineer-learning` templates it into the T&C-ready disclosure, counsel reviews the language. Three signatures.
- **EU AI Act Article 11 technical file:** this module writes the recsys-specific sections (chapter 09 table), `ai-risk-engineer-learning` compiles the full file, counsel reviews. Three signatures.
- **NYC LL 144 bias audit:** this module writes the impact-ratio pipeline (chapter 03 + chapter 09), `ai-risk-engineer-learning` packages the audit report, counsel confirms auditor independence. Three signatures.
- **FCRA adverse-action notice:** this module writes the attribution-explanation service (chapter 09), `ai-risk-engineer-learning` templates the notice, counsel approves the content. Three signatures.
- **DP-trained ranker:** this module specifies which model is DP-trained (chapter 08), `ai-privacy-engineer-learning` validates the budget and attests, counsel confirms DPIA sufficiency. Three signatures.

If any of the three signatures is missing from the release checklist, the candidate is not ready for the regulated vertical.

## A summary of what belongs where

A quick reference table for the mental model:

| Topic | This module (mod-112) | `ai-risk-engineer-learning` | `ai-privacy-engineer-learning` | Counsel |
|---|---|---|---|---|
| Impossibility-result derivation | uses (ch 03) | derives | — | — |
| Group-disaggregated metrics | builds (ch 03) | packages | — | reviews |
| Exposure-fairness measurement | builds (ch 02) | packages | — | — |
| Diversity reranker | builds (ch 04) | — | — | — |
| Calibration reranker | builds (ch 05) | — | — | — |
| Cold-start recipes | builds (ch 06) | — | — | — |
| Debiasing training loop | builds (ch 07) | — | — | — |
| Privacy plumbing (user rights) | builds (ch 08) | — | packages | authors flags |
| DP-SGD application | applies (ch 08) | — | derives budget | approves DPIA |
| Platform-signal degradation | builds (ch 08) | — | packages | — |
| COPPA children surface | builds (ch 08) | — | packages | determines detection rule |
| DSA Art 27 disclosure | writes content (ch 09) | templates | — | approves language |
| EU AI Act Art 11 tech file | writes recsys sections (ch 09) | compiles | — | reviews |
| NYC LL 144 audit | runs pipeline (ch 09) | packages report | — | confirms independence |
| FCRA adverse action | builds attribution (ch 09) | templates | — | approves content |
| Cross-team program | ships first version | — | — | — |
| ↑ *(staff-scope orchestration lives in mod-113)* | | | | |

## Summary

- Four peers: `ai-risk-engineer-learning` (level 25) for governance / impossibility-proof depth; `ai-privacy-engineer-learning` (level 25) for DP / FL / PET depth; legal counsel for regulatory opinion; mod-113 for staff-scope program leadership.
- This engineer writes the recsys-truthful content of the measurement, reranker, launch-gate, and audit artefacts. Peer tracks re-frame and re-package for their audience. Counsel reads the final result and signs the attestation.
- Each regulated release has a three-signature checklist (engineering / peer-track / counsel). Missing any signature is a shipping block.
- The quick-reference table at the end of this chapter is the handoff mental model.

Module close. mod-113 picks up the staff-scope reframing — orchestrating the responsible-recsys work across teams.
