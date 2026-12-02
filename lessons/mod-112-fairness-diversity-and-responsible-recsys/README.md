# mod-112-fairness-diversity-and-responsible-recsys: Fairness, Diversity, Calibration, Debiasing, Privacy, and Responsible Recsys

**Estimated effort:** 14 hours

## Learning objectives

- Engineer exposure-fairness evaluation — Singh & Joachims (KDD 2018), Diaz et al. Expected Exposure (CIKM 2020), Biega et al. Equity of Attention (SIGIR 2018) — and know the amortised-vs-single-impression distinction that governs the metric choice
- Engineer group-fairness evaluation across protected attributes (where legally permissible + constrained by consent + privacy) and reason about the mathematical incompatibilities that force a metric choice (recsys-equivalent of the Chouldechova / Kleinberg impossibility results covered in `ai-risk-engineer-learning`)
- Engineer diversification — MMR (Carbonell & Goldstein SIGIR 1998) + DPP-based reranking (Chen et al. NeurIPS 2018) + submodular-set rerankers — and know how to tune the accuracy-vs-diversity frontier
- Engineer calibrated recommendations (Steck RecSys 2018 Best Paper) — matching the distribution of recommendations to a user's long-run interests rather than only the next-click prediction
- Engineer cold-start recipes — content-based, LightFM-style hybrid, LLM-generated-embedding bootstrap (bridging mod-109), meta-learning cold-start — and know the Camacho-Alves (Inf. Proc. & Mgmt. 2023) survey
- Engineer debiasing for popularity bias, selection bias, exposure bias — grounded in the Chen et al. Bias and Debias in Recsys (TOIS 2022) survey — and pair with the IPS / DR counterfactual estimators of mod-107
- Engineer privacy-preserving personalization — differential privacy in training (DP-SGD, briefly, linked to `ai-privacy-engineer-learning` for depth), Apple AppTrackingTransparency (ATT) constraints, CCPA + GDPR Article 22 opt-out plumbing, COPPA for children surfaces
- Align to regulated verticals — EU DSA Articles 27 and 38 (recommender transparency + non-profiling option), EU AI Act Annex III (education / employment / credit when ranking is the decision), NYC LL 144 for employment-matching recommender systems (bias-audit obligation), FCRA when recsys ranks financial offers
- Cite the boundary to `ai-risk-engineer-learning` (peer, level 25) on deep governance evidence packaging and `ai-privacy-engineer-learning` (peer, level 25) on privacy-engineering depth; legal opinion stays with counsel

## Chapter index

| # | Chapter | What it covers |
|---|---|---|
| 01 | [Why Responsible Recsys at Level 40](01-why-responsible-recsys-at-level-40.md) | The five stakeholder classes, the four engineering workstreams, the chapter map. |
| 02 | [Exposure Fairness — Singh & Joachims, Diaz Expected Exposure, Biega Equity of Attention](02-exposure-fairness.md) | Provider-side fairness metrics; the amortised-vs-single-impression distinction that governs the metric choice. |
| 03 | [Group Fairness in Recsys and the Impossibility Results](03-group-fairness-and-the-impossibility-results.md) | Protected-attribute metrics in the ranking shape; the Chouldechova / Kleinberg mathematical incompatibility. |
| 04 | [Diversification — MMR, DPP, Submodular Rerankers](04-diversification-mmr-dpp-submodular.md) | The three canonical diversity rerankers; the accuracy-vs-diversity frontier. |
| 05 | [Calibrated Recommendations — Steck 2018](05-calibrated-recommendations-steck-2018.md) | Matching the recommendation distribution to the user's long-run taste; KL-divergence calibration. |
| 06 | [Cold-Start Recipes — Content, LightFM, LLM-Embedding Bootstrap, Meta-Learning](06-cold-start-recipes.md) | The four canonical cold-start families and when each wins. |
| 07 | [Popularity, Selection, and Exposure Bias — the Chen et al. TOIS 2022 Taxonomy](07-debiasing-popularity-selection-exposure.md) | The remaining recsys biases and the pairing to mod-107's IPS / DR estimators. |
| 08 | [Privacy-Preserving Personalization](08-privacy-preserving-personalization.md) | DP-SGD overview, Apple ATT constraints, CCPA + GDPR Article 22 opt-out plumbing, COPPA. |
| 09 | [Regulated Verticals — DSA, EU AI Act, NYC LL 144, FCRA](09-regulated-verticals.md) | The obligation-to-engineering-artefact map for the four regulations that bind production recsys today. |
| 10 | [Boundaries to Peer Tracks](10-boundary-to-risk-privacy-legal.md) | What `ai-risk-engineer-learning`, `ai-privacy-engineer-learning`, and legal counsel own; the three-signature release checklist. |

## Structure

- `01-…md` … `10-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts aligned with the chapters.
- `labs/`: long-form hands-on labs (scaffold only; populated separately).
- `quizzes/`: knowledge checks (scaffold only; populated separately).
- `resources.md`: external references cited by the chapters.

## Exercises

| # | Exercise | Anchored in |
|---|---|---|
| 01 | [Exposure Fairness Eval with Singh-Joachims and Diaz Expected Exposure](exercises/exercise-01-exposure-fairness-eval-with-singh-joachims-and-diaz-expected-exposure.md) | ch 02 |
| 02 | [MMR and DPP Diversification Reranker](exercises/exercise-02-mmr-and-dpp-diversification-reranker.md) | ch 04 |
| 03 | [Steck Calibrated Recommendations Reproduction](exercises/exercise-03-steck-calibrated-recommendations-reproduction.md) | ch 05 |
| 04 | [Cold-Start Recipe Sweep with LightFM and LLM-Embedding Bootstrap](exercises/exercise-04-cold-start-recipe-sweep-with-lightfm-and-llm-embedding-bootstrap.md) | ch 06 |
| 05 | [Popularity and Selection Bias Debiasing with IPS](exercises/exercise-05-popularity-and-selection-bias-debiasing-with-ips.md) | ch 07 |
| 06 | [DSA and EU AI Act Recsys Obligation-to-Engineering-Artefact Map](exercises/exercise-06-dsa-and-eu-ai-act-recsys-obligation-to-engineering-artifact-map.md) | ch 09 |
| 07 | [NYC LL 144 Bias-Audit Recipe for Employment Matching](exercises/exercise-07-nyc-ll144-bias-audit-recipe-for-employment-matching.md) | ch 03 + ch 09 |

## Prerequisites

- **mod-105** (deep ranking / multi-task) — the ranker whose output we rerank.
- **mod-107** (learning-to-rank + counterfactual eval) — the IPS / DR machinery chapter 07 composes with, and the launch-gate pattern chapters 02, 03, 09 extend.
- **mod-109** (LLM-era recsys) — the content embedding techniques chapter 06's cold-start recipe 3 depends on.
- **mod-110** (evaluation + online experimentation) — the A/B discipline the responsible-recsys launch gate extends.

## Peer tracks referenced

- `ai-risk-engineer-learning` (level 25) — impossibility-proof derivations, model-card authorship depth, EU AI Act Article 9 risk-management-system structure, NIST AI RMF composition. This module uses the results; the peer track owns the depth.
- `ai-privacy-engineer-learning` (level 25) — DP-SGD mathematics, federated-learning protocols, PET vendor selection, DPIA authorship. Chapter 08 names the handoff.
