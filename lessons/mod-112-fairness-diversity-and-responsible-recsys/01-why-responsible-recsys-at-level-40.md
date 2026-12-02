# Why Responsible Recsys at Level 40

## Motivation

Through mod-101 – mod-111 the ranker got good at predicting what the user will click next. mod-107 made the prediction unbiased with respect to position; mod-108 shaped the data-collection policy that makes it unbiased in the long run; mod-110 built the online-experimentation discipline that filters the candidate models that look good offline from the ones that actually ship. All of that machinery optimises the same objective: "of these K candidates, which K' are most likely to earn the user's engagement signal."

This module admits that *engagement* is not the only objective a production recommender is accountable to. Five other objectives arrive in parallel, enforced by stakeholders who are not the user and not the product team:

- **Item providers / creators / merchants** demand that the exposure they get from the recommender is proportional to their quality or their contract, not an artefact of a long-tail distribution that the ranker never surfaces. This is the *exposure-fairness* conversation (chapter 02) and it is a provider-side obligation, not a user-side one.
- **Protected-attribute groups** demand that the recommender's error rates, exposure rates, and ranking qualities don't vary unacceptably with legally protected characteristics. This is the *group-fairness* conversation (chapter 03), and it comes with a non-negotiable mathematical constraint: you cannot satisfy every reasonable group-fairness definition at once, so you pick (chapter 03's reframing of the Chouldechova / Kleinberg impossibility results for ranking).
- **The user themselves** — not just the next click, but the *long-run distribution of what the user actually engages with* — demands that the recommender match the shape of their taste, not amplify the narrow mode the next-click model found (chapter 05, Steck 2018 calibrated recommendations). Related to this: on a mature surface the user's experience is also graded on *diversity within a session* (chapter 04 — MMR / DPP rerankers), not just the probability that any single slot earned a click.
- **Regulators** enforce surface-specific obligations: the EU Digital Services Act Articles 27 and 38 require VLOPs to publish the main parameters of their recommender and to offer a non-profiling option; the EU AI Act Annex III names education-, employment-, and credit-ranking recommenders as high-risk; NYC Local Law 144 requires an independent bias audit for employment-matching recommenders; the US Fair Credit Reporting Act governs recsys that rank financial offers. Chapter 09 names the engineering artefacts each obligation maps to.
- **Privacy-engineering constraints** — differential privacy during training, Apple AppTrackingTransparency's opt-out, CCPA's "do not sell", GDPR Article 22's "right to a human decision", COPPA for children surfaces — reshape what training data and what personalization signals the ranker is allowed to see. Chapter 08 walks the plumbing.

At the level-20 engineer ("ship the ranker"), those five objectives are someone else's problem. At the level-30 engineer ("tune the ranker"), they're treated as side constraints that appear in a config file. At level 40 — the scope this track is targeted at — they are *first-class engineering problems* that the engineer decomposes into measurements, reranking stages, launch-gate checks, and audit artefacts, the same way they decomposed offline NDCG and online A/B lifts in the earlier modules. This module is the toolbox for doing that work.

## What "responsible recsys" is, concretely

In this module the term **responsible recsys** means the engineering practices that let a recommender satisfy the five stakeholder classes above *without* abandoning the engagement objective. Specifically:

1. **A measurement discipline.** Every stakeholder class above has at least one canonical metric in the literature. Exposure fairness has Singh & Joachims' disparate-exposure gap (KDD 2018), Diaz et al.'s Expected Exposure (CIKM 2020), and Biega et al.'s Equity of Attention (SIGIR 2018). Group fairness has the standard recsys adaptations of the risk-engineering metrics. Diversity has intra-list similarity, α-NDCG, and set coverage. Calibration has Steck's KL-divergence on genre distributions. Each metric has a regime where it's the right question and regimes where it's the wrong question; the engineer owns knowing which is which.
2. **A reranking stage that sits between the ranker and the policy head.** On most production surfaces, responsible-recsys constraints are enforced not by retraining the ranker but by a *post-ranking reranker* that takes the top-N ranker output and permutes it to satisfy exposure, diversity, calibration, or policy constraints. MMR (Carbonell & Goldstein SIGIR 1998), DPP-based rerankers (Chen et al. NeurIPS 2018), and submodular-set rerankers are the canonical recipes (chapter 04); calibrated-reranking (Steck 2018) is the analogue for taste-distribution matching (chapter 05); fairness-aware rerankers (Singh & Joachims KDD 2018 plus later LP-based variants) handle the exposure case. The reranker is the lowest-cost, highest-leverage intervention and the engineer should reach for it before reaching for a retrain.
3. **A launch-gate checklist that composes with chapter 10 of mod-107.** mod-107's launch gate killed candidate rankers that were offline false-positives before they hit A/B. This module extends that checklist with responsible-recsys dimensions: did the candidate model regress exposure parity across providers? Did it regress calibration to the user's long-run taste? Did it drop diversity below the floor the product team set? In regulated verticals, did it regress the bias-audit numbers that NYC LL 144 or the EU AI Act Article 15 require?
4. **A documentation / audit artefact.** EU DSA Article 27 requires the main parameters of the recommender to be published; the EU AI Act Article 11 technical documentation requirement, when the recommender is high-risk (Annex III), forces a record of the training data, the risk-management decisions, and the post-market monitoring; NYC LL 144 requires a dated bias-audit report; the FCRA adverse-action framework requires an explanation plumbing. Chapter 09 walks what the engineer produces and chapter 10 draws the boundary to `ai-risk-engineer-learning` for governance-evidence packaging and to legal counsel for the regulatory opinion itself.

The level-40 move is the fourth one. You can get through a career writing code for (1) – (3) without ever being named-responsible for (4). The job ladders in this track are specifically about carrying (4) as engineering ownership, not as a legal-team deliverable that engineering supports.

## Where this module sits in the track

- Everything **upstream** of this module (mod-101 – mod-111) assumed the ranker's single objective was engagement, modulo the propensity corrections of mod-107.
- Everything **downstream** of this module (mod-113) is the staff-scope reframing — how a level-45+ engineer stages responsible-recsys work as program-level milestones across multiple teams.
- Peer tracks at level 25 (one level down):
  - `ai-risk-engineer-learning` owns deep governance-evidence packaging, EU AI Act Article 9 risk-management-system depth, NIST AI RMF composition, and model-card / system-card discipline. This module *cites* those artefacts; it does not re-teach them.
  - `ai-privacy-engineer-learning` owns the depth of DP accountant theory, federated-learning secure-aggregation protocols, PETs vendor-selection, and privacy-impact-assessment authorship. This module *composes* those results; it does not re-derive the privacy mathematics.
- Legal opinion stays with counsel. The engineer writes the artefacts; counsel reads the regulation and signs the attestation. Chapter 10 names that handoff.

The organising claim is: a level-40 recsys engineer carries responsible-recsys as four discrete engineering workstreams (measurement, reranker, launch gate, audit artefact), knows which peer owns the adjacent depth, and can defend the metric choice against both a skeptical product team and a skeptical risk-engineering team.

## Why now, and why in this order

Three pragmatic reasons the chapters are ordered the way they are:

### Measurement before intervention

Chapters 02 (exposure fairness) and 03 (group fairness) land before chapter 04 (diversification) because intervening without measurement produces un-defendable launches. "Our reranker increases diversity" is unfalsifiable without a diversity metric; "our reranker closes the provider-exposure gap by X" is a shippable claim. The chapter order forces the engineer to answer "what are we measuring" before "what are we changing."

### Calibration before cold-start

Chapter 05 (calibrated recommendations, Steck 2018) lands before chapter 06 (cold-start recipes) because the calibration frame reframes cold-start. The default cold-start question — "how do we score items for a user with no history" — can be answered content-first, hybrid (LightFM), LLM-embedding-first, or meta-learning. The calibration frame adds: "and whichever recipe we pick, how do we guarantee the first ten recommendations span the user's declared taste rather than collapsing onto one mode." Meeting that constraint changes which cold-start recipe you reach for.

### Debiasing before privacy

Chapter 07 (popularity / selection / exposure debiasing, Chen et al. TOIS 2022) lands before chapter 08 (privacy) because the debiasing machinery — IPS, DR, counterfactual reasoning — is foundational to the privacy-preserving training recipes (DP-SGD interacts with the propensity-weighted loss in non-obvious ways; naive concatenation under-samples rare groups and widens the fairness gap).

### Regulated verticals as the capstone

Chapter 09 (DSA / EU AI Act / NYC LL 144 / FCRA) is the capstone because the regulatory obligations *compose the earlier chapters*. An EU DSA Article 38 non-profiling option is a specific reranker (chapter 04's set-coverage reranker, in effect) plus a specific audit artefact (chapter 10's peer-track handoff). An NYC LL 144 bias audit is a specific group-fairness measurement (chapter 03) plus a specific annual reporting artefact. The regulation names *what* must be true; the preceding chapters are *how* you make it true.

## Chapter map

| # | Chapter | What it covers |
|---|---|---|
| 01 | *(this)* Why Responsible Recsys at Level 40 | The five stakeholder classes, the four engineering workstreams, the chapter map. |
| 02 | Exposure Fairness — Singh & Joachims, Diaz Expected Exposure, Biega Equity of Attention | Provider-side fairness metrics; the amortised-vs-single-impression distinction that governs the metric choice. |
| 03 | Group Fairness in Recsys and the Impossibility Results | Protected-attribute metrics in the ranking shape; the Chouldechova / Kleinberg mathematical incompatibility and the metric-choice forcing function it implies. |
| 04 | Diversification — MMR, DPP, Submodular Rerankers | The three canonical diversity rerankers; the accuracy-vs-diversity frontier and how to tune it. |
| 05 | Calibrated Recommendations — Steck 2018 | Matching the recommendation distribution to the user's long-run taste; KL-divergence calibration; calibrated-reranking as a reranker pass. |
| 06 | Cold-Start Recipes — Content, LightFM, LLM-Embedding Bootstrap, Meta-Learning | The four canonical cold-start families and when each wins; bridging to the mod-109 LLM-embedding bootstrap. |
| 07 | Popularity, Selection, and Exposure Bias — the Chen et al. TOIS 2022 Taxonomy | The seven canonical recsys biases, debiasing techniques, and the pairing to mod-107's IPS / DR estimators. |
| 08 | Privacy-Preserving Personalization | DP-SGD overview, Apple ATT constraints, CCPA + GDPR Article 22 opt-out plumbing, COPPA for children surfaces. |
| 09 | Regulated Verticals — DSA, EU AI Act, NYC LL 144, FCRA | The obligation-to-engineering-artefact map for the four regulations that actually bind production recsys today. |
| 10 | Boundaries to Peer Tracks | What `ai-risk-engineer-learning`, `ai-privacy-engineer-learning`, and legal counsel own; what this engineer hands off; what gets written down. |

## Summary

- Responsible recsys is the discipline of satisfying five stakeholder classes (users-as-next-click, users-as-long-run-taste, providers, protected groups, regulators) without abandoning engagement.
- The level-40 engineer owns four discrete workstreams: *measurement* (chapters 02, 03, 05), *reranking interventions* (chapters 04, 05, 07), *launch gate composition* (chapters 02, 03, 07, 09), *audit artefact authorship* (chapters 08, 09, 10).
- Measurement comes before intervention, calibration reframes cold-start, debiasing precedes privacy, regulatory verticals compose the earlier chapters as the capstone.
- Peer tracks (`ai-risk-engineer-learning`, `ai-privacy-engineer-learning`) own the adjacent depth; this module names the handoff but does not re-teach the peer's core. Legal opinion stays with counsel.

Chapter 02 opens with the first workstream — measurement — in its provider-fairness form.
