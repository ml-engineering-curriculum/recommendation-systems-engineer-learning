# Boundary to `model-evaluation-engineer-learning`

## Motivation

The second half of this module — chapters 05 – 10 — leans heavily on methodology from the causal-inference literature: propensity scores, inverse probability weighting, doubly-robust estimation, variance bounds, bias-variance decomposition. For a working recsys engineer that's enough to ship the launch gate. But a few questions keep recurring in production debugging that live *one level up* from mod-107's concerns:

- *When is my DR estimator's variance bound tight?* Does the asymptotic argument actually apply at my sample size?
- *What is the right metric for the metric itself?* If SNIPS and DR disagree, how do I decide which is right without running the A/B I'm trying to avoid?
- *How do I distinguish bias in the propensity model from bias in the reward model?* Both show up as "DR disagrees with SNIPS"; is there a decomposition?
- *Is my KuaiRec-style validation itself valid?* The validation protocol has its own identification assumptions — what breaks them?

These are **methodology-of-methodology** questions. They live at the level-30 peer `model-evaluation-engineer-learning`, not at the level-40 Recommendation Systems Engineer. This chapter names what that peer owns, what this engineer consumes, and where the organisation puts the dividing line.

## What the peer owns

The level-30 `model-evaluation-engineer-learning` track covers (at engineer depth):

- **Experimental design.** Factorial designs, blocking, stratification; what sample size does a given effect size and statistical power require; what a correctly-sized A/B actually looks like.
- **Hypothesis testing and multiple comparisons.** Frequentist vs. Bayesian A/B frameworks; false-discovery-rate control (BH, Bonferroni, Hochberg); stopping rules under sequential testing; CUPED and other variance-reduction techniques.
- **Causal inference foundations.** The potential-outcomes framework (Rubin 1974); propensity scores (Rosenbaum & Rubin 1983); the identifying assumptions for IPW, matching, regression adjustment; the doubly-robust estimator's derivation (Robins, Rotnitzky, Zhao 1994).
- **Off-policy / counterfactual methodology.** When is IPS consistent vs. unbiased vs. neither; when does the DR estimator's double-robustness actually bind; variance bounds (semi-parametric efficiency bound of Hahn 1998; Chernozhukov et al. ECTA 2018 debiased ML).
- **Meta-analysis.** Pooling results across multiple experiments; random-effects vs. fixed-effects; heterogeneity.
- **The validity-of-the-validity-check question.** For any metric-of-metrics framework (reliability, convergence, divergence), the methodology peer owns the proofs and the practical techniques.

The recsys engineer **uses** IPS, SNIPS, DR, POEM; the methodology peer **owns their validity conditions**. When the launch gate's SNIPS and DR disagree and the recsys engineer doesn't know whether to trust one or the other, the methodology peer is the escalation path.

## What this engineer owns and consumes

### Owns (mod-107's bounded scope)

- **Picking the right loss shape for a recsys surface.** Pointwise / pairwise / listwise, LambdaMART vs. ListNet vs. TF-Ranking neural. The chapter 02 and 04 trade-off.
- **Shipping GBDT and neural LTR in production.** LightGBM `lambdarank`, XGBoost `rank:ndcg`, TF-Ranking. Operationalise.
- **Choosing a click model for this surface.** PBM vs. cascade vs. trust-bias. The chapter 05 decision.
- **Estimating propensities for this surface.** RandPair vs. online-logged. Cross-validation across methods. The chapter 06 recipe.
- **Plugging estimated propensities into training.** IPS-LTR. Variance control via clipping. The chapter 07 recipe.
- **Computing OPE estimates for candidate rankers.** SNIPS and DR with bootstrap CIs. The chapter 08 recipe.
- **Validating the estimators periodically** against a fully-observed benchmark (chapter 09).
- **Running the pre-A/B launch gate** on every candidate (chapter 10).

Note the common thread: the mod-107 engineer owns the **recipe application** — turning published methodology into working production pipelines for a specific recsys surface. The specific choice of PBM over cascade, of clipping threshold `τ = 0.01` over `τ = 0.1`, of a 20 % cross-method-agreement tolerance — these are **engineering judgment calls** grounded in empirical validation, not derived from first-principles methodology.

### Consumes (peer-owned material)

- **The IPS estimator's unbiasedness result.** Joachims, Swaminathan, Schnabel WSDM 2017 gives the result; the methodology peer owns its derivation and the conditions under which it binds.
- **The doubly-robust property.** Dudík, Langford, Li ICML 2011. Methodology peer owns the proof; mod-107 uses the implication ("unbiased if either model is correct").
- **SNIPS consistency.** Swaminathan & Joachims NeurIPS 2015. Methodology peer owns the convergence analysis.
- **Variance bounds and confidence intervals.** The bootstrap procedures in chapter 08 and the ESS computations in chapter 10 are standard in the methodology peer's track; mod-107 uses them as given.
- **Sample-size / power calculations.** When the launch gate asks "is the margin discriminable from zero", the width of the bootstrap CI is a methodology peer artefact.

## The organisation-level division of labour

When a launch-gate dispute escalates — "candidate ranker A's DR estimate says +3 % but SNIPS says −1 %; do we ship?" — the organisation's response is typically:

1. **Recsys engineer (mod-107 owner) debugs the inputs.** Are the propensities fresh? Is the reward model healthy? Does the sanity-check on production policy reproduce? Most disputes end here.
2. **If the inputs look clean, methodology peer is the referee.** The methodology peer reviews the bias-variance trade-off of the two estimators under the specific logging-policy / target-policy relationship; recommends which one is more trustworthy *for this specific scenario*.
3. **If methodology peer is unsure, the dispute is resolved by A/B.** You cannot debate the counterfactual indefinitely; at some point the organisation has to buy information by running the test.

This is the handoff that makes the gate run smoothly in practice. The recsys engineer owns the operational pipeline; the methodology peer owns the validity-of-validity question; A/B is the ground truth.

## Where this module deliberately does not go

Three bodies of work that mod-107 touches but does not teach at engineer depth:

- **Debiased / double ML** (Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, Robins, *Double/Debiased Machine Learning for Treatment and Structural Parameters*, ECTA 2018). The modern general theory of cross-fitting + orthogonal moments + ML nuisance estimates. The DR estimator mod-107 uses is a specific instance of this framework; the general theory lives in the methodology peer's track.
- **Semi-parametric efficiency bounds.** For a given identification setup, there is a *best possible* estimator whose variance no other estimator can beat (Hahn 1998; Van der Vaart). Mod-107 ships DR and SNIPS without claiming either is efficient; the methodology peer owns the efficiency-bound discussion.
- **Causal discovery.** When the structure of the causal graph is unknown (which variables confound which), discovery methods identify the graph from data. mod-107 assumes the graph (click = exposure × relevance for PBM, etc.); the methodology peer handles discovery.

These are genuinely level-30 depth. A level-40 recsys engineer who tries to re-derive debiased ML from scratch while also shipping the launch gate is spending time badly. Partner with the methodology peer.

## Where mod-107 trains its own successors

Chapter 10's launch gate is the artefact that composes the module. For a level-40 engineer joining a team that already has a mature gate, the onboarding path is:

1. Read mod-107 chapters 01 – 10 to understand the shape and theory.
2. Read the team's specific gate document and run one candidate through it end-to-end with a mentor.
3. Debug one gate failure with the mentor.
4. Author the gate for the *next* surface the team ships; cross-review with mentor.

Chapter 11 of mod-113 (staff-scope program leadership) will cover how to **compose per-surface gates** across an organisation — unifying the per-surface launch checklists into an org-wide launch standard. That is a level-50+ activity; mod-107 is the per-surface version.

## Related adjacent modules in this track

Three modules this one borders explicitly:

- **mod-108 — Bandits, RL, and exploration.** mod-108 owns the data-collection policy; mod-107 consumes it. The handoff: mod-108's exploration generates propensity-structured logs; mod-107 uses those logs for OPE and IPS-LTR. POEM lives at the boundary — it is counterfactual *learning* (mod-107 vocabulary) and off-policy *reinforcement learning* (mod-108 vocabulary).
- **mod-110 — Evaluation and online experimentation.** mod-110 owns the A/B test itself — randomisation infrastructure, SRM checks, metric definitions, interleaving as a within-user variance-reduction technique. The launch gate from chapter 10 is mod-107's filter *before* mod-110's experiment.
- **mod-111 — Serving, MLOps, continuous training.** mod-111 operationalises the gate as an automated promotion filter in a continuous-training pipeline; mod-107 authors the gate, mod-111 schedules it.

## Summary

- Methodology-of-methodology depth (variance bounds, validity-of-validity, debiased ML, semi-parametric efficiency) lives at the level-30 peer `model-evaluation-engineer-learning`, not at this level-40 engineer.
- This engineer owns the *recipe application*: picking losses, propensity estimators, click models, launch-gate thresholds for a specific recsys surface, and shipping the operational pipeline.
- The division of labour on launch-gate disputes: recsys engineer debugs inputs; methodology peer refs on estimator trustworthiness; A/B resolves when methodology is uncertain.
- Three bodies of work this module touches but doesn't teach: debiased ML, semi-parametric efficiency bounds, causal discovery.
- Adjacent modules: mod-108 (data-collection policy that generates the logs this module uses), mod-110 (the A/B test the launch gate filters into), mod-111 (operational home of the gate).
- Succession path for level-40 engineers on a mature gate: read theory → shadow a run → debug a failure → author the next surface's gate.

This closes the module. The deliverable — the pre-A/B offline launch gate from chapter 10 — composes everything in chapters 01 – 09 and is the artefact a working level-40 engineer ships to a mature recsys organisation.
