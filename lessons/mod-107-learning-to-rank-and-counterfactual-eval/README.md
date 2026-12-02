# mod-107-learning-to-rank-and-counterfactual-eval: Learning to Rank, Position Bias, and Counterfactual Evaluation

**Estimated effort:** 14 hours

This module is where a level-40 Recommendation Systems Engineer stops training rankers that predict "will this user click this item" and starts training rankers that predict "of these K items, which K' do I put on top" — the move from pointwise classification to **learning-to-rank (LTR)** losses, through the production GBDT workhorses (LightGBM `lambdarank`, XGBoost `rank:ndcg`) and the TF-Ranking neural comparator, and then into the harder half: admitting that production training data is drawn from a *past exposure policy* mediated by **position bias**, correcting training with **IPS-LTR** (Joachims, Swaminathan, Schnabel WSDM 2017) and **Recommendations-as-Treatments** (Schnabel et al. ICML 2016), evaluating candidate rankers with **off-policy estimators** — IPS, SNIPS (Swaminathan & Joachims NeurIPS 2015), doubly robust (Dudík, Langford, Li ICML 2011), POEM — validating those estimators against a **fully-observed benchmark** (KuaiRec, Gao et al. CIKM 2022), and composing the whole stack into a **pre-A/B offline launch gate** that kills bad candidates before they pay the A/B tax.

Chapter 10 is where this module's "author the launch gate" theme lives: the module is not a tour of estimators but a release-checklist that a mature recsys organisation runs on every candidate ranker. Chapter 11 draws the boundary to the level-30 peer `model-evaluation-engineer-learning` on methodology-of-methodology depth that this module deliberately consumes rather than re-derives.

## Learning objectives

- Build pointwise / pairwise / listwise LTR baselines — RankNet (Burges et al. ICML 2005), LambdaRank, LambdaMART (Burges 2010), ListNet (Cao et al. ICML 2007) — and know when each shape is the right choice.
- Build production GBDT LTR with LightGBM `lambdarank` and XGBoost `rank:ndcg` / `rank:pairwise` — the stable workhorse of web ranking — and benchmark against TF-Ranking neural LTR (Pasumarthi et al. KDD 2019).
- Engineer position-bias correction — PBM + cascade models + trust bias (Agarwal et al. WWW 2019) — and estimate propensities via intervention experiments (randomised-swap) and online-logged interventions.
- Engineer IPS-LTR (Joachims, Swaminathan, Schnabel WSDM 2017) + Recommendations-as-Treatments (Schnabel et al. ICML 2016) propensity-weighted training as the standard unbiased-LTR recipe.
- Engineer counterfactual off-policy evaluation — IPS, SNIPS, DR, POEM counterfactual risk minimisation — on KuaiRec (Gao et al. CIKM 2022) as a fully-observed benchmark.
- Build a pre-A/B offline launch gate that uses DR / SNIPS off-policy estimates to kill bad candidates before they pay the A/B tax.
- Cite the boundary to `model-evaluation-engineer-learning` (peer, level 30) on methodology-of-methodology depth.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The LTR Contract and Where Pointwise Breaks](01-the-ltr-contract-and-where-pointwise-breaks.md) | Why pointwise losses break on ranking; the LTR contract (group / qid); the four failure modes; the counterfactual-turn preview; the chapter map. |
| 02 | [RankNet, LambdaRank, LambdaMART, ListNet](02-ranknet-lambdarank-lambdamart-listnet.md) | The four canonical LTR losses; RankNet's pairwise logistic, LambdaRank's metric weighting, LambdaMART-in-GBDT as production default, ListNet's Plackett-Luce top-1. Decision matrix for loss-family selection. |
| 03 | [LightGBM `lambdarank` and XGBoost `rank:ndcg`](03-lightgbm-lambdarank-and-xgboost-rank-ndcg.md) | The production GBDT LTR pipeline end-to-end on MSLR-WEB10K / Yahoo LTR; the five hyperparameters that matter; feature-store integration; serving. |
| 04 | [TF-Ranking — Neural LTR and the GBDT-vs-Neural Ablation](04-tf-ranking-neural-vs-gbdt-ablation.md) | Pasumarthi et al. KDD 2019; the LambdaLoss framework (Wang et al. CIKM 2018); when neural beats GBDT (groupwise scoring, rich embeddings, multi-task); DASALC's honest "neural caught up, not pulled ahead" result. |
| 05 | [Position Bias — PBM, Cascade, and Trust-Bias Click Models](05-position-bias-pbm-cascade-trust-bias.md) | The three canonical click models; why pointwise cannot see position bias; why "add position as a feature" doesn't fix it; which click model to use for which surface. |
| 06 | [Propensity Estimation — Randomised-Swap and Online-Logged Interventions](06-propensity-estimation-randomised-swap-and-online-logged.md) | RandPair / randomised-swap (Wang 2018 adjacent-swap variant), EM / Regression EM on PBM, validation discipline, handoff to mod-108. |
| 07 | [IPS-LTR and Recommendations-as-Treatments](07-ips-ltr-and-recommendations-as-treatments.md) | Joachims, Swaminathan, Schnabel WSDM 2017 propensity-weighted LTR; Schnabel et al. ICML 2016 Recommendations-as-Treatments; variance control via clipping; implementation in LightGBM. |
| 08 | [Off-Policy Evaluation — IPS, SNIPS, DR, POEM](08-off-policy-evaluation-ips-snips-dr-poem.md) | The OPE estimator family; IPS unbiased / high variance, SNIPS self-normalised, DR doubly-robust, POEM variance-regularised policy learning; Open Bandit Pipeline as reference. |
| 09 | [KuaiRec — A Fully-Observed Benchmark](09-kuairec-as-a-fully-observed-benchmark.md) | Gao et al. CIKM 2022; the fully-observed small matrix; the OPE validation protocol; lessons (SNIPS ≫ IPS; DR beats SNIPS when reward model is reasonable; propensity errors hurt most). |
| 10 | [The Pre-A/B Offline Launch Gate](10-the-pre-ab-offline-launch-gate.md) | Six-check release checklist composing chapters 05 – 09; thresholds; recovery paths; organisation-level cost to stand up; failure modes. |
| 11 | [Boundary to `model-evaluation-engineer-learning`](11-boundary-to-model-evaluation-engineer.md) | What methodology-of-methodology depth lives at the peer track (debiased ML, efficiency bounds, causal discovery); what this engineer consumes vs. owns; dispute-resolution handoff. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [LambdaRank and LambdaMART with LightGBM](exercises/exercise-01-lambdarank-and-lambdamart-with-lightgbm.md) | 2 h |
| 02 | [TF-Ranking Neural vs GBDT Ablation](exercises/exercise-02-tf-ranking-neural-vs-gbdt-ablation.md) | 2 h |
| 03 | [Position-Bias Estimation with Randomised-Swap Intervention](exercises/exercise-03-position-bias-estimation-with-randomised-swap-intervention.md) | 3 h |
| 04 | [IPS-LTR and Recommendations-as-Treatments](exercises/exercise-04-ips-ltr-and-recommendations-as-treatments.md) | 3 h |
| 05 | [SNIPS and Doubly Robust Off-Policy Estimators on KuaiRec](exercises/exercise-05-snips-and-doubly-robust-off-policy-estimators-on-kuairec.md) | 2 h |

Exercises 01 → 05 chain: the LightGBM LambdaMART baseline in 01 is the floor every later exercise must clear; 02 builds the TF-Ranking neural comparator and the ablation discipline; 03 produces propensity estimates from a simulated RandPair intervention; 04 plugs those propensities into IPS-LTR training; 05 evaluates the trained candidates with SNIPS and DR on KuaiRec's fully-observed benchmark.

## Structure

- `01-…md` … `11-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — level-40 role framing and the multi-stage cascade; the ranker that LTR fits lives at the mod-101 chapter-02 cascade spots.
- **mod-102** of this track — classical foundations. BPR is the pointwise-vs-pairwise ancestor; CTR / GBM baselines are the floors LTR must clear.
- **mod-103** of this track — feature stores and parity. Every LTR feature originates from the mod-103 hierarchy; training-serving skew in this module is the mod-103 chapter 07 incident.
- **mod-105** of this track — deep ranking. The pointwise BCE ranker is the baseline LTR replaces; the DLRM skeleton is still the host for neural LTR heads.
- **mod-106** of this track — sequential and session recsys. Sequence-encoder outputs feed LTR as features; the position-bias story composes with session dynamics.

## What comes next

- **mod-108 — Bandits, RL, and exploration.** mod-108 designs the data-collection policy that produces the propensity-structured logs this module uses. POEM in chapter 08 is the direct bridge.
- **mod-109 — LLM and generative recsys.** The LTR frame extends to generative candidate scorers; off-policy evaluation of generative rankers is an active area.
- **mod-110 — Evaluation and online experimentation.** mod-110 owns the A/B test itself; the launch gate from chapter 10 is mod-107's filter before mod-110's experiment.
- **mod-111 — Serving, MLOps, continuous training.** Operationalises the launch gate as an automated promotion filter in the continuous-training pipeline.
- **mod-112 — Fairness, diversity, and responsible recsys.** The gate's safety / responsible-recsys guardrails (chapter 10 check 6) are owned by mod-112.
- **mod-113 — Staff-scope recsys program leadership.** Composes per-surface launch gates into an org-wide launch standard.
