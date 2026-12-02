# mod-110-evaluation-and-online-experimentation: Offline / Online Evaluation and Online Experimentation Discipline

**Estimated effort:** 14 hours

This module is where a level-40 Recommendation Systems Engineer stops treating "we measured a 1 % NDCG lift" as a shippable claim and starts treating it as **input to a disciplined launch decision** — a decision grounded in a credible offline-metric slate with confidence intervals and slicing (chapters 01, 03, 04), honest about the sampled-metric and reproducibility failure modes that corrupted the recsys literature from roughly 2016 – 2019 (chapters 02, 03), and completed by a trustworthy A/B test (Kohavi-Tang-Xu, chapter 05) with variance reduction (CUPED and interleaving, chapter 06), network-aware designs for marketplace surfaces (chapter 07), and an organisational experimentation standard (chapter 08) that composes the whole stack with the mod-107 chapter 10 pre-A/B offline gate.

Chapter 08 is where this module's "author the standard" theme lives: the module is not a tour of statistical techniques but a release-discipline the level-40 engineer owns for their team. Chapter 09 draws the boundary to the level-30 peer `model-evaluation-engineer-learning` on statistical-methodology depth and to `ai-eval-engineer-learning` on agent-loop / LLM-output evaluation.

## Learning objectives

- Author the offline-metric slate — recall@K, NDCG, MRR, HR, AUC, logloss, per-slice slices, Wilson CIs, ablation + seeds — and read the Krichene-Rendle *On Sampled Metrics for Item Recommendation* critique (KDD 2020 Best Paper) so the engineer knows which published "improvements" are sampling artefacts.
- Apply the Dacrema-Cremonesi-Jannach reproducibility standard (RecSys 2019 Best Paper) — ablations, matched baselines, matched hyperparameter search, matched data splits — as the floor for any recsys-launch recommendation this role makes.
- Benchmark with RecBole, Cornac, and Elliot — knowing which framework earns its weight on which setting.
- Design A/B experiments by Kohavi-Tang-Xu *Trustworthy Online Controlled Experiments* — unit of randomisation, SRM detection, novelty + primacy, heterogeneous treatment effects, power + MDE analysis, sequential testing + early-stopping.
- Apply CUPED variance reduction (Deng et al. WSDM 2013) and interleaving (Chapelle et al. TOIS 2012, Radlinski Team-Draft CIKM 2008, Netflix interleaving) to accelerate the A/B loop.
- Engineer network / spillover / interference detection — cluster-randomised experiments, switchback, graph-cluster designs — on marketplace surfaces (DoorDash, Instacart, Airbnb).
- Author the organisation's online-experimentation standard document; wire launch-gates to both the counterfactual-offline pre-gate in mod-107 and the A/B readout here.
- Cite the boundary to `model-evaluation-engineer-learning` (peer, level 30) on statistical methodology depth and `ai-eval-engineer-learning` (peer, level 30) on app-layer agent-loop evaluation.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Offline Metric Slate](01-the-offline-metric-slate.md) | Recall@K, NDCG, MRR, HR, AUC, logloss; Wilson score intervals for rates, paired-bootstrap for ranking / calibration metrics; the slice discipline (user × item × temporal × fairness); seeds and ablations. The slate as a team-owned document. |
| 02 | [Sampled Metrics and the Krichene-Rendle Critique](02-sampled-metrics-and-the-krichene-rendle-critique.md) | Why "1 positive + 99 negatives" evaluation is a biased estimator that does not preserve model rankings; the KDD 2020 Best Paper result; the two bias corrections; the fingerprints of sampled-metric drift. |
| 03 | [The Dacrema Reproducibility Standard](03-the-dacrema-reproducibility-standard.md) | Dacrema-Cremonesi-Jannach RecSys 2019 Best Paper. Six checklist items — matched baselines, matched hyperparameter budgets, matched splits, ablations, multi-benchmark, statistical significance — as the launch floor. |
| 04 | [Benchmarking with RecBole, Cornac, and Elliot](04-benchmarking-with-recbole-cornac-and-elliot.md) | The three canonical benchmarking frameworks compared; decision matrix for which earns its weight when; composition pattern (Cornac for prototyping, RecBole for the sweep, Elliot for the formal readout). |
| 05 | [Trustworthy A/B Experiments — Kohavi-Tang-Xu](05-trustworthy-ab-experiments.md) | Unit of randomisation, power and MDE, SRM detection, novelty and primacy, HTE decomposition, sequential testing and the peeking problem. The reference text for every subsequent chapter. |
| 06 | [CUPED and Interleaving — Accelerating the A/B Loop](06-cuped-and-interleaving.md) | Deng et al. WSDM 2013 CUPED variance reduction (25 – 60 %); Team-Draft Interleaving (Radlinski-Kurup-Joachims CIKM 2008) and Chapelle et al. TOIS 2012 (10× – 100× effective sample on ranker-vs-ranker comparisons); when to use which. |
| 07 | [Network Spillover and Marketplace Experiments](07-network-spillover-and-marketplace-experiments.md) | SUTVA violation on two-sided marketplaces; cluster-randomised, switchback, graph-cluster designs; industrial references (DoorDash, Instacart, Airbnb, Facebook, Lyft); the bias-vs-power trade-off. |
| 08 | [Authoring the Online Experimentation Standard](08-authoring-the-online-experimentation-standard.md) | The team-owned standard document composing chapters 01 – 07 with mod-107 chapter 10's pre-A/B offline gate: scope, slate, gate, A/B design, monitoring, analysis, ship criteria, post-ship monitor, exceptions. |
| 09 | [Boundaries to Peer Evaluation Tracks](09-boundaries-to-peer-eval-tracks.md) | What depth lives at `model-evaluation-engineer-learning` (peer, L30) and `ai-eval-engineer-learning` (peer, L30) that this role deliberately consumes rather than re-owns; the handoff protocols. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Offline Metric Slate Authoring with Wilson CIs](exercises/exercise-01-offline-metric-slate-authoring-with-wilson-cis.md) | 2 h |
| 02 | [Krichene-Rendle Sampled Metrics Replication](exercises/exercise-02-krichene-rendle-sampled-metrics-replication.md) | 2 h |
| 03 | [Dacrema Reproducibility Check on Two Neural Recsys Claims](exercises/exercise-03-dacrema-reproducibility-check-on-two-neural-recsys-claims.md) | 2 h |
| 04 | [A/B Power, MDE, and SRM](exercises/exercise-04-a-b-power-mde-and-srm-exercise.md) | 2 h |
| 05 | [CUPED Variance Reduction and Interleaving](exercises/exercise-05-cuped-variance-reduction-and-interleaving.md) | 3 h |
| 06 | [Network Spillover Detection on a Marketplace Simulation](exercises/exercise-06-network-spillover-detection-on-marketplace-sim.md) | 2 h |

Exercises 01 → 06 compose: the slate module built in 01 (with its Wilson and paired-bootstrap CIs) is reused in every later exercise's statistical analysis; 02 operationalises the chapter-02 sampled-metrics critique on the slate; 03 applies the chapter-03 Dacrema checklist as a reproducibility audit; 04 builds the A/B health tooling (power, MDE, SRM, peeking simulation); 05 builds CUPED and interleaving on top of the A/B tooling; 06 simulates a marketplace to make the chapter-07 spillover trade-off concrete.

## Structure

- `01-…md` … `09-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — level-40 role framing and the multi-stage cascade; the A/B tests in this module always target a specific cascade-position's metric.
- **mod-102** of this track — classical foundations. ItemKNN, BPR, SVD are the matched-baseline bank the Dacrema standard (chapter 03) requires.
- **mod-103** of this track — feature stores and parity. Training-serving skew (mod-103 chapter 07) is a frequent cause of SRM; CUPED's pre-period covariate also lives in the feature store.
- **mod-105** of this track — deep ranking. The candidate rankers that fill the slate are mod-105's output; this module is how they get launched.
- **mod-107** of this track — learning to rank and counterfactual evaluation. Chapter 10 of mod-107 is the pre-A/B offline gate this module's chapter 08 composes with the A/B readout.

## What comes next

- **mod-111 — Serving, MLOps, continuous training.** The online experimentation standard (chapter 08) is the policy; mod-111 is the automation. The pre-A/B offline gate becomes an automated promotion filter in the continuous-training pipeline; A/B results feed back as training signal.
- **mod-112 — Fairness, diversity, and responsible recsys.** Protected sub-group definitions in the slice discipline (chapter 01) and the ship-criteria HTE rules (chapter 08) come from mod-112.
- **mod-113 — Staff-scope recsys program leadership.** Composes per-team experimentation standards into an org-wide standard; owns the handoffs to the peer tracks (chapter 09).

## Peer-track cross-references

- `model-evaluation-engineer-learning` (peer, level 30): methodology-of-methodology depth — causal-inference theory, debiased ML, semi-parametric efficiency, sequential-testing derivation, experimental design theory, HTE formal estimators. This module consumes those techniques as named recipes; the depth is owned there.
- `ai-eval-engineer-learning` (peer, level 30): LLM / agent / RAG evaluation depth. When the recsys surface is composed with an LLM (mod-109's generative-recsys territory), the generation-side evaluation is this peer track's domain.
