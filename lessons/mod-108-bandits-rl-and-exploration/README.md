# mod-108-bandits-rl-and-exploration: Contextual Bandits, Reinforcement Learning, and Exploration for Recsys

**Estimated effort:** 14 hours

This module is where a level-40 Recommendation Systems Engineer stops training rankers that passively consume logs from a frozen production policy and starts **actively shaping the data-collection policy itself** — deliberate exploration via contextual bandits, slate-RL, and (where warranted) full reinforcement learning. The module builds up through four increasing problem shapes: the **multi-armed bandit** (Slivkins; Lattimore-Szepesvári) and its three canonical primitives — **ε-greedy**, **UCB** (Auer, Cesa-Bianchi, Fischer 2002), and **Thompson sampling** (Thompson 1933; Chapelle & Li 2011); the **contextual bandit**, implemented first via **LinUCB** (Li, Chu, Langford, Schapire WWW 2010) and then through the production stack of **Vowpal Wabbit** `--cb_explore_adf` with the **ILOVETOCONBANDITS** algorithm (Agarwal et al. ICML 2014) and the **Multiworld Testing Decision Service** architecture (Agarwal et al. NSDI 2016); the **slate** problem, with **SlateQ** (Ie et al. IJCAI 2019) and **Top-K Off-Policy REINFORCE** (Chen et al. WSDM 2019) as the two canonical production recipes for sets-of-recommendations; and finally **full-RL via ReAgent / Horizon** (Gauci et al. 2018), with an explicit decision rule for when the extra operational cost actually earns its exploration-regret price.

Chapter 09 is where this module's "author the standard" theme lives: the module is not a tour of algorithms but a framework for deciding, per surface, which technique to run, what regret budget it is allowed to burn, and how it composes with mod-110's A/B + CUPED discipline. Chapter 10 draws the boundary to the level-25 peer `ai-risk-engineer-learning` on adversarial-ML and exploration-abuse (promotion pumping, manipulation-via-exploration-signal).

## Learning objectives

- Read Slivkins and Lattimore-Szepesvári at engineer depth; implement **ε-greedy, UCB, Thompson sampling, and LinUCB** (Li et al. WWW 2010) baselines on a multi-armed + contextual-bandit simulator.
- Build production contextual-bandit learning with **Vowpal Wabbit** (Microsoft Research) — covering the **ILOVETOCONBANDITS** algorithm (Agarwal et al. ICML 2014), the **Multiworld Testing Decision Service** (Agarwal et al. NSDI 2016) architecture, and the logging-propensities + replay discipline.
- Build slate-RL with **SlateQ** (Ie et al. IJCAI 2019) and the **Top-K Off-Policy REINFORCE** recipe (Chen et al. WSDM 2019) — the two canonical production recipes for sets of recommendations, not single items.
- Build an applied-RL recipe with **Meta ReAgent (Horizon)** — enough to reason about when supervised + bandit is enough and when full-RL earns its exploration-regret cost.
- Author the **exploration-exploitation standard** the organisation adopts — which surfaces run a bandit, which run full-RL, which stay supervised, which safety guard caps exploration regret in aggregate — and wire it into the A/B + CUPED discipline in mod-110.
- Cite the boundary to `ai-risk-engineer-learning` (peer, level 25) for red-team / adversarial-ML on exploration-abuse (promotion pumping, manipulation-via-exploration-signal).

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Exploration Contract and Where Supervised Breaks](01-the-exploration-contract-and-where-supervised-breaks.md) | Why supervised ranking leaves money on the table; the four failure modes (cold-start, feedback loop, missing counterfactuals, online drift); the exploration contract; the chapter map. |
| 02 | [Multi-Armed Bandit Baselines — ε-Greedy, UCB, Thompson](02-multi-armed-bandit-baselines-eps-greedy-ucb-thompson.md) | The three foundational algorithms; regret bounds at engineer depth; when each is the right default. |
| 03 | [LinUCB and the Contextual Bandit](03-linucb-and-the-contextual-bandit.md) | Li, Chu, Langford, Schapire WWW 2010; the first production-scale contextual bandit; disjoint vs. hybrid LinUCB; implementation sketch; Yahoo! Front Page case study. |
| 04 | [Vowpal Wabbit Contextual Bandit — Logging and Replay](04-vowpal-wabbit-contextual-bandit-logging-and-replay.md) | The VW `--cb_explore_adf` production recipe; the CB-to-cost-sensitive reduction; logging propensities; counterfactual-replay evaluation; four production bugs and their signatures. |
| 05 | [ILOVETOCONBANDITS and the Decision Service Architecture](05-ilovetoconbandits-and-the-decision-service-architecture.md) | Agarwal et al. ICML 2014's monster-arm CB algorithm; Agarwal et al. NSDI 2016's five-component Decision Service architecture (explore-and-serve, join log, online learner, OPE, policy store + deployment). |
| 06 | [Slate-RL with SlateQ](06-slate-rl-with-slateq.md) | Ie et al. IJCAI 2019; the slate decomposition under (SC) and (RTDS) assumptions; conditional-logit choice model; greedy top-K slate selection. |
| 07 | [Top-K Off-Policy REINFORCE](07-top-k-off-policy-reinforce.md) | Chen et al. WSDM 2019; the YouTube-style policy-gradient recipe; the top-K correction term `λ_K(s, a) = K · (1 − π(a|s))^{K-1}`; importance-weight clipping. |
| 08 | [Applied RL with ReAgent / Horizon](08-applied-rl-with-reagent-horizon.md) | Gauci et al. 2018; discrete DQN, parametric DQN, DDPG / SAC, BCQ; the decision rule for when full-RL earns its exploration-regret cost. |
| 09 | [The Exploration-Exploitation Standard](09-the-exploration-exploitation-standard.md) | The organisation-wide standard: decision table, regret budget, six safety guards, integration with mod-110 A/B + CUPED via the two-slot traffic pattern. |
| 10 | [Boundary to `ai-risk-engineer-learning`](10-boundary-to-ai-risk-engineer.md) | What the AI-risk peer owns on exploration-abuse / adversarial-ML; what the recsys engineer monitors vs. escalates. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Bandit Baselines — ε-Greedy, UCB, Thompson, LinUCB](exercises/exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb.md) | 2 h |
| 02 | [VW Contextual Bandit with Logging and Replay](exercises/exercise-02-vw-contextual-bandit-with-logging-and-replay.md) | 3 h |
| 03 | [ILOVETOCONBANDITS and the Decision Service Architecture](exercises/exercise-03-ilovetoconbandits-and-decision-service-architecture.md) | 3 h |
| 04 | [SlateQ Slate-RL on a Recsys Simulator](exercises/exercise-04-slateq-slate-rl-on-recsys-sim.md) | 3 h |
| 05 | [Top-K Off-Policy REINFORCE — YouTube-Style](exercises/exercise-05-top-k-off-policy-reinforce-youtube-style.md) | 3 h |

Exercises 01 → 05 chain: 01 builds the four foundational bandit primitives on a shared simulator; 02 moves to a production library (VW) and enforces the propensity-logging discipline, including reproducing four canonical production bugs; 03 wraps the VW CB into the five-component Decision Service skeleton with canary deployment and multiworld-testing OPE; 04 and 05 move from single-item bandits to slates — SlateQ's value-based decomposition and Top-K Off-Policy REINFORCE's policy-gradient recipe — graded against both a myopic baseline and each other.

## Structure

- `01-…md` … `10-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — level-40 role framing and the multi-stage cascade; exploration policies replace the deterministic ranker at the mod-101 cascade spots.
- **mod-102** of this track — classical foundations. BPR, CTR baselines, GBMs are the supervised floors every exploration policy must beat.
- **mod-103** of this track — feature stores and parity. Every CB / RL feature originates from the mod-103 hierarchy; propensity logging piggybacks on the mod-103 serving-log discipline.
- **mod-105** of this track — deep ranking. The DLRM pattern is the host for the learned reward models in VW `--cb_type mtr`, SlateQ `Q̄`, and Top-K REINFORCE's policy / value nets.
- **mod-107** of this track — learning-to-rank and counterfactual evaluation. mod-108's exploration policies are precisely the mechanism that generates the propensity-structured logs mod-107 ch. 06 – 10 depend on; IPS / SNIPS / DR from mod-107 ch. 08 are reused throughout mod-108.

## What comes next

- **mod-109 — LLM and generative recsys.** Exploration composes with generative candidate scorers; the exploration standard from ch. 09 extends to generative-slot decisions.
- **mod-110 — Evaluation and online experimentation.** mod-110 owns A/B and CUPED; ch. 09's two-slot traffic pattern is the integration point.
- **mod-111 — Serving, MLOps, continuous training.** Operationalises the Decision Service skeleton from ch. 05 at surface-maturity scale.
- **mod-112 — Fairness, diversity, and responsible recsys.** The Guard-4 (exploration-abuse) safety mechanism from ch. 09 composes with mod-112's broader fairness-and-responsibility guardrails.
- **mod-113 — Staff-scope recsys program leadership.** Composes per-surface exploration-exploitation standards into an org-wide program.
