# The Exploration Contract and Where Supervised Breaks

## Motivation

Through mod-102 – mod-107 the recsys stack produced a ranker — classical, deep, sequential, LTR — that converts `(user, candidate_set)` into a top-K list. Every one of those rankers was **trained from logs the current production policy generated**. The training data is not a sample of what users would have liked; it is a sample of *what the system showed, filtered through what users then did*. mod-107 chapters 05 – 07 named one half of the consequence — position bias — and corrected it with IPS-LTR. This module names the other half: **the ranker never sees items it chose not to show**.

A supervised-learning pipeline that only trains on logged `(user, shown_item, reward)` tuples converges to a local optimum defined by the policy that generated the logs. New items sit at the back of the queue with a default score; successful items stay on top because they get more impressions and more reinforcement. The policy is in a feedback loop with itself, and the only cure is **deliberate exploration** — spending some impressions on arms the current policy would not pick, to generate the data that would let a better policy emerge.

Exploration is not free. Every impression spent on a suboptimal item is an impression not spent on the item the current policy thinks is best. The cost shows up as **regret** — the gap between the reward you got and the reward the best-in-hindsight policy would have gotten. The level-40 Recommendation Systems Engineer owns the question: *which surfaces pay this cost, how much, and what are they buying?*

This module answers that question by working up from the smallest possible exploration problem (multi-armed bandits) to the largest (full reinforcement learning on recsys slates), stopping at the two production sweet spots — the **contextual bandit** (Vowpal Wabbit + the Decision Service pattern) and **slate-RL** (SlateQ and Top-K Off-Policy REINFORCE). Chapter 09 composes the result into an organisation-wide **exploration-exploitation standard** that says, for each surface, whether it runs supervised, bandit, or full-RL, and how its exploration regret is budgeted against mod-110's A/B + CUPED discipline.

## Where supervised breaks

Four failure modes a level-40 engineer should be able to name without hesitation.

### 1. The cold-start trap

A new item (or a new user) has no clicks, no watches, no label of any kind. The supervised ranker gives it a cold-start default score (popularity prior, embedding fallback, or just the GBDT's response to a null-valued feature). If that default score is below the K-th threshold, the item is never shown — which means it never generates clicks — which means its score stays at the default forever. The item is *rejected by the label-generation process itself*, not by user preference. Supervised retraining doesn't fix this; the next model trained on the next log will see exactly the same cold-start pattern.

Exploration fixes it directly: a bandit policy that spends ε of its impressions on under-shown items collects the labels the ranker needs. UCB and Thompson sampling formalise the idea — they give new items a confidence-weighted boost until the uncertainty shrinks. Chapter 02 builds the mechanism.

### 2. The feedback loop

Even for *existing* items the supervised pipeline is biased toward items the production policy already favours. A ranker trained on yesterday's logs will rank today's top-K roughly the same as yesterday — the training data is literally yesterday's top-K's clicks — and the gap between "what the ranker thinks is good" and "what would actually be good if we explored" compounds every retraining cycle. mod-107 chapters 05 – 07 correct the position-bias half of this (clicks at low positions are reweighted). But IPS-LTR cannot create labels for items that received *zero* impressions. Exploration generates those labels.

### 3. No counterfactual signal for the ranker as a whole

Supervised evaluation (AUC, NDCG, offline MAP) answers "how well does this candidate predict labels we observed?". It cannot answer "what would have happened if we had shown items this candidate would have ranked top-K but the production policy didn't?". mod-107 chapter 08 introduced IPS, SNIPS, DR off-policy estimators — they estimate the counterfactual *from logs* under assumptions (overlap, propensity accuracy, reward-model fidelity). Those assumptions get *dramatically easier* to satisfy when the logging policy already explores: known propensities (because the policy wrote them to the log), guaranteed overlap (because every arm gets some impressions), well-conditioned importance weights (because the propensities don't go to zero on the target policy's actions). A system that logs `(context, action, reward, π₀(action | context))` tuples with real stochastic `π₀` is **designed for OPE**; a system with deterministic logging requires heroics to get the same answers.

### 4. The online-to-offline drift

A ranker that performs well offline on logged data can degrade online because the online policy's exposure distribution drifts over time (new content, new users, seasonality). Supervised retraining is a lagging indicator — the model sees the drift only after enough affected impressions have accumulated. A bandit that re-estimates its posterior online catches the drift in real time, at the cost of exploration regret. For surfaces with fast drift (news, trending content, flash sales) this is the single biggest reason to run a bandit.

**Consequence.** Supervised is fine for stable, long-tail-sparse surfaces where the item catalogue turns over slowly and the policy's exposure distribution is well-studied. Everywhere with cold-start pressure, fast content turnover, or a requirement to evaluate many candidate policies cheaply, the pipeline eventually grows exploration machinery. This module builds that machinery.

## The exploration contract, named

At each round `t`, the recsys system observes a context `x_t` (user features, request context, session state), chooses an action `a_t` (an item or a slate), and observes a reward `r_t` (click, dwell, purchase, or some linear combination). The exploration policy is:

```
π(a | x)  — a probability distribution over actions given the context
π₀        — the logging policy that generated the historical data
π̂        — a candidate policy we want to evaluate from π₀'s logs
```

A **bandit** operates one action at a time and assumes each round's choice is independent — no state carries over. A **contextual bandit** conditions the per-arm reward on `x`. A **slate bandit / slate-RL** returns a set of `K` actions and the reward depends on the whole set. A **full-RL** agent treats the user's trajectory as a sequence of states; actions at round `t` shape the state at round `t+1`; the objective is discounted cumulative reward.

The four shapes are not just increasing complexity — they are increasing *claims* about what the system can control:

| Shape | What it claims |
|---|---|
| Multi-armed bandit | Arms are fixed; rewards are i.i.d. given arm |
| Contextual bandit | Rewards depend on `(context, arm)`; context is i.i.d. |
| Slate bandit | Reward is a function of the whole slate, not just one arm |
| Full RL | Actions change the future state distribution; sequential long-horizon objective |

The level-40 engineer's primary job in this module is to pick the smallest shape that matches the surface's actual dynamics. Over-claiming (choosing full-RL when a contextual bandit would do) buys exploration regret you don't need; under-claiming (running a single-arm bandit on a slate) leaves money on the table because the slate's internal diversity structure is invisible to the algorithm.

## The three canonical primitives

Chapter 02 builds the three primitives that every production exploration system is made of:

- **ε-greedy** — the simplest exploration recipe. With probability `1 − ε` play the greedy action; with probability `ε` play a uniformly random action. Cheap, robust, surprisingly hard to beat on short horizons.
- **Upper Confidence Bound (UCB)** — Auer, Cesa-Bianchi, Fischer (2002). Play the arm with the highest `mean + bonus`, where the bonus shrinks as the arm is pulled more. Deterministic, order-optimal regret bound, the baseline every theory paper is graded against.
- **Thompson sampling** — sample a reward model from the posterior, play the arm that model says is best. Randomised, Bayesian, usually beats UCB empirically despite looser theoretical guarantees.

These primitives generalise cleanly to the contextual case (chapter 03's LinUCB, chapter 04's VW regression-reductions) and compose into the production machinery (chapter 05's ILOVETOCONBANDITS and Decision Service). The module revisits them again in chapters 06 – 07 when the slate structure is bolted on, and in chapter 08 when the sequential state structure is bolted on.

## The regret budget

Every exploration policy has a **regret curve**: the cumulative gap between its reward and the best-arm reward, as a function of impressions. The regret tells you what you are *paying* for exploration. The level-40 engineer's second primary job is to **budget** that payment against what A/B testing (mod-110) would have cost to learn the same thing.

For a multi-armed bandit over `K` arms with sub-Gaussian rewards:

- **Uniform random** has regret `O(T)` — linear in impressions; you pay forever.
- **ε-greedy with constant ε** has regret `O(T)` too — linear, just at rate `ε · Δ_max` where `Δ_max` is the worst arm gap.
- **ε-greedy with ε_t = 1/t** or UCB has regret `O(K log T / Δ_min)` — logarithmic; you pay a one-time price and then taper.
- **Thompson sampling** is `O(K log T / Δ_min)` in expectation and typically has tighter constants than UCB in practice.

These are the Lattimore–Szepesvári / Slivkins regret bounds the module cites rather than re-derives; chapter 02 develops the intuition and chapters 05, 09 compose the bounds with the organisational A/B budget. A candidate bandit launch that cannot show a *bounded* regret cost against the current policy is not approved for traffic; a candidate full-RL launch has to show that bounded regret *plus* a plausible argument that long-horizon reward justifies the much larger exploration surface.

## The counterfactual advantage

Aside from fixing cold-start and feedback loops, exploration has a second payoff: it makes **everything downstream in mod-107 easier**. A deterministic logging policy forces you to reconstruct propensities after the fact (chapter 06 of mod-107); a stochastic logging policy *writes propensities to the log directly*. A deterministic policy produces logs where the overlap between target policy `π̂` and `π₀` is often near-zero for large parts of the action space; a stochastic policy produces logs with wide overlap by construction. SNIPS variance drops, DR's reward-model bias matters less, the launch gate in mod-107 chapter 10 gets stricter thresholds for free.

This is the operational reason even teams that *do* have a well-working supervised pipeline tend to introduce a thin layer of exploration — the point isn't always to learn a better bandit; sometimes it is just to improve OPE quality for the supervised candidates the team is already shipping.

## Boundaries — what this module does not re-teach

Three adjacent bodies of work this module composes with but does not own:

- **Causal inference methodology-of-methodology.** The derivations of IPS / SNIPS / DR consistency and variance bounds live at `model-evaluation-engineer-learning` (peer, level 30). mod-107 chapter 11 already drew that boundary; this module inherits it.
- **Online experimentation (A/B, CUPED, sequential testing).** mod-110 of this track owns the experiment itself. This module produces the *policies* A/B tests; the exploration standard in chapter 09 wires the two together.
- **Adversarial ML on exploration signals.** The `ai-risk-engineer-learning` peer (level 25) owns red-team / adversarial-ML on exploration-abuse — promotion pumping (seller cliques inflating their bandit arm), manipulation-via-exploration-signal, and detection. Chapter 10 of this module names the boundary.

## Chapter map

| # | Chapter | What it covers |
|---|---|---|
| 01 | *(this)* The Exploration Contract and Where Supervised Breaks | Why supervised ranking leaves money on the table; the four failure modes; the exploration contract; the chapter map. |
| 02 | [Multi-Armed Bandit Baselines — ε-Greedy, UCB, Thompson](02-multi-armed-bandit-baselines-eps-greedy-ucb-thompson.md) | The three foundational algorithms; regret bounds at engineer depth; when each is the right default. |
| 03 | [LinUCB and the Contextual Bandit](03-linucb-and-the-contextual-bandit.md) | Li, Chu, Langford, Schapire WWW 2010; the first production-scale contextual bandit; disjoint vs. hybrid LinUCB; implementation sketch. |
| 04 | [Vowpal Wabbit Contextual Bandit — Logging and Replay](04-vowpal-wabbit-contextual-bandit-logging-and-replay.md) | The VW `--cb_explore_adf` production recipe; logging propensities; counterfactual-replay evaluation; reductions from CB to cost-sensitive classification. |
| 05 | [ILOVETOCONBANDITS and the Decision Service Architecture](05-ilovetoconbandits-and-the-decision-service-architecture.md) | Agarwal et al. ICML 2014's monster-arm CB algorithm; Agarwal et al. NSDI 2016's Multiworld Testing Decision Service; the production architecture (explore, log, train, deploy, counterfactually evaluate). |
| 06 | [Slate-RL with SlateQ](06-slate-rl-with-slateq.md) | Ie et al. IJCAI 2019; the slate-decomposition trick that avoids the combinatorial action space; the two conditional-independence assumptions and when they hold. |
| 07 | [Top-K Off-Policy REINFORCE](07-top-k-off-policy-reinforce.md) | Chen et al. WSDM 2019; the YouTube-style policy-gradient recipe; the top-K correction term; the importance-weight clipping that makes it stable. |
| 08 | [Applied RL with ReAgent / Horizon](08-applied-rl-with-reagent-horizon.md) | Gauci et al. (Meta ReAgent / Horizon) applied-RL recipe; discrete DQN, parametric DQN, continuous SAC; when supervised + bandit is enough and when full-RL earns its exploration-regret cost. |
| 09 | [The Exploration-Exploitation Standard](09-the-exploration-exploitation-standard.md) | The organisation-wide standard: which surfaces run supervised, bandit, slate-RL, or full-RL; regret budgeting; integration with mod-110 A/B + CUPED. |
| 10 | [Boundary to `ai-risk-engineer-learning`](10-boundary-to-ai-risk-engineer.md) | What the AI-risk peer owns on exploration-abuse / adversarial-ML; what this engineer monitors vs. escalates. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Bandit Baselines — ε-Greedy, UCB, Thompson, LinUCB](exercises/exercise-01-bandit-baselines-eps-greedy-ucb-thompson-linucb.md) | 2 h |
| 02 | [VW Contextual Bandit with Logging and Replay](exercises/exercise-02-vw-contextual-bandit-with-logging-and-replay.md) | 3 h |
| 03 | [ILOVETOCONBANDITS and the Decision Service](exercises/exercise-03-ilovetoconbandits-and-decision-service-architecture.md) | 3 h |
| 04 | [SlateQ Slate-RL on a Recsys Simulator](exercises/exercise-04-slateq-slate-rl-on-recsys-sim.md) | 3 h |
| 05 | [Top-K Off-Policy REINFORCE — YouTube-Style](exercises/exercise-05-top-k-off-policy-reinforce-youtube-style.md) | 3 h |

Exercises 01 → 05 chain: 01 builds the baseline bandit zoo; 02 moves to a production-grade library (VW) and enforces the propensity-logging discipline; 03 operationalises the Decision Service architecture around that library; 04 and 05 move from single-item bandits to slates; each exercise is graded against the simpler one it extends.

## Summary

- Supervised recsys pipelines live in a feedback loop with their own exposure policy; cold-start, trending content, and counterfactual evaluation all bite them for the same underlying reason — the labels are generated by the policy itself.
- Exploration breaks the loop by **deliberately spending impressions** on actions the current policy would not pick, paying a known **regret** to generate the labels (and the known propensities) a better policy — or a cleaner OPE pipeline — needs.
- The module builds up through four problem shapes — multi-armed bandit, contextual bandit, slate bandit, full-RL — and names the production sweet spot (contextual bandit + slate-RL) and the organisation's exploration-exploitation standard in chapter 09.
- Boundaries: methodology-of-methodology to `model-evaluation-engineer-learning` (chapter 11 of mod-107); A/B + CUPED to mod-110; exploration-abuse / adversarial-ML to `ai-risk-engineer-learning` (chapter 10 of this module).

Chapter 02 opens the module with the three canonical bandit primitives — ε-greedy, UCB, and Thompson sampling.
