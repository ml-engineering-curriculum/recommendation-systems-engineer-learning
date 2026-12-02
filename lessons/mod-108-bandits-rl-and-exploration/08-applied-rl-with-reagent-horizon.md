# Applied RL with ReAgent / Horizon

## Motivation

Chapters 06 – 07 are **slate-RL** — the per-round action is a slate, and the algorithms optimise expected cumulative reward over a horizon where user state is modelled explicitly. A production team that reaches this point has already paid for propensity-logged exploration (chapters 04 – 05), a slate decomposition (chapter 06 or 07), and the operational discipline to retrain policies at a cadence that keeps logging-policy drift tractable. The investment is substantial.

The question this chapter answers: *when is the next step — full reinforcement learning with the whole deep-RL toolkit (DQN, parametric DQN, SAC, actor-critic) — worth it?*

The reference implementation is **ReAgent** (formerly **Horizon**; Gauci, Conti, Liang, Virochsiri, He, Kaden, Narayanan, Ye, Chen, Fujimoto, 2018 / arXiv 1811.00260) — Meta's open-source applied-RL platform. ReAgent packages DQN, parametric DQN, DDPG, and SAC with the production glue needed to actually run them: an off-policy evaluation framework, discrete and continuous action handling, training-serving separation, propensity-logging integration. Since ~2018 it has been Meta's reference pattern for applied-RL across ads, notifications, and ranking surfaces.

This chapter builds the mental model of what full-RL buys over slate-RL, what it costs, and how ReAgent packages the pattern. The chapter's main work is the **decision**: *which surfaces warrant full-RL and which should stop at slate-RL (chapter 06 – 07) or contextual bandits (chapter 04 – 05)?* Chapter 09 wires that decision into the organisation's exploration-exploitation standard.

## The applied-RL contract, re-stated

RL in the Sutton-Barto sense:

```
At each step t:
    Observe state s_t
    Choose action a_t ~ π(· | s_t)
    Receive reward r_t
    Transition s_{t+1} ~ P(· | s_t, a_t)

Goal: maximise  E[ Σ_t γ^t · r_t ]
```

What makes this **applied** RL as opposed to game-playing RL (Atari, Go, StarCraft) is the production constraints:

- **No simulator by default.** You can't let the agent explore freely in a sandbox — exploration regret is paid in real user experience. All learning is **off-policy** on logged production data.
- **Partial observability.** The true user state is a mix of their long-term preferences, short-term context, and emotional / temporal state the system doesn't observe. The "state" `s_t` the agent uses is always an approximation.
- **Reward shaping is a product decision.** A game has a well-defined win condition. A recsys surface has a mix of objectives — CTR, dwell, retention, revenue, policy compliance — that have to be composed into a scalar reward with weights that encode product strategy.
- **Delayed and sparse rewards.** The click is immediate; the retention effect is weeks away. Credit-assignment over long horizons is harder than in bandit / slate-RL where the horizon is implicitly one or a few rounds.

Each of these is a tax that full-RL pays relative to a contextual bandit. The bandit assumes reward is immediate (no horizon), context captures everything (no partial-observability concerns), and reward is scalar and observed per impression. Every assumption full-RL adds is more degrees of freedom to tune and more ways the learning pipeline can go wrong.

## ReAgent's algorithm portfolio

ReAgent packages four algorithm families that between them cover most applied-RL deployments. Each solves a specific shape of action space.

### 1. Discrete DQN

For small, fixed action spaces (`|A| ≤ ~100`). The Q-network outputs one score per action; the policy picks argmax (or softmax for exploration). Mnih et al. Nature 2015 (Atari DQN) is the direct ancestor.

Recsys use case: a handful of ranking-objective choices (e.g., "optimise for CTR", "optimise for dwell", "optimise for retention"), a policy over surface configurations. Not for per-item ranking; the action space is too small.

### 2. Parametric DQN

For large / variable action spaces where each action has features — exactly the recsys case. Instead of a Q-head per action, parametric DQN embeds the action as a feature vector `x_a` and computes `Q(s, a) = f(s, x_a)` with a single network.

Recsys use case: ranking items from a large pool. This is ReAgent's workhorse for recsys. The structure is the direct generalisation of chapter 03's LinUCB linear-reward model: replace the linear function with a neural one.

### 3. Deep Deterministic Policy Gradient (DDPG) / Soft Actor-Critic (SAC)

For continuous action spaces — thresholds, allocations, bids. DDPG (Lillicrap et al. ICLR 2016) and SAC (Haarnoja et al. ICML 2018) are the standard deep-RL algorithms for continuous control.

Recsys use case: not the per-item recommendation surface. The relevant surfaces are things like notification-send-rate thresholding, ad-bid optimisation, and content-moderation threshold choice — any surface where the output is a continuous number rather than an item id.

### 4. Discrete Batch Constrained Q-learning (BCQ)

Fujimoto, Meger, Precup ICML 2019. The off-policy variant of DQN that explicitly handles the distribution shift between behaviour policy and target policy — crucial for applied RL where all training is on logged data.

Recsys use case: fitting an RL policy on a large production log without the stability pathologies of vanilla DQN. The standard choice when you already have logged data and cannot run an online agent.

## What ReAgent does beyond the algorithm

The algorithm paper (DQN, DDPG, SAC) is maybe 20 % of what makes an applied-RL deployment work. The other 80 % is the glue — and that is what ReAgent provides:

### Data layer

ReAgent consumes **MDPs-from-logs** — logged `(s_t, a_t, r_t, s_{t+1})` trajectories with propensities. The data pipeline is where the propensity-logging discipline from chapter 04 lives: without `π₀(a_t | s_t)` in the log, ReAgent cannot off-policy-train or off-policy-evaluate.

### Training layer

Standard PyTorch infrastructure with RL-specific additions: replay buffers, target networks, reward normalisation, learning-rate schedules tuned for off-policy stability. The Horizon paper (Gauci et al. 2018) describes the training-time choices and defaults that make deep-RL stable on logged data at scale.

### Evaluation layer — Counterfactual Policy Evaluation (CPE)

The ReAgent / Horizon framework includes **counterfactual policy evaluation** (CPE) — essentially the SNIPS / DR estimators from mod-107 chapter 08 packaged as RL-specific methods. For each candidate RL policy, CPE produces an estimate of its performance on historical data; the launch gate from mod-107 chapter 10 then filters candidates.

The paper also includes **Sequential DR** and other long-horizon off-policy estimators adapted for the trajectory shape of RL data. These are the RL-specific variants of mod-107's one-shot CB estimators.

### Serving layer

TorchScript export of policies for low-latency serving. Policy version tags on every decision for log-correlation. Canary deployment patterns matched to Decision Service's model from chapter 05.

The practical consequence: picking ReAgent means picking a **stack**, not just an algorithm. A team that only wants DQN can run it in raw PyTorch; a team that wants to run DQN *and* have the logging, OPE, launch-gate, and canary-rollout infrastructure already shaped around it picks ReAgent.

## The decision — supervised, bandit, slate-RL, full-RL?

This is the module's load-bearing question and the one chapter 09 operationalises for the organisation. Here is the engineering heuristic the decision comes down to:

### When supervised is enough

- Reward is near-immediate (user response within a session).
- Action space is a well-studied catalogue with slow turnover.
- Short-term metric (CTR, conversion) is the business objective.
- Position-bias and feedback-loop effects are either absent or already corrected (mod-107 chapters 05 – 07).
- OPE infrastructure is expensive to stand up or the team is early in its maturity.

Most recsys surfaces live here. Supervised-with-IPS-correction + mod-107's launch gate is *good enough*.

### When contextual bandit (chapter 04 – 05) wins

- Reward is near-immediate.
- You have cold-start pressure or need rapid policy iteration.
- You want OPE-grade propensities for free.
- The action is a single item (or `K` independently chosen items).

This is the sweet spot the module spent chapters 04 – 05 on. Decision Service + VW is the canonical stack.

### When slate-RL (chapter 06 – 07) wins

- Reward depends on the whole slate, not independent items.
- Reward horizon extends beyond the current impression (next-session return, repeat engagement).
- The team can fund per-item Q-learning (SlateQ) or policy-gradient (Top-K Off-Policy REINFORCE) infrastructure.

This is the second sweet spot — large video, feed, and discover surfaces at scale.

### When full-RL earns its exploration-regret cost

A full-RL deployment is justified only when **all** of the following hold:

- **Long-horizon reward is a dominant objective.** Not "we care about retention a little" — retention is the primary metric and short-term optimisation will hurt it. Think weeks-of-return rather than per-session engagement.
- **The state is observable enough to be useful.** If the agent's `s_t` is a crude approximation of true user state, long-horizon credit assignment is noise.
- **The surface has enough traffic to stabilise deep-RL training.** Deep-RL is sample-hungry; tens of millions of trajectories per day is a rough floor.
- **The organisation can fund the full operational stack.** CPE infrastructure, canary deployment, rollback paths, incident response for RL-specific failure modes (policy collapse, importance-weight explosion, exploration-regret overshoot).
- **Slate-RL has been shown insufficient.** Full-RL is a strictly larger-cost generalisation of slate-RL; the slate-RL baseline must be run first and must be shown to leave long-horizon value on the table before full-RL earns the investment.

Most recsys organisations find that chapters 06 – 07 cover the production need. Full-RL is genuinely warranted for surfaces where multi-step user state (notification cadence, long engagement sessions, cross-session content sequencing) is the whole game — and even there, a parametric DQN or BCQ with careful engineering is typically preferred over the deeper SAC / PPO recipes that dominate game-playing RL.

## Production notes from the Horizon paper

Gauci et al. 2018 (arXiv 1811.00260) describes Meta's then-production deployments of Horizon across three surfaces: **page administrator notifications**, **message delivery**, and **360-degree video streaming bitrate selection**. Three observations worth internalising:

- **The biggest wins were on surfaces with explicit long-horizon objectives.** Notifications (reducing fatigue over weeks) and streaming bitrate (minimising rebuffering over full-video duration) are the classic cases; per-item recommendation (which is a slate problem) was explicitly flagged as a case where supervised + rules was competitive.
- **Reward shaping drives the result.** The paper is explicit that most of the engineering time went into defining the reward function, not into tuning the algorithm. A well-shaped reward with vanilla DQN beat a poorly-shaped reward with a sophisticated agent every time.
- **Off-policy evaluation gated every launch.** No policy shipped without a CPE-passing scorecard; roughly half the candidates that passed online smoke-tests failed CPE and were killed before A/B. The gate is the operational analogue of mod-107 chapter 10's launch gate, applied to RL candidates.

<!-- needs-research: specific numeric improvements (watch time, rebuffering rate, notification open rate) are reported in the Horizon paper and in subsequent Meta engineering posts; cite exact numbers before using as a baseline in training materials. -->

## When to escalate to a dedicated applied-RL team

A level-40 Recommendation Systems Engineer can own supervised, CB, and slate-RL recipes end-to-end. Full-RL at production scale is typically a **cross-team** responsibility — the RL expertise, the simulator discipline, and the long-horizon evaluation machinery usually live in a dedicated applied-RL team that the recsys team integrates with. Chapter 09's exploration-exploitation standard names this handoff: for surfaces where full-RL is warranted, the recsys team owns the surface + the data + the launch criteria; the applied-RL team owns the algorithm + the training stack + the CPE.

## Implementation sketch

A parametric DQN loss with discrete BCQ-style action-constraint, similar in spirit to what ReAgent runs for recsys:

```python
def parametric_bcq_loss(s, a_logged, r, s_next, a_candidates_next,
                        beta_prob, q_net, q_target_net, bcq_threshold=0.3,
                        gamma=0.9):
    # Q-value of the logged action at state s
    q_sa = q_net(s, a_logged).squeeze(1)

    # Max Q-value over candidate actions at next state that satisfy
    # BCQ's behaviour-policy support constraint
    with torch.no_grad():
        q_s_next_all = q_target_net(s_next, a_candidates_next)   # (batch, |A|)
        mask = beta_prob >= bcq_threshold * beta_prob.max(dim=1, keepdim=True).values
        q_s_next_all = q_s_next_all.masked_fill(~mask, float('-inf'))
        q_s_next_max = q_s_next_all.max(dim=1).values

    target = r + gamma * q_s_next_max
    loss = F.smooth_l1_loss(q_sa, target)
    return loss
```

The BCQ mask constrains the next-state argmax to actions the behaviour policy would plausibly have chosen — the key stability trick that makes vanilla off-policy DQN work on logged data.

## Boundary — what this chapter does not cover

- **Policy-gradient method theory.** PPO, TRPO, SAC. The policy-gradient canon (Sutton & Barto 2nd ed. ch. 13) is the reference; applying it in recsys is usually through chapter 07's Top-K Off-Policy REINFORCE, not from scratch.
- **Model-based RL.** Learning a world model (Dreamer, MuZero) and planning over it. For recsys, world models are the user-behaviour simulators from RecSim (chapter 06); the model-based planning layer is less widespread and remains research-grade for most recsys applications.
- **Deep-RL stability-tuning folklore.** Target networks, reward normalisation, Huber losses, gradient clipping, double DQN, duelling networks. All real, all in ReAgent, all out of scope for this chapter's engineering-depth coverage.
- **Multi-agent RL.** For surfaces with multiple competing optimisers (e.g., different recommendation modules sharing a user's attention), the multi-agent setting is a research area orthogonal to this module.

## Summary

- **ReAgent / Horizon** (Gauci et al. 2018; open-source at Meta) is the reference applied-RL platform. It packages four algorithm families — discrete DQN, parametric DQN, DDPG / SAC, BCQ — with the operational glue (logged data, off-policy counterfactual policy evaluation, serving, canary deployment) that production RL needs.
- Applied RL's taxes relative to a contextual bandit: off-policy learning on logged data, partial observability, reward shaping as a product decision, delayed and sparse rewards. Each of these is a degree of freedom to tune and a way the pipeline can fail.
- The engineer's decision rule: full-RL is warranted only when long-horizon reward dominates, user state is observable enough to be useful, the surface has enough traffic for sample-hungry deep-RL, and slate-RL has been shown insufficient. Most recsys surfaces stop at slate-RL or earlier.
- When full-RL is warranted, it is usually a cross-team deployment — recsys owns the surface and the launch criteria; a dedicated applied-RL team owns the algorithm, the training stack, and the CPE infrastructure.

Chapter 09 composes the module into an **organisation-wide exploration-exploitation standard** — which surfaces run supervised, bandit, slate-RL, or full-RL; how exploration regret is budgeted; how the standard integrates with mod-110's A/B and CUPED discipline.
