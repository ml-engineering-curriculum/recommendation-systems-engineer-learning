# exercise-04: SlateQ Slate-RL on a Recsys Simulator

**Estimated effort:** 3 hours

## Objective

Implement and run the SlateQ algorithm (chapter 06) on a recsys slate simulator. Fit a per-item Q function `Q̄(s, i)` jointly with a conditional-logit choice model `v(s, i)`; use the SlateQ decomposition to pick slates greedily; compare long-horizon engagement against (a) a myopic top-K CTR baseline and (b) a per-item contextual bandit baseline. The output is a working SlateQ implementation and a report showing where the slate-RL objective pays off and where it doesn't.

This is the exercise that makes chapter 06's "the decomposition is tractability-buying, not truth-telling" concrete — you will see the single-consumption and reward-transitions-depend-on-selection assumptions pass or fail on different simulator configurations.

## Prerequisites

- Chapter 06 of this module.
- Exercise 01 (regret-curve discipline) and exercise 02 (VW CB for the baseline).
- Python 3.10+, `numpy`, `torch >= 2.0`, `matplotlib`. CPU-only is fine; the simulator is small.
- RecSim-NG (https://github.com/google-research/recsim_ng) — recommended but not strictly required; a from-scratch slate simulator is acceptable if RecSim-NG is painful to install on your platform. The exercise acceptance criteria reference the from-scratch option.

## Problem statement

Build a slate-recsys simulator with observable user state, a consumption model, and a reward model. Implement SlateQ end-to-end: per-item Q-learning, conditional-logit choice model, greedy slate selection. Compare against two baselines. Vary simulator configurations to probe the SlateQ decomposition's sensitivity to its two assumptions (single-consumption, reward-and-transitions-depend-on-selection).

## Requirements

### Part A — the simulator

Build `slate_sim.py` with the following structure. Use configurable parameters so later parts can probe sensitivity.

User state:
```
s_t = (interest_vector ∈ R^{d_interest}, session_fatigue ∈ [0, 1])
```

Catalogue:
```
I items, each with feature vector x_i ∈ R^{d_item}
Each item has a latent "topic" t_i ∈ {1, ..., T_topics}
```

Per-slate dynamics (round `t`):

1. User sees slate `A_t` of `K` items.
2. User's "attraction" to item `i ∈ A_t` is `v(s, i) = <interest, x_i> + topic_affinity(s, t_i) − fatigue_penalty(s)`.
3. Consumption is sampled from a **conditional logit** over `{A_t ∪ ∅}` with scores `v(s, i)` and `v(s, ∅) = 0`.
4. If item `i` is consumed, user receives immediate reward `r(s, i) = <interest, x_i>`; interest shifts by `η · x_i` toward the consumed item's topic; fatigue decreases slightly.
5. If nothing is consumed, user receives reward 0 and fatigue increases.
6. Return `s_{t+1}` and `r_t`.

Session: 20 rounds then reset.

The simulator has three configurable "modes" that exercise SlateQ's assumptions:

- **SlateQ-friendly**: standard single-consumption conditional-logit (as above). Both (SC) and (RTDS) hold cleanly.
- **Multi-click**: users may consume up to 3 items per slate (iid Bernoullis on each item's attraction-logit). (SC) fails.
- **Slate-aware reward**: reward depends on the whole slate composition (e.g., diversity bonus on top of per-item reward). (RTDS) fails.

### Part B — the SlateQ agent

Build `slateq.py`:

```
class SlateQAgent:
    def __init__(self, d_state, d_item, K, |I|, hidden=128, gamma=0.9)
    def pick_slate(s, candidate_idx) -> slate_idx[K]
    def update(batch_of_transitions) -> loss
```

Components:

- **Shared encoder** `φ(s) ∈ R^{hidden}` — a small MLP over state.
- **Per-item Q head** `Q̄(s, i) = <φ(s), ψ(x_i)>` where `ψ` is a small item encoder.
- **Choice-model head** `v(s, i)` — same input, separate output. Trained jointly from observed consumption with cross-entropy on the conditional-logit distribution.
- **Greedy slate selection**: `pick_slate` implements the chapter-06 sketch — greedy top-K maximising `Σ P(i | A, s) · Q̄(s, i)` under the choice-model distribution.

Training loop:

- **Choice-model loss** — MLE on the conditional logit from observed per-round consumption data.
- **Per-item Q-learning loss** — one-step Bellman:
  ```
  Q̄(s, i) ← r + γ · max_{A'} Σ_{j ∈ A'} P(j | A', s') · Q̄(s', j)
  ```
  The target uses the current SlateQ slate-selection logic recursively (one inner slate optimisation per training sample).

### Part C — baselines

Build two baselines for comparison:

1. **Myopic top-K CTR** — predicts immediate reward `r̂(s, i)` with a supervised regressor on `(s, i, r)` rows, picks top-K per round.
2. **Per-item contextual bandit** — reuses VW `--cb_explore_adf` from exercise 02, served per slot (K independent bandit calls per slate).

Both baselines are myopic — no long-horizon reward modelling.

### Part D — three experiments

**Experiment 1 — SlateQ-friendly mode.** Train SlateQ and both baselines for 50 000 rounds. Compare: cumulative reward per round, average session total reward, 90-day user-retention proxy (sessions-with-at-least-one-consumption / total sessions). Expected: SlateQ wins on long-horizon metrics (session reward, retention) while matching baselines on immediate CTR.

**Experiment 2 — Multi-click mode.** Same comparison. Expected: SlateQ's advantage degrades; the (SC) assumption failure makes SlateQ's choice-model estimates systematically wrong. Name the degradation.

**Experiment 3 — Slate-aware reward mode.** Same comparison. Expected: SlateQ's advantage degrades differently; the per-item Q estimates miss the diversity component of the reward. A hybrid ("SlateQ + diversity re-rank") stretch goal in the next section is the production fix.

### Part E — deliverables

Place all files under `lessons/mod-108-bandits-rl-and-exploration/exercises/exercise-04/your-work/`:

1. `slate_sim.py` — the simulator with all three modes.
2. `slateq.py` — SlateQ agent + choice model.
3. `baselines.py` — myopic CTR and per-item CB.
4. `experiment.py` — the three experiments.
5. `results.md` — three plots (one per experiment), a comparison table, and 4 – 8 sentences on how SlateQ's assumptions degraded gracefully (or didn't) in experiments 2 and 3.

The comparison table should have rows for `SlateQ`, `Myopic top-K`, `Per-item CB`, and columns for immediate CTR, session reward, retention proxy — one block per experiment.

## Starter guidance

- **Initialise from supervised.** SlateQ is easier to train stable-ly if you first fit the choice-model head on random-policy data for 10 000 rounds, then turn on Q-learning. Cold-starting both heads simultaneously from random weights gives a slow, noisy initial phase.
- **Scale `γ` carefully.** `γ = 0.9` is the chapter-06 default; `γ = 0` turns SlateQ into myopic top-K and is a useful sanity check (it should match the myopic baseline exactly). `γ = 0.99` is where the interesting slate-RL dynamics live but training is slower.
- **The choice-model vs. Q-head separation matters.** They share `φ(s)` but have separate heads; backprop them with separate losses. If you tie them, the model collapses to a single score that is neither a good choice score nor a good Q value.
- **The greedy slate optimisation is `O(K · |pool|)`.** For `|pool| = 100, K = 5` that is `500` ops per round — negligible. You do not need the LP-based exact optimisation for this exercise.
- **Metrics are session-level, not round-level.** Immediate CTR is per-round; session reward and retention are session-level — compute them over whole sessions and average across sessions.

## Acceptance criteria

- All five deliverables present.
- SlateQ trains without pathological divergence (loss remains bounded; Q values don't explode). Sanity check: at `γ = 0`, SlateQ's choices should match the myopic baseline within rounding.
- **Experiment 1**: SlateQ's session-reward is strictly higher than both baselines' (by at least 5 %), with comparable or slightly higher immediate CTR.
- **Experiment 2**: SlateQ's advantage over the baselines on session reward **shrinks** compared to Experiment 1 (name the shrinkage).
- **Experiment 3**: SlateQ's advantage on session reward **also shrinks** compared to Experiment 1, and the degradation mode is visibly different from Experiment 2's (name it).
- `results.md` names which simulator configurations most and least favour SlateQ, and ties the observation to the (SC) and (RTDS) assumptions.

## Stretch goals

- Add a **multi-click SlateQ variant** that explicitly models each item's independent click probability rather than a conditional-logit choice. Compare against the standard SlateQ on Experiment 2.
- Add a **slate-aware reward term** to SlateQ by augmenting `Q̄(s, i)` with a diversity bonus based on the chosen slate's intra-slate similarity. Compare to the base SlateQ on Experiment 3.
- Add a **BCQ-style constraint** (chapter 08's trick): restrict the Q-learning target's inner max to actions the behaviour policy would have assigned non-trivial probability to. Train on a biased-logging-policy variant of the simulator and compare.
- Swap the choice-model from conditional logit to **Plackett-Luce** (over ordered choices). Does the training stability change? Does the slate quality change?
- Run RecSim-NG's **InterestEvolution** environment end-to-end; this is the simulator the SlateQ paper used. Reproduce (approximately) the paper's long-horizon engagement gain against a myopic baseline.
