# Slate-RL with SlateQ

## Motivation

Chapters 02 – 05 built bandits and contextual bandits that pick one action per round. Most recsys surfaces don't work that way. A feed shows 20 items at once; a search page shows 10 results; a carousel shows 6 thumbnails. The user's experience is of the **slate** — the whole set — not of any single item in it. Reward attributions follow the slate shape too: a user who clicks item 3 of a 10-item slate was presented with the other 9 items simultaneously, and the "no click" signal on each of them is conditional on the presence of item 3.

The obvious generalisation of contextual bandits to slates — treat each slate of `K` items as a single action in an action space of size `|I| choose K` — is computationally impossible. For a candidate pool of 1 000 items and a slate of 10, there are `10^23` possible slates; no exploration algorithm can fit per-slate statistics. The production problem is to decompose the slate into per-item decisions in a way that keeps the computational cost linear in `K · |I|` while preserving most of the slate-level reward structure.

**SlateQ** (Ie, Jain, Narvekar, Agarwal, Wu, Chen, Boutilier, IJCAI 2019) is Google's answer, deployed on YouTube's recommendation surface. The key insight is a conditional-independence decomposition that reduces slate-Q-learning to per-item Q-learning plus a small number of slate-level corrections. This chapter builds that decomposition at engineer depth, names the two assumptions it rests on, and shows the production recipe.

## Why the slate structure matters

A single-item contextual bandit treats the slate items as independent — it picks each of `K` items by scoring them independently and taking the top-K. That approach misses three things:

### 1. Reward complementarity / substitution

Showing two very similar items in a slate often earns less combined reward than showing them in different slates: once the user has decided they like one, the second is redundant. A pure top-K ranker picks the K highest-scored items regardless of similarity, so it produces redundant slates when the top K happen to be similar.

### 2. Position-conditional reward

The reward on slate position 1 is not the same reward distribution as slate position K — a top-K ranker optimising a single score does not know where in the slate the item will end up, and the user's click probability depends heavily on that. mod-107 chapter 05's position-bias story is this problem seen from the training side; slate-RL is this problem seen from the decision side.

### 3. Attention budget

A user has limited attention to spend on a slate. If positions 1 – 3 are compelling, position 4's click probability is *lower* (attention spent) or *higher* (session momentum) depending on the surface. Modelling this is a slate-level reward function, not a per-item one.

SlateQ addresses all three through its decomposition — not because the decomposition is exact, but because it is tractable and good enough to ship.

## The SlateQ decomposition

### Setup

The slate-RL problem at round `t`:

```
State:   s_t                        # user features + session context
Slate:   A_t = {a_1, ..., a_K}      # K items selected from candidate pool I
Reward:  r_t = R(s_t, A_t)          # a function of the whole slate
Next state: s_{t+1} ~ P(· | s_t, A_t)   # user's response may change state
```

The Q-function for slate-RL would be `Q(s, A)` — expected discounted cumulative reward starting from state `s` and choosing slate `A`. There are `|I| choose K` slates, so `Q(s, A)` is impossible to tabulate or regress against.

### The two conditional-independence assumptions

SlateQ assumes two properties about user behaviour:

**(SC) Single Consumption** — the user consumes at most one item from the slate per round. Formally:

```
P(consume item i | A, s)  ≥ 0,   for i ∈ A
Σ_{i ∈ A} P(consume item i | A, s) + P(consume nothing | A, s) = 1
```

**(RTDS) Reward / Transition Depend on Selection** — the per-slate reward and next-state transition depend only on which item was consumed, not on the full slate composition:

```
R(s, A) = Σ_{i ∈ A} P(consume i | A, s) · r(s, i)   + P(consume nothing) · 0
P(s' | s, A) = Σ_{i ∈ A} P(consume i | A, s) · P(s' | s, i)
             + P(consume nothing | A, s) · P(s' | s, consume-nothing)
```

The two assumptions together are **tractability-buying**, not **truth-telling**. They are approximately true on feed surfaces and video surfaces (YouTube, TikTok) where users predominantly click one video per impression; they are approximately false on surfaces where users click multiple items simultaneously (search results, e-commerce grids where users open multiple product pages).

### The decomposition

Under (SC) and (RTDS), the slate Q-function decomposes exactly:

```
Q(s, A) = Σ_{i ∈ A}  P(consume i | A, s) · [ r(s, i) + γ · V(s'(s, i)) ]
       = Σ_{i ∈ A}  P(consume i | A, s) · Q̄(s, i)
```

where `Q̄(s, i)` is the **per-item Q value** — the discounted cumulative reward of the state-action-transition `(s, i, s'(s, i))` *for a single item*. Per-item Q is tractable: there are `|I|` items, not `|I| choose K` slates, and standard Q-learning can regress `Q̄(s, i)` from CTR + value-estimate data.

The slate-decision problem is then:

```
A* = argmax_{A : |A| = K} Σ_{i ∈ A} P(consume i | A, s) · Q̄(s, i)
```

### The choice model

`P(consume i | A, s)` — the probability of consuming item `i` given the slate is `A` — is a **choice model**. SlateQ's standard choice is a **conditional logit** model inspired by McFadden's discrete choice (McFadden 1974):

```
P(consume i | A, s) = exp(v(s, i)) / (exp(v(s, ∅)) + Σ_{j ∈ A} exp(v(s, j)))
```

where `v(s, i)` is an item-attractiveness score (learnable from click data; `v(s, ∅)` is the attractiveness of "nothing"). The choice-model parameters are learned separately from `Q̄`.

Under the conditional logit, the slate-selection problem `A* = argmax_{A} Σ_i P(i | A) · Q̄(s, i)` reduces to a **fractional-knapsack-like problem** that can be solved either exactly (by linear programming) or approximately by greedy selection. SlateQ's paper gives both variants; greedy is what the production implementation uses.

## The algorithm, end-to-end

```
Per round t:
    Observe state s_t
    For each item i in candidate pool: compute Q̄(s_t, i)
    For each item i in candidate pool: compute v(s_t, i)
    Solve (approximately) A_t = argmax_{A} Σ_i P(i | A, s_t) · Q̄(s_t, i)
    Serve A_t; observe which item (if any) consumed and reward r_t
    Observe s_{t+1}
    Update Q̄ and v from the log

Learning:
    Per-item Q-regression:    Q̄(s, i) ← r + γ · max_A' Σ_{j ∈ A'} P(j | A', s') · Q̄(s', j)
    Choice-model update:     maximum likelihood of the conditional logit on observed consumption data
```

The per-item Q-regression uses a slate-aware bootstrap — the target value `max_A' Σ_j P(j|A',s') · Q̄(s',j)` is the SlateQ-optimal continuation value, so `Q̄` learns to reflect long-horizon reward under SlateQ serving.

### Compute cost

Per round:

- `|I|` per-item Q-evaluations — `O(|I|)` with a shared encoder.
- Choice-model evaluations — `O(|I|)`.
- Greedy slate optimisation — `O(K · |I|)` (K greedy picks over the pool).

For `|I| = 10 000` and `K = 20`, that's `~200 000` ops plus the shared-encoder forward pass — real-time-feasible on a single GPU.

## What SlateQ gives you, and what it doesn't

### Gives

- **Slate-level optimisation at near-linear cost.** The combinatorial-action-space problem collapses to Q-learning + a cheap top-K pick.
- **Reward-complementarity awareness.** The choice model's denominator — the slate's competing items — penalises picking two very similar items; the slate-level objective drops when similar items split the per-item probabilities.
- **A clean on-policy / off-policy boundary.** `Q̄` can be fit from either on-policy data (SARSA-style) or off-policy data (DQN-style); the slate-level objective is the same.

### Doesn't

- **Multi-click sessions.** The (SC) assumption fails if users commonly click multiple items. Workarounds exist (Jiang, Krishnamurthy, Agarwal NeurIPS 2019; Ie et al. extensions) but are more delicate.
- **Position bias within the slate.** SlateQ assumes `P(consume i | A)` is position-independent — the choice depends only on which items are in the slate, not on where in the slate they are. mod-107 chapter 05's position-bias correction is a parallel concern that has to be composed in.
- **Content diversity constraints.** SlateQ's objective is pure expected reward; diversity has to be injected either as a reward shaping term or as a post-hoc rerank layer.
- **Long attention sessions.** If reward propagates across many rounds (user returns tomorrow because of today's slate), the discount factor `γ` carries the weight — but the (RTDS) assumption that per-slate transitions depend only on consumption is a strong simplification.

## Production notes from the YouTube deployment

The Ie et al. IJCAI 2019 paper reports SlateQ's YouTube deployment at (what was then) the largest scale reported for a production slate-RL system. Three details from the paper worth internalising:

- **Simulator-first.** The authors validated SlateQ extensively in **RecSim** (Ie, Hsu, Mladenov, Jain, Narvekar, Wang, Wu, Boutilier, 2019; open-sourced by Google), a configurable recsys simulator that lets you parameterise user models, catalogue sizes, and reward shapes. RecSim is where all the regret vs. engagement comparisons in the paper happen; production launch came after.
- **Discount factor is a product decision.** `γ ∈ [0.0, 1.0]` controls how much future reward the ranker trades for current. YouTube's deployment chose `γ > 0` large enough to reward "long-session-building" video sequences, but small enough that the system does not sacrifice short-session CTR for speculative future value. Choosing `γ` is where product strategy meets algorithm design; it is not an ML hyperparameter.
- **Comparison to myopic ranker.** Against a pointwise CTR ranker, SlateQ showed statistically significant gains on long-horizon engagement metrics (user returns, session length) with neutral-to-slight-positive short-term CTR. This is the "earns its exploration cost" pattern — the slate-RL objective trades a small amount of short-term optimality for a larger amount of long-horizon value. Chapter 09 wires this into the exploration standard.

## When to reach for SlateQ vs. a simpler slate algorithm

Decision matrix, roughly:

| Situation | Recommended approach |
|---|---|
| Short-horizon reward; slate independence approximately holds; slate size ≤ 10 | Top-K CB from chapter 04, no slate-RL. |
| Long-horizon reward; user state is observable; single-consumption assumption holds | **SlateQ** — this chapter's recipe. |
| Long-horizon reward; want to avoid the (SC) assumption | **Top-K Off-Policy REINFORCE** — chapter 07. |
| Combinatorial constraints (diversity caps, group constraints) | SlateQ + constrained slate optimisation, or MMR-style post-processing. |
| Small `K`, slate rewards non-decomposable | Brute-force slate-Q over all slates, if `|I| choose K` is tractable. |

The next chapter covers the Top-K Off-Policy REINFORCE recipe, which is the sibling production recipe to SlateQ and often wins on surfaces where the single-consumption assumption is weak.

## Implementation sketch

Minimal SlateQ-style slate optimisation given per-item `Q̄` and `v` scores:

```python
import numpy as np

def choice_prob(scores, slate_idx, no_choose_score=0.0):
    """Conditional logit P(i | A) for each i in slate."""
    exp = np.exp(scores[slate_idx])
    denom = np.exp(no_choose_score) + exp.sum()
    return exp / denom

def greedy_slate(q_bar, v, K, candidate_idx):
    """Greedy slate selection maximising Σ P(i | A) · Q̄(i)."""
    chosen = []
    remaining = list(candidate_idx)
    for _ in range(K):
        best_item, best_gain = None, -np.inf
        for cand in remaining:
            trial = chosen + [cand]
            probs = choice_prob(v, trial)
            trial_value = (probs * q_bar[trial]).sum()
            if trial_value > best_gain:
                best_item, best_gain = cand, trial_value
        chosen.append(best_item)
        remaining.remove(best_item)
    return chosen
```

The greedy is `O(K · |candidates|)`; the exact LP-based slate optimisation is only worth running when the greedy's suboptimality matters (usually it doesn't).

Exercise 04 builds the full SlateQ loop on top of RecSim-NG or a from-scratch simulator and compares long-horizon engagement vs. a top-K CB baseline.

## Boundary — what this chapter does not cover

- **The choice-model learning problem.** SlateQ's conditional-logit `v(s, i)` is fit from consumption data; its own training involves negative sampling and all the usual recsys-training considerations. mod-105's deep-ranking chapter is the host for that machinery.
- **RL stability at scale.** Deep Q-networks can be unstable; target networks, replay buffers, and double-DQN tricks apply here as they do in all deep RL. Chapter 08's ReAgent / Horizon framework packages these.
- **Policy-gradient-based slate-RL.** Chapter 07's Top-K Off-Policy REINFORCE is the policy-gradient sibling of SlateQ's value-based approach.
- **Simulator calibration.** RecSim's parameters have to be grounded in production user behaviour; miscalibrated simulators produce misleading comparisons. Chapter 09 and mod-110 touch on this.

## Summary

- Slate problems in recsys have a combinatorial action space (`|I| choose K` possible slates) that makes direct Q-learning infeasible.
- **SlateQ** (Ie et al. IJCAI 2019) decomposes the slate Q-function under two assumptions — **(SC)** single-consumption per slate, and **(RTDS)** reward-and-transitions-depend-only-on-selection — into per-item Q-learning plus a conditional-logit choice model over the slate.
- Under SlateQ, the slate-optimisation problem is a near-linear-cost greedy top-K pick weighted by the choice-model denominator; the slate-level objective naturally penalises redundant slates.
- Deployed at scale on YouTube; the paper shows long-horizon engagement gains at neutral short-term CTR vs. a myopic CTR ranker. RecSim is the open-source simulator the paper uses for validation and the exercises build on.
- SlateQ's two assumptions are the main limitation; chapter 07's Top-K Off-Policy REINFORCE is the policy-gradient alternative that relaxes them.

Chapter 07 builds the Top-K Off-Policy REINFORCE recipe — Chen et al. WSDM 2019 — which drives YouTube's policy-gradient slate recommender and formalises the top-K correction term that makes off-policy slate learning stable.
