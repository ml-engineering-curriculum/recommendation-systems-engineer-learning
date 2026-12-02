# LinUCB and the Contextual Bandit

## Motivation

The multi-armed bandit assumes rewards depend only on the arm. For recsys that assumption is wrong on arrival: click probability on an item depends on *who* the user is, *when* the request arrived, *where* it came from. A user who loves cooking videos should see different top-K choices than a user who loves sports highlights; a bandit that ignores the user and learns a single reward distribution per item will spend most of its exploration regret relearning what the context should have told it on round one.

The **contextual bandit** adds a feature vector `x_t` per round. The algorithm's job is now to learn `r_t ≈ f(x_t, a)` for each arm `a`, and to explore arms whose `f(x_t, a)` is still uncertain *in the current context*. This chapter builds the first production-scale contextual bandit — **LinUCB** (Li, Chu, Langford, Schapire, WWW 2010) — and its two main variants (disjoint and hybrid). It is the algorithm that ran on the Yahoo! Front Page Today Module and the canonical reference implementation every production team starts from.

## The contextual-bandit contract

The per-round protocol:

```
Round t:
    Observe context x_t ∈ R^d                      # user + request features
    For each arm a ∈ {1, ..., K_t}:                # K_t may vary (candidate pool)
        Receive per-arm feature vector x_{t,a}     # may include item features
    Pick an arm a_t
    Observe r_t = r(x_t, a_t) + noise
Goal: minimise regret vs. a policy that knows r exactly
```

Two features of this contract matter:

- **The per-arm feature vector `x_{t,a}` lets the context mix in item features.** Disjoint LinUCB uses only `x_{t,a}` (per-arm parameters, no shared cross-arm structure); hybrid LinUCB splits into `(z_{t,a}, x_{t,a})` where `z_{t,a}` is a shared-across-arms feature vector and `x_{t,a}` is arm-specific. Hybrid is what recsys usually runs because user × item interactions share user-side structure across all candidate items.

- **The candidate pool `K_t` can change every round.** New items appear, old items vanish; the algorithm has to handle a growing / shrinking arm set. LinUCB handles this naturally — each arm's parameters are stored per-arm and new arms are initialised from a prior.

A supervised ranker's contract is "predict the reward of each arm, sort, return top-K". LinUCB's contract is "predict the reward of each arm *and* a confidence bound; pick the one with the highest **upper** bound". The confidence bound is where the exploration comes from.

## The linear reward assumption

LinUCB assumes:

```
r(x, a) = x_a^T · θ_a + noise                        # disjoint variant
r(x, a) = z_a^T · β + x_a^T · θ_a + noise            # hybrid variant
```

That is, the expected reward is **linear in features**. The assumption is restrictive — real reward surfaces are nonlinear — but it buys two things:

1. **Closed-form ridge regression.** Given observations `{(x_i, r_i)}` for arm `a`, the ridge-regression estimate of `θ_a` is `(X^T X + λI)^{−1} X^T r`, computable in `O(d²)` per update. No gradient descent, no hyperparameter tuning beyond `λ`.
2. **Closed-form confidence bounds.** The uncertainty in `θ_a` is captured by the inverse covariance matrix `A_a^{−1} = (X^T X + λI)^{−1}`; the predicted reward for a new context has a standard-error term `sqrt(x^T A_a^{−1} x)` that falls as the algorithm sees more data in directions of `x`.

These two buy you a UCB-style algorithm whose *bonus term is context-aware*. A new item in an unusual direction of user feature space gets a big bonus; the same new item in a direction the algorithm has already seen a thousand times gets no bonus. This is exactly the shape a recsys exploration policy wants.

## Disjoint LinUCB

### Algorithm

Li, Chu, Langford, Schapire, WWW 2010 §3.1:

```
Initialise: A_a = I_d (d × d identity),  b_a = 0_d   for each arm a
For t = 1, 2, ...:
    Observe x_t and candidate pool
    For each arm a:
        θ̂_a = A_a^{-1} · b_a
        p_{t,a} = θ̂_a^T · x_{t,a} + α · sqrt(x_{t,a}^T · A_a^{-1} · x_{t,a})
    Pick a_t = argmax_a p_{t,a}
    Observe r_t
    Update:
        A_{a_t}  += x_{t,a_t} · x_{t,a_t}^T
        b_{a_t}  += r_t · x_{t,a_t}
```

The hyperparameter `α` controls exploration. Li et al. derive `α = 1 + sqrt(log(2/δ) / 2)` for a `1 − δ` confidence level; typical production values are `α ∈ [0.5, 2.0]`. Large α → more exploration, more regret per round, faster learning; small α → less exploration, lower immediate regret, slower convergence.

### Per-arm state and memory

`A_a ∈ R^{d×d}` and `b_a ∈ R^d` per arm; total memory `O(K · d²)`. For `d = 100` features and `K = 10 000` items, that's `10^10 / 2 ≈ 5 GB` just for the covariance matrices. Production LinUCB keeps `A_a` in a key-value store, materialises `A_a^{−1}` lazily, and uses the Sherman-Morrison identity to update `A_a^{−1}` in `O(d²)` per round without re-inverting.

### What disjoint LinUCB cannot do

A new arm (item added to the catalogue mid-campaign) has `A_a = I, b_a = 0`. Its `θ̂_a = 0`, its UCB bonus is `α · sqrt(x^T x)`. That is a reasonable cold-start — the bonus will force some exploration — but the algorithm has no way to **transfer** anything it learned from the thousands of other arms to the new one. Every new item relearns from scratch what the first item already taught the system.

Hybrid LinUCB fixes this.

## Hybrid LinUCB

### Algorithm

The key change is to split per-arm features into two blocks:

```
r(x, a) = z_{t,a}^T · β + x_{t,a}^T · θ_a + noise
```

`β ∈ R^{d_z}` is a **shared** coefficient across all arms — it captures cross-arm structure (e.g., "this user loves video, so every video-shaped item gets a +0.3 reward boost regardless of the specific video"). `θ_a ∈ R^{d_x}` is arm-specific — the within-arm variation.

Li et al. WWW 2010 §3.2 gives the full update formula; the shape is unchanged (ridge-regression closed form, UCB bonus from the inverse covariance), with the additional bookkeeping that the shared-coefficient covariance aggregates across arms.

### Why hybrid matters for recsys

For a recsys feature set shaped like `[user_features × item_category_features]` plus `item_specific_features`, hybrid LinUCB lets a cold-started item inherit `β` immediately. A new cooking video gets the "this user loves cooking" boost from `β` on round one; it only has to learn its own `θ_a` from its own impressions. Cold-start regret falls by roughly a factor of `d_z / (d_z + d_x)`.

### The scaling trade-off

Hybrid is more expensive per update — `O((d_z + d_x)^2)` per round instead of `O(d_x^2)` for disjoint — but the shared coefficients mean the per-arm covariance matrices `A_a` can be smaller (lower `d_x`), so for large `K` hybrid often wins on total memory as well as regret.

## What LinUCB can and cannot handle

### Where it shines

- **New-item cold-start.** Hybrid LinUCB's shared coefficients transfer immediately.
- **Fast turnover surfaces.** The `O(d²)` per-round update keeps up with real-time traffic.
- **Logged propensities.** LinUCB is deterministic conditional on history; but you can derive explicit propensities from a softmax-of-UCB-scores overlay (or just inject stochasticity with ε-greedy on top), and the resulting log is OPE-grade.
- **Legibility.** Every decision has an explicit decomposition into "the model thinks this item is worth 0.3 clicks and the exploration bonus adds 0.1". Debuggable in a way deep contextual bandits are not.

### Where it breaks

- **Nonlinear reward surfaces.** Linear is often wrong. User-item interactions from mod-105's DLRM pattern are high-order; LinUCB can approximate them only through feature engineering.
- **Very high-dimensional features.** `d > 1000` makes `O(d²)` matrix operations expensive per round; `O(d³)` matrix inversions become infeasible. Chapter 04's regression-reduction via VW handles this cleanly.
- **Non-stationary rewards.** No forgetting mechanism; `A_a` grows monotonically. Sliding-window LinUCB or discounted LinUCB variants exist but are less well-studied.
- **Combinatorial action spaces (slates).** LinUCB picks one arm; slate-RL (chapter 06) handles sets.

## Implementation sketch

Minimal disjoint LinUCB (production code would add Sherman-Morrison incremental inversion, warm-start priors, and arm-state persistence):

```python
import numpy as np

class LinUCBDisjoint:
    def __init__(self, n_arms, d, alpha=1.0, lam=1.0):
        self.alpha = alpha
        self.A = np.array([lam * np.eye(d) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, d))

    def choose(self, contexts):
        # contexts: (n_arms, d) per-arm feature vectors for this round
        ucbs = np.zeros(len(contexts))
        for a, x in enumerate(contexts):
            A_inv = np.linalg.inv(self.A[a])
            theta_hat = A_inv @ self.b[a]
            mean = theta_hat @ x
            bonus = self.alpha * np.sqrt(x @ A_inv @ x)
            ucbs[a] = mean + bonus
        return int(np.argmax(ucbs)), ucbs

    def update(self, arm, context, reward):
        x = context
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
```

The production version this sketch omits:

- **Sherman-Morrison update** for `A^{-1}`: `A^{-1} − (A^{-1} x x^T A^{-1}) / (1 + x^T A^{-1} x)`. Turns the per-round cost from `O(d^3)` matrix inversion into `O(d^2)` rank-one update.
- **Warm-starting `A_a`** from a global prior for cold-started arms.
- **Batched updates** for log-and-replay workflows: pretend the algorithm chose each arm exactly as the logged policy did, and re-fit from the log.
- **Propensity reconstruction.** For OPE downstream, the logging policy's propensity is needed. Disjoint LinUCB is deterministic; the production fix is either (a) add a Bayesian variant (sample `θ_a` from its posterior each round — that is linear Thompson sampling, Agrawal & Goyal ICML 2013), or (b) overlay with ε-greedy and log `ε / K + (1 − ε) · 1{a = argmax}` as the propensity.

Exercise 01 includes LinUCB (disjoint variant) on a contextual-bandit simulator.

## The Yahoo! Front Page Today Module case study

Li et al. WWW 2010 ran LinUCB on the Yahoo! Front Page Today Module, the news-article recommendation surface that was Yahoo!'s most-visited page at the time. The paper reports:

- **Setup.** User features + article features (30 – 50 dims each after dimensionality reduction). Hybrid LinUCB with `α` tuned on a held-out set. Replay-evaluated against a logged uniformly-random policy (which, because of the uniform logging, admits unbiased replay — see chapter 04).
- **Result.** Hybrid LinUCB beat disjoint LinUCB, UCB1, and ε-greedy on cumulative CTR; LinUCB with `α = 0.3` was the best configuration on their data. The paper gives the exact numbers; the point for this module is that the hybrid variant's cold-start advantage was observable on a real surface, not just a simulator.

The paper's **replay evaluation methodology** is the second reason it is a landmark. Because the production logging policy was uniformly random (fixed-arm exposure), every logged observation is a valid counterfactual observation for any candidate policy. Chapter 04 generalises this to non-uniform logging policies via importance weighting; LinUCB is the algorithm, and replay is how you evaluate it.

## Boundary — what this chapter does not cover

- **Linear Thompson sampling** (Agrawal, Goyal ICML 2013) — the Bayesian analogue of LinUCB that samples `θ_a ~ N(θ̂_a, σ² A_a^{−1})` and plays the argmax of `θ_a^T x`. Natural propensity logging (sampled θ → explicit per-arm probabilities via Monte Carlo); typically beats LinUCB empirically for the same reason Thompson beats UCB on the MAB.
- **Gaussian process bandits / kernel bandits** (Srinivas et al. ICML 2010 GP-UCB) — generalise LinUCB to nonlinear reward surfaces. Theoretically clean, computationally expensive; usually the wrong production choice.
- **Regression-based reductions** — the VW line (chapter 04) sidesteps the linearity assumption by treating contextual-bandit learning as a sequence of cost-sensitive classification problems. This is the production direction.
- **Combinatorial / slate LinUCB variants** — they exist (C²UCB, Qin et al. 2014) but are less widely deployed than the slate-RL algorithms in chapters 06 – 07.

## Summary

- The contextual bandit adds per-round feature vectors and per-arm feature vectors to the MAB; the algorithm must learn how `r` depends on `(x, a)` rather than just on `a`.
- **LinUCB** (Li et al. WWW 2010) assumes a linear reward model, fits ridge regression per arm (disjoint) or shared-plus-arm-specific (hybrid), and plays the arm with the highest UCB (`mean + α · confidence`). Closed-form, debuggable, deployed at Yahoo!, Microsoft, elsewhere.
- **Hybrid LinUCB** solves cold-start by sharing a coefficient block `β` across arms — a new item inherits the shared coefficients on round one and only learns its own residual `θ_a` from its impressions.
- LinUCB's linearity assumption is restrictive; chapter 04 moves to Vowpal Wabbit's regression-reduction framework which uses any supervised learner inside the CB loop.
- LinUCB is deterministic conditional on history; production propensity logging requires an overlay (ε-greedy or linear Thompson sampling) to produce OPE-grade propensity records.

Chapter 04 moves from a specific algorithm to a production library — Vowpal Wabbit — and shows the propensity-logging and counterfactual-replay discipline that makes any contextual bandit actually operable in production.
