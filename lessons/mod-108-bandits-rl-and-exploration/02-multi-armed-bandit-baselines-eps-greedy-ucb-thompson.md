# Multi-Armed Bandit Baselines — ε-Greedy, UCB, Thompson

## Motivation

The multi-armed bandit is the smallest problem that still exhibits the exploration-exploitation tension named in chapter 01. There is no context, no slate, no sequential state — just `K` arms with unknown reward distributions, `T` rounds to play, and a single scalar reward per round. Every production recsys exploration algorithm in this module is a generalisation of one of the three primitives this chapter builds on top of this smallest problem.

Treating the chapter as "just baselines" is a mistake. The regret bounds the three algorithms satisfy on the MAB are exactly the bounds the production variants inherit (with context-dependent constants). The intuition for *why* they work transfers directly: UCB's optimism-under-uncertainty is what LinUCB re-uses (chapter 03); Thompson sampling's posterior sampling is what the production bandit policies use for production stochasticity (chapter 04); ε-greedy is what every mature team eventually falls back to when nothing fancier is working.

The chapter is organised as: the formal MAB problem, the three algorithms, the regret bounds (stated, not re-derived — Lattimore-Szepesvári and Slivkins own the derivations at engineer depth), and a decision matrix for picking the right primitive.

## The multi-armed bandit, formally

The classical stochastic MAB problem (Robbins 1952; Lai & Robbins 1985):

```
Input:   K arms, each with an unknown reward distribution P_a with mean μ_a
Round t: pick an arm a_t ∈ {1, ..., K}, observe reward r_t ~ P_{a_t}
Goal:    maximise cumulative reward Σ_t r_t   (equivalently, minimise regret)

Regret(T) = T · μ* − E[Σ_t r_t]
          = Σ_a Δ_a · E[N_a(T)]
          where Δ_a = μ* − μ_a   is the per-arm gap
                μ* = max_a μ_a   is the best-arm mean
                N_a(T) = # of times arm a was pulled in T rounds
```

Two observations shape everything below:

1. **Regret decomposes into per-arm pulls.** The algorithm's total regret is `Σ_a Δ_a · (expected pulls of arm a)`. A good algorithm pulls the best arm `T − o(T)` times and pulls each suboptimal arm `o(T)` times. The question "how few times does the algorithm need to pull each suboptimal arm to confidently rule it out?" is the question every algorithm answers differently.

2. **Lai & Robbins' lower bound.** No algorithm can achieve expected regret `o(log T)` on the stochastic MAB in general — there is an `Ω(log T · Σ_a 1/Δ_a)` lower bound. This is the floor everything this chapter builds is trying to approach; the three primitives all achieve `O(log T)` regret with different constants.

The sub-Gaussian assumption (rewards bounded or lightly-tailed) is what lets the concentration inequalities below be stated cleanly. Bernoulli (click-vs-no-click) rewards are sub-Gaussian by construction; dwell-time or revenue rewards usually require clipping or trimming first.

## ε-greedy

### Algorithm

```
Initialise: N_a = 0, μ̂_a = 0 for each arm a
For t = 1, 2, ..., T:
    With probability ε_t, play a_t ~ Uniform({1, ..., K})      # explore
    With probability 1 − ε_t, play a_t = argmax_a μ̂_a           # exploit
    Observe r_t
    Update N_{a_t} += 1
    Update μ̂_{a_t} += (r_t − μ̂_{a_t}) / N_{a_t}                 # running mean
```

### Regret

Two regimes:

- **Constant ε (ε_t = ε for all t):** Regret is `O(T · ε · Δ_max)` — linear, because the algorithm wastes an `ε` fraction of pulls uniformly forever. Fine if `T` is small; terrible asymptotically.
- **Decaying ε_t = min(1, c·K/(d²·t)) with `d ≤ Δ_min`:** Regret is `O(K log T / d)` — logarithmic, matching the Lai-Robbins order, but requires knowing a lower bound `d` on the minimum arm gap, which is almost never known in practice. See Auer, Cesa-Bianchi, Fischer 2002 §3 for the full statement.

### What makes ε-greedy worth knowing

ε-greedy is the dumbest algorithm that works at all. Its regret bound is worse than UCB and Thompson (both are UCB-tight), but it has four properties that keep it in production:

- **No reward-distribution assumptions.** Works with any reward model — binary, continuous, bounded, unbounded. UCB's confidence bonus needs sub-Gaussian structure to be tight.
- **No per-arm state beyond the mean estimate.** O(K) memory, O(1) per-round compute.
- **Robust to non-stationarity.** With a constant `ε` the algorithm is always exploring; if reward distributions drift, ε-greedy re-adapts automatically. UCB and Thompson need explicit non-stationarity treatment (sliding-window UCB, Bayesian Thompson with a drift prior).
- **A floor, not a ceiling.** Every team's first exploration algorithm is ε-greedy with ε = 0.05 or 0.1. If something more sophisticated doesn't beat that, the something is broken.

## Upper Confidence Bound (UCB)

### Algorithm — UCB1

Auer, Cesa-Bianchi, Fischer, Machine Learning 2002 §2:

```
Initialise: play each arm once
For t = K + 1, ..., T:
    a_t = argmax_a [μ̂_a + sqrt(2 · log(t) / N_a)]
    Observe r_t, update N_{a_t}, μ̂_{a_t}
```

The bonus term `sqrt(2 · log(t) / N_a)` is a **confidence bound** — an upper bound on the plausible mean of arm `a` given the observations so far, at a confidence level that grows (slowly, as `log t`) with the number of rounds played.

### Why optimism works

Consider the two kinds of arms UCB can misidentify:

- **Optimistic estimate of a bad arm.** UCB plays it, the sample mean updates toward the true (low) mean, the bonus shrinks. After `O(log T / Δ²)` pulls, the UCB index of that arm falls below the index of the best arm and the algorithm stops picking it.
- **Pessimistic estimate of the best arm.** This is the dangerous failure mode — if UCB thinks the best arm is worse than it is, it stops pulling it. But the bonus term is an *upper* bound on the mean; the bonus grows with `log t` while `N` is small, keeping the best arm in contention until enough pulls have confirmed its true mean.

The principle — **optimism in the face of uncertainty** — is the central idea the rest of the module reuses. LinUCB (chapter 03) applies the same optimism to a linear reward model; the contextual bandit in VW (chapter 04) applies it over the output of a cost-sensitive classifier.

### Regret

UCB1 achieves expected regret `O(Σ_{a : Δ_a > 0} log T / Δ_a + K)` — matching the Lai-Robbins lower bound up to constants. Lattimore-Szepesvári *Bandit Algorithms* §7 has the proof at engineer depth. The `log T / Δ_a` dependence says: the harder it is to distinguish arm `a` from the best (smaller `Δ_a`), the more pulls it takes to rule it out, which compounds linearly in the number of arms.

### Variants worth knowing

- **UCB-V** (Audibert, Munos, Szepesvári 2009) — a variance-adaptive bonus `sqrt(2 · V̂_a · log t / N_a) + 3b·log t / N_a` with `V̂_a` the empirical variance of arm `a` and `b` an upper bound on reward magnitude. Tighter on low-variance arms; the one you want if your reward signal is sparse.
- **KL-UCB** (Garivier, Cappé 2011) — uses the KL divergence between an arm's empirical distribution and the plausible best, instead of a sub-Gaussian concentration. Order-optimal for Bernoulli rewards (click-no-click signals); the right UCB to use if your reward is 0/1.
- **Successive Elimination** — periodically prune arms whose UCB upper bound falls below some surviving arm's lower bound. A cleaner theoretical object than UCB1; practical when `K` is large enough that even `O(log t)` pulls of known-bad arms are too expensive.

## Thompson sampling

### Algorithm

Thompson sampling (Thompson 1933, revived by Chapelle & Li NeurIPS 2011):

```
Initialise: prior P_a over each arm's mean μ_a
For t = 1, ..., T:
    Sample θ_a ~ P_a(μ_a | observations so far)   for each arm a
    Play a_t = argmax_a θ_a
    Observe r_t
    Update P_{a_t}(μ_{a_t} | observations)         # Bayesian posterior
```

The central idea: **sample a plausible world from the posterior, play the best arm in that world**. Arms with wide posteriors (few observations) get sampled over a wide range and sometimes win; arms with narrow posteriors (many observations) get sampled near their mean and win or lose based on the mean.

### The Bernoulli special case

For Bernoulli rewards, the Beta-Binomial conjugate posterior gives the cleanest implementation and is what production Bernoulli Thompson samplers actually run:

```
Prior: μ_a ~ Beta(α_a, β_a)              # typically α_a = β_a = 1 (uniform)
After observing c_a clicks in N_a pulls:
       μ_a ~ Beta(α_a + c_a, β_a + N_a − c_a)
Sampling at round t:
       θ_a ~ Beta(α_a + c_a, β_a + N_a − c_a)
       a_t = argmax_a θ_a
```

Twenty lines of Python. Two sufficient statistics per arm. This is the Thompson sampling production recsys teams start with when the reward is a click.

### Regret

Agrawal & Goyal (COLT 2012; JMLR 2017) proved Thompson sampling achieves the same `O(K log T / Δ_min)` order as UCB on the stochastic MAB, and Russo & Van Roy (Mathematics of OR 2014) extended it to Bayesian regret and more general priors. Empirical comparisons (Chapelle & Li 2011) typically show Thompson sampling outperforming UCB by 10 – 30 % in cumulative regret at finite `T`, especially when reward distributions have sharp gaps between the best and second-best arm.

### Why Thompson tends to beat UCB in practice

Two reasons, both worth internalising:

- **UCB's bonus is a worst-case bound.** The `sqrt(2 · log t / N)` term is calibrated for the hardest reward distribution consistent with the sub-Gaussian assumption. For "nice" reward distributions it is loose — UCB is more conservative than it needs to be, explores more than it should. Thompson's posterior is calibrated to the actual data.
- **Randomisation diversifies exploration.** Two UCB agents with the same history make the same choice; two Thompson agents sample different θs and make different choices. On a production surface where multiple shards of traffic share the same policy, Thompson sampling naturally spreads exploration across shards; UCB concentrates it on whichever shard hits the tie-breaker first.

## When each primitive is the right default

A decision matrix:

| Situation | Default primitive | Reason |
|---|---|---|
| New surface, uncertain reward model, want to ship in a week | ε-greedy with ε = 0.05 | Hard to break; no distributional assumptions; the floor every other algorithm has to beat. |
| Bernoulli reward (click / no click), finite arms, stationary | **Thompson sampling with Beta-Binomial** | Conjugate posterior is trivial; usually beats UCB empirically; natural propensity output. |
| Continuous reward (dwell, revenue), want strong theory | UCB1 or UCB-V | Confidence bonus works for any sub-Gaussian reward; theory is tight and legible. |
| Non-stationary reward (trending / seasonal) | **ε-greedy with constant ε**, or sliding-window UCB | Fixed exploration rate adapts automatically; non-stationarity variants exist but are more fragile. |
| Very large `K` (`> 1000` arms) | Thompson with structured priors, or move to a contextual bandit (chapter 03) | Any per-arm algorithm has `Θ(K)` regret-per-round in the exploration phase; batch into shared structure. |
| Need propensity logging for OPE | **Thompson sampling or softmax-ε-greedy** | Posterior-sampling probability is a natural propensity; deterministic UCB needs synthetic propensity injection. |

The last row is the operational tie-breaker in production. A VW-backed contextual bandit (chapter 04) will log propensities regardless, but at the MAB layer the choice of primitive shapes what the log can contain.

## Implementation sketch

Minimal Bernoulli Thompson sampler in Python (production-shaped — accumulator per arm, sample once per round):

```python
import numpy as np

class BetaThompson:
    def __init__(self, K, alpha_prior=1.0, beta_prior=1.0):
        self.alpha = np.full(K, alpha_prior)
        self.beta  = np.full(K, beta_prior)

    def choose(self, rng):
        samples = rng.beta(self.alpha, self.beta)
        return int(np.argmax(samples)), samples

    def update(self, arm, reward):
        self.alpha[arm] += reward         # reward ∈ {0, 1}
        self.beta[arm]  += (1.0 - reward)

    def propensity(self, arm, rng, n_mc=1000):
        # P(arm = argmax of sampled θ) estimated by Monte Carlo
        wins = 0
        for _ in range(n_mc):
            samples = rng.beta(self.alpha, self.beta)
            if int(np.argmax(samples)) == arm:
                wins += 1
        return wins / n_mc
```

Three practical notes the production version adds:

- **Log the sampled θ along with the chosen arm.** Monte-Carlo propensity reconstruction is expensive; if you logged `θ_t`, the propensity `π₀(a | x_t)` can be computed exactly for any candidate arm given the per-arm posterior parameters at time `t`.
- **Prior parameters matter early.** With `(α, β) = (1, 1)` the uniform prior gives every new arm a 50 % expected reward — much higher than most production CTRs. Set `(α, β) = (α₀, β₀)` from a global prior like `(α₀ = total_clicks / K, β₀ = total_misses / K)` so new arms start near the surface's average.
- **Decay old evidence for non-stationary surfaces.** Multiply `α` and `β` by a decay factor `γ < 1` each night; old data gets down-weighted and the algorithm regains sensitivity to drift.

Exercise 01 builds all three primitives from scratch on a MAB simulator and graphs the regret curves.

## Boundary — what this chapter does not cover

- **Bayesian regret bounds, information-theoretic bounds, best-of-both-worlds algorithms.** These live at theoretical depth in Lattimore-Szepesvári *Bandit Algorithms* (2020) chapters 7, 36, and 37. Methodology-of-methodology questions ("is UCB's confidence bound tight under my reward model?") escalate to `model-evaluation-engineer-learning` per mod-107 chapter 11's boundary.
- **Pure exploration / best-arm identification.** This module's bandits are *regret-minimising*; a separate problem is "spend budget identifying the best arm, then commit". That is a mod-110 adjacency when the surface is a one-shot shipping decision rather than an ongoing serve.
- **Contextual rewards.** The next chapter extends UCB to the linear-contextual case (LinUCB). The MAB primitives this chapter built are the inner loop of everything that follows.

## Summary

- The MAB problem has `K` arms, unknown rewards, and a `log T`-order regret lower bound (Lai-Robbins). The three canonical primitives — ε-greedy, UCB1, Thompson sampling — all achieve `O(K log T / Δ_min)` regret with different constants and operational properties.
- **ε-greedy** is the floor: no distributional assumptions, O(1) per-round compute, robust to non-stationarity, and the baseline every other algorithm must beat.
- **UCB1** encodes optimism-under-uncertainty; its confidence bonus `sqrt(2 · log t / N)` is a conservative upper bound tuned for the worst case. Order-optimal, deterministic, and the theoretical workhorse.
- **Thompson sampling** samples from the posterior and plays the best arm in the sampled world; the Bernoulli Beta-Binomial case is twenty lines of code and typically outperforms UCB empirically. It is the production default when the reward is 0/1 and propensity logging matters.
- Pick the smallest primitive that matches the reward model and the propensity requirements of the OPE pipeline downstream.

Chapter 03 extends UCB to the linear-contextual case — LinUCB, the first production-scale contextual bandit and still a reference implementation at Yahoo!, Microsoft, and elsewhere.
