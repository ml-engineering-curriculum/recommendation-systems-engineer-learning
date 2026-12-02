# exercise-01: Bandit Baselines — ε-Greedy, UCB, Thompson Sampling, and LinUCB

**Estimated effort:** 2 hours

## Objective

Implement the four canonical bandit primitives from chapters 02 and 03 — **ε-greedy**, **UCB1**, **Thompson sampling** (Beta-Binomial), and **LinUCB** (disjoint variant) — on a shared simulator and compare their cumulative-regret curves across stationary and non-stationary settings. The output is a working implementation of each algorithm plus a report naming when each primitive is the right default on your simulator.

This is the foundational exercise the module builds on: every subsequent exercise (02 – 05) uses the regret-curve discipline developed here as its evaluation lens.

## Prerequisites

- Chapters 02 and 03 of this module.
- Python 3.10+, `numpy >= 1.24`, `matplotlib >= 3.7`, `scipy >= 1.11`. No GPU required.
- Basic probability and linear algebra.

## Problem statement

Build a small MAB + contextual-bandit simulator. Implement the four algorithms. Graph regret curves. Write up what you see.

The simulator must support at least:

- **Stochastic MAB** with configurable `K` arms and Bernoulli rewards; configurable per-arm means.
- **Contextual bandit** with a linear reward model — reward `r = θ_a^T · x + noise` where `x` is sampled per round and `θ_a` is a fixed per-arm parameter vector. Dimension `d` configurable.
- **Non-stationary MAB**: the per-arm means drift smoothly (random walk) or shift abruptly (change-point) over the `T` rounds.

## Requirements

### Part A — the simulator

Build `simulator.py` with three classes:

1. `BernoulliMAB(K, means, seed)` — fixed Bernoulli arms. `step(arm) -> reward` and `best_mean()`.
2. `LinearBandit(K, d, thetas, noise_std, seed)` — linear-reward contextual bandit. `context() -> x`, `step(arm, x) -> reward`, `best_arm(x) -> int` for regret computation.
3. `NonStationaryBernoulli(K, means_fn, seed)` where `means_fn(t) -> np.ndarray[K]` lets the means change over `t`. Provide at least one random-walk variant (`means_t = clip(means_{t-1} + N(0, σ²), 0, 1)`) and one change-point variant (means swap at a fixed `t_change`).

Write a small unit test that each simulator returns rewards in the expected range and that `best_mean() / best_arm()` do what they claim.

### Part B — the four algorithms

Build `algorithms.py` with four classes, each implementing a common interface:

```
class BanditAlgorithm:
    def choose(self, context=None) -> (arm, propensity_vec)
    def update(self, arm, context, reward) -> None
```

Implement:

1. **`EpsGreedy(K, eps, rng)`** — constant-ε variant. `choose` returns the greedy arm w.p. `1 − ε` and a uniformly-random arm w.p. `ε`. `propensity_vec[arm] = (1 − ε) · 1{arm == greedy} + ε / K`.
2. **`UCB1(K)`** — plays each arm once, then `argmax_a μ̂_a + sqrt(2 log t / N_a)`. Propensity is deterministic: 1 on the chosen arm, 0 otherwise (name this in your report).
3. **`BetaThompson(K, alpha0, beta0, rng)`** — Beta-Binomial Thompson sampling. `choose` samples `θ_a ~ Beta` and returns argmax. Approximate propensity by Monte Carlo (sample N times, count fractions where each arm wins); 500 MC samples is fine for the exercise.
4. **`LinUCBDisjoint(K, d, alpha, lam)`** — chapter 03's algorithm. `choose(context)` requires the per-arm feature vectors; for the LinearBandit simulator, use the same `x` for every arm and let `θ_a` differ per arm (the paper's disjoint setup).

All four share the propensity interface; this sets up exercise 02's counterfactual-replay machinery.

### Part C — the experiment runner

Build `experiment.py` that:

1. Takes a simulator, a list of algorithms, `T` rounds, and `R` independent seeds.
2. For each `(algorithm, seed)` pair, runs `T` rounds and records `(round, chosen_arm, propensity, reward, instantaneous_regret, cumulative_regret)`.
3. Averages across seeds and computes 95 % quantile bands.
4. Produces a regret-curve plot (cumulative regret vs. round) and a per-arm pull-count bar chart.

Use `T = 10 000` rounds and `R ≥ 10` seeds as a minimum.

### Part D — the three experiments

Run and report the following three:

**Experiment 1 — stochastic Bernoulli MAB.** `K = 10`, means drawn from `Uniform(0.01, 0.3)` with one arm set to `0.5`. Evaluate all four algorithms (LinUCB with per-arm one-hot features as a degenerate contextual case). Expected shape: UCB and Thompson achieve `O(log T)` regret; ε-greedy with constant `ε = 0.1` shows linear regret; LinUCB on one-hot features should behave similarly to UCB.

**Experiment 2 — linear contextual bandit.** `K = 10`, `d = 5`, `θ_a` drawn from `N(0, I)` per arm, context `x_t` drawn from `N(0, I)`, noise `N(0, 0.1²)`. Evaluate all four — the MAB algorithms will ignore context (treat each arm as a single-dim Bernoulli with mean `E[θ_a^T x]`) and LinUCB will use it. Expected shape: LinUCB dominates MAB algorithms; the gap grows with `d`.

**Experiment 3 — non-stationary Bernoulli.** Same shape as Experiment 1 but with a change-point halfway through `T` where the best arm changes to a previously middling arm. Evaluate UCB, Thompson, and constant-ε. Expected shape: constant-ε recovers; UCB and plain Thompson are stuck on the pre-change best-arm estimate. This is the "ε-greedy is surprisingly robust" lesson.

### Part E — deliverables

Place all files under `lessons/mod-108-bandits-rl-and-exploration/exercises/exercise-01/your-work/`:

1. `simulator.py` — the three simulators.
2. `algorithms.py` — the four algorithms.
3. `experiment.py` — the runner + plotting.
4. `results.md` — three regret-curve plots (one per experiment) + 4 – 8 sentences of analysis.

The `results.md` must name:

- Which algorithm has the lowest regret at `T = 10 000` in each experiment.
- The observed regret-order consistency with the chapter 02 theory (UCB ≈ Thompson ≪ ε-greedy asymptotically; ε-greedy wins on non-stationary).
- The LinUCB-vs-MAB gap in Experiment 2 and how it scales with `d` (run a quick `d ∈ {2, 5, 10}` sweep as part of the analysis).

## Starter guidance

- **Seed everything.** `np.random.default_rng(seed)` per algorithm per experiment. Without it the regret curves wiggle.
- **Compute regret on expected reward, not observed reward.** `instantaneous_regret[t] = best_mean − μ[chosen_arm]`, not `best_reward_realised − chosen_reward_realised`. The latter has baseline variance you are adding spuriously.
- **Normalise plots.** Plot `cumulative_regret / T` vs. `log(t)` to check the `O(log T)` claim visually — asymptotically-log-regret curves become straight lines with negative slope on this scale.
- **Sanity-check with `K = 2`.** With two arms you can compute the exact regret curves analytically; your implementation's output should match within sampling noise.
- **Thompson's propensity approximation is cheap.** Monte Carlo propensity with 500 samples is `O(500 · K)` per round; acceptable for `K = 10` and `T = 10 000`.

## Acceptance criteria

- All four algorithms implemented and tested against the simulator unit tests.
- Three regret-curve plots produced (one per experiment), each with 95 % quantile bands over `R ≥ 10` seeds.
- In Experiment 1, **UCB1 and Beta-Thompson both show `O(log T)` regret curves** (visually, slope decreasing in log-scale). Constant-ε shows a visibly linear curve.
- In Experiment 2, **LinUCB's final regret is at least 2× lower than the best MAB algorithm's**. If it is not, debug — LinUCB's confidence bound likely has an implementation bug.
- In Experiment 3, **ε-greedy recovers from the change-point** (regret flattens after the change) while UCB does not visibly recover (regret keeps growing roughly linearly).
- `results.md` has the three plots and 4 – 8 sentences of analysis naming the observed patterns.

## Stretch goals

- Add **KL-UCB** (Garivier & Cappé 2011) and verify it beats UCB1 on Bernoulli rewards (the tighter confidence bound buys 5 – 15 % lower regret).
- Add **linear Thompson sampling** (Agrawal & Goyal ICML 2013) and compare it to LinUCB on Experiment 2.
- Measure **per-round latency** of each algorithm on `K = 1000` arms. LinUCB is `O(K · d²)`; with `d = 100`, that is `K · d² = 10^7` operations per round. Where do the production bottlenecks live?
- Add a **Monte Carlo variance reduction** for Thompson's propensity estimate (control variates or stratified sampling). Does it reduce the Monte Carlo noise in the logged propensities without materially changing the MC cost?
- Implement **sliding-window UCB** (Garivier & Moulines 2008) for Experiment 3 and compare its change-point recovery to constant-ε.
