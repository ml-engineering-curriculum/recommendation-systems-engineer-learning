# exercise-06: Network Spillover Detection on a Marketplace Simulation

**Estimated effort:** 2 hours

## Objective

Simulate a two-sided-marketplace surface with explicit supply constraints (modelled on food delivery / ride-share / lodging patterns), run **both** a naive user-level A/B and a cluster-randomised A/B on the same simulated change, and quantify the interference bias in the user-level result. This makes concrete what chapter 07 argued: SUTVA violation on marketplaces produces biased user-A/B reads, and cluster designs recover the true effect at the cost of statistical power.

By the end you should have (a) a working marketplace simulator, (b) numeric evidence of the spillover bias direction and magnitude, and (c) a decision rule for when the user-A/B bias is large enough to justify the cluster-design power sacrifice.

## Prerequisites

- Chapter 07 of this module (Network Spillover and Marketplace Experiments).
- Exercise 04 of this module (power / MDE / SRM tools).
- Python 3.10+, `numpy`, `pandas`, `matplotlib`, `scipy.stats`.

## Problem statement

### Part 1 — the marketplace simulator

Build `marketplace_sim.py` modelling a simplified food-delivery / lodging surface with:

- **10 cities** ("clusters").
- Each city has **50 restaurants** (the supply side). Each restaurant has a daily capacity of ~15 orders — so the city's daily supply is ~750 slots.
- Each city has **2 000 users** per day — so demand exceeds supply (roughly 2.7× over-demand).
- Each user issues one food-order request per day.

The matching mechanism:

1. User opens the app; a ranker scores all 50 restaurants in their city.
2. User picks from the top 10 ranked (probabilistically weighted by score).
3. The chosen restaurant decrements its remaining capacity.
4. If the user's top-ranked choice is "sold out" (capacity 0), they cascade to next-ranked, etc.
5. A user whose top-10 are all sold out drops out (loss = unmet demand).

The outcome metric is **orders per user** (1 if a user got a non-sold-out match in their top-10, 0 otherwise).

The ranker:

- **Control ranker (R_A):** ranks restaurants by a generic quality score.
- **Treatment ranker (R_B):** `R_A` quality + a boost for top-decile "attractive" restaurants that the team hypothesises will drive more orders.

Simulate a 14-day window.

### Part 2 — the user-level A/B

Run a user-level 50/50 randomisation across all 10 cities simultaneously:

- Each user is independently assigned to control (sees `R_A`) or treatment (sees `R_B`).
- Simulate the 14-day window.
- Compute observed orders per user in each arm.
- Compute the arm difference with 95 % CI (Wilson or two-proportion normal).

Report:

- Observed treatment effect `τ̂_AB = mean(Y | treatment) − mean(Y | control)`.
- 95 % CI.
- Over-time breakdown (the spillover is most severe during peak demand).

### Part 3 — the cluster-randomised A/B

Run the same experiment but randomise at the **city** level:

- 5 cities get `R_A` all users; 5 cities get `R_B` all users.
- Simulate the 14-day window.
- Compute observed orders per user per city, then per-arm city means.
- Compute the arm difference across cities with cluster-robust CI (either the between-city variance estimator or a block-bootstrap resampling cities).

Report:

- Observed treatment effect `τ̂_cluster` (across cities).
- 95 % CI (wider than `τ̂_AB`'s because the effective `n` is 10, not `n_users`).
- The city-level ICC (intra-cluster correlation of the outcome).

### Part 4 — the ground-truth comparison

Simulate the all-vs-nothing contrast directly: run one simulation with ALL users getting `R_A`, another with ALL users getting `R_B`. Compare city-level mean outcomes. This is the **ground truth** `τ_true` — the quantity the business actually wants to know ("if we shipped `R_B` globally, what's the delta?").

Report:

- `τ_true`.
- The bias of the user-A/B: `τ̂_AB − τ_true`. This is the interference bias.
- The bias of the cluster-A/B: `τ̂_cluster − τ_true`. This should be ≈ 0.

**Expected finding:** `τ̂_AB` meaningfully over-estimates `τ_true` because treatment users cannibalise supply from control users — the exact DoorDash-style interference from chapter 07. `τ̂_cluster` matches `τ_true` within CI but has a much wider CI.

### Part 5 — the demand-saturation sensitivity sweep

Vary the simulation's demand/supply ratio:

- Under-supplied: 2 000 users vs. 750 slots (default; 2.7×).
- Balanced: 500 users vs. 750 slots (0.67×).
- Over-supplied: 100 users vs. 750 slots (0.13×).

For each saturation level, run both A/B designs and report `|τ̂_AB − τ_true|` (interference bias). Plot bias vs. saturation.

**Expected finding:** interference bias is proportional to supply scarcity. In the over-supplied regime, user-A/B is nearly unbiased; in the under-supplied regime, interference is severe.

This gives the decision rule: user-A/B is safe when the surface is over-supplied; cluster design is required when the surface is under-supplied.

### Part 6 — switchback variant

As a stretch, extend the simulator to switchback: each city gets `R_A` during odd hours and `R_B` during even hours (randomised assignment per-city-per-hour to avoid temporal confounding). Compute `τ̂_switchback` and compare to `τ_true`.

Report:

- `τ̂_switchback`.
- Its CI (narrower than `τ̂_cluster` because effective `n = cities × hours`).
- Its bias vs. `τ_true`.

### Part 7 — deliverables

Place all files under `lessons/mod-110-evaluation-and-online-experimentation/exercises/exercise-06/your-work/`:

1. `marketplace_sim.py` — Part 1's simulator.
2. `user_ab.py` — Part 2's user-level A/B harness.
3. `cluster_ab.py` — Part 3's cluster-randomised harness.
4. `ground_truth.py` — Part 4's all-vs-nothing simulation.
5. `sensitivity.py` — Part 5's demand-sensitivity sweep.
6. `switchback.py` — Part 6 (stretch).
7. `results.md` — 1 page: the three estimators (user-A/B, cluster-A/B, ground truth), the bias of each, the saturation sensitivity plot, 3 – 5 sentences on when to use which design.

## Starter guidance

- **Keep the simulator small.** 10 cities × 2 000 users × 14 days = 280 000 user-days. Vectorised NumPy runs this in seconds. Don't iterate per-user in Python.
- **Determinism.** Fix a seed for the simulator (restaurant capacities, user preferences, random choice ties). For the statistical analysis, run multiple seeds and report seed-variance.
- **Supply cascade.** The "user cascades to next-ranked when top-choice is sold out" is the interference mechanism. Make sure this is modelled; a simulator without the cascade will show no interference and the exercise fails.
- **Treatment quality.** The treatment ranker should produce a modest-but-real improvement in the attractive-restaurant surfacing: let's say `R_B` orders are ~10 % higher than `R_A` orders under over-supply (no cascade pressure). The interference bias then amplifies this to ~20 – 30 % under under-supply, which is the exact pattern DoorDash's team has described publicly.
- **Cluster-robust CI.** Simplest valid: compute per-city mean outcome; bootstrap cities (resample with replacement); 95 % CI from 2.5 / 97.5 percentiles. This is a block-bootstrap at the cluster level. Avoid the mistake of using user-level standard errors — they under-estimate variance by ignoring intra-cluster correlation.
- **The right outcome metric.** Orders per user (binary) is the natural metric. Total orders per city is NOT a valid user-level outcome; but it is a valid city-level outcome and can be used for the cluster-level analysis as an alternative.

## Acceptance criteria

- The simulator runs and produces per-user outcomes for 10 cities × 2 000 users × 14 days.
- Part 2 user-A/B produces a biased `τ̂_AB` (point estimate different from ground truth).
- Part 3 cluster-A/B produces a near-unbiased `τ̂_cluster` with a wider CI than Part 2.
- Part 4's ground truth is reported; the biases of Parts 2 and 3 are computed numerically.
- Part 5's sensitivity sweep demonstrates the bias scales with supply scarcity.
- `results.md` reports all four estimators side-by-side with CIs, the sensitivity plot, and the when-to-use-which decision rule.

## Stretch goals

- Implement the switchback variant from Part 6 and show it matches `τ_true` with a tighter CI than cluster-A/B.
- Add asymmetric temporal demand (lunch rush, dinner rush); verify your switchback design handles the temporal autocorrelation. A deterministic switching pattern would systematically bias; a randomised pattern should recover.
- Implement a "two-sided TTE" analysis: vary saturation of treatment from 0 % to 100 % across cities (rather than binary), fit the city-level outcome as a function of saturation, report the slope as the marginal interference effect.
- Replace the uniform-across-cities demand with a city-size distribution (some big cities, some small). Show the cluster-A/B variance is dominated by the big-city variance; propose a cluster-size-weighted estimator (Horvitz-Thompson-flavoured).
- Model a social-graph interference variant: users form a friendship graph; a user's experience is affected by whether their friends are getting better recommendations ("my friend showed me a great restaurant from `R_B`"). Compare geographic clustering (wrong because interference is along social edges, not city edges) to graph-cluster (right).
- Hook the simulator up to Exercise 04's SRM detector and confirm both A/B designs pass SRM (SRM is about randomisation integrity, not interference — they are separate concerns).
- Produce the exercise's output as a mini-report formatted for a launch-proposal attachment: reviewers should be able to read it and decide the design question.
