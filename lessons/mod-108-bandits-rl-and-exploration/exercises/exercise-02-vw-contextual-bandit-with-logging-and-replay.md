# exercise-02: Vowpal Wabbit Contextual Bandit with Logging and Replay

**Estimated effort:** 3 hours

## Objective

Operationalise chapter 04 by running Vowpal Wabbit's `--cb_explore_adf` on a simulated recsys workload, enforcing the four-field propensity-logging discipline, and evaluating candidate policies offline via counterfactual replay (IPS / SNIPS). The output is a working VW CB pipeline, an honest log, and a side-by-side comparison of at least three candidate policies evaluated against the log.

This exercise is where the production discipline from chapter 04 becomes real. The common bugs listed in that chapter (deterministic-propensity leak, propensity-after-update race, reward-join dropouts, feature-pipeline skew) are each reproducible on this simulator and each produces a specific, observable failure in the replay output — part of the exercise is reproducing the bugs, seeing the symptom, and fixing them.

## Prerequisites

- Chapters 02 – 04 of this module.
- Exercise 01 for the regret-curve evaluation intuition.
- Python 3.10+, `vowpalwabbit >= 9.9.0` (the `pyvw` Python bindings), `numpy`, `pandas`.
- Rough familiarity with VW's CLI; the Python `pyvw` API is a thin wrapper over the CLI and the exercise uses it.

## Problem statement

Build a small simulator of a news-recommendation surface (K items in a candidate pool, each with features; a user with features; a contextual reward model). Run VW `--cb_explore_adf` as the serving policy. Write propensity-structured logs. Train candidate policies offline and evaluate them via counterfactual replay against the log. Reproduce the four chapter-04 bugs and show each one's observable signature.

## Requirements

### Part A — the simulator

Build a `NewsSim` class that, per round:

1. Samples a context `x_user ∈ R^{d_u}` from a fixed prior.
2. Samples a candidate pool of `K` items from a catalogue of `|I|` items, each with features `x_item ∈ R^{d_i}`.
3. Given a chosen item index `a ∈ {0, ..., K-1}`, returns a Bernoulli reward with `P(click | x_user, x_item_a) = σ(x_user^T W x_item_a + b)`, where `W` is a fixed interaction matrix and `b` is a bias. `W`, `b`, and the catalogue are fixed across the whole experiment.

Use `d_u = d_i = 10`, `|I| = 1000`, `K = 20`, simulator horizon `T = 50 000` rounds. The simulator must be deterministic given a seed.

### Part B — VW serving layer

Build `vw_server.py` that wraps VW with:

- **Training mode.** Streaming updates from logged observations. `--cb_explore_adf --epsilon 0.1 --cb_type mtr -q sa` as the starting hyperparameters; feel free to vary.
- **Inference mode.** Given a formatted context, returns the full action probability distribution.
- **Policy versioning.** Every time you train, bump the policy version; the version stamps every row of the log.

The VW input line format from chapter 04 is what you emit per round:

```
shared |user <user_features>
<cost>:<probability> |action <item_features>  # for the chosen action
|action <item_features>                        # for the others
```

### Part C — the join log

Build `join_log.py` that simulates the log-and-join:

- `write_decision(request_id, context, action_set, chosen_action, propensity_vector, policy_version)` — writes the decision immediately.
- `write_reward(request_id, reward)` — writes the reward asynchronously (from the simulator's observation of the click).
- `read_window(start, end) -> DataFrame` — returns the joined rows for the given time window, with `r = 0` imputed for rows missing a reward by the deadline.

The log is just a Pandas DataFrame on disk (CSV or Parquet) for this exercise; nothing fancy.

### Part D — three candidate policies

Train and evaluate three candidate policies:

1. **`πA` — VW CB baseline.** Train a VW `--cb_explore_adf --epsilon 0.1 --cb_type mtr` on the log; this is the straightforward production candidate.
2. **`πB` — VW with `--cover 5`.** The ILOVETOCONBANDITS approximation (chapter 05). Compare its propensity structure to `πA`'s ε-greedy.
3. **`πC` — a supervised baseline.** Fit a plain logistic regression (or LightGBM) on `(x_user, x_item_chosen, reward)` rows — no off-policy correction. Use `top-1 argmax` as the policy (deterministic; log the degenerate propensity `1.0`).

For each candidate, use counterfactual replay to estimate `V̂(π_candidate)` from the log:

- **IPS**: `V̂_IPS(π) = (1/N) Σ (π(a | x) / π₀(a | x)) · r`
- **SNIPS**: `V̂_SNIPS(π) = Σ (π(a | x) / π₀(a | x)) · r  /  Σ (π(a | x) / π₀(a | x))`

Compute bootstrap 95 % CIs over 1 000 user resamples.

### Part E — four bugs, four repros

Produce four small experiments, each reproducing one of the chapter-04 bugs on your pipeline:

1. **Deterministic-propensity leak.** Modify `vw_server.py` to log `propensity = 1.0` on every row regardless of the sampled action. Re-run the three candidates' replay-evaluation. Expected signature: IPS / SNIPS estimates no longer discriminate between policies; the effect is largest for `πC` because its logged propensity on its own chosen actions under the broken logging is also `1.0` (so `π_C / π₀ = 1` always).
2. **Propensity-after-update race.** Modify `vw_server.py` to compute the propensity from the current policy version at log-write time (after a training update may have happened) rather than at decision time. In a run where training happens every 1 000 rounds, this makes propensities biased toward the newer policy. Signature: SNIPS shows a positive bias for recently-trained candidates.
3. **Reward-join dropouts.** Run the join with an unbounded window; a late-arriving reward (simulate by delaying 10 % of reward writes by 100 rounds) causes the "write with `r = 0`" behaviour to fire on some rows that actually had rewards. Signature: the log's overall CTR is under-reported; replay estimates are systematically low.
4. **Feature-pipeline skew.** Compute features one way at training time and another (different normalisation) at inference. Signature: candidate policies that look great in replay perform poorly in-live-simulation (an obvious analogue of a training-serving skew incident).

For each bug: name the signature you observe and the fix that restores correctness.

### Part F — deliverables

Place all files under `lessons/mod-108-bandits-rl-and-exploration/exercises/exercise-02/your-work/`:

1. `simulator.py` — the `NewsSim`.
2. `vw_server.py` — the VW wrapper.
3. `join_log.py` — the log + join.
4. `replay.py` — IPS / SNIPS implementations + bootstrap CI.
5. `experiment.py` — the main experiment loop; produces the comparison table.
6. `bugs.md` — four short sections, one per bug, each with:
   - What you changed to reproduce the bug.
   - The observed signature (metric or plot).
   - The fix.
7. `results.md` — the candidate-policy comparison table + 4 – 8 sentences of analysis.

The `results.md` table must have at least:

| policy | logged propensity shape | V̂_IPS | V̂_SNIPS | 95% CI | ESS/N |

## Starter guidance

- **Verify VW is installed correctly** by running `vw --cb_explore_adf --help` from the shell before you start. Pyvw wraps the CLI; if the CLI is broken, pyvw is broken.
- **Keep the simulator's reward model simple at first.** `σ(x_user^T W x_item_a)` with `W` sampled from `N(0, 0.3² I)` gives a well-separated reward structure where even ε-greedy learns something in `T = 50 000` rounds.
- **Log the full propensity vector, not just the chosen-action's propensity.** Yes, the chosen-action propensity is enough for IPS / SNIPS; but logging the full vector lets you compute `π_candidate(a_logged | x)` for *any* candidate without calling the candidate's inference code on every log row. This is the standard operationalisation.
- **ESS is the single most useful diagnostic.** Compute `ESS / N` for every candidate; if it is below 0.1, the candidate is too far from the logging policy for the replay to be meaningful.
- **For the deterministic baseline (`πC`), the degenerate propensity `π₀(a | x) = 1.0` means IPS / SNIPS simply reports the logging-policy's observed CTR on `πC`-argmax rows.** Explicitly document this failure mode in `results.md`.

## Acceptance criteria

- All six deliverables present under your working directory.
- The VW CB pipeline trains without error on the simulated log and `πA`'s in-live-simulation regret is strictly lower than a uniform-random baseline (sanity check).
- The IPS, SNIPS, and bootstrap-CI implementations agree with `obp.ope` or equivalent reference implementations on toy inputs (unit test this).
- The comparison table shows IPS and SNIPS producing similar estimates for `πA` and `πB` (candidates close to the logging policy), but SNIPS producing a materially lower-variance estimate than IPS on `πC` (which is far from the logging policy and has high importance weights).
- Each of the four bug reproductions in `bugs.md` names a specific observable signature; "the estimate changes" alone is insufficient — state the direction and the metric.
- The `results.md` analysis names the ESS floor at which replay stops being trustworthy on your data and states which candidate (if any) you would promote to shadow A/B.

## Stretch goals

- Add **doubly robust (DR)** as a third estimator. Train a reward model on a held-out slice of the log and show whether DR reduces variance relative to SNIPS on `πC`.
- Replace the VW CB wrapper with a hand-written **IPS gradient step** on a logistic-regression reward head, using the log's recorded propensities. Does the hand-written version match VW's regret within sampling noise?
- Add **propensity clipping** at various thresholds (`c ∈ {5, 10, 50, 100, inf}`) and measure the bias-variance curve of the resulting SNIPS estimate.
- Run **continuous training** (VW `--save_resume`) for 10 cycles of 5 000 rounds each; measure the policy-drift KL between successive policy versions and compare to a single-training-round baseline. This is where chapter 09's Guard-5 safety guard would fire.
- Build a **mini Decision Service** skeleton (anticipating exercise 03): a request queue, a serving loop, a continuous-training loop. Measure p99 serving latency and training throughput.
