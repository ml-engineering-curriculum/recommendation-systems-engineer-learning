# exercise-05: Top-K Off-Policy REINFORCE — YouTube-Style

**Estimated effort:** 3 hours

## Objective

Implement the Top-K Off-Policy REINFORCE recipe from chapter 07 — Chen et al. WSDM 2019 — including the two signature contributions: **importance-weighted off-policy correction with clipping**, and the **top-K correction term** `λ_K(s, a) = K · (1 − π(a | s))^{K-1}`. Compare against (a) a supervised top-K baseline (no off-policy correction, no top-K correction), (b) an ablation that disables the top-K correction (importance-weighting only), and (c) exercise 04's SlateQ. The output is a working policy-gradient slate recommender and a report naming when the top-K correction materially matters.

The exercise's core teaching objective is that the top-K correction is not a theoretical nicety — ablating it produces a visibly worse policy on reasonable simulator configurations. You should be able to see the shape of the improvement empirically.

## Prerequisites

- Chapters 06 and 07 of this module.
- Exercise 04 (the slate simulator and the SlateQ baseline — reused here).
- Python 3.10+, `numpy`, `torch >= 2.0`, `matplotlib`.
- A GPU is helpful but not required; the training set is small.

## Problem statement

Reuse the slate simulator from exercise 04. Train a Top-K Off-Policy REINFORCE policy end-to-end from a propensity-logged training set (collected under a biased logging policy). Ablate the top-K correction and the importance-weight clipping. Compare against supervised baselines and against SlateQ. Report which configurations exhibit the policy-gradient advantage.

## Requirements

### Part A — the logged training set

Reuse `slate_sim.py` from exercise 04 in **SlateQ-friendly mode** (single-consumption, (RTDS) holds). Collect a logging-policy dataset:

1. Train a weak myopic top-K CTR ranker on 10 000 random-policy rounds.
2. Convert the ranker into a stochastic logging policy via a softmax-over-scores with temperature `T_log = 1.0`.
3. Run the stochastic logging policy for 200 000 rounds; record each round's `(s_t, slate_A_t, consumed_item_or_none, r_t, π₀(consumed | s_t, A_t))`.
4. The resulting log is your training set.

Hold out the final 20 000 rounds for validation.

### Part B — the policy network

Build `policy_net.py`:

```
class TopKPolicy(nn.Module):
    __init__(d_state, d_item, hidden=128)
    forward(state, candidate_items) -> logits  # shape (candidate_size,)
    # π(a | s) = softmax(logits)[a]
```

Also build `value_net.py`:
```
class ValueNet(nn.Module):
    __init__(d_state, hidden=128)
    forward(state) -> V(s)
```

The value net is the REINFORCE baseline (subtracted from reward to reduce variance).

### Part C — the Top-K REINFORCE training loop

Build `topk_reinforce.py` implementing the chapter-07 loss:

```
Given a batch of (s, a, r, β(a|s)) logged tuples with slate size K:
    logits = policy(s)
    log_pi = log_softmax(logits)
    pi_a = exp(log_pi[a])

    # Importance weight, clipped
    w = min(pi_a / β(a|s), c)

    # Top-K correction
    lambda_K = K * (1 - pi_a).clamp(min=eps) ** (K - 1)

    # Advantage
    adv = r - V(s).detach()

    # Policy loss
    L_policy = - mean(w * lambda_K * adv * log_pi[a])

    # Value loss
    L_value  = mse(V(s), r)

    # Entropy regularisation
    L_entropy = - mean(sum(exp(log_pi) * log_pi, dim=-1))

    L = L_policy + L_value - 0.001 * L_entropy
```

Three ablations to implement side by side:

1. **Full recipe** — importance-weighted + top-K corrected.
2. **No top-K correction** — set `λ_K = 1` identically. This is "off-policy REINFORCE without the paper's main contribution".
3. **No off-policy correction** — set `w = 1` identically. This is "supervised policy-gradient on the log" (biased but low variance).

Train each for 100 epochs on the logged training set. Evaluate at the end by running each policy in-live-simulation for 20 000 rounds (collecting fresh reward).

### Part D — experiments

**Experiment 1 — Full recipe vs. ablations.** Compare the three variants on in-live-simulation cumulative reward over the 20 000 round evaluation horizon. Expected: full recipe wins; no-top-K-correction does noticeably worse (especially at larger `K`); no-off-policy-correction does worst of all because the policy drifts further from the logging policy during training.

**Experiment 2 — Varying `K`.** Train the full recipe and the no-top-K ablation for `K ∈ {3, 5, 10, 20}`. The chapter-07 argument says the top-K correction's effect is greater when `K` is larger. Reproduce the shape of this result.

**Experiment 3 — Varying clipping threshold.** Train the full recipe with clipping thresholds `c ∈ {1, 5, 10, 50, 1000}`. `c = 1` disables off-policy reweighting entirely (biased, matches ablation #3 roughly); `c = 1000` is effectively unclipped (unbiased, high variance). Expected: a U-shape — best performance at intermediate `c`.

**Experiment 4 — Head-to-head with SlateQ.** Load the SlateQ policy from exercise 04 (same simulator config). Compare in-live-simulation reward over a 20 000-round horizon. Expected: SlateQ and Top-K REINFORCE are competitive; neither dominates universally.

### Part E — deliverables

Place all files under `lessons/mod-108-bandits-rl-and-exploration/exercises/exercise-05/your-work/`:

1. `logging_policy.py` — builds the logging-policy data.
2. `policy_net.py`, `value_net.py` — the policy and value networks.
3. `topk_reinforce.py` — the training loop with the three ablation flags.
4. `experiment.py` — runs all four experiments.
5. `results.md` — plots for each experiment + comparison table + 4 – 8 sentences of analysis.

The comparison table should include rows for the three ablations plus SlateQ, with columns for cumulative reward at 20 000 rounds, average session reward, retention proxy.

## Starter guidance

- **Initialise from a supervised ranker.** Chapter 07 is explicit: random initialisation makes policy-gradient training very slow. Pre-train the policy net's weights on the logged training data via supervised MLE (predict logged action as a classification problem) for 10 epochs, then switch to Top-K REINFORCE.
- **Check `λ_K` numerically.** For `π(a | s) ≈ 1/|I|` and `K = 5`, `λ_K ≈ K · (1 − 1/|I|)^{K-1} ≈ K`. For `π(a | s) ≈ 1` (an already-dominant action), `λ_K ≈ K · 0^{K-1} ≈ 0`. If you don't see this shape numerically, the correction is misimplemented.
- **Guard against `(1 − π)^{K-1}` underflow.** For `π ≈ 1`, `(1 − π) ≈ 0`, and `(1 − π)^{K-1}` can underflow to zero. Add a small `eps` inside the `pow`.
- **The entropy coefficient is a stabiliser.** `1e-3` to `1e-4` is the usual range. Too large → policy collapses toward uniform; too small → policy can overcommit to a local optimum. Chapter 07 uses it as a safety mechanism, not a main regulariser.
- **Log the policy's action-distribution over time.** Periodically compute the distribution over a random subset of states and plot its entropy. A collapsing entropy is a red flag — raise the entropy coefficient or lower the learning rate.

## Acceptance criteria

- All five deliverables present.
- The full-recipe policy trains stably (loss decreases; policy entropy does not collapse to zero).
- **Experiment 1**: the **full recipe** beats the **no-top-K ablation** on cumulative reward by at least 5 % at `K = 10`. If it does not, debug — the most common cause is `λ_K` numerical underflow.
- **Experiment 2**: the full-recipe-minus-ablation gap **grows with `K`** across the range `K ∈ {3, 5, 10, 20}`.
- **Experiment 3**: the unclipped (`c = 1000`) variant is **visibly higher-variance** across training (loss curves wiggle more) than the moderately-clipped (`c = 10`) variant; the fully-clipped-off (`c = 1`) variant performs worse than moderate clipping on cumulative reward.
- **Experiment 4**: SlateQ and the full-recipe Top-K REINFORCE both outperform the myopic top-K baseline from exercise 04; neither dominates the other by more than 15 % on cumulative reward.
- `results.md` names which recipe you would pick for this simulator and why.

## Stretch goals

- Add a **multi-reward-head** variant: the simulator produces click + dwell signals; the policy's advantage is `α · click + β · dwell`. Fit `α, β` from product priorities and show the policy's chosen slates shift accordingly. YouTube's deployment combines multiple reward heads this way.
- Implement **actor-critic with GAE** (Schulman et al. ICLR 2016 Generalised Advantage Estimation) and compare its stability vs. the REINFORCE-with-value-baseline you built.
- Implement **PPO-style clipping** on the importance weight (Schulman et al. 2017) and compare to the hard-cap clipping used here.
- Add a **propensity re-estimation step** before training: use the log's observed action frequencies to estimate `β̂(a | s)` and compare to using the logged `β(a | s)` directly. Chapter 06 of mod-107's propensity-estimation discipline applied to a policy-gradient loop.
- Reproduce one of the chapter-07 paper's ablations (e.g., varying the softmax temperature of the logging policy, varying the entropy coefficient) on your simulator and compare the qualitative shape of the result to the paper.
