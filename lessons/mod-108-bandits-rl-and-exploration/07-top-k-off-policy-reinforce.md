# Top-K Off-Policy REINFORCE

## Motivation

SlateQ (chapter 06) is a value-based slate-RL algorithm — learn `Q̄(s, i)`, then pick a slate that maximises the weighted sum. The policy-gradient sibling is **Top-K Off-Policy REINFORCE** (Chen, Beutel, Covington, Jain, Belletti, Chi, WSDM 2019). It drives (as of the paper's publication) YouTube's primary policy-gradient recommender, and it is the production recipe to reach for when:

- The slate's single-consumption assumption (SlateQ's (SC)) is weak.
- The team already has a deep ranker and wants to turn it into a policy by softmaxing.
- The reward model admits REINFORCE-style gradient estimation but not clean per-item Q-learning.

The paper introduces two ideas that go beyond textbook REINFORCE and are what make the recipe work at scale:

1. **Off-policy correction via importance weighting**, with explicit bias-variance control that keeps the gradient stable even when the behaviour policy is very different from the target.
2. **A top-K correction term** that adapts REINFORCE from "choose one action" to "choose the top-K actions from a softmax distribution". The correction is the key contribution and is the reason the paper is named *Top-K* Off-Policy REINFORCE.

This chapter builds both ideas at engineer depth and situates the recipe against SlateQ.

## REINFORCE recap

The classic REINFORCE policy-gradient update (Williams 1992):

```
Objective:      J(π) = E_{s, a ~ π}[r(s, a)]
Gradient:       ∇ J = E_{s, a ~ π}[r(s, a) · ∇ log π(a | s)]
Sample update:  θ ← θ + α · r_t · ∇ log π_θ(a_t | s_t)      for each sampled (s, a, r)
```

For a softmax policy `π_θ(a | s) = exp(f_θ(s, a)) / Σ_a' exp(f_θ(s, a'))`, `∇ log π` is `∇ f(s, a) − E_{a' ~ π}[∇ f(s, a')]` — in practice you compute `∇ f(s, a)` from the sampled action and subtract an expected-under-π gradient as a baseline.

Two problems with applying REINFORCE directly to a recsys surface:

- **On-policy requirement.** REINFORCE assumes `(s_t, a_t)` was sampled from `π_θ`. Production logs are sampled from `π₀` (a previous version of the policy, or a mix of versions, or a logging policy entirely different from `π_θ`). Using them directly produces biased gradients.
- **Single-action assumption.** Standard REINFORCE picks one action per round; recsys slates present K actions simultaneously.

Chen et al.'s two contributions address these two problems.

## Off-policy correction

### The importance-weighted gradient

Given an action logged under behaviour policy `β` (the `π₀` we met in mod-107 chapter 06), the off-policy gradient of the target policy `π_θ` is:

```
∇ J(π_θ) = E_{s, a ~ β}[ (π_θ(a | s) / β(a | s)) · r(s, a) · ∇ log π_θ(a | s) ]
```

The `π_θ / β` ratio is the familiar importance weight. In theory this is unbiased. In practice:

- **β might not be known exactly.** Production logs can mix multiple versions of the policy, and the logged propensity is only approximate. mod-107 chapter 06's propensity-estimation recipes (RandPair, online EM) apply.
- **The variance of `π_θ / β` is unbounded.** When `β(a | s)` is small (the action the agent is now sampling with high probability was rarely sampled by the logging policy), the importance weight explodes. The gradient variance follows.

### Clipping and bias-variance trade-off

The paper applies **weight capping** — clip `π_θ / β` at a maximum `c` (typically 10 – 100). This introduces a bias (the gradient is now a lower-bounded estimate of the true gradient) but bounds the variance. For production, the bias is a known constant trade-off; the variance reduction is what makes the gradient actually usable.

The paper also normalises by a running estimate of `β`, which lets the recipe accommodate the fact that production `β` varies over time (policy updates deployed between log-write and training).

### Contrast with SNIPS

mod-107 chapter 08 introduced SNIPS as a self-normalised variant of IPS. The same idea applies to policy gradients: normalise the importance weights to sum to the batch size, trading a small bias for a large variance reduction. The paper uses a variant of this normalisation; the practical effect is that the gradient becomes stable even when the policy has drifted substantially from the logging distribution.

## The top-K correction

### Why the top-K slate breaks REINFORCE

REINFORCE's gradient is derived for a policy that samples *one* action per round. The recsys production behaviour is "sample K distinct items from the softmax without replacement" — the policy is a sampler over sets, not individuals.

Consider the probability that item `i` appears in the top-K slate sampled without replacement from `π`. For small `π(i | s)`:

```
P(i ∈ top-K | s)  ≈  K · π(i | s)
```

That is, items with small individual probabilities are `K`-times more likely to appear in the slate than in the single-action setting. A naive REINFORCE update that uses `∇ log π(a_t | s_t)` for every observed (slate, item, reward) tuple **undercounts** the gradient for low-probability items by a factor of ~`K`.

### The correction term

Chen et al. derive the corrected gradient. For the top-K-without-replacement sampler:

```
∇ J_topK(π) ≈ E_{s, a_t ~ β}[ λ_K(s, a_t) · (π(a_t|s) / β(a_t|s)) · r(s, a_t) · ∇ log π(a_t|s) ]
              where  λ_K(s, a) = K · (1 − π(a|s))^{K-1}
```

The factor `λ_K(s, a) = K · (1 − π(a | s))^{K-1}` is the top-K correction. Its intuition:

- For a high-probability item (`π(a | s)` near 1), `(1 − π)^{K-1}` is near 0 — the item is almost certainly in the slate already; an additional push gives little marginal gain.
- For a low-probability item (`π(a | s)` near 0), `(1 − π)^{K-1}` is near 1 — pushing the item's probability up linearly increases its slate-inclusion probability, so the gradient should be larger. Multiplied by `K`, the correction says each "almost-zero-probability" item is worth K times as much gradient signal as it would be in a single-action policy.

This is the key insight of the paper: the top-K correction makes REINFORCE's gradient track the right quantity for slate-with-replacement-style policies, and it is a one-line change to the per-sample loss.

## The full Top-K Off-Policy REINFORCE loss

Combining both contributions:

```
Per logged sample (s, a, r, β(a|s)):
    w = min(π_θ(a|s) / β(a|s), c)           # clipped importance weight
    λ_K = K · (1 − π_θ(a|s))^{K-1}          # top-K correction
    loss_sample = −w · λ_K · r · log π_θ(a|s)
θ ← θ − learning_rate · ∇_θ loss_sample
```

Three implementation details:

- **`π_θ(a | s)` is a soft-max-over-candidates probability.** The policy network is the standard recsys deep ranker; softmax over the candidate pool gives `π`.
- **The baseline.** The paper uses a learned value function `V_φ(s)` as a REINFORCE baseline — subtract `V_φ(s)` from `r` before the update to reduce variance. This is the actor-critic structure that most policy-gradient recsys recipes land on.
- **Training stability knobs.** Entropy regularisation (penalise `H(π)` getting too small) prevents policy collapse. Weight clipping at `c ∈ [10, 100]`. Learning rate on the lower end (`~1e-4`) to avoid gradient spikes from occasionally-large `w · λ_K` factors.

## Comparison to SlateQ

SlateQ and Top-K Off-Policy REINFORCE are sibling production recipes. The choice between them is driven by three questions:

| Question | SlateQ favours | Top-K REINFORCE favours |
|---|---|---|
| Does the user consume at most one slate item? | Yes — (SC) holds cleanly | No — multi-consumption surfaces |
| Is `Q̄(s, i)` learnable from logs? | Yes — per-item reward is observable | Reward model is noisy; policy-gradient more robust |
| Do you need a clean choice model? | Yes — conditional logit is natural | No — policy is a softmax; choice is implicit |
| How large is `|I|`? | Up to ~10k, limited by Q-function capacity | Scales to 100k+ with softmax over embeddings |
| Importance-weighting infrastructure? | Minimal (`Q̄` learns from `(s, i, r)`) | Required — logging propensities non-negotiable |

In practice teams run both. YouTube deployed both SlateQ (Ie et al. 2019) and a policy-gradient approach aligned with Chen et al. (2019); the paper reports Top-K REINFORCE on top of a very large catalogue (millions of videos) where SlateQ's `Q̄` per-item regression is harder to fit with the same stability.

## What the recipe does not do

Three things the paper carefully flags that the engineer should internalise:

- **The recipe is a policy-gradient method, not a global optimiser.** Policy gradients converge to local optima; the quality of the local optimum depends on initialisation. Chen et al. initialise from a supervised ranker (treat its logits as the initial policy) — this is also what most production implementations do. Starting from random weights is wrong.
- **The recipe does not fix cold-start by itself.** The exploration comes from the softmax temperature and the entropy regularisation; new items with no logged plays still receive effectively zero gradient. Chapters 02 – 05's exploration mechanisms (ε-greedy overlay, Thompson-like posterior sampling) are a separate layer that composes on top.
- **The paper is honest about the importance-weight ceiling.** The clipping threshold `c` introduces a bias that scales with the policy's drift from the logging distribution. If the policy drifts too far too fast, the clipped gradient becomes systematically biased away from the true optimum. Production teams mitigate by (a) continuously refreshing the logging distribution via canaried deployments, and (b) capping how far the policy can drift between retrains.

## Production notes from the YouTube deployment

Chen et al. report (at some level of abstraction, as all industry papers do) that Top-K Off-Policy REINFORCE on YouTube:

- **Beat a strong supervised ranker baseline** on long-horizon engagement (user-days-watched and session-length-at-horizon-N) with a modest increase in short-term click-through.
- **Did not beat the supervised ranker on short-term CTR.** The policy-gradient recipe trades immediate optimality for long-horizon value — the same pattern as SlateQ's YouTube deployment in chapter 06.
- **Required careful propensity-logging infrastructure.** The paper is explicit that the logging-propensity discipline from chapter 04 is a prerequisite; without it, no form of off-policy correction works.

These observations justify the "when full-RL earns its exploration-regret cost" framing from the module's learning objectives: when a product values long-horizon engagement over short-term optimality, and the organisation can fund the logging-and-replay discipline, the policy-gradient slate recipes are the production-grade option. Otherwise, a contextual bandit from chapter 05 is a cheaper fit.

## Implementation sketch

Minimal per-sample Top-K REINFORCE loss in PyTorch-flavoured pseudocode:

```python
def topk_offpolicy_loss(s, a, reward, beta_prob, policy_net, value_net,
                        K, clip=10.0):
    logits = policy_net(s)                      # (batch, |candidates|)
    log_pi = F.log_softmax(logits, dim=-1)
    pi_a   = log_pi.gather(1, a.unsqueeze(1)).exp().squeeze(1)
    log_pi_a = log_pi.gather(1, a.unsqueeze(1)).squeeze(1)

    w = torch.clamp(pi_a / beta_prob, max=clip)
    lambda_K = K * (1.0 - pi_a).clamp(min=1e-8).pow(K - 1)
    advantage = reward - value_net(s).squeeze(1).detach()

    policy_loss = -(w * lambda_K * advantage * log_pi_a).mean()
    value_loss  = F.smooth_l1_loss(value_net(s).squeeze(1), reward)
    entropy     = -(log_pi.exp() * log_pi).sum(dim=-1).mean()

    return policy_loss + value_loss - 0.001 * entropy
```

The pieces this sketch omits for production:

- **Trajectory-aware advantage estimation.** The `reward` in the sketch is per-step; a full trajectory recipe uses discounted returns `G_t = Σ γ^k r_{t+k}` or GAE (Schulman et al. ICLR 2016).
- **Multi-head reward.** YouTube's deployment combines multiple reward heads (click, watch, like) with learned weights.
- **Candidate-set subsampling.** `|candidates|` is too large for a dense softmax at scale; sampled softmax or mixed negative sampling are needed.

Exercise 05 builds the full recipe, with the top-K correction term tested in isolation on a simulator.

## Boundary — what this chapter does not cover

- **Policy-gradient convergence theory.** The REINFORCE family's convergence rates and the role of baselines are the policy-gradient canon (Sutton & Barto 2nd ed. ch. 13). Methodology-of-methodology depth lives at the `model-evaluation-engineer-learning` peer.
- **Actor-critic refinements.** PPO, SAC, DDPG, and friends are options when REINFORCE's variance is unacceptable; chapter 08 covers the ReAgent / Horizon packaging that productionises them.
- **IPS-based policy-gradient convergence proofs.** When the behaviour policy and the target policy are far apart, the importance-weighted gradient's convergence is delicate; Swaminathan & Joachims ICML 2015's POEM formalises the counterfactual-risk-minimisation framework the recipe lives inside.

## Summary

- **Top-K Off-Policy REINFORCE** (Chen et al. WSDM 2019) adapts the REINFORCE policy-gradient to the recsys slate setting via two ideas: **importance-weighted off-policy correction** with clipping, and the **top-K correction term** `λ_K(s, a) = K · (1 − π(a|s))^{K-1}` that fixes the under-counting of low-probability items under top-K-without-replacement sampling.
- The recipe is the policy-gradient sibling of SlateQ (chapter 06). SlateQ favours surfaces where the single-consumption assumption holds and per-item Q-learning is clean; Top-K REINFORCE favours surfaces where multi-consumption happens or the catalogue is too large for per-item Q.
- Three production rules: initialise from a supervised ranker, not from random; the exploration comes from entropy regularisation (not from the recipe itself); importance-weight clipping biases the gradient under drift — refresh the logging distribution frequently.
- Deployed at YouTube; the paper reports long-horizon engagement gains at neutral-to-slightly-positive short-term CTR, the same shape as SlateQ's deployment.

Chapter 08 moves one step further — to full reinforcement learning with ReAgent / Horizon — and names the decision rule for when full-RL earns its substantially larger exploration-regret cost over contextual bandits and slate-RL.
