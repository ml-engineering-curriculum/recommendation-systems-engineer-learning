# Off-Policy Evaluation — IPS, SNIPS, Doubly Robust, and POEM

## Motivation

Chapter 07 fixed *training*: how to learn an unbiased ranker from biased click data. This chapter fixes *evaluation*: given a candidate ranker `π̂` and logs from a production ranker `π₀`, estimate the policy value of `π̂` from the logs alone, *without* shipping `π̂` to an A/B test.

The problem is called **off-policy evaluation (OPE)**. A level-40 engineer should be able to recognise it on sight: "I have logs from policy A. I want to know what the metric would look like under policy B. The data wasn't collected under B." Any time an offline AUC lift fails to replicate in an A/B test, OPE methodology is what explains why.

Four estimators dominate the OPE literature, listed in rough order of sophistication:

1. **IPS** — inverse propensity scoring. Unbiased but high variance.
2. **SNIPS** (Swaminathan & Joachims NeurIPS 2015) — self-normalised IPS. Consistent (not unbiased), lower variance.
3. **DR** (Dudík, Langford, Li, *Doubly Robust Policy Evaluation and Learning*, ICML 2011) — combines IPS with a direct-method reward model. Unbiased if *either* the propensity estimate or the reward model is correct; variance reduces when both are reasonable.
4. **POEM** (Swaminathan & Joachims, *Counterfactual Risk Minimization: Learning from Logged Bandit Feedback*, ICML 2015) — policy optimisation, not just evaluation. Learns `π̂` directly by minimising a variance-penalised counterfactual risk estimate.

This chapter builds all four in enough detail that the engineer can implement the evaluation gate in chapter 10.

## The bandit-feedback frame

OPE literature uses the bandit-feedback vocabulary; it helps to adopt it:

- **Context** `x` — the request (user + query + candidate set).
- **Action** `a` — the recommendation. For contextual bandits: picking one item. For slate / list recommendation: picking a ranked list. The ranking case is more complex but the core estimators generalise.
- **Reward** `r ∈ [0, R_max]` — the observed outcome (click, dwell, purchase).
- **Logging policy** `π₀(a | x)` — the production stochastic policy that generated the logs.
- **Target policy** `π̂(a | x)` — the candidate policy we want to evaluate.

Note that both policies are **stochastic** in this framing. Deterministic rankers are a limiting case (point mass on one action per context), but almost every OPE estimator wants a stochastic logging policy because its variance blows up when `π₀` is too deterministic (support mismatch). This is the handoff to mod-108: for OPE to work, the *data-collection* policy needs enough stochasticity to cover the action space the target policy might want. Chapter 06 named this.

The value of the target policy is:

```
V(π̂) = E_{x ~ p(x), a ~ π̂(· | x)}[ r(x, a) ]
```

We want to estimate `V(π̂)` from `{(x_i, a_i, r_i, π₀(a_i | x_i))}` i.i.d. tuples. The propensity `π₀(a_i | x_i)` is the probability the logging policy assigned to the chosen action — in ranking terms, this is where `θ_k` from chapter 06 enters.

## IPS — inverse propensity scoring

### The estimator

```
V̂_IPS(π̂) = (1 / N) Σ_i [ π̂(a_i | x_i) / π₀(a_i | x_i) ] · r_i
```

Weight each log tuple by the ratio of target-policy-probability to logging-policy-probability for the observed action.

### Properties

- **Unbiased.** `E[V̂_IPS] = V(π̂)` exactly, as long as `π̂` has support ⊆ support of `π₀` (no action receives positive probability under `π̂` but zero probability under `π₀`).
- **High variance.** Weights can get large when `π₀(a_i | x_i)` is small. Variance scales with the **importance-weighted effective sample size**, not the raw sample size: if most weights are near zero and a handful are huge, the effective sample is tiny.
- **Support violation = infinite variance.** If `π̂` wants to take actions `π₀` never explored, the estimator breaks. In practice: clip weights or require shared support.

### Practical clipping

```
V̂_IPS,clipped(π̂) = (1 / N) Σ_i min( π̂(a_i | x_i) / π₀(a_i | x_i), M ) · r_i
```

for a cap `M`. Clipped IPS is biased (because large weights are truncated) but has bounded variance. `M = 100` is a reasonable starting point. The bias-variance trade-off favours clipping on almost every real-world log.

## SNIPS — self-normalised IPS

### The estimator

```
V̂_SNIPS(π̂) = [ Σ_i (π̂(a_i | x_i) / π₀(a_i | x_i)) · r_i ] / [ Σ_i π̂(a_i | x_i) / π₀(a_i | x_i) ]
```

Divide the IPS numerator by the sum of the importance weights themselves.

### Why this helps

The key observation from Swaminathan & Joachims NeurIPS 2015: in expectation, `Σ_i π̂ / π₀ → N` (the sum of importance weights should equal the sample size). But *in any finite sample*, the sum fluctuates — and when it fluctuates downward, IPS under-estimates; when it fluctuates upward, IPS over-estimates. SNIPS cancels that fluctuation by dividing by the realised weight sum.

### Properties

- **Consistent, not unbiased.** `E[V̂_SNIPS] → V(π̂)` as `N → ∞`, but for finite N there is a small bias (from the ratio of two unbiased estimators).
- **Much lower variance.** Often orders of magnitude lower on heavy-tailed importance weights.
- **Robust to the "weights don't average to 1" problem.** Works even when the raw IPS weight sum is far from N.

In practice, **SNIPS is the default evaluator**. IPS is the honest textbook estimator; SNIPS is what you ship. For the pre-A/B launch gate in chapter 10, SNIPS is the first thing on the checklist.

## Doubly Robust — DR

### The estimator

Combine IPS with a **direct method (DM)** reward model `r̂(x, a)` that predicts the reward from context and action:

```
V̂_DR(π̂) = (1 / N) Σ_i [ E_{a ~ π̂(· | x_i)}[ r̂(x_i, a) ]
                                 + (π̂(a_i | x_i) / π₀(a_i | x_i)) · (r_i − r̂(x_i, a_i)) ]
```

In words:
1. For each context `x_i`, predict the expected reward under `π̂` using the reward model `r̂`. This is the direct-method term; it is biased (as good as `r̂`) but has low variance.
2. Add an IPS-weighted correction for the *residual* `(r_i − r̂(x_i, a_i))` — the part of the actual reward that the reward model didn't explain. This corrects whatever bias `r̂` has, at the cost of IPS variance only on the residual.

### The doubly-robust property

The headline result (Dudík, Langford, Li, ICML 2011):

- If `r̂` is exactly the true reward function, the IPS correction has zero mean and `V̂_DR = DM`. Unbiased.
- If the propensities `π₀` are exactly correct, the first term's bias is cancelled by the IPS correction (standard IPS result). Unbiased.
- **The estimator is unbiased when *either* model is correct.** This is the "double" in doubly robust.

Variance intuition: the IPS variance is on the residuals, not on the raw rewards. If `r̂` is decent, the residuals are small and the IPS term adds little variance.

### Properties

- **Unbiased** under the correctness-of-either condition.
- **Lower variance than vanilla IPS** when `r̂` is reasonable.
- **Requires a reward model.** This is the operational cost — you have to train `r̂` on the same log data, which doubles the modelling work. For a mature team this is a reasonable price.

DR is the **gold-standard off-policy evaluator** for bandit-feedback problems. Chapter 10's launch gate uses DR as the primary signal, with SNIPS as the variance-friendly check.

### Extensions

- **Self-normalised DR (SNDR, SWITCH-DR).** Combine DR with SNIPS's self-normalisation; reduces variance further. See Wang, Agarwal, Dudík, *Optimal and Adaptive Off-Policy Evaluation in Contextual Bandits*, ICML 2017 and the SWITCH estimator.
- **Doubly-robust for slates / ranks.** The DR-for-slates line (Swaminathan, Krishnamurthy, Agarwal, Dudík, Langford, *Off-policy Evaluation for Slate Recommendation*, NeurIPS 2017; the PseudoInverse estimator). The ranking case is harder because the action space is combinatorial; PseudoInverse exploits per-position additivity. Agarwal et al. SIGIR 2019 integrates PseudoInverse-style estimation with the trust-bias correction.

## POEM — counterfactual risk minimization

### The step from evaluation to learning

Swaminathan & Joachims, *Counterfactual Risk Minimization: Learning from Logged Bandit Feedback*, ICML 2015. The step: once you have an off-policy estimator `V̂(π̂)`, you can optimise it directly with respect to the parameters of `π̂`:

```
π̂* = argmax_θ V̂(π_θ)   subject to a variance regulariser
```

POEM's innovation is the **variance regulariser**:

```
POEM_objective(θ) = V̂_IPS(π_θ) − λ · √(Var̂[π_θ, D] / N)
```

Subtract a confidence-bound-style penalty `λ · (empirical IPS variance)^{1/2}`. This prevents the optimiser from exploiting the *estimate*'s random fluctuations — pushing `π̂` into regions where IPS variance is huge and the apparent value estimate is noise.

### Properties

- **Principled handling of variance.** The regulariser directly penalises uncertainty in the estimator, which protects against exploitation bias.
- **One-step learning.** Unlike the two-step "estimate `θ_k`, then plug into training" from chapter 07, POEM optimises the policy against the counterfactual risk end-to-end.
- **Operationally heavier.** The variance term complicates gradient computation; most production teams start with IPS-LTR (chapter 07) and only escalate to POEM when needed.

### Successor work

- **BanditNet** (Joachims, Swaminathan, de Rijke, ICLR 2018). Combines POEM with deep networks; clarifies the equivariance / translation-invariance issues with IPS gradients for neural policies.
- **Self-normalised counterfactual risk minimisation** (Swaminathan, Joachims, NeurIPS 2015 companion work). Uses SNIPS inside the CRM objective; often more stable.
- **BanditNet / DeepCB variants** (follow-ups across KDD / NeurIPS). Various combinations with contextual bandits (mod-108).

POEM is the direct bridge from mod-107 to mod-108: CRM is "optimise the ranker using off-policy evaluation as the objective"; bandits are "deploy a policy that *collects* the data for the next CRM round". The level-40 engineer should see this as one picture.

## Which estimator in which situation

| Estimator | Bias | Variance | Needs | Use for |
|---|---|---|---|---|
| **IPS** | unbiased | high | propensities | theoretical baseline; rarely shipped |
| **IPS clipped** | low bias | bounded | propensities + clip | sanity check |
| **SNIPS** | consistent | low | propensities | **default evaluator** |
| **DR** | unbiased if either model correct | low–moderate | propensities + reward model | **production launch gate** |
| **SNDR / SWITCH** | consistent, low | lowest | propensities + reward model | high-stakes launch, A/B replacement |
| **PseudoInverse (slates)** | unbiased (slate IPS) | moderate | per-position propensities | slate / list evaluation |
| **POEM** | bounded by variance regulariser | regularised | propensities (training-time) | policy learning, not evaluation |

Practical rule: for the chapter-10 launch gate, compute **SNIPS and DR** on every candidate model. If they agree, confidence is high. If they disagree, debug — that disagreement is the signal that one of the inputs (propensity, reward model) is wrong.

## The "trust-ability" of an OPE result

A result like "this candidate ranker is +3 % on DR-estimated reward" is only trustworthy under several checks:

- **Effective sample size** (ESS = `(Σ w)² / Σ w²` for the importance weights) is a meaningful fraction of N. ESS < 0.1 × N is a red flag; most weight is concentrated on a few tuples.
- **Propensity support.** Every `π̂(a | x) > 0` has `π₀(a | x) > 0`. Compute the fraction of target-policy action-probability that is on actions with `π₀ = 0`; if > 1 % you have support mismatch.
- **Reward-model residual CTR is small.** For DR, if the residuals are large and the IPS correction dominates, the "doubly robust" protection is thinner.
- **Bootstrap confidence intervals** are tight enough to discriminate the candidate from the baseline. A DR estimate of +3 % with a 95 % CI of (−5 %, +11 %) is not a shippable signal.
- **Sanity against the known-good baseline.** DR / SNIPS on the *current production policy* should reproduce its known live metric within tolerance. If it doesn't, the OPE setup is broken, not the candidate.

Chapter 10 codifies these checks into a shippable launch gate.

## Open-source OPE libraries

Three the engineer should know:

- **Open Bandit Pipeline (OBP)** (Saito, Aihara, Matsutani, Narita, *Open Bandit Dataset and Pipeline*, NeurIPS 2021 Datasets & Benchmarks). Python library with IPS, SNIPS, DR, SWITCH-DR, more, plus the Open Bandit Dataset (ZOZOTOWN fashion-retail logs with real logging-policy probabilities). The reference implementation.
- **scikit-counterfactual-estimation** (community). Smaller, simpler; good for teaching.
- **vowpal-wabbit** (Microsoft). The `vw --cb_explore` and friends implement contextual-bandit learning with built-in OPE; the oldest production-grade library in this space.

OBP is the right starting point for an engineer picking up OPE in 2026.

## Summary

- **IPS** is the unbiased-but-high-variance estimator; theoretically clean, operationally fragile.
- **SNIPS** self-normalises the importance weights; consistent, much lower variance, the standard evaluation choice.
- **DR** combines IPS with a direct-method reward model; unbiased if *either* model is correct, often the lowest-variance unbiased estimator you can build.
- **POEM** optimises the policy directly against a variance-regularised counterfactual risk estimate; the training-side counterpart to the evaluation-side DR.
- Trustworthiness checks (ESS, support, bootstrap CIs, baseline reproducibility) are non-negotiable before shipping an OPE-based decision.
- Open Bandit Pipeline is the reference Python implementation; the Open Bandit Dataset is the canonical benchmark log.

Chapter 09 brings in the dataset that lets you *validate* OPE estimators: KuaiRec (Gao et al. CIKM 2022), the rare fully-observed recsys log that gives you ground-truth counterfactual outcomes.
