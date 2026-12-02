# Vowpal Wabbit Contextual Bandit — Logging and Replay

## Motivation

LinUCB (chapter 03) is a specific algorithm with a specific reward model (linear). A production contextual bandit needs to accommodate any reward model the team has lying around — a logistic regressor, a gradient-boosted tree, a deep DLRM head. **Vowpal Wabbit (VW)** (Microsoft Research; John Langford et al.) is the library that implements this through a **reduction from contextual-bandit learning to supervised learning** — a design that lets the CB layer treat any regressor as a black box.

VW is the de-facto industry contextual bandit. It is what the Multiworld Testing Decision Service (chapter 05) runs on top of; it is what Microsoft's Personalizer product uses underneath; it has been in production at Microsoft, Yandex, and open-source users since ~2013. This chapter builds the mental model of how VW turns CB into supervised learning, and — as importantly — the **logging-and-replay discipline** without which no CB in production actually works.

The second half of the chapter is the discipline, not the library. Even if you replace VW with a from-scratch LinUCB or a pytorch CB loop, the logging and replay rules are the same. Internalise them here.

## Why reductions matter

LinUCB couples the exploration mechanism (optimism-under-uncertainty via inverse covariance) tightly to the reward model (linear ridge regression). If you want a nonlinear reward model, LinUCB doesn't help — you have to re-derive the confidence bounds, which is an open research problem for most reward-model families.

A **reduction** separates the two concerns. VW's `--cb_explore_adf` (the production contextual-bandit-explore flag) implements the following structure:

```
supervised regressor  ←────────── cost-sensitive classification problem
                                  ↑
contextual bandit     ────────→   (constructed round by round from CB history)
```

The CB-to-cost-sensitive reduction (Langford & Zhang NIPS 2007; Dudík, Langford, Li ICML 2011; later Agarwal et al. ICML 2014) says: *given a contextual-bandit log with known propensities, turn each observation into a cost-sensitive-classification example and feed it to any supervised learner that can minimise expected cost.* The supervised learner's quality controls the regret; the propensity structure of the log controls the unbiasedness.

The practical consequence: VW ships with ~10 supervised learners (linear, logistic, neural networks via `--nn`, factorisation machines, tree boosting via plugin), and any of them can be the reward-model backbone of the CB. You pick the learner for your reward model's shape; the CB machinery is unchanged.

## The IPS reduction, step by step

The simplest reduction — Inverse Propensity Scoring — produces a cost-sensitive-classification example from each CB observation:

```
Logged observation:     (x_t, a_t, r_t, p_t)      where p_t = π₀(a_t | x_t)
Cost-sensitive example: context = x_t
                        for each action a in action set:
                            cost[a] = { -r_t / p_t   if a == a_t
                                      { 0            otherwise
```

The supervised learner is asked to predict the per-action cost; at inference it picks `argmin_a cost(x)` as the recommended action. The negation (`-r_t`) turns a reward-maximisation problem into a cost-minimisation problem (so cost-sensitive classification machinery applies).

Two properties of this reduction are worth staring at:

- **Unbiased.** `E[cost[a] | x] = -E[r | x, a] · (P(a_t = a | x) / p_t) = -E[r | x, a]` under the propensity-weighted construction. The supervised learner is fit on an unbiased estimate of the per-action reward.
- **High variance.** When `p_t` is small (the logging policy almost never played action `a_t`), the cost for that example is huge — the gradient from that one observation can swamp thousands of others. Chapter 08 of mod-107 is where we met this; the fix is the same here (clip `1/p_t` at a cap, switch to SNIPS, or move to DR).

VW implements several variants of this reduction behind flags:

- `--cb_type ips` — plain IPS.
- `--cb_type dr` — doubly robust; uses an estimated reward model as a control variate.
- `--cb_type mtr` — multi-task regression; fits a reward model directly without the IPS reweighting (biased but lower variance, often best in practice).

The flag is a one-token decision and VW's docs recommend `mtr` as the production default; `dr` for when variance matters; `ips` only for didactic clarity.

## The `--cb_explore_adf` contract

`cb_explore_adf` is VW's action-dependent-features contextual bandit — "adf" meaning the action set varies per round (e.g., the candidate pool). Example input line:

```
shared |user age:25 geo=US
0:0.5:0.2 |action title="cooking video 42" category=food
|action title="sports clip 7" category=sports
|action title="news article 3" category=news
```

Parsed:

- `shared` — features of the context (user + request), shared across all candidate actions.
- Each `|action ...` block — features of one candidate arm.
- The `0:0.5:0.2` prefix on the first action means "this action was the one chosen (`0` = index 0), the cost was `0.5` (so reward `-0.5`), and the logging-policy propensity was `0.2`". The other actions have no cost / propensity — they were not chosen.

VW consumes these lines in a streaming fashion, fits the underlying regressor incrementally, and when asked to make a choice (`vw --cb_explore_adf --predict`) outputs a per-action probability distribution over the action set — the **output propensities**.

### Four exploration policies VW implements

VW's `--cb_explore_adf` supports several exploration strategies, flagged separately from the underlying reduction:

- `--epsilon ε` — ε-greedy: with probability `1 − ε` pick the regressor's argmin-cost action, with probability `ε` uniformly randomise over all actions. Cheap, hard to break, the production default.
- `--bag N` — bootstrap-bagging Thompson sampling: train `N` versions of the regressor on bootstrap samples, play the greedy action from a uniformly sampled bag. Approximates full Thompson sampling.
- `--cover N` — a covering-exploration scheme (Agarwal et al. ICML 2014 — the ILOVETOCONBANDITS algorithm from chapter 05), which constructs a small set of policies that together "cover" the uncertainty surface.
- `--softmax --lambda λ` — softmax over scores with temperature `1/λ`. Simple to tune, gives a smooth exploration distribution.

Each strategy produces a different output-propensity distribution — the four flags are, in effect, four different implementations of the exploration primitives from chapter 02. Picking between them is the production trade-off of chapter 05's standard.

## The logging-and-replay discipline

The library is optional. **The discipline is not.** A contextual bandit that does not log the propensity under which each decision was made cannot be evaluated off-policy, cannot be unbiasedly retrained, and cannot be compared against alternatives — which means it cannot be shipped except in the trivial case where the current policy *is* the only policy anyone will ever consider.

### What the log must contain

For every served request, write a single row:

```
timestamp, request_id, user_id, context_features, action_set, chosen_action,
reward, policy_version, propensity_of_chosen_action, propensity_vector
```

Four of these are non-negotiable:

1. **`context_features`** — the exact features the model saw. Reconstructing from "the request parameters" post-hoc is where every team eventually has a data incident (feature pipeline changed, logs don't match training). Log the actual feature vector the model consumed.
2. **`chosen_action`** — straightforward.
3. **`reward`** — joined after the fact once the user interaction completes. mod-103 chapter 05's feature-store discipline applies: define a reward-join window (e.g., 30 minutes for clicks, 24 hours for purchases), and after the window, write the row to the log regardless of whether the reward fired. A missing reward is `r = 0`, not a dropped row.
4. **`propensity_of_chosen_action`** — the probability the logging policy assigned to the action it actually chose, at the moment it chose it. This is the one most teams get wrong, usually by logging `propensity = 1.0` under a deterministic policy or by computing the propensity *after* a policy update has shifted the distribution.

The fifth — **`propensity_vector`** (the full distribution over all candidate actions) — is nice-to-have for slate OPE (chapter 06) and for debugging. For single-action CB, the chosen-action propensity is sufficient.

### Why the propensity must be the *logging-time* propensity

A CB decision at time `t` is made by policy `π₀_{version_t}`. The propensity `π₀_{version_t}(a_t | x_t)` is a snapshot of that policy's distribution at time `t`. If the policy is updated at time `t + 1` to `π₀_{version_{t+1}}`, re-computing the propensity using the new policy's distribution is **wrong**: the reward `r_t` was observed under the old policy, and the OPE math relies on the pairing `(action, reward, propensity-that-chose-the-action)`.

The operational pattern: log the propensity *inline* at decision time. Do not try to reconstruct it from "the model version at time t" because by the time you do that, you have lost race conditions (requests in flight across a deploy), truncation (the reward is logged by a different service with a different model version), and numerical drift (floating-point sampling is not deterministic across machines). VW's `--cb_explore_adf --predict` outputs the full distribution; log it as part of the response and treat it as ground truth.

### Counterfactual replay

Once logs with correct propensities exist, **counterfactual replay** evaluates candidate policies offline:

```
For each logged observation (x_t, a_t, r_t, p_t):
    For each candidate policy π̂:
        Compute π̂(a_t | x_t)
        Contribute (π̂(a_t | x_t) / p_t) · r_t  to the IPS estimator for π̂
```

This is exactly SNIPS / IPS / DR from mod-107 chapter 08 applied to CB logs. Two constraints that matter here:

- **Replay is honest only when the log is honest.** A CB log with deterministic logging (`p_t = 1.0` always) cannot replay-evaluate any candidate different from the logging policy. A CB log with a correct stochastic policy can replay-evaluate any candidate whose action-support is covered.
- **Variance scales with policy distance.** Candidate policies that look like the logging policy have low-variance replay estimates; candidates that choose very differently have high-variance estimates. Effective sample size `ESS = (Σ w)² / Σ w²` where `w = π̂ / p` tells you how trustworthy the replay is per candidate.

The replay evaluation is what chapter 05 of this module wraps into the Decision Service's offline policy evaluation. For the engineer at this level, it is what you run every time you consider deploying a new CB policy.

### The Yahoo! WWW 2010 special case

Li et al. (chapter 03) used a **uniformly-random logging policy** on Yahoo! Front Page, which gives `p_t = 1/K` for every observation. Under uniform logging, importance weights are all `K`, variance is minimal, and replay is nearly as trustworthy as A/B. This is sometimes called **unbiased offline evaluation** or the **replayer**, and Li, Chu, Langford, Wang's companion paper (Li, Chu, Langford, Wang, WSDM 2011 "Unbiased Offline Evaluation of Contextual-Bandit-Based News Article Recommendation Algorithms") formalises it.

Uniform logging is beautiful theoretically but expensive operationally — every impression is maximally random, which maximises regret. In production the compromise is a small **exploration arm** (say 1 – 5 % of traffic) running uniform-or-near-uniform logging, while the rest of traffic runs the exploit policy. The uniform slice produces OPE-grade data; the exploit slice produces revenue. This architecture is what chapter 05's Decision Service formalises.

### The common bugs

Four bugs that recur in every team's first CB deployment:

- **Deterministic propensity leak.** A policy wrapper picks argmax deterministically but logs `p = 1.0`. Any OPE estimator with these logs returns an unbiased estimate *of the logging policy's reward* and a garbage estimate of any other policy (division by 1 doesn't correct for anything).
- **Propensity-after-update race.** The policy is updated between the decision and the log-write; the log-write pulls the current propensity, not the decision-time propensity. Fix: log propensity inline at decision time.
- **Reward-join dropouts.** The reward join runs with an unbounded window; late-arriving rewards shift the dataset; model training uses a snapshot that excludes them. Define a fixed window, write rows with `r = 0` if no reward fires by the deadline, and stop retroactively updating.
- **Feature-pipeline skew.** Training reads features from one pipeline; serving reads from another. CB is especially sensitive because propensity mismatches compound through importance weights. mod-103 chapter 07's training-serving skew check applies here verbatim.

Exercise 02 is where these bugs hit; fix each one on a small VW CB simulator and build the integration tests that catch them going forward.

## A `--cb_explore_adf` worked example

A minimal end-to-end VW CB loop:

```bash
# Training (streaming)
cat cb_log.txt | vw --cb_explore_adf --epsilon 0.1 --cb_type mtr \
    -q sa -f cb_model.vw --save_resume

# Serving (predict probabilities)
echo "shared |user age:25 geo=US
|action title='video A' cat=food
|action title='video B' cat=sports" | \
    vw -i cb_model.vw --cb_explore_adf --testonly -p stdout
```

The `-q sa` flag is a feature-interaction flag — construct cross-products between `shared` features and `action` features. For recsys, this is almost always what you want; user × item interactions are the whole game.

The `--save_resume` flag writes the full model + optimiser state, so a training job that crashes can resume from the checkpoint rather than re-reading the whole log. VW is designed for streaming training over gigabyte-scale CB logs; a few hours of impressions is a model refresh.

## Where VW stops helping

VW's CB layer is single-action. Slate problems — "recommend a set of 10 items, reward is a function of the whole set" — need the slate-RL machinery of chapters 06 – 07. VW does have `--slates` (Slate Contextual Bandit; Swaminathan et al. NeurIPS 2017), but the algorithm space for slates is larger than VW alone covers; chapters 06 – 07 build the two canonical production recipes.

VW's CB layer is also not stateful. For recsys surfaces where the current recommendation affects future user state (long-horizon engagement, next-session return), chapter 08's ReAgent / Horizon stack is the production option. The CB-vs-RL decision is chapter 09's exploration standard.

## Summary

- Vowpal Wabbit implements contextual bandits as a **reduction** to supervised learning: each CB observation becomes a cost-sensitive-classification example and any supervised learner can be the regressor backbone. Flags select the exploration strategy (`--epsilon`, `--bag`, `--cover`, `--softmax`) independently from the reward-model reduction (`--cb_type ips | dr | mtr`).
- The CB **log** must contain context, chosen action, reward, and the **logging-time propensity**; propensity is computed inline at decision time, not reconstructed from the model version post-hoc.
- **Counterfactual replay** uses the logged `(x, a, r, p)` tuples to evaluate candidate policies offline — the same SNIPS / IPS / DR machinery from mod-107 chapter 08, now applied to CB rather than LTR logs.
- Four recurring production bugs: deterministic-propensity leak, propensity-after-update race, reward-join dropouts, feature-pipeline skew. The integration tests that catch them belong in the mod-111 CT pipeline.
- VW's CB layer is single-action and non-stateful. Slate problems and long-horizon engagement escalate to chapters 06 – 08.

Chapter 05 wraps the VW CB primitives into the production architecture that Microsoft Research calls the Multiworld Testing Decision Service, along with the ILOVETOCONBANDITS algorithm that drives its exploration strategy.
