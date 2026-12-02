# ILOVETOCONBANDITS and the Decision Service Architecture

## Motivation

Chapter 04 built the VW contextual-bandit primitive and the logging-and-replay discipline. What it did not build is the **architecture** that runs them in production. A level-40 engineer has to turn the per-request `--cb_explore_adf` call into a service that:

- Decides in real time (tail latency < 10 ms).
- Logs propensity-structured observations without losing the propensity.
- Trains new policies continuously from those logs.
- Evaluates candidate policies offline before deploying them.
- Deploys new policies without breaking in-flight logging.

Microsoft Research published this architecture end-to-end in two papers:

- **Agarwal, Bird, Cozowicz, Hoang, Langford, Lee, Li, Melamed, Oshri, Ribas, Sen, Slivkins. *A Multiworld Testing Decision Service.* NSDI 2016.** The architectural paper.
- **Agarwal, Hsu, Kale, Langford, Li, Schapire. *Taming the Monster: A Fast and Simple Algorithm for Contextual Bandits (ILOVETOCONBANDITS).* ICML 2014.** The algorithm that drives it.

Together these two papers are the reference blueprint for a production contextual bandit. This chapter builds the mental model in both directions — the ILOVETOCONBANDITS algorithm first, then the Decision Service architecture it lives inside.

## ILOVETOCONBANDITS, at engineer depth

### The problem it solves

Earlier contextual-bandit algorithms — EXP4, Epoch-Greedy, RegressorElimination — had either exponential-in-the-number-of-policies regret bounds, impractical computation per round, or both. ILOVETOCONBANDITS (Agarwal, Hsu, Kale, Langford, Li, Schapire ICML 2014) is the first algorithm that achieves **optimal regret** `O(sqrt(KT · log |Π|))` while running in **polynomial time per round** — specifically `O(T^{1.5})` with periodic policy recomputation, or amortised-linear with lazy updates.

The `log |Π|` term is what makes it practical. Even if the policy class `Π` has `2^100` policies, the regret bound scales with `log |Π| = 100 · log 2 ≈ 70` — small compared to `sqrt(KT)`. The algorithm never enumerates `Π`; it uses an **optimisation oracle** that solves a cost-sensitive-classification problem over `Π` whenever it needs to.

### The algorithm shape

ILOVETOCONBANDITS maintains a distribution `Q_t` over policies in `Π`. At each round:

1. **Sample an action from `Q_t`-weighted exploration.** Compute `π̂_t(a | x_t) = Σ_{π ∈ Π} Q_t(π) · 1{π(x_t) = a}`. This is a mixture-over-policies probability for each action.
2. **Mix with uniform exploration.** Use `p_t(a | x_t) = (1 − μ) · π̂_t(a | x_t) + μ · 1/K` where `μ` is a small (~5 %) uniform-exploration floor. The floor guarantees every arm has at least some probability — overlap.
3. **Observe `r_t`, log `(x_t, a_t, r_t, p_t(a_t | x_t))`.**
4. **Periodically (not every round) re-optimise `Q`.** Solve a convex-optimisation problem over `Q` that minimises regret subject to variance constraints. This is where the policy-space oracle comes in — the optimisation reduces to a sequence of cost-sensitive-classification problems.

The paper calls this scheme **Monster** (hence "Taming the Monster") — the original policy-mixing idea was Epoch-Greedy's monster, tamed into a tractable algorithm.

### What matters for production

Three practical consequences of this structure the engineer should internalise:

- **The policy class `Π` is a hyperparameter.** In VW's implementation, `Π` is parameterised by a supervised learner (linear, logistic, neural). `|Π|` is implicit in the learner's capacity. The algorithm's regret scales with `log |Π|`; a larger, more expressive policy class pays `log(bigger)` more regret.
- **The uniform-exploration floor is not optional.** The `μ · 1/K` floor is what guarantees every arm has at least `μ/K` probability. Without it, the importance weights for underrepresented arms blow up and the policy-mixture math falls apart. For a surface with `K = 10 000` candidate items, `μ = 0.05` gives every arm `p ≥ 5 × 10^{-6}` — small but nonzero.
- **The optimisation oracle is lazy.** Re-optimising `Q` every round would be `O(T^2)` total; the paper does it on an **epoch schedule** (round 1, 2, 4, 8, 16, ...). Between epochs, the mixture is held fixed. This is the "fast" part of the paper's title.

VW's `--cover N` flag is a cheaper approximation of ILOVETOCONBANDITS — it maintains `N` policies (`N = 5` is a common production value) that are updated to approximately cover the regret surface, rather than solving the full optimisation. Empirically `--cover 5 --psi 0.01` performs competitively with the full algorithm on most CB benchmarks and is what the Decision Service uses by default.

## The Decision Service architecture

Agarwal, Bird, Cozowicz et al. NSDI 2016 formalises the five-component architecture that a production contextual bandit needs:

```
                     ┌──────────────┐
                     │   Policy     │
                     │   Store      │
                     │ (versioned)  │
                     └──────┬───────┘
                            │ latest policy
                            ▼
    request  ──────▶  ┌──────────────┐  ──────▶ response
                      │  Explore &   │           (action + probs)
                      │  Serve       │
                      └──────┬───────┘
                             │ (x, a, p, policy_version, request_id)
                             ▼
                      ┌──────────────┐
                      │  Join Log    │ ◀────── reward events
                      │ (with reward)│         (by request_id)
                      └──────┬───────┘
                             │ joined log
                             ▼
                 ┌─────────────────────────┐
                 │  Online Learner / OPE   │
                 │   (VW --cb_explore_adf) │
                 └────────┬────────────────┘
                          │ new policy
                          ▼
                     ┌──────────┐
                     │ Deploy / │
                     │  Review  │
                     └──────────┘
```

Each component solves one problem; the paper's main contribution is that they are a *composable set* — you can swap any one component (replace VW with a from-scratch learner, replace join log with Kafka, replace explore-and-serve with a different CB algorithm) without breaking the others, as long as the logging contract from chapter 04 is honoured.

### Component 1 — explore-and-serve

This is where VW's `--cb_explore_adf` lives. The request comes in with context `x_t`, the current policy produces a distribution over actions, an action is sampled from the distribution, and the triple `(x_t, chosen action, decision-time propensity)` is written to the log before the response is returned.

Production knobs:

- **Tail-latency SLA.** The CB inference has to meet the surface's p99 latency. VW is CPU-only and fast; a `--cb_explore_adf --cover 5` inference on a few hundred candidate actions is sub-millisecond. If your reward model is a deep network, inference moves to a GPU box and the explore-and-serve layer talks to it over a local RPC.
- **Fail-open to a default policy.** If the policy service is down, serve from a frozen fallback policy (usually the previous deployed version). Do not serve uniformly-random traffic to users during an outage; the exploration regret budget is finite.
- **Idempotency.** The decision for request `request_id` must be deterministic given `(request_id, policy_version, feature_snapshot)`. If the explore-and-serve layer is retried by the upstream, the retry must produce the same decision — otherwise the log's chosen-action claim does not match what the user actually saw.

### Component 2 — the join log

The join log is the system of record. A row is written when:

```
join({x_t, a_t, p_t, policy_version, request_id},
     {reward_t})   ──▶ joined row
```

The reward side arrives asynchronously (a click five minutes later, a purchase an hour later). The join operates on a fixed window — the paper suggests a window from decision time to decision time + reward-join-deadline, typically between 5 minutes (click signals) and 24 hours (conversion signals). After the deadline, the row is written with `r = 0` if no reward has arrived, and the row becomes immutable.

Production knobs:

- **At-least-once vs. exactly-once delivery.** At-least-once with deduplication by `request_id` is the operationally safe choice; exactly-once is expensive and most teams don't need it.
- **Fault isolation between decision and reward.** A reward-logging outage must not break decision-logging (or you lose both halves of the row). The paper argues for independent pipelines.
- **Schema versioning.** The context-feature schema changes over time. Mix old and new schemas in the join log explicitly; downstream training code has to handle both.

### Component 3 — the online learner

VW's `--cb_explore_adf` operating on the joined log. The learner runs in two modes:

- **Continuous training (CT).** VW streams through new log data and updates the policy incrementally. New policy versions are pushed to the policy store every N minutes or every M rows.
- **Full retraining.** On a daily cadence (or after a feature-schema change), the learner retrains from scratch on a sliding window of the join log. The result overrides the CT-trained policy.

The CT loop is what makes the system adaptive on short timescales (a surface drift on the hour); the full retrain is what prevents drift accumulation over weeks.

### Component 4 — offline policy evaluation

The replay machinery from chapter 04. Given a candidate policy `π̂` and the join log, compute SNIPS / DR estimates of `V(π̂)`; compare to `V(π₀)` (the production policy, which is also SNIPS-estimated from the same log as a sanity check); produce the launch-gate scorecard from mod-107 chapter 10.

The Decision Service exposes this as a service — a candidate policy artefact is submitted, the OPE pipeline runs against the current log window, and a pass/fail-plus-reasoning report comes out. This is how new policies are approved for deployment.

### Component 5 — the policy store and deployment

The policy store is versioned: every deployed policy has a version ID that the explore-and-serve layer records on every log row. Deployment is a canary pattern:

- **Shadow mode.** The new policy's outputs are logged alongside the current policy's, but only the current policy's outputs are returned to users. No user impact; purely monitoring.
- **Canary.** A small traffic slice (1 – 5 %) sees the new policy; the rest sees the old. Log rows include a `policy_version` field so downstream analysis can compare.
- **Full rollout.** The new policy takes 100 % of traffic. The old version remains in the policy store as a rollback target.

Production knob: the **policy-version-in-log** is non-negotiable. Without it, a candidate policy evaluated against yesterday's log is being compared to a mix of yesterday's production policy and whatever had been canary'd — the comparison is meaningless.

## What the Decision Service pattern buys

Three operational properties that distinguish it from "run VW on your logs":

### 1. Replayability of any experiment

Because every log row carries `policy_version` and `propensity`, any historical period can be replay-evaluated for any candidate policy. "What would policy X have earned last Tuesday?" is a query, not a project.

### 2. Multiple simultaneous experiments on the same log

The paper's "Multiworld Testing" naming refers to this: the same join log can simultaneously support OPE evaluation of dozens of candidate policies, as long as all of their actions fall in the support of the logging policy. Teams can test ideas in parallel without renting separate traffic slices.

### 3. Explicit separation of "did we learn from this impression" and "did we serve correctly"

The join log is the serving side; the online learner is the training side. The two are coupled only through the join log's schema — not through shared code. A training outage doesn't cause a serving outage; a serving outage halts learning but does not corrupt the log.

## Where the Decision Service pattern reaches its limits

- **Slates.** The single-action structure of VW's `cb_explore_adf` doesn't naturally cover slate problems. Decision Service papers reference slate-CB (VW's `--slates`) but the tooling is less mature than the single-action tooling; chapter 06 explains why slate-RL is the usual production answer.
- **Long-horizon state.** Decisions at round `t` are assumed to be independent of decisions at round `t−1` (modulo whatever's in the context features). For sequential engagement (multi-impression session dynamics), full-RL (chapter 08) handles state transitions explicitly.
- **Human-in-the-loop policies.** Decision Service assumes the policy can be fully automated. Policies that include human review loops (editorial surfaces, high-risk domains) need additional infrastructure outside the DS pattern.

## Implementation sketch — a mini Decision Service

A minimal Decision Service in Python, enough to run exercise 03:

```python
class DecisionService:
    def __init__(self, policy, join_log, policy_store):
        self.policy = policy          # has .predict(ctx) -> (action, probs)
        self.join = join_log          # has .write(decision), .join(rewards)
        self.store = policy_store     # versioned policy artefact store

    def serve(self, request):
        ctx = request.context
        action, probs = self.policy.predict(ctx)
        decision = {
            "request_id": request.id,
            "timestamp": request.ts,
            "context": ctx,
            "action_set": request.actions,
            "chosen_action": action,
            "propensity": float(probs[action]),
            "propensity_vector": probs.tolist(),
            "policy_version": self.policy.version,
        }
        self.join.write(decision)
        return action

    def observe_reward(self, request_id, reward):
        self.join.add_reward(request_id, reward)

    def train_candidate(self, window):
        log = self.join.read(window)
        candidate = fit_cb(log)        # VW or equivalent
        return candidate

    def ope_candidate(self, candidate, window):
        log = self.join.read(window)
        return snips_dr_report(candidate, log)

    def deploy(self, candidate):
        self.store.register(candidate)
        self.policy = candidate
```

Exercise 03 builds this skeleton and exercises its OPE path end-to-end on a synthetic recsys workload.

## Summary

- **ILOVETOCONBANDITS** (Agarwal, Hsu, Kale, Langford, Li, Schapire ICML 2014) is the first contextual-bandit algorithm to achieve optimal regret `O(sqrt(KT · log |Π|))` with polynomial per-round compute. VW's `--cover` flag is its production approximation.
- The **Multiworld Testing Decision Service** (Agarwal, Bird, Cozowicz, Hoang, Langford, Lee, Li, Melamed, Oshri, Ribas, Sen, Slivkins NSDI 2016) formalises the five-component architecture every production CB needs: explore-and-serve, join log, online learner, OPE, policy store + deployment.
- Non-negotiable production discipline: log propensity inline at decision time; store `policy_version` on every row; use a fixed reward-join window; separate serving and training fault domains.
- The architecture buys three properties no ad-hoc CB pipeline gets: replayability of historical periods, simultaneous testing of multiple candidate policies, and clean separation between serving and training infrastructure.
- Where the pattern breaks: slate action spaces (chapter 06), long-horizon state dynamics (chapter 08).

Chapter 06 moves from single-action contextual bandits to **slate** problems — recommending a set of `K` items — starting with the SlateQ decomposition that avoids the combinatorial-action-space blowup.
