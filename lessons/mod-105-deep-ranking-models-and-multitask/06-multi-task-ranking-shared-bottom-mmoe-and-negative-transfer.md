# Multi-Task Ranking — Shared Bottom, MMoE, and Negative Transfer

## Motivation

Chapters 02–05 built single-task rankers: one backbone, one head, one target. Chapter 01 flagged the production reality: real rankers are **multi-task**. A YouTube ranker predicts `p(click)` *and* `p(watch > 30 s)` *and* `p(like)` *and* `p(dislike)` *and* `p(subscribe)`. A Taobao ranker predicts `p(click)` *and* `p(conversion)` *and* `p(add-to-cart)`. A LinkedIn feed ranker predicts `p(react)` *and* `p(share)` *and* `p(comment)` *and* `p(apply)`. Each head is combined into a single surface-level ordering by a business-metric-weighted sum (mod-101 chapter 05); the architectural question is how the heads share representation with each other.

This chapter builds the foundations of multi-task ranking:

1. **Shared bottom** — the baseline. One backbone, `T` task-specific heads. Caruana, *Multitask Learning*, Machine Learning 1997.
2. **MMoE** — the first widely-adopted response to negative transfer. Ma, Zhao, Yi, Chen, Hong, Chi, *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts*, KDD 2018.
3. **Negative transfer**, the failure mode these architectures fight.

Chapters 07 (PLE) and 08 (ESMM) specialise further — PLE for extreme negative transfer regimes, ESMM for the specific CTR × CVR entire-space problem. Both inherit the shared-bottom vocabulary this chapter establishes.

## Why multi-task

Three reasons a ranker is trained multi-task rather than single-task:

- **Business-metric calibration.** No single engagement signal captures what the business wants. Clicks over-optimise click-bait; watch-time over-optimises long videos; likes over-optimise bland positive-affect content. The level-40 business-metric contract (mod-101 chapter 05) lists three-to-ten engagement signals; the ranker must predict each.
- **Data efficiency.** A head that has few labels (e.g. `p(subscribe)`, with maybe 1 in 1000 impressions receiving a subscribe) benefits from the shared representation learned by the data-rich head (`p(click)`). Multi-task learning is a sample-efficient regime for rare labels.
- **Single-pass serving.** Serving `T` separate rankers at 10 ms each costs `T × 10 ms` end-to-end; one shared-bottom ranker with `T` heads costs ~10 ms + `T × (head latency)` which is dominated by the shared backbone. At serving, multi-task is a cost optimisation.

## The shared-bottom baseline

The shared-bottom architecture is the simplest possible multi-task ranker:

```
                     ┌──────────────────┐
                     │  Shared backbone │
                     │  (DLRM, DCN v2,  │
input features ────▶ │   DeepFM, etc.)  │
                     └────────┬─────────┘
                              │
             ┌────────────────┼────────────────┐
             ▼                ▼                ▼
     ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
     │ Task 1 head  │ │ Task 2 head  │ │ Task T head  │
     │ (MLP)        │ │ (MLP)        │ │ (MLP)        │
     └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
            ▼                ▼                ▼
          ŷ_1              ŷ_2              ŷ_T
```

Formally:

```
h = Backbone(x)                           # shared representation ∈ R^d
ŷ_t = Head_t(h)  for t = 1 … T            # per-task prediction
L = Σ_t w_t · BCE(ŷ_t, y_t)               # weighted multi-task loss
```

The weights `w_t` are hyperparameters, typically set to balance the magnitude of the losses (which can differ by orders of magnitude for tasks with different base rates). Learnable task-weight schemes (Kendall, Gal & Cipolla, *Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics*, CVPR 2018, called **uncertainty weighting**) are an option; they parameterise `w_t` as a function of a learnable per-task log-variance.

### When shared-bottom works

The shared-bottom baseline is adequate when:

- **Tasks are strongly correlated.** All tasks are "variants of the same underlying intent" — e.g. `p(click)` and `p(click-then-stay)` on a content surface. The shared representation captures most of what each task needs.
- **Capacity is limited.** When the shared backbone is small and each head has few parameters, there is not enough capacity for tasks to over-specialise. The shared representation is forced to compromise, and the compromise is usually good enough.
- **Data imbalance is severe.** A head with very few labels is mostly going to use the shared representation as-is; task-specific architectures don't help when there is nothing to specialise on.

### Where shared-bottom fails — negative transfer

**Negative transfer** is the name for the failure mode where training on multiple tasks *hurts* one of the tasks relative to training it alone. The shared backbone has to compromise its representation across the tasks, and if the tasks are weakly correlated (or anti-correlated), the compromise damages at least one of them.

Classic observations in the literature (Ma et al. 2018; Tang et al. 2020):

- **Task-correlation threshold.** If two tasks' per-sample residuals (after their optimal single-task models) are correlated above ~0.5, shared-bottom usually helps both. Below that, at least one task is worse off. In production recsys, click and watch-time have correlation ≈ 0.6 – 0.7 (shared-bottom helps); click and conversion have correlation ≈ 0.2 – 0.3 (shared-bottom often hurts).
- **Loss-weight sensitivity.** Shared-bottom is highly sensitive to the task weights `w_t`. Doubling `w_click` can halve the AUC on `p(conversion)`. Hand-tuning the weights becomes a game of whack-a-mole as the task set changes.
- **Gradient conflict.** When the gradients of task-specific losses point in opposite directions in the shared backbone's parameter space, the shared backbone averages them — moving in a direction that is useless to both.

The negative-transfer regime is what MMoE and PLE are designed to fix.

## MMoE — Multi-gate Mixture-of-Experts

Ma et al. KDD 2018 propose **MMoE**: replace the single shared backbone with a *bank of expert networks*, and let each task learn its own *gating network* over the experts. Each task reads a task-specific weighted combination of the experts, so tasks can share parameters where helpful and specialise where not.

### Architecture

```
                          ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
                          │   Expert 1   │  │   Expert 2   │  │   Expert E   │
input features ────▶      │   (MLP)      │  │   (MLP)      │  │   (MLP)      │
                          └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
                                 │                 │                 │
                     ┌───────────┼─────────────────┼─────────────────┤
                     │           ▼                 ▼                 ▼
                     │                     concatenated bank of expert outputs
                     ▼
              ┌───────────────┐    ┌───────────────┐          ┌───────────────┐
              │ Gating net 1  │    │ Gating net 2  │          │ Gating net T  │
              │ softmax over  │    │ softmax over  │  …       │ softmax over  │
              │ E experts     │    │ E experts     │          │ E experts     │
              │ reads x       │    │ reads x       │          │ reads x       │
              └──────┬────────┘    └──────┬────────┘          └──────┬────────┘
                     │                    │                          │
                     ▼                    ▼                          ▼
             weighted sum of        weighted sum of             weighted sum of
             expert outputs         expert outputs              expert outputs
                     │                    │                          │
                     ▼                    ▼                          ▼
             ┌───────────┐         ┌───────────┐              ┌───────────┐
             │ Head 1    │         │ Head 2    │              │ Head T    │
             └─────┬─────┘         └─────┬─────┘              └─────┬─────┘
                   ▼                     ▼                          ▼
                  ŷ_1                   ŷ_2                        ŷ_T
```

Formally, with `E` experts and `T` tasks:

```
# Experts — each is an MLP or shared backbone module
e_i = Expert_i(x)    for i = 1 … E       # e_i ∈ R^d

# Per-task gating networks
g_t(x) = softmax(V_t · x)               # g_t ∈ R^E  (one scalar per expert, sums to 1)

# Task-specific weighted sum of experts
h_t = Σ_i g_t(x)[i] · e_i                # h_t ∈ R^d

# Per-task head
ŷ_t = Head_t(h_t)
```

Two architectural points:

1. **Experts are shared across tasks.** All `T` gating networks read the same bank of `E` experts; experts' parameters are updated by gradients from every task. This is where the sample-efficiency gain over independent per-task networks comes from.
2. **Gates are task-specific.** Each task's `g_t` learns which experts to attend to. If task 1 and task 2 are strongly correlated, their gates will converge on overlapping expert distributions. If they are weakly correlated, their gates diverge and the tasks effectively route through different experts — avoiding the negative transfer that would plague a single shared backbone.

### Why "multi-gate" (and not single-gate)

The original mixture-of-experts (Jacobs, Jordan, Nowlan, Hinton, *Adaptive Mixtures of Local Experts*, Neural Computation 1991) has a *single* gate over the experts. Ma et al.'s contribution is to argue that in a multi-task setting, each task needs **its own gate** — otherwise you're back to a shared representation (one gate → one weighted-expert vector → shared across tasks).

The "multi-gate" is the specific MMoE insight: `T` gates, shared experts. MoE-with-one-gate is the Mixture-of-Experts Tower (MoT) baseline Ma et al. compare against; MMoE beats it on their synthetic + Google-production benchmarks.

### MMoE hyperparameters

- **Number of experts `E`.** Typical 4 – 16. Too few collapses to shared-bottom; too many is sample-inefficient. The paper's Google deployment uses 8.
- **Expert architecture.** Each expert is a small MLP — one or two layers, `d_expert` typically 256 – 512.
- **Gate temperature.** Softmax over experts; the default temperature is 1.0. Lowering temperature pushes toward hard assignment (sparse routing); raising it pushes toward uniform assignment.
- **Gate inputs.** The gating network reads the *raw input* `x` or the *expert-bank output* or a *projection* of `x`. Ma et al. use the raw input; later papers (Tang et al.'s PLE in chapter 07) revisit this.

### MMoE in PyTorch

```python
import torch
import torch.nn as nn


class Expert(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.mlp(x)


class MMoE(nn.Module):
    def __init__(self, in_dim, expert_dim, num_experts, num_tasks, head_sizes=(128, 64)):
        super().__init__()
        self.experts = nn.ModuleList(
            [Expert(in_dim, expert_dim) for _ in range(num_experts)]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(in_dim, num_experts) for _ in range(num_tasks)]
        )
        heads = []
        for _ in range(num_tasks):
            layers, prev = [], expert_dim
            for h in head_sizes:
                layers += [nn.Linear(prev, h), nn.ReLU()]
                prev = h
            layers += [nn.Linear(prev, 1)]
            heads.append(nn.Sequential(*layers))
        self.heads = nn.ModuleList(heads)
        self.num_experts = num_experts
        self.num_tasks = num_tasks

    def forward(self, x):
        # Experts: stack their outputs into (B, E, D)
        e = torch.stack([expert(x) for expert in self.experts], dim=1)
        y = []
        for t in range(self.num_tasks):
            g = torch.softmax(self.gates[t](x), dim=-1)                  # (B, E)
            h = torch.einsum("be,bed->bd", g, e)                         # (B, D)
            y.append(torch.sigmoid(self.heads[t](h)).squeeze(-1))
        return y        # list of (B,) tensors, one per task
```

In production this is placed on top of a shared ranker backbone (DLRM / DCN v2 feature-interaction output) — the `in_dim` is the backbone's output dimension, not the raw feature dimension.

## Loss construction for multi-task

The multi-task loss is a weighted sum:

```
L = Σ_t w_t · BCE(ŷ_t, y_t)
```

Three practical patterns for choosing `w_t`:

### Static weights

Hand-picked so each task's loss contributes roughly equally in magnitude. For a two-task CTR + CVR model with click rate 5 % and conversion rate 0.5 %, the raw BCE losses can differ by 10× — equal weighting is unbalanced. Typical fix: scale weights inversely to the task base rate, then tune.

### Uncertainty weighting

Kendall et al. CVPR 2018 parameterise `w_t = 1 / (2 σ_t²)` with a learnable `log σ_t²`:

```
L = Σ_t [ 1/(2 σ_t²) · BCE(ŷ_t, y_t) + log σ_t ]
```

The `log σ_t` term prevents the model from trivially pushing all `σ_t → ∞`. Learnable weights adapt during training: harder tasks get larger `σ`, hence smaller loss weight, automatically.

### GradNorm (Chen, Badrinarayanan, Lee, Rabinovich, *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks*, ICML 2018)

Dynamically adjust weights so that each task's gradient norm on the shared layers remains at the same magnitude. More involved to implement (needs a second backward pass), but produces stable training on strongly imbalanced task sets.

In practice: start with static per-base-rate weights, upgrade to uncertainty weighting if task-set changes become frequent, consider GradNorm only on heavily imbalanced deployments.

## Diagnosing negative transfer

A level-40 engineer should own a per-task-regression dashboard:

- **Per-task AUC vs single-task baseline.** Train each task as a single-task model, report AUC. The multi-task AUC for the same task must be ≥ single-task; otherwise, negative transfer is active on that task.
- **Per-task log-loss.** AUC can disguise calibration regressions; log-loss catches them.
- **Gate entropy (MMoE-specific).** Report `H(g_t)` for each task. If all `g_t` collapse to the same distribution, MMoE has reduced to shared-bottom and MMoE's benefit is lost. If gates are very different, specialisation is happening.
- **Task-weight sweep.** On a quarterly cadence, re-tune `w_t`. Business-metric weights drift as surfaces mature.

If negative transfer persists after re-tuning weights and MMoE routing is collapsing, escalate to PLE (chapter 07).

## Common failure modes

- **Gate collapse.** All gates converge on one or two experts; the rest of the experts receive little gradient and become useless. Fix: add L2 regularisation on the gates' output distribution (encouraging entropy), or use a hard mixture (top-k gating) that forces expert utilisation.
- **Task-weight dominance.** One task's loss magnitude dominates; the shared bottom (and experts) are over-fit to it. Fix: normalise losses before weighting, or switch to uncertainty weighting.
- **Head over-capacity.** If each task's head is deep, task-specific capacity can over-fit despite MMoE sharing. Fix: start with shallow heads (two layers) and only add depth with a per-task-regression rationale.
- **Label leakage across tasks.** If task 2's label is derivable from task 1's (e.g. `like` implies `click`), training on both independently is fine, but any feature engineering that leaks the label will be caught. ESMM (chapter 08) is the architecture that intentionally exploits such a dependency.

## What this chapter has not covered

- **PLE** — the task-shared vs task-specific expert split that fixes MMoE's "experts collapse to shared-bottom" failure mode under severe negative transfer. Chapter 07.
- **ESMM** — the entire-space factorisation for CTR × CVR that handles sample-selection bias. Chapter 08.
- **MoE routing at scale** — top-k gating, load balancing, expert parallelism. Primarily LLM-scale concerns; for recsys MMoE/PLE deployments, standard dense softmax gating works at reasonable `E`.
- **Serving-time cost of multi-task heads.** Mod-111 serving chapter; at `T = 5`, `E = 8`, the overhead is typically 5–15 % on top of the shared backbone cost.

## Summary

- **Multi-task ranking is the production default**: one ranker, `T` heads, one combined business score. The architectural question is how the backbone representation is shared across tasks.
- The **shared-bottom baseline** — one backbone, `T` task-specific heads — works when tasks are strongly correlated but suffers **negative transfer** when they are not.
- **MMoE** (Ma et al. KDD 2018) addresses negative transfer with a bank of **shared experts** and **task-specific gating networks**. Each task reads its own weighted combination of the experts; strongly-correlated tasks share experts, weakly-correlated tasks route through different experts.
- Loss construction uses either static per-task weights, uncertainty weighting (Kendall et al. 2018), or GradNorm (Chen et al. 2018). Start static, upgrade as needed.
- Operational diagnostics: per-task AUC and log-loss vs single-task baselines, gate entropy, task-weight sweep.
- When MMoE gate collapses or negative transfer persists even after tuning, escalate to PLE (chapter 07). When the task structure is specifically CTR × CVR with sample-selection bias, escalate to ESMM (chapter 08).

Chapter 07 is PLE — the architecture that fixes MMoE's "experts implicitly collapse to shared" failure mode by introducing an **explicit** separation between shared and task-specific experts.
