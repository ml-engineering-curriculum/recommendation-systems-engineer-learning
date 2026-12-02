# PLE — Progressive Layered Extraction

## Motivation

Chapter 06 built shared-bottom and MMoE, and named the negative-transfer failure mode they fight. **PLE** (Tang, Liu, Zhao, Zeng, Lin, Jiang, *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations*, RecSys 2020 — **Best Paper**) is the Tencent-authored paper that identified a subtle but important failure of MMoE at Tencent News's production scale: under extreme task imbalance or weak task correlation, MMoE's "task-specific gates" tend to converge on the *same* subset of experts, effectively reducing MMoE to a shared-bottom model and losing the specialisation benefit.

Tang et al. call this the **seesaw phenomenon**: when you push one task's performance up, another task's performance goes down, and the system never finds a Pareto improvement. PLE's answer is to make the task-shared vs task-specific split **explicit in the architecture** rather than leaving it to the gates to discover.

Why this matters for a level-40 engineer:

1. PLE is the state-of-the-art multi-task ranker in 2026 for "many weakly-correlated tasks" scenarios. Tencent, Kuaishou, Pinterest, and multiple open-source recsys frameworks ship it.
2. The architectural pattern — explicit shared vs task-specific experts, with multi-level extraction — is a reusable idea. You will see it in follow-up papers (CGC, PLE-lite, task-conditioned networks).
3. The paper's diagnosis — the seesaw phenomenon — is a useful vocabulary for reading A/B-test results in multi-task production surfaces.

This chapter walks CGC first (the single-layer version of PLE), extends to PLE (multi-layer), builds a reference PyTorch implementation, and names the trade-offs against MMoE.

## The seesaw phenomenon, diagnosed

Tencent News's recommendation surface has multiple weakly-correlated tasks:

- `p(click)` — did the user click the article?
- `p(share)` — did the user share it?
- `p(like)` — did the user like it?
- `p(comment)` — did the user comment?
- `p(dwell > 60 s)` — did the user read past a threshold?

The pairwise sample-level correlations are weak (most impressions receive none of these actions; some receive one or two). Tang et al. report that under this regime:

- **Single-task baselines** (train each task separately) are the implicit upper bound. A multi-task model should match or beat them on every task.
- **Shared-bottom** improves some tasks and hurts others relative to single-task; the hurt is severe (several AUC points on the rarer tasks).
- **MMoE** reduces the hurt but exhibits the **seesaw**: every attempt to push one task past its single-task baseline comes at the cost of another task falling below its single-task baseline.
- **PLE** is the first architecture in the paper's benchmark that Pareto-improves every task simultaneously (no seesaw).

The paper's ablation shows the gate distributions explicitly: MMoE's per-task gates for Tencent's four tasks have cosine similarities ≈ 0.95 — they are effectively the same distribution. The "mixture-of-experts" has collapsed to "pick-one-shared-mixture-of-experts". PLE fixes this by **not allowing** the task-specific gate to attend to task-specific experts belonging to other tasks.

## Customized Gate Control (CGC) — the single-layer primitive

Before building PLE, the paper introduces its single-layer building block: **Customized Gate Control (CGC)**.

### Architecture

```
          ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
          │ Task-1       │  │ Task-2       │  │ Task-T       │  │ Shared       │  │ Shared       │
          │ specific     │  │ specific     │  │ specific     │  │ expert 1     │  │ expert S     │
          │ expert 1-A   │  │ expert 2-A   │  │ expert T-A   │  │              │  │              │
          │ expert 1-B   │  │ expert 2-B   │  │ expert T-B   │  │              │  │              │
          └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
                 │                 │                 │                 │                 │
                 └─────────────┬───┘                 │                 │                 │
                               │                     │                 │                 │
                               ▼                     ▼                 ▼                 ▼
                      ┌─────────────────────────────────────────────────────┐
                      │   Task-1 CGC gate reads:                            │
                      │     task-1 specific experts (1-A, 1-B)              │
                      │   + shared experts (1 … S)                          │
                      │   → softmax weights → weighted sum → h_1            │
                      └─────────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                                       ┌─────────┐
                                       │ Head 1  │─▶ ŷ_1
                                       └─────────┘

                      ┌─────────────────────────────────────────────────────┐
                      │   Task-2 CGC gate reads:                            │
                      │     task-2 specific experts (2-A, 2-B)              │
                      │   + shared experts (1 … S)                          │
                      │   → softmax weights → weighted sum → h_2            │
                      └─────────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                                       ┌─────────┐
                                       │ Head 2  │─▶ ŷ_2
                                       └─────────┘
```

Formally, let:

- `E_t = {e_t^1, …, e_t^{M_t}}` be the task-t-specific experts (expert count `M_t`).
- `E_s = {e_s^1, …, e_s^S}` be the shared experts (expert count `S`).

Each task's gating network is defined over `E_t ∪ E_s` — the task's own experts **plus** the shared experts, but **not** other tasks' task-specific experts:

```
g_t(x) = softmax(V_t · x)                      g_t ∈ R^{M_t + S}
h_t = Σ_{e ∈ E_t ∪ E_s} g_t(x)[e] · e(x)
ŷ_t = Head_t(h_t)
```

The key difference from MMoE: in MMoE, every task's gate reads every expert; in CGC, each task's gate reads only its own task-specific experts plus the shared pool. Task 1's specific experts receive gradients *only* from task 1; shared experts receive gradients from all tasks. This is the architectural partition.

### Why this helps

The failure mode in MMoE is that during training, task-specific gradients flowing into task-"specific" experts get averaged with gradients from other tasks (because every task reads every expert). The "specific" experts aren't really specific — they are just experts that happen to have been picked by one task but still receive gradients from others.

CGC changes that: each task-specific expert only receives gradients from its own task. There is no cross-task contamination of task-specific experts. Shared experts remain shared, with gradient flow from every task. The partition is now a *hard* architectural prior, not a soft prior the gates have to discover.

## PLE — Progressive Layered Extraction

PLE extends CGC by stacking it into multiple layers. The intuition: a single CGC layer separates "what's shared" from "what's task-specific" at one level of abstraction; stacking multiple CGC layers progressively extracts features at multiple abstraction levels.

### Architecture

```
layer 1 (closest to input):
    shared experts S^1
    task-1 specific experts E_1^1
    task-2 specific experts E_2^1
    ...
    task-T specific experts E_T^1

    ──> T task-specific outputs (h_t^1) + 1 shared output (h_s^1, derived from shared experts
                                                                  alone)

layer 2:
    layer-2 shared experts S^2 — input is (h_s^1)
    layer-2 task-t specific experts E_t^2 — input is (h_t^1)
    ...

    ──> again T task-specific outputs + 1 shared output

...

layer L (closest to heads):
    final per-task h_t^L → per-task head → ŷ_t
```

Three design decisions:

1. **Shared experts have their own gate too.** In PLE (not CGC alone), the shared experts output a *shared task-independent* representation `h_s^l` that is itself routed via a gate over the shared experts. This is what makes stacking work: layer `l+1`'s shared experts read `h_s^l`, not any task's `h_t^l`.
2. **Task-specific experts read the layer-`l-1` task-specific output.** Each task's layer-`l` task-specific experts take `h_t^{l-1}` as input. So task-specific information is progressively refined up the stack, never mixed with other tasks' specific outputs.
3. **Shared experts read the layer-`l-1` shared output.** The shared track is its own column.

### Formally

At layer `l`:

```
# Experts at layer l
shared experts e_s^{l, 1}, …, e_s^{l, S}            each reads h_s^{l-1}
task-t specific experts e_t^{l, 1}, …, e_t^{l, M_t} each reads h_t^{l-1}

# Gates at layer l
g_t^l(h) = softmax(V_t^l · h)       g_t^l ∈ R^{M_t + S}         gates task-specific and shared experts
g_s^l(h) = softmax(V_s^l · h)       g_s^l ∈ R^S                 gates ONLY shared experts

# Outputs at layer l
h_t^l = Σ_{e ∈ E_t^l ∪ E_s^l} g_t^l(h_t^{l-1})[e] · e(input)
h_s^l = Σ_{e ∈ E_s^l} g_s^l(h_s^{l-1})[e] · e(h_s^{l-1})
```

Initial inputs: `h_t^0 = h_s^0 = x` (all paths read the raw input at layer 0).

Task heads read the final `h_t^L`:

```
ŷ_t = Head_t(h_t^L)
```

### Why "progressive"

The authors call the architecture "progressive" because each layer of CGC extracts a progressively more refined task-specific vs task-shared split. Early layers mix task-shared and task-specific more heavily (the task's gate still gives substantial weight to shared experts); later layers push more weight onto the task-specific experts as the representation approaches the per-task head. This is the empirical finding; the paper reports gate distributions by layer to show the progression.

### PLE hyperparameters

The paper reports best Tencent News results with:

- **`L = 2` CGC layers.** More layers don't help; two is enough to separate task representations at one abstract level and refine them at a second.
- **Experts per task.** `M_t = 2` for each task.
- **Shared experts.** `S = 2` or `S = 4` depending on the task count.
- **Expert MLPs.** Two hidden layers, width 256 – 512.
- **Task heads.** One or two hidden layers, width 128 – 256.

Total expert count grows as `L × (T · M_t + S)`. For four tasks, two experts per task, four shared experts, two layers: `2 × (4 × 2 + 4) = 24` experts. Not small, but tractable.

## PLE in PyTorch

```python
import torch
import torch.nn as nn


class ExpertMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.mlp(x)


class CGCLayer(nn.Module):
    """One PLE layer: shared experts + per-task specific experts + per-task + shared gates."""

    def __init__(self, in_dim, out_dim, num_tasks, specific_per_task=2, num_shared=2, hidden=512):
        super().__init__()
        self.num_tasks = num_tasks
        self.M_t = specific_per_task
        self.S = num_shared
        # Experts
        self.specific_experts = nn.ModuleList(
            [
                nn.ModuleList([ExpertMLP(in_dim, out_dim, hidden) for _ in range(specific_per_task)])
                for _ in range(num_tasks)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [ExpertMLP(in_dim, out_dim, hidden) for _ in range(num_shared)]
        )
        # Task-specific gates: read task-specific inputs, output softmax over (M_t + S) experts
        self.task_gates = nn.ModuleList(
            [nn.Linear(in_dim, specific_per_task + num_shared) for _ in range(num_tasks)]
        )
        # Shared gate: reads shared input, outputs softmax over S experts
        self.shared_gate = nn.Linear(in_dim, num_shared)

    def forward(self, h_tasks, h_shared):
        # h_tasks: list of T tensors shape (B, in_dim) — per-task carry
        # h_shared: tensor shape (B, in_dim) — shared carry
        # Compute all experts on the appropriate inputs
        shared_outs = [e(h_shared) for e in self.shared_experts]                 # list of (B, D)
        new_task_outs, task_expert_outs = [], []
        for t in range(self.num_tasks):
            specific_outs = [e(h_tasks[t]) for e in self.specific_experts[t]]
            task_expert_outs.append(specific_outs + shared_outs)
        # Task gates read their own carry input
        for t in range(self.num_tasks):
            gate = torch.softmax(self.task_gates[t](h_tasks[t]), dim=-1)         # (B, M_t+S)
            stacked = torch.stack(task_expert_outs[t], dim=1)                     # (B, M_t+S, D)
            new_task_outs.append(torch.einsum("be,bed->bd", gate, stacked))
        # Shared gate reads shared carry
        gate_s = torch.softmax(self.shared_gate(h_shared), dim=-1)
        stacked_s = torch.stack(shared_outs, dim=1)
        new_h_shared = torch.einsum("be,bed->bd", gate_s, stacked_s)
        return new_task_outs, new_h_shared


class PLE(nn.Module):
    def __init__(
        self,
        in_dim,
        layer_dims=(512, 256),
        num_tasks=4,
        specific_per_task=2,
        num_shared=2,
        head_sizes=(128, 64),
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        prev = in_dim
        for d in layer_dims:
            self.layers.append(
                CGCLayer(prev, d, num_tasks, specific_per_task, num_shared)
            )
            prev = d
        heads = []
        for _ in range(num_tasks):
            seq, p = [], prev
            for h in head_sizes:
                seq += [nn.Linear(p, h), nn.ReLU()]
                p = h
            seq += [nn.Linear(p, 1)]
            heads.append(nn.Sequential(*seq))
        self.heads = nn.ModuleList(heads)
        self.num_tasks = num_tasks

    def forward(self, x):
        h_tasks = [x for _ in range(self.num_tasks)]
        h_shared = x
        for layer in self.layers:
            h_tasks, h_shared = layer(h_tasks, h_shared)
        return [torch.sigmoid(self.heads[t](h_tasks[t])).squeeze(-1) for t in range(self.num_tasks)]
```

In production, `x` is the DLRM/DCN v2 backbone's output, not raw features.

## PLE vs MMoE — when to pay for it

PLE has more parameters than MMoE for the same number of tasks and experts (because it has `T × M_t` task-specific experts in addition to `S` shared experts, per layer). The question is when the additional cost pays:

- **Weak task correlation.** When single-task AUCs are much higher than shared-bottom or MMoE AUCs for *at least one* task, negative transfer is severe and PLE is justified. The paper's Tencent News benchmark is the canonical example.
- **Many tasks (T > 4).** With more tasks, MMoE gates have more experts to disperse across and the collapse-to-same-distribution failure is more likely. PLE's explicit partition scales better.
- **High-stakes long-tail tasks.** When a rare task (e.g. `p(subscribe)` at 0.1 % base rate) is business-critical, MMoE's gate for that task may fail to recruit distinctive experts. PLE guarantees task-specific capacity.

Conversely, don't pay for PLE when:

- Tasks are strongly correlated (click + watch-time + dwell). MMoE's gates will naturally share experts; the shared bottom already works.
- Few tasks (T = 2) and balanced. MMoE's parameter count is already small; the architectural simplicity of MMoE is worth the small AUC gap.
- You are at prototype stage. MMoE is simpler to debug; graduate to PLE only when the regression dashboard justifies it.

A rule of thumb from the PLE-shipping teams: start with MMoE, monitor per-task-vs-single-task AUC gaps, and upgrade to PLE when the gap on at least one task exceeds ~0.5 % absolute and does not close with hyperparameter tuning.

## Common failure modes

- **Specific-expert starvation.** If a task is very rare, its task-specific experts may not receive enough gradient to specialise. Fix: boost the rare task's loss weight (uncertainty weighting from chapter 06), or reduce `M_t` for that task.
- **Shared expert collapse.** The shared experts can still collapse to a single effective output if the shared gate concentrates all its mass on one. Monitor gate entropy on the shared path specifically.
- **Layer-count confusion.** The "two CGC layers" recipe can be confused with "two experts per task". They are different hyperparameters. Verify layer count by tracing the forward pass.
- **Gradient imbalance across layers.** Early-layer experts receive gradients from later-layer gates via the gate's input. If late layers have very different gradient magnitudes across tasks, early-layer shared experts can be dominated. Mitigation: gradient clipping or GradNorm (chapter 06).

## What this chapter has not covered

- **ESMM** — the entire-space CTR × CVR architecture for a very specific multi-task shape. Chapter 08.
- **CGC and PLE variants with attention-based gates** — later follow-ups (e.g. PLE with task-adaptive attention). Not production-centre-of-mass as of 2026; worth a note.
- **Hybrid PLE + DCN** — PLE on top of a DCN v2 feature-interaction backbone is the most common production shape. The PLE paper is written as a drop-in replacement for the top of the ranker; the backbone is orthogonal.

## Summary

- **PLE** (Tang et al. RecSys 2020 Best Paper) is the response to **MMoE's gate-collapse failure** under weak task correlation. The seesaw phenomenon — can't improve one task without regressing another — is the symptom PLE is engineered to break.
- **CGC** is PLE's single-layer primitive: each task has its own task-specific experts plus a pool of shared experts, with per-task gates reading only its own + shared experts. Task-specific experts receive gradients *only* from their own task.
- **PLE stacks** multiple CGC layers (typically 2) with task-specific and shared carries passing through each layer. Early layers mix task-shared and task-specific heavily; later layers approach per-task heads with more specific weight.
- PLE costs more parameters than MMoE but delivers Pareto improvements over single-task baselines in the Tencent News benchmark where MMoE could not.
- Upgrade to PLE when the per-task-vs-single-task AUC gap on at least one task exceeds ~0.5 % absolute and resists MMoE hyperparameter tuning.

Chapter 08 handles the special case where the task structure is **CTR × CVR with sample-selection bias** — the problem shape every e-commerce surface shares and that ESMM fixes.
