# ESMM — Entire-Space Multi-Task Learning for CTR × CVR

## Motivation

MMoE (chapter 06) and PLE (chapter 07) handle multi-task ranking for *independent* tasks — tasks whose labels are jointly observable on every impression. **ESMM** (Ma, Zhao, Hao, Guo, Xu, Gai, *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate*, SIGIR 2018) solves a sharper and more common problem shape: the special-case multi-task where one task's label is **conditional** on another task's label.

In e-commerce, the canonical shape is **CTR × CVR**:

- `p(click)` — did the user click the item? Observable on every impression.
- `p(conversion)` — did the user convert (buy) after clicking? Observable only on clicked items.

A naive "train a CVR model on clicked impressions only" approach suffers from two specific pathologies:

1. **Sample selection bias.** The CVR model is trained on the click-conditional distribution but serves on the full impression distribution. Serving distribution ≠ training distribution → biased predictions.
2. **Extreme data sparsity.** Click rates are typically 1 – 10 %; conversion rates are 0.1 – 1 % of impressions. A CVR model trained on clicks only sees a few percent of the data a CTR model sees — and most of the long-tail users and items are never represented.

ESMM's innovation is to train both tasks on the **entire space** (all impressions) by factorising:

```
p(conversion, click | impression) = p(click | impression) · p(conversion | click, impression)
             pCTCVR                      pCTR                        pCVR
```

and minimising BCE on `pCTCVR` and `pCTR` directly — both quantities observable on every impression. The `pCVR` sub-network is trained *through* `pCTCVR` as the product form; it never sees the click-conditional loss directly and thus escapes the sample-selection bias.

This chapter walks the problem, the ESMM architecture, the training recipe, and the production context. Every e-commerce ranker since 2018 — Taobao, Lazada, Instacart, DoorDash, Shopee — uses either ESMM or a derivative.

## The CTR × CVR problem, formally

Consider an e-commerce impression (`u`, `i`, `c`) — user `u`, item `i`, context `c`. The observed events are:

- **Impression**: the item was shown. Always observed.
- **Click**: the user clicked. Observed on every impression as 0/1.
- **Conversion**: the user converted (purchased). Observed on every impression as 0/1, but is 0 with probability 1 unless the user clicked (modulo edge cases like post-view conversions, which are typically out of scope).

The business targets:

```
pCTR(x)  = P(click = 1 | impression x)
pCVR(x)  = P(conversion = 1 | click = 1, impression x)
pCTCVR(x) = P(conversion = 1 | impression x)
         = pCTR(x) · pCVR(x)
```

Three observations:

1. `pCTR` and `pCTCVR` are *directly observable* on every impression — the labels are `click = 1` and `conversion = 1` respectively. Both can be trained on the entire-space sample.
2. `pCVR` is **conditional** on click. To train it directly, you can only use the clicked sub-sample — which is biased.
3. The product identity `pCTCVR = pCTR · pCVR` lets you train `pCVR` *implicitly* by minimising `pCTCVR` loss and sharing the `pCTR` parameters.

ESMM is the direct application of this factorisation.

## The sample selection bias, concretely

Suppose a CVR model trained on clicks assigns `pCVR(x) = 0.5` for a particular user-item pair. At serving, this prediction is combined with the retrieval score to rank items. Two bias sources contaminate it:

- **The user distribution is different.** Users who click are a self-selected subset (more engaged, more informed, more intentional) than the general impression-receiving population. A CVR model trained only on this subset over-estimates conversion probability for the general population, because the general population includes users who would never click in the first place.
- **The item distribution is different.** Items that get clicked are items that match the user's inferred intent. A CVR model trained on this subset over-estimates conversion for items that might be *presented* to a user but are not a good intent match.

At serving, the ranker scores `pCVR` over all candidates (not just those that would be clicked). The model is asked to generalise from the click-conditional distribution to the impression distribution — a hard problem that no amount of regularisation fully fixes.

## The data sparsity problem, concretely

If the click rate is 3 % and the conversion rate (of clicks) is 10 %, then:

- CTR model trains on 100 % of impressions, with 3 % positives.
- Click-only CVR model trains on 3 % of impressions, with 10 % positives.
- ESMM pCVR trains on 100 % of impressions, with 0.3 % positives (as the implicit `pCTCVR` target is the conversion label on impressions).

A click-only CVR model has 30× less training data than CTR. In the long tail — rare items, cold-start users, niche categories — the click-only CVR model has near-zero training examples. Prediction quality collapses.

ESMM lets `pCVR` benefit from all 100 % of impressions through the shared embedding layer with `pCTR`. Items that have been impressed (even without clicks) contribute gradient to the shared embeddings; those gradients reach `pCVR` indirectly.

## The ESMM architecture

```
                      ┌───────────────────────┐
user id, item id, ──▶ │ Shared embedding      │
context features      │ layer (one table per  │
                      │ sparse feature)       │
                      └──────────┬────────────┘
                                 │
                   ┌─────────────┴─────────────┐
                   ▼                           ▼
            ┌──────────────┐            ┌──────────────┐
            │ CTR sub-net  │            │ CVR sub-net  │
            │ (MLP)        │            │ (MLP)        │
            └──────┬───────┘            └──────┬───────┘
                   │                           │
                   ▼                           ▼
             pCTR = σ(f_CTR(x))          pCVR = σ(f_CVR(x))
                   │                           │
                   └────────────┬──────────────┘
                                ▼
                       pCTCVR = pCTR · pCVR
                                │
                                ▼
                 Loss = BCE(pCTR, y_click) + BCE(pCTCVR, y_conversion)
```

Four design decisions:

1. **Shared embedding layer.** The sparse-feature embedding tables are shared between the CTR and CVR sub-networks. This is where the data-sparsity gain comes from: every impression's gradient reaches the embedding tables, not just clicked impressions'.
2. **Separate per-task sub-networks.** Each task has its own MLP ("tower") on top of the shared embeddings. This isolates the task-specific interaction patterns.
3. **Product form `pCTCVR = pCTR · pCVR`.** The product is computed in logit-space in practice: `log pCTCVR = log pCTR + log pCVR`, which lets you use a single sigmoid cross-entropy on the two combined logits.
4. **Two BCE losses on entire-space labels.** `BCE(pCTR, y_click)` is standard CTR loss over all impressions; `BCE(pCTCVR, y_conversion)` is entire-space conversion loss (0 for most impressions, 1 for the rare conversions). The CVR model never receives a *direct* loss — its gradient flows only through the `pCTCVR` loss.

### Loss function

```
L(x, y_click, y_conversion) = BCE(pCTR(x), y_click) + λ · BCE(pCTCVR(x), y_conversion)
```

with `λ` a loss-weight hyperparameter (typically 1 or scaled inversely to the conversion rate to balance the two losses' magnitudes).

### Why the product `pCTCVR = pCTR · pCVR` must be numerically careful

In FP32, `pCTR ≈ 0.03` and `pCVR ≈ 0.1` gives `pCTCVR ≈ 0.003`. In FP16, representing 0.003 exactly is possible but gradient propagation through such small products can underflow. The production fix: compute in logit space.

```python
log_p_ctr = F.logsigmoid(f_ctr(x))              # log pCTR
log_p_cvr = F.logsigmoid(f_cvr(x))              # log pCVR
log_p_ctcvr = log_p_ctr + log_p_cvr             # log pCTCVR
loss_ctr = -(y_click * log_p_ctr + (1 - y_click) * torch.log1p(-torch.exp(log_p_ctr)))
loss_ctcvr = -(y_conv * log_p_ctcvr + (1 - y_conv) * torch.log1p(-torch.exp(log_p_ctcvr)))
```

The `torch.log1p(-exp(log_p))` trick computes `log(1 - p)` without ever materialising the small `p`. This is the key numerical-stability detail.

## ESMM in PyTorch

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ESMM(nn.Module):
    def __init__(self, sparse_vocab_sizes, emb_dim, dense_in, mlp_sizes=(256, 128, 64)):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(v, emb_dim) for v in sparse_vocab_sizes]
        )
        in_dim = dense_in + emb_dim * len(sparse_vocab_sizes)

        def mlp(sizes):
            layers, prev = [], in_dim
            for h in sizes:
                layers += [nn.Linear(prev, h), nn.ReLU()]
                prev = h
            layers += [nn.Linear(prev, 1)]
            return nn.Sequential(*layers)

        self.ctr_tower = mlp(mlp_sizes)
        self.cvr_tower = mlp(mlp_sizes)

    def forward(self, dense, sparse_ids):
        embs = [emb(sparse_ids[k]) for k, emb in enumerate(self.embeddings)]
        x = torch.cat([dense] + embs, dim=-1)
        log_p_ctr = F.logsigmoid(self.ctr_tower(x).squeeze(-1))
        log_p_cvr = F.logsigmoid(self.cvr_tower(x).squeeze(-1))
        log_p_ctcvr = log_p_ctr + log_p_cvr
        return log_p_ctr, log_p_cvr, log_p_ctcvr


def esmm_loss(log_p_ctr, log_p_ctcvr, y_click, y_conv, weight_ctcvr=1.0):
    # Numerically-stable BCE in log-space
    def bce_from_log_p(log_p, y):
        return -(y * log_p + (1 - y) * torch.log1p(-torch.exp(log_p).clamp(max=1.0 - 1e-7)))

    loss_ctr = bce_from_log_p(log_p_ctr, y_click).mean()
    loss_ctcvr = bce_from_log_p(log_p_ctcvr, y_conv).mean()
    return loss_ctr + weight_ctcvr * loss_ctcvr
```

Three things to note:

- The CVR tower's output `log_p_cvr` is **not** a training target. It flows into `log_p_ctcvr` only. At *serving*, however, `exp(log_p_cvr)` is a usable per-sample CVR estimate that is now sample-selection-bias-corrected and sparsity-corrected.
- The `.clamp(max=1 - 1e-7)` guard on `exp(log_p)` is what keeps `log1p(-exp(log_p))` from NaN when `log_p ≈ 0`. Production code must have this.
- The two towers have *identical* architecture by convention. Making them different is possible (and sometimes helpful for task specialisation), but strays from the paper.

## The ESMM extensions

### ESMM + MMoE / PLE

ESMM composes cleanly with MMoE (chapter 06) or PLE (chapter 07): replace the two independent towers with a shared MMoE / PLE backbone that emits two task-specific representations (one for CTR, one for CVR), then compute `pCTCVR = pCTR · pCVR` on their outputs. This gives you ESMM's entire-space factorisation *plus* MMoE's negative-transfer protection.

In practice, this composition is what Taobao and Lazada actually ship — ESMM + PLE on top of a DLRM/DCN v2 backbone. The paper's original two-tower shape is the didactic baseline; the composition is the production reality.

### ESMM²

A follow-up (Wen et al., *Entire Space Multi-Task Modeling via Post-Click Behavior Decomposition for Conversion Rate Prediction*, SIGIR 2020) extends ESMM with intermediate post-click behaviours (add-to-cart, add-to-wishlist, etc.) as additional conditional tasks. The factorisation becomes `pConv = pClick · pCart|Click · pConv|Cart`, and each conditional probability is a sub-network trained through the product.

Not strictly necessary on all surfaces but widely adopted in e-commerce where the funnel between click and conversion is multi-step.

### Delayed conversions

In some e-commerce surfaces, conversions happen hours or days after the click. This introduces a subtle problem: the conversion label for a recent impression is still "unknown" rather than "0", and training on "0" wherever the label hasn't materialised yet is biased against delayed conversions. ESMM itself doesn't handle this — the fix is a separate mechanism (**delayed-feedback modelling**; Chapelle, *Modeling Delayed Feedback in Display Advertising*, KDD 2014, is the canonical reference).

## Operating ESMM in production

Three specific operational concerns:

- **Label pipeline.** Both labels — click and conversion — must be joined onto the impression log before training. The join needs to respect a conversion-attribution window (e.g. "a conversion within 7 days of the click is attributable"). The join window is a surface-specific business decision from mod-101 chapter 05.
- **Per-task calibration.** `pCTR` from the shared-embedding ESMM typically calibrates well because it's trained on entire-space BCE. `pCVR` is derived from the product, so its direct calibration is less tight — monitor `pCVR` calibration (deviations of predicted from observed CVR in bins) separately.
- **A/B-test weight tuning.** The business-score combination `final_score = w_CTR · pCTR + w_CVR · pCVR` (or `w_CTR · pCTR + w_CVR · pCTCVR`, or variants involving logit-space combinations) is a per-surface decision. Taobao's Ma et al. 2018 paper describes a bidding-style weight that is optimised through an online A/B grid.

## Common failure modes

- **Numerical underflow on pCTCVR.** `pCTCVR` can be ≤ 1e-4 for most impressions. Compute in log-space; use `torch.log1p(-exp(log_p))` for the BCE "negatives" term.
- **CVR tower starvation.** Because the CVR tower receives gradient only through `pCTCVR` (which is weighted by a very rare conversion label), the CVR tower can be slow to train. Fix: boost `weight_ctcvr` early in training (e.g., 2× – 5×), decrease it later.
- **Confusing CVR vs CTCVR at serving.** Downstream serving code expects `pCVR` or `pCTCVR` depending on the ranking policy. Make sure which one is wired in; using `pCTCVR` where `pCVR` is expected effectively "double-counts" the CTR signal.
- **Delayed-conversion mislabelling.** Conversions that happen after the training-data snapshot are labelled 0, biasing the model. Fix: either delay the training-set release past the attribution window, or use a delayed-feedback method.
- **Attribution window drift.** The window is a business parameter; if it changes, retrain from scratch or the model's predictions become biased. Treat the window as a documented, versioned feature.

## What this chapter has not covered

- **Non-e-commerce multi-task** — the rest of multi-task ranking (CTR + watch-time, CTR + like, CTR + dwell) is well-handled by MMoE/PLE from chapters 06–07 and does not need ESMM's entire-space factorisation.
- **Delayed-feedback modelling** — a separate paper line; worth reading if your conversion funnel is slow.
- **Ad-auction + CVR** — advertising surfaces have additional constraints (pacing, budget, bidder incentives) that are an auction-theoretic topic, not an ESMM topic.

## Summary

- **ESMM** (Ma et al. SIGIR 2018) is the multi-task architecture for CTR × CVR with **sample-selection bias** and **data sparsity** — exactly the problem shape every e-commerce recsys has.
- The core identity: `pCTCVR = pCTR · pCVR`. Both `pCTR` and `pCTCVR` are entire-space observable; the `pCVR` sub-network is trained through the product, never with a direct click-conditional loss.
- The architecture is a **shared embedding layer** + **two task-specific towers** (CTR and CVR). The shared embeddings are the data-sparsity fix; the entire-space product is the sample-selection-bias fix.
- **Loss**: `BCE(pCTR, click) + λ · BCE(pCTCVR, conversion)`. Both labels are available on every impression. `pCVR` is read off the CVR tower at *serving*, not at training.
- **Numerical care**: compute `log pCTCVR = log pCTR + log pCVR` and derive BCE in log-space to avoid underflow on the typical `pCTCVR ≈ 1e-4` scale.
- **Production composition**: ESMM is usually deployed *on top* of a shared MMoE or PLE backbone (chapters 06–07) sitting on a DLRM or DCN v2 feature-interaction backbone (chapters 02–05). The ESMM paper describes the top of the network; the rest of the stack is modular.

Chapters 09 and 10 switch gears from architecture to infrastructure: how to scale the shared embedding layer across many nodes (TorchRec sharding, chapter 09) and how to run a collisionless, dynamic-vocabulary table at billion-feature scale (Monolith + HugeCTR HPS, chapter 10).
