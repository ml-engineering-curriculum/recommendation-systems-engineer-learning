# GRU4Rec — Session RNNs and the Sampled Loss

## Motivation

GRU4Rec (Hidasi, Karatzoglou, Baltrunas, Tikk. *Session-based Recommendations with Recurrent Neural Networks*, ICLR 2016) is the paper that made sequence modelling practical for recsys. Two earlier facts made the field stuck: Markov-chain and item-CF baselines (mod-102) threw away session structure beyond pairs; and training an RNN on user-event logs — millions of sessions, each with a different length, with a cross-entropy over millions of items — was too slow and memory-hungry to be practical. Hidasi et al. fixed both with two engineering tricks — **session-parallel mini-batches** and the **TOP1 / BPR sampled loss** — and shipped a model that beat every non-neural baseline on the RecSys 2015 Challenge (YOOCHOOSE clickstream).

For a level-40 engineer, GRU4Rec is the baseline. It is the simplest architecture in this module; it is the fastest to iterate on; it is still competitive on short sessions; it is the one production teams reach for when they need a sequential model *this sprint* and don't have the infra budget for a transformer. Chapter 05 (SASRec) will show when the transformer wins on quality; until then GRU4Rec is the thing to build first.

## The GRU4Rec architecture

```
                   session ::= [item_1, item_2, …, item_n]
                   
item_t ─ embed ─▶  x_t ──▶  GRU_cell(x_t, h_{t-1}) ──▶  h_t  ──▶  scores_t = h_t · E^T
                                                                          ↑
                                                                   item-embedding
                                                                   table (shared)

targets:    scores_t(item_{t+1}) high, scores_t(negative samples) low
```

The components:

1. **Item-id embedding table.** One row per item in the catalogue; dim typically 50 – 100 for the paper's datasets, 128 – 256 for modern deployments. Shared between input and output ("tied embeddings").
2. **GRU layer(s).** The paper uses 1 – 3 GRU layers of 100 – 1000 units; dropout between layers. GRU over LSTM because the paper finds GRU trains faster and plateaus at the same quality on their datasets.
3. **Output head.** The model predicts the next item in the session. Scores are dot-products between the GRU hidden state and the item-embedding table.
4. **Loss.** The paper's two key loss functions (both sampled — see "The sampled loss" below):
   - **TOP1** — a listwise relaxation of pairwise ranking: `L = mean_j σ(r̂_j - r̂_i) + σ(r̂_j²)` over negative samples j for target item i.
   - **BPR** — pairwise Bayesian Personalised Ranking: `L = -mean_j log σ(r̂_i - r̂_j)`.
   - The 2018 follow-up adds **BPR-max** and **TOP1-max** — softmax-weighted variants that give large weight to the hardest negatives; empirically better on large catalogues.

## The two engineering tricks

### 1) Session-parallel mini-batches

Naive mini-batching concatenates timesteps across a fixed batch of sessions. Problem: sessions have very different lengths. If batch size is B and the longest session in the batch is L, the GRU runs L × B steps even if B − 1 of the sessions are short.

**Session-parallel mini-batching** solves it:

- Pick B sessions. Feed each session's first event into the GRU in parallel.
- At the next step, feed each session's second event. If a session is shorter and ended, swap in a new session at that batch slot.
- Reset the GRU hidden state for that slot when the session changes.

The result: every forward pass consumes one event per session, and short sessions are replaced as they end. Throughput becomes **constant in sequence length**, which is critical when user sessions range from 2 events to hundreds.

```python
def session_parallel_batches(sessions, batch_size):
    active = [next_session() for _ in range(batch_size)]
    cursor = [0] * batch_size
    while active:
        inputs = [active[i][cursor[i]] for i in range(len(active))]
        targets = [active[i][cursor[i] + 1] for i in range(len(active))]
        yield inputs, targets, reset_mask
        for i in range(len(active)):
            cursor[i] += 1
            if cursor[i] + 1 >= len(active[i]):
                active[i] = next_session()
                cursor[i] = 0
                reset_mask[i] = True
            else:
                reset_mask[i] = False
```

The `reset_mask` signals to the GRU that the hidden state at that slot should be zeroed before the next step.

### 2) The sampled loss

A session RNN's natural loss is categorical cross-entropy over the full item catalogue: `-log p(item_{t+1} | h_t)` with `p` a softmax over all |V| items. At |V| ≈ 10⁵ – 10⁸ (realistic catalogue), the softmax is the dominant cost of every step — both in forward (reading |V| rows of the embedding table) and backward (updating all |V| rows).

Hidasi et al. use **sampled negatives** — for each training event, score the target plus K sampled negatives (K ≈ 100 – 2048), and compute a pairwise ranking loss over the K + 1 scores. The sampler is typically:

- **In-session positives as other-session negatives** — the most computationally cheap. The batch itself provides B − 1 negatives for free: at timestep t, every *other* session's target at that same t is a negative for this session's target.
- **Popularity-corrected uniform** — sample uniformly, correct for popularity bias in the loss (the 2018 follow-up adds this).
- **Hard negatives** — sample proportional to score, concentrating gradient on near-misses.

Loss variants:

- **TOP1**: `L = mean_j (σ(r̂_j - r̂_i) + σ(r̂_j²))`. The σ(r̂_j²) term is an L2-style regulariser on negative scores — the paper reports it stabilises training when many negatives are easy.
- **BPR**: `L = -mean_j log σ(r̂_i - r̂_j)`.
- **BPR-max** (2018): `L = -log Σ_j s_j · σ(r̂_i - r̂_j)` with `s_j ∝ exp(r̂_j)` — a softmax weighting over negatives that puts most of the gradient on the hardest.

For a level-40 engineer: start with BPR or BPR-max. The TOP1 variants are of historical interest and the paper's benchmark comparison, but BPR-max is the one modern GRU4Rec implementations use.

## Example — PyTorch sketch

```python
import torch
import torch.nn as nn

class GRU4Rec(nn.Module):
    def __init__(self, n_items, embed_dim=128, hidden_dim=128, n_layers=1):
        super().__init__()
        self.item_embed = nn.Embedding(n_items, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers, batch_first=False)
        self.n_items = n_items

    def forward(self, item_ids, hidden):
        """
        item_ids: (batch,) long tensor — one event per session in the batch
        hidden:   (n_layers, batch, hidden_dim)
        returns:  hidden state (n_layers, batch, hidden_dim), next_hidden
        """
        x = self.item_embed(item_ids).unsqueeze(0)   # (1, batch, embed_dim)
        out, hidden = self.gru(x, hidden)             # (1, batch, hidden_dim)
        return out.squeeze(0), hidden

    def score(self, hidden_top, candidate_ids):
        """
        hidden_top:    (batch, hidden_dim)
        candidate_ids: (batch, K+1) — target + K negatives
        returns:       (batch, K+1) scores
        """
        cand_embed = self.item_embed(candidate_ids)   # (batch, K+1, embed_dim)
        return torch.einsum('bd,bkd->bk', hidden_top, cand_embed)

def bpr_max_loss(scores, target_index=0):
    """
    scores: (batch, K+1) — index 0 is target, 1..K are negatives
    """
    pos = scores[:, 0:1]
    neg = scores[:, 1:]
    weight = torch.softmax(neg, dim=-1)
    return -torch.log(torch.sum(weight * torch.sigmoid(pos - neg), dim=-1) + 1e-24).mean()
```

The only non-obvious line is the `reset_mask` application: inside the training loop, when a session ends on a given slot, zero that column of `hidden` before the next call. The paper and reference implementation both support "layer-wise" resets for stacked GRUs.

## Scaling considerations

- **Catalogue size.** The item-embedding table is `n_items × embed_dim × 4 bytes`. At 10⁸ items and 128-dim embeddings, that is 50 GB — needs the TorchRec sharding from mod-105 chapter 09. Most published GRU4Rec benchmarks use datasets with 10⁴ – 10⁵ items; production deployments hit 10⁷ – 10⁸.
- **Session length.** GRU4Rec's wall-clock scales linearly with session length because the GRU is sequential. For sessions > 50 events, SASRec's parallelism advantage dominates, independent of quality.
- **Serving.** At serving, the GRU runs step-by-step on the user's live events. Each event is a cheap forward pass (one GRU step + one embedding lookup). The user's hidden state is cached per-session; a fresh request only runs the GRU on new events since the last request.
- **Cold-start sessions.** The first event in a session has no history. The paper handles this by initialising the hidden state to zero. Productions often add a user-embedding bias as the initial hidden state so the model has a weak prior even on the first click.

## What GRU4Rec does well — and where it stops

**Does well.** Short sessions (2 – 20 events), high-churn item catalogues where long-range dependencies are rare (news, e-commerce flash deals), low-latency per-request serving (one GRU step per event is fast).

**Stops well.** Long sessions (> 50 events — the sequential dependency makes training slow); multi-session histories (the paper is strictly session-scoped — GRU4Rec treats each session independently); candidate-conditional ranking (the paper's output is a probability over items, not an attention score over history conditioned on a candidate — for that, go to DIN in chapter 03); interpretability (a GRU hidden state is opaque; attention weights in DIN give per-event explanations).

**Relation to later chapters.** Everything in chapters 03 – 08 improves one of these failure modes: DIN/DIEN add candidate-conditional attention, SASRec/BERT4Rec/S3-Rec replace the GRU with a parallelisable transformer, PinnerFormer handles the long-sequence multi-session case.

## Summary

- GRU4Rec (Hidasi et al., ICLR 2016) is a GRU over the user's current session's item-id embeddings; the final hidden state scores against the item-embedding table.
- Two engineering tricks make it practical: **session-parallel mini-batches** (constant throughput in session length) and the **TOP1 / BPR sampled loss** (constant softmax cost in catalogue size). The 2018 follow-up adds BPR-max — the one to use in new work.
- Scales linearly with session length because the RNN is sequential. For long sessions, SASRec's parallelism wins; chapters 05 – 07 build the transformer family.
- The simplest competitive sequential baseline. Every production sequence recipe should start with a GRU4Rec baseline to measure the lift of further sophistication against.

Chapter 03 opens the behaviour-attention family with DIN — Alibaba's reference pattern for *candidate-conditional* sequence modelling in a ranker.
