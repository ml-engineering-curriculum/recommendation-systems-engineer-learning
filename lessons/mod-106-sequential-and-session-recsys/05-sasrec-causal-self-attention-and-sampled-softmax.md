# SASRec — Causal Self-Attention and Sampled Softmax

## Motivation

GRU4Rec and DIEN are both sequential — the RNN processes one timestep at a time, so training wall-clock scales linearly with the length of the sequence. At that point in 2018 the NLP field had already moved past RNNs for most sequence tasks: *Attention is All You Need* (Vaswani et al., 2017) introduced the transformer and showed that self-attention + feed-forward + residual connections could match or beat recurrent architectures while parallelising across the entire sequence.

**SASRec** (Kang, McAuley. *Self-Attentive Sequential Recommendation.* ICDM 2018) was the first widely-cited paper to carry that transformer architecture into sequential recsys. The model is a one-sided transformer — causal attention, next-item prediction, sampled-softmax loss — trained end-to-end on user interaction sequences. SASRec outperformed GRU4Rec and FPMC (Markov chain + MF) on all seven public benchmarks the paper reported, often by a comfortable margin, and does so with much faster training (parallel across the sequence) and better quality on long sequences.

For a level-40 engineer, SASRec is the canonical "transformer over sessions" entry point. It is almost exactly a GPT-style decoder re-labelled: items instead of tokens, next-item prediction instead of next-token prediction, item-embedding tied-weight head instead of vocabulary projection. Chapter 06 shows the bidirectional (BERT4Rec) variant; chapter 07 shows the self-supervised (S3-Rec) extension.

## The SASRec architecture

```
item sequence s = [s_1, s_2, …, s_L]   (padded / truncated to L)
           │
           ▼
item-embed E + positional-embed P  →  x ∈ R^(L × d)
           │
           ▼
       ┌──────────────────────────────┐
       │  Block × B:                  │
       │    self-attention (causal)   │
       │    LayerNorm, residual       │
       │    position-wise FFN         │
       │    LayerNorm, residual       │
       └──────────────┬───────────────┘
                      │
                      ▼
            final hidden states f ∈ R^(L × d)
                      │
                      ▼ (for position t)
          score(item i, position t) = f_t · E_i
                      │
                      ▼
          train:  sampled-softmax loss — target s_{t+1} vs. K sampled negatives
          serve:  rank all items by f_L · E_i   (or top-K ANN on E and query f_L)
```

### Inputs

- **Item-id embedding table** `E ∈ R^(|V| × d)`. Shared between input and output ("tied embeddings"), a convention SASRec inherits from NLP and that RecSys papers now generally adopt.
- **Positional embeddings** `P ∈ R^(L × d)` — learned, added to item embeddings. SASRec uses absolute positional embeddings (BERT-style). Relative-position variants and rotary embeddings (`nlp-engineer-learning`, peer level 30) are later improvements.
- **Padding / truncation** — sequences longer than L are truncated to the most recent L; shorter sequences are left-padded.

### Self-attention block

Standard transformer encoder block with a **causal mask** — position t can attend to positions 1..t but not to t+1..L. This mirrors GPT-style training: the model predicts the next item at every position, given only the past.

```
Attention(Q, K, V) = softmax((QK^T + M) / √d) · V
M_{ij} = 0 if j ≤ i else −∞   (causal)
```

For a level-40 engineer: the transformer block itself is **not re-taught in this module** — it is a given from the `nlp-engineer-learning` peer (level 30). What *is* a recsys concern:

- **Block count B.** 1 – 4 self-attention blocks is standard. More depth is possible but usually unnecessary; the paper shows diminishing returns past B = 2.
- **Attention head count.** 1 – 4 heads. Fewer heads than NLP transformers because the "vocabulary" (item set) is more semantically clustered.
- **Sequence length L.** 50 – 200 is the public benchmark range; production deployments extend to 10³ with the long-sequence techniques in chapter 08.
- **Hidden dimension d.** 32 – 256. SASRec is deliberately small — the item embeddings are the memory cost, not the transformer parameters.

### Training objective — next-item prediction with sampled softmax

At every position t, the model emits `f_t` and must predict `s_{t+1}`. Loss over the sequence is:

```
L = -Σ_t log p(s_{t+1} | s_{≤t})
```

where `p(i | s_{≤t}) = softmax(f_t · E) at index i`. The softmax is over the full item set `|V|` and is the dominant cost (same catalog-size problem as GRU4Rec in chapter 02).

SASRec's loss is the **sampled binary cross-entropy** (the paper's choice, often re-written as pairwise BPR in reimplementations):

```
L_t = -log σ(f_t · E_{s_{t+1}}) - log(1 - σ(f_t · E_{negative}))
```

One negative per positive per step is the paper's recipe — though reimplementations frequently sample K > 1. When combined with the implicit in-batch negatives (other positions in the same batch), the effective negative count is `B × L − 1`, which is often enough. Sampled-softmax over K ≈ 100 – 1000 is the practical modern choice.

### Serving

At serve time, encode the user's history → take the last-position hidden state `f_L` → rank candidates by `f_L · E_i`. Three options for the ranking step:

1. **Score all |V| items.** Only tractable for small catalogues (< 10⁵).
2. **Score a pre-selected candidate set** (mod-104 retrieval delivers it). SASRec plays the role of a ranker's user tower; the retriever has already culled to 500 – 5000 items.
3. **ANN index on E; use `f_L` as the query.** SASRec can *also* play the role of a retriever's user tower — the user representation is candidate-independent, so the usual two-tower ANN playbook (mod-104) applies.

This last option is important. SASRec collapses the retriever / user-tower question into "train a decent sequence encoder" — a single model can produce the user vector for both retrieval (ANN lookup over `E`) and ranking (concatenated with the DLRM user slice).

## Example — PyTorch sketch

```python
import torch
import torch.nn as nn

class SASRec(nn.Module):
    def __init__(self, n_items, max_len=50, d=64, n_heads=2, n_blocks=2, dropout=0.2):
        super().__init__()
        self.item_embed = nn.Embedding(n_items + 1, d, padding_idx=0)   # +1 for pad id
        self.pos_embed = nn.Embedding(max_len, d)
        self.dropout = nn.Dropout(dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_heads, dim_feedforward=d, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_blocks)
        self.max_len = max_len

    def forward(self, item_ids):
        """
        item_ids: (batch, L) long tensor, 0 = pad
        returns:  (batch, L, d)  hidden states
        """
        B, L = item_ids.shape
        positions = torch.arange(L, device=item_ids.device).unsqueeze(0).expand(B, L)
        x = self.item_embed(item_ids) + self.pos_embed(positions)
        x = self.dropout(x)
        causal_mask = torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
        key_padding_mask = (item_ids == 0)
        return self.encoder(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)

    def predict(self, hidden_last, candidate_ids):
        """
        hidden_last:  (batch, d)
        candidate_ids:(batch, K)
        """
        cand = self.item_embed(candidate_ids)         # (batch, K, d)
        return torch.einsum('bd,bkd->bk', hidden_last, cand)
```

The `norm_first=True` + `GELU` + `batch_first=True` configuration is the modern standard; the original paper used post-norm + ReLU. On short sequences, the difference is small; for long sequences, pre-norm is much more stable.

## Why SASRec beats GRU4Rec on quality and speed

Two mechanisms:

1. **Parallel training.** The self-attention block computes all L positions in parallel on every step. GRU4Rec must run L sequential GRU steps. Training wall-clock on long sequences is where SASRec pulls ahead most visibly — typically 3 – 10× faster on L > 50 at comparable or better quality.
2. **Long-range dependencies.** A GRU's effective receptive field is bounded by the gating dynamics — in practice ~20 – 50 steps in a well-trained GRU. Self-attention has unbounded receptive field by construction. On sequences where the important item is 100 steps back, SASRec wins.

The quality lift over GRU4Rec on the paper's benchmarks: typically +3 – 15 % on Recall@10 and NDCG@10, varying by dataset. Larger lifts on the longer-sequence benchmarks (ML-1M: avg length 165) than the short-sequence ones (Beauty: avg length 8.8).

## Scaling considerations

- **Attention cost.** O(L² · d) per sequence per layer. At L = 200 and d = 64, a 2-layer stack is ~5 M flops per sequence — cheap. At L = 2000 (long-sequence setting), it is 500 M flops per sequence, and 10⁸ users × a few epochs becomes a real training bill. FlashAttention (`nlp-engineer-learning`) is the standard remediation; PinnerFormer's sampled encoder (chapter 08) is the recsys-native remediation.
- **Item-embedding table.** Same scaling concern as GRU4Rec and DIN — `|V| × d × 4 bytes`. Sharded with TorchRec as in mod-105 chapter 09; made collisionless with Monolith as in mod-105 chapter 10.
- **Positional embedding.** Learned-absolute positional embedding does not extrapolate beyond `max_len` seen at training. For deployments that want to extend history length post-hoc, use relative-position or rotary embeddings instead (an `nlp-engineer-learning` concern).
- **Causal mask vs. full mask.** The causal mask is essential for the next-item objective — remove it and the model trivially solves the task by attending to the target. The next chapter (BERT4Rec) *does* use a full-attention mask, but pairs it with a masked-item prediction objective to compensate.

## Where SASRec stops

SASRec is a one-sided (causal) model trained on next-item prediction. Two limitations drive the next two chapters:

- **Only sees past, not future.** In batch training, the model could in principle see the future and condition on it — the causal mask prevents this. But that mask is a training-time constraint motivated by the serving-time constraint. *During training*, the full history is visible; using only the past is leaving signal on the table. BERT4Rec (chapter 06) uses a bidirectional MLM objective that exploits all of it.
- **Supervision only from next-item.** Each training example emits one positive label per position. On sparse sequences, that is a thin signal. S3-Rec (chapter 07) adds four self-supervised pretext tasks that extract additional signal from item attributes and segment structure.

## Summary

- SASRec (Kang & McAuley, ICDM 2018) is a causal-attention transformer over item sequences, trained with sampled-softmax / BCE on next-item prediction. Think "GPT for item ids".
- Faster to train than GRU4Rec because self-attention parallelises across the sequence; better quality on long-range dependencies because attention has unbounded receptive field.
- The user representation is **candidate-independent** — the last-position hidden state scores dot-product against item embeddings — so SASRec can play both the retriever-user-tower and ranker-user-slice roles. This is a key difference from DIN/DIEN, which are candidate-conditional and ranker-only.
- Attention cost is O(L² · d); long-sequence deployments need either FlashAttention, linear-attention variants, or chapter 08's sampled-encoder pattern.
- Transformer-backbone depth lives in `nlp-engineer-learning`; this chapter consumes it and names only the recsys-specific choices (loss, objective, embedding table, serving).

Chapter 06 opens the bidirectional variant — BERT4Rec — and names where the cloze/MLM objective pays over next-item prediction and where it doesn't.
