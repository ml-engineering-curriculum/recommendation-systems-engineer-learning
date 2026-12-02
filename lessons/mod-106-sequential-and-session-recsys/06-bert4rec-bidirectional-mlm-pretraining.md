# BERT4Rec — Bidirectional MLM Pretraining

## Motivation

SASRec in chapter 05 is a one-sided (causal) transformer trained on next-item prediction. The causal mask is a *training-time* constraint motivated by the *serving-time* constraint — at serve time, the model must not peek at the future, because by definition it hasn't happened yet. But during offline training the full history is already observed, and only using the leftward context wastes signal. NLP already made this move: BERT (Devlin et al., 2018) replaced GPT's causal objective with a bidirectional cloze/MLM objective and reported large gains on downstream tasks.

**BERT4Rec** (Sun, Liu, Wu, Pei, Lin, Ou, Jiang. *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* CIKM 2019) carries that move into sequential recsys. The architecture is a bidirectional transformer; the training objective is **masked-item prediction** — at each example, a random fraction of items in the sequence is replaced with a `[mask]` token and the model must predict the original items, attending bidirectionally to the unmasked context. At serve time, a `[mask]` is appended to the end of the user's history and the model's prediction at that position is the ranking score.

For a level-40 engineer, BERT4Rec is the bidirectional variant of chapter 05. The architectural differences from SASRec are small; the *objective* difference is what matters. The chapter also names a now-well-known caveat: subsequent replication studies have found that BERT4Rec's gains over SASRec are much smaller than the original paper reported, and are sensitive to hyperparameter tuning — a level-40 engineer should know this before picking the model.

## The BERT4Rec architecture

```
item sequence s = [s_1, s_2, …, s_L]
                            │
         random masking of mask_fraction (ρ = 0.2) positions
         replace with [mask]; keep original ids as targets
                            │
                            ▼
item-embed E + positional-embed P → x ∈ R^(L × d)
                            │
                            ▼
       ┌──────────────────────────────┐
       │  Block × B:                  │
       │    self-attention (full,     │  ← full mask, no causal
       │      no causal mask)         │
       │    LayerNorm, residual       │
       │    FFN, LayerNorm, residual  │
       └──────────────┬───────────────┘
                      │
                      ▼
           final hidden states f ∈ R^(L × d)
                      │
                      ▼   (at every masked position t)
          loss_t = cross-entropy(f_t · E, true s_t)
```

### Differences from SASRec

- **Attention mask.** Full attention — every position attends to every other position. SASRec's causal mask is removed.
- **Training objective.** Masked-item prediction (cloze / MLM). The paper uses a mask fraction of ρ = 0.2 on their public benchmarks — i.e. ~20 % of the items in each sequence are masked at random; the model predicts the masked items given the unmasked context.
- **Serving.** A `[mask]` is appended at position L+1, and the model predicts the next item at that position. (At training time, the last-position behaviour is often also masked with higher probability, to match the serving-time distribution.)
- **No left-to-right next-item loss** — the training objective is masked prediction only.

### The special `[mask]` token

The item-embedding table has `|V| + 1` rows — one extra row for the `[mask]` token. At training the mask token is substituted into masked positions; at serve the mask token is appended at the predict-next position. The mask-token embedding is learned.

## Training loss

For each training sequence:

1. Pick a random subset `M ⊆ {1, …, L}` with `|M| ≈ ρ · L`. Replace `s_t` with `[mask]` for `t ∈ M`. (Following BERT's "15% replace with 80% mask / 10% random / 10% unchanged" convention is optional in BERT4Rec; the paper uses a simpler 100% masking.)
2. Forward pass gives `f_t` for all t.
3. For `t ∈ M`, compute cross-entropy of `softmax(f_t · E)` against the true `s_t`.

The full softmax over `|V|` items is used in the paper. Modern reimplementations use a sampled softmax over K negatives (same trick as SASRec and GRU4Rec) when the catalogue is large.

## Why bidirectional might help

The paper's argument: next-item prediction sees only the *leftward* context, so the model cannot learn that "after this item I later clicked that one" — information from the right side of a position is ignored. A bidirectional objective exposes that information during training, producing richer item and position representations. At serve time, the bidirectional model sees only the past (the mask is appended to the right), but it has *learned* bidirectional representations.

The analogy to BERT vs. GPT in NLP is exact. The question — unresolved then and partly unresolved now — is whether the recsys task rewards bidirectional pretraining as much as it rewarded bidirectional pretraining in NLP.

## The replication caveat

The original BERT4Rec paper reports comfortable improvements over SASRec on the public MovieLens / Amazon / Steam benchmarks (often +5 – 20 % on NDCG@10). **Petrov and Macdonald** (*A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation*, RecSys 2022) re-ran the paper with multiple published implementations and found that the reported gains were sensitive to training-regime details (number of epochs, sequence length, random seed) and were often not reproducible under standard training budgets. Their finding: with enough training budget and the right hyperparameters, BERT4Rec can match or slightly exceed SASRec on the same benchmarks, but the ratio of training cost to quality lift is poor compared to a well-tuned SASRec.

For a level-40 engineer:

- **Default to SASRec.** It is faster to train, has fewer failure modes, and in a well-tuned regime matches BERT4Rec on most benchmarks.
- **Reach for BERT4Rec when** — you already have the transformer infra and training budget, your sequences are long enough that bidirectional context plausibly helps, *and* you are willing to invest in the hyperparameter search Petrov & Macdonald show is necessary.
- **Do not cite BERT4Rec's original numbers as production ground-truth.** Use the replication study's numbers instead.

<!-- needs-research: cite the exact Petrov & Macdonald replication delta between their re-tuned BERT4Rec and their SASRec baseline once a reviewer wants hard numbers (currently paraphrased as "match or slightly exceed"). -->

## Example — training-step sketch

```python
import torch

def mask_sequence(item_ids, vocab_size, mask_token_id, mask_fraction=0.2):
    """
    item_ids: (batch, L) long tensor
    returns:  (masked_input, labels, loss_mask)
      masked_input: input with masked positions replaced by mask_token_id
      labels: original ids at masked positions, -100 elsewhere (ignored by CE)
      loss_mask: (batch, L) bool — True where loss contributes
    """
    probs = torch.rand_like(item_ids, dtype=torch.float)
    loss_mask = probs < mask_fraction
    masked_input = torch.where(loss_mask, torch.full_like(item_ids, mask_token_id), item_ids)
    labels = torch.where(loss_mask, item_ids, torch.full_like(item_ids, -100))
    return masked_input, labels, loss_mask

def bert4rec_loss(model, item_ids, mask_token_id, vocab_size):
    masked_input, labels, loss_mask = mask_sequence(item_ids, vocab_size, mask_token_id)
    hidden = model(masked_input)                       # (B, L, d)
    logits = hidden @ model.item_embed.weight.T        # (B, L, |V|)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, vocab_size),
        labels.view(-1),
        ignore_index=-100)
    return loss
```

The `ignore_index=-100` trick is borrowed verbatim from BERT training in NLP — positions that are not masked contribute zero loss. The model is BERT with a different tokeniser.

## Scaling and production notes

- **Training cost.** Masked prediction forces the model to converge on fewer positive signals per step (only the ρ·L masked positions contribute loss, vs. SASRec where every position contributes). Expected effect: BERT4Rec needs ~1/ρ more epochs to reach comparable training loss. This is the second half of the replication caveat.
- **Serving cost.** Identical to SASRec at serve time — one forward pass through the transformer, then a softmax or dot-product against candidates.
- **Mask fraction.** ρ = 0.15 is the BERT default; BERT4Rec paper uses 0.2. For long sequences (L ≫ 100) smaller ρ can help, because the fraction of corrupted signal per sequence otherwise grows and the task becomes harder than useful.
- **Position of last-item masking.** To mimic the serving-time pattern, make sure some fraction of training examples mask the *last* position; otherwise there is train/serve skew on the exact position the model will be asked to predict at serve.

## The deeper question — is bidirectional the right prior here?

The strongest intellectual criticism of BERT4Rec is this: in NLP, bidirectional context is clearly real information (the word *after* "bank" disambiguates "river bank" vs. "savings bank"). In sequential recsys, the item *after* the current one is causally determined by the current state of the user — "I will click item y next" is partly caused by "I clicked item x now", and that causal direction is strictly left-to-right. A bidirectional model can memorise the forward-and-backward consistency in a dataset without acquiring a better representation of the *user's left-to-right generative process*.

The counter-argument: the training-set is observational, not causal, and the model's job is to *predict* a held-out item given its context — the context is bidirectional at training time, and the model learns richer representations from that context even if the serving-time problem is left-to-right.

Both sides have a defensible case. The empirical answer across benchmarks is "sometimes bidirectional helps a little, usually not enough to justify the cost over a well-tuned SASRec". Chapter 10 (authoring the standard) is where a level-40 engineer takes a position for their organisation.

## Summary

- BERT4Rec (Sun et al., CIKM 2019) replaces SASRec's causal mask + next-item loss with **full attention + masked-item prediction** — the BERT recipe applied to item sequences.
- Architecture is nearly identical to SASRec (same embedding + positional encoding + transformer encoder stack); the mask on the attention is lifted and the loss computes on `[mask]` positions.
- Introduces a `[mask]` item id that is substituted into masked positions in training and appended at the predict-next position at serve.
- The original paper's gains over SASRec have been shown by Petrov & Macdonald (RecSys 2022) to be smaller and more hyperparameter-sensitive than reported; BERT4Rec is a reasonable upgrade over SASRec *given* the training budget and tuning willingness, otherwise SASRec remains the default.
- Transformer-backbone depth lives in `nlp-engineer-learning`; this module names only the recsys-specific choices.

Chapter 07 extends the self-attentive family with S3-Rec — self-supervised pretext objectives that extract additional signal from item attributes and segment structure.
