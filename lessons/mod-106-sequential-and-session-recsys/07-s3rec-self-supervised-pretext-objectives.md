# S³-Rec — Self-Supervised Pretext Objectives

## Motivation

SASRec (chapter 05) and BERT4Rec (chapter 06) train a transformer on the direct sequential-recsys objective — predict the next item (or a masked item) given the history. The signal per training example is thin: one (or ρ·L) items per sequence contribute loss. The item-embedding table must learn tens of millions of rows of parameters from that thin signal.

NLP had the same problem. BERT's answer was to add a second self-supervised objective — next-sentence prediction — on top of masked-language-modelling, and later lines (SimCLR, MoCo in vision, SimCSE in NLP) made clear that *any* reasonable self-supervised pretext task helps. The question for recsys became: *what pretext tasks are available that an item-sequence model can learn from without requiring labels*?

**S³-Rec** (Zhou, Wang, Zhao, Wang, Du, Wen, Zhao, Wen. *S³-Rec: Self-Supervised Learning for Sequential Recommendation with Mutual Information Maximization.* CIKM 2020) is the paper that answered. It defines **four pretext tasks** that exploit the structure of (item, attribute, segment) tuples in the data, trains the transformer on all four during a pretraining phase, then fine-tunes on the usual next-item objective. S³-Rec reports consistent gains over BERT4Rec and SASRec on public benchmarks; the four-task recipe has been copied and extended in several follow-up papers (CL4SRec, DuoRec, ICLRec).

For a level-40 engineer, this chapter is about the general pattern — *extract additional training signal from item metadata and sequence structure via self-supervised objectives* — more than about S³-Rec's specific four tasks. Chapter 10 names when this pretrain-then-fine-tune pattern is worth the engineering overhead for an organisation.

## The four pretext tasks

S³-Rec defines four tasks, each using mutual-information maximisation (a contrastive formulation) between two views of the data. Writing `I(X; Y)` for mutual information:

### 1) Associated Attribute Prediction (AAP)

**Task.** Predict an item's attributes from its embedding.

**Why.** Item ids have no meaning on their own; the attributes (category, brand, creator, genre) are the semantic structure. Forcing the item embedding to predict its own attributes anchors each embedding in the attribute space.

**Form.** For each item i with attribute set A_i = {a_1, …, a_k}, a positive is `(E_i, a_j)` for `a_j ∈ A_i` and a negative is `(E_i, a')` for `a' ∉ A_i`. Loss is contrastive (InfoNCE-style).

### 2) Masked Item Prediction (MIP)

**Task.** Predict a masked item in the sequence given its unmasked neighbours — the BERT4Rec objective, applied during pretraining.

**Why.** Captures the item–item co-occurrence structure without any attribute information. This is the backbone objective that transformers for sequences want.

**Form.** Identical to BERT4Rec chapter 06.

### 3) Masked Attribute Prediction (MAP)

**Task.** Predict the attributes of a masked item in the sequence.

**Why.** Even when the exact item is hard to recover (ties on ids, sparse data), the *attributes* of the masked position may be predictable from the neighbours — "the masked thing is an action movie" is a weaker but useful target.

**Form.** At each masked position t, predict the set `A_{s_t}` of attributes of the masked item. The loss is the sum of per-attribute contrastive losses against the attribute embeddings.

### 4) Segment Prediction (SP)

**Task.** Predict whether a given subsequence (segment) comes from the same session / same user / same local chunk as the surrounding context.

**Why.** Captures *session-level* coherence — the model learns that certain subsequences "belong together" even when the exact items don't co-occur elsewhere. The analogue of BERT's next-sentence prediction.

**Form.** For a sequence s, split into context c and segment s'. Positive pair: (c, s') from the same session. Negative pair: (c, s'') where s'' is a subsequence sampled from a different user's history. Contrastive loss against the pooled context and segment representations.

## The S³-Rec training recipe

Two stages:

1. **Pretraining.** Train the transformer and attribute-embedding tables under the sum of the four pretext losses:

   ```
   L_pre = λ_AAP · L_AAP + λ_MIP · L_MIP + λ_MAP · L_MAP + λ_SP · L_SP
   ```

   The paper weighs them equally (λ = 1) in most experiments. Pretraining runs for an epoch or two over the full dataset.

2. **Fine-tuning.** Train the pretrained transformer on the standard next-item objective (SASRec-style, with sampled-softmax or BCE loss) to convergence. Attribute embeddings may be frozen or jointly tuned.

The split mirrors BERT in NLP: a large self-supervised pretraining pass on an auxiliary objective, then a smaller fine-tune on the downstream task.

## Where S³-Rec's gains come from

The paper's ablation is instructive. Removing each task and measuring the drop:

- **AAP** gives the largest improvement in dense-attribute domains (e-commerce, where items have rich metadata). It is near-zero in domains where attributes are a single id (anonymised clickstreams).
- **MIP** is the backbone — removing it collapses pretraining.
- **MAP** adds a small marginal gain on top of AAP + MIP.
- **SP** helps most on *session-structured* data (where there are clear session boundaries in the log) and little on pure sequential data.

The lesson: *the right pretext objective depends on what metadata you actually have*. A platform with rich item attributes and clear session boundaries gets all four; a platform with only item ids gets ~MIP alone, which is BERT4Rec. The engineering decision in chapter 10 includes *what metadata is available*.

## The general pretext pattern — beyond S³-Rec's four

A level-40 engineer should read S³-Rec as **evidence for a pattern**, not a commitment to the exact four tasks:

- **Contrastive sequence augmentation** (CL4SRec, Xie et al., 2020): augment the sequence (crop, mask, reorder) and force augmentations of the same sequence to embed near each other. Does not require attributes — useful on pure clickstream data.
- **Intent contrastive learning** (ICLRec, Chen et al., 2022): cluster user histories and contrast within/between clusters.
- **Duplicate representation learning** (DuoRec, Qiu et al., 2022): re-use the same transformer with two dropout realisations; contrast the two outputs — the SimCSE idea.

Each of these is an application of the same pattern: *define a view-pair relation, train a contrastive loss over it, pretrain the transformer, fine-tune on the main task*. The specific loss is a knob. S³-Rec happens to be the one that named the recsys-specific attribute and segment views; later papers extended the view-pair space.

## Example — contrastive loss sketch

```python
import torch
import torch.nn.functional as F

def info_nce(anchor, positive, negatives, temperature=0.1):
    """
    anchor:    (batch, d)
    positive:  (batch, d)
    negatives: (batch, K, d)
    returns:   scalar loss
    """
    a = F.normalize(anchor, dim=-1)
    p = F.normalize(positive, dim=-1)
    n = F.normalize(negatives, dim=-1)
    pos_sim = (a * p).sum(-1, keepdim=True) / temperature     # (B, 1)
    neg_sim = torch.einsum('bd,bkd->bk', a, n) / temperature  # (B, K)
    logits = torch.cat([pos_sim, neg_sim], dim=-1)            # (B, 1+K)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)

# Associated Attribute Prediction: anchor = item embedding, positive = attribute embedding
#                                  negatives = embeddings of random other attributes.
# Masked Attribute Prediction: anchor = transformer output at masked position,
#                              positive = attribute of masked item.
# Masked Item Prediction: standard BERT4Rec softmax or BCE with sampled negatives.
# Segment Prediction: anchor = pooled context embedding, positive = pooled segment from
#                     the same session, negatives = pooled segments from other users.
```

The whole S³-Rec paper is four instances of this same `info_nce` with different (anchor, positive, negative) definitions.

## Scaling notes

- **Pretraining cost.** The four losses are all computed on the same forward pass through the transformer, so each pretraining step is 1 – 2× the cost of a single-objective step. Across an extra epoch of pretraining, the extra compute is modest.
- **Attribute embedding tables.** Adding per-attribute embedding tables grows memory. For a platform with 10³ categories, 10⁴ brands, 10⁵ creators, that is tens of GB of extra embeddings — same TorchRec sharding story as items in mod-105 chapter 09.
- **Train-serve skew.** The attribute tables must be versioned together with the item-embedding table at serving time — otherwise a stale attribute table can degrade predictions. mod-103 chapter 07's parity story applies verbatim.
- **When the pretraining is dropped.** Some deployments report that initialising with S³-Rec pretraining and fine-tuning to convergence matches joint-training-from-scratch on the final objective — i.e. the auxiliary tasks might not be necessary if training is long enough. This is an empirical question per surface.

## When to reach for S³-Rec

- **High-metadata domains.** Items have rich attributes (e-commerce, movies, music, long-form content). AAP and MAP do real work.
- **Session-structured logs.** Clear session boundaries, reasonable intra-session coherence. SP pays.
- **Thin per-user signal.** Many items per sequence but sparse labels on the downstream task — pretext tasks fatten the training signal.

## When not to reach for it

- **Thin-attribute domains.** If an item is just an id and a title, only MIP / SP are usable and the architecture collapses to BERT4Rec with extra plumbing.
- **Short training budget.** Pretraining doubles the epoch count; a well-tuned SASRec with the same budget is often just as good.
- **Serving-latency sensitivity to the model size.** S³-Rec doesn't fundamentally change the serve-time model size, but it is a common accompaniment to larger transformers that do.

## Summary

- S³-Rec (Zhou et al., CIKM 2020) adds four self-supervised pretext tasks — Associated Attribute Prediction, Masked Item Prediction, Masked Attribute Prediction, Segment Prediction — to the transformer-over-sequences recipe.
- Each task is an InfoNCE-shaped contrastive loss between (anchor, positive, negatives); the four together make a pretraining objective; standard next-item fine-tuning follows.
- The gain per task depends on the data: AAP / MAP pay in high-metadata domains, SP pays in session-structured logs, MIP is always the backbone. In pure-id, flat-log domains, the extra machinery doesn't pay.
- Read S³-Rec as evidence for the general pattern — *pretext-task pretraining on top of a transformer-over-sequences baseline* — and treat the four tasks as one choice point rather than a doctrine. Chapter 10 names the organisation-level decision.

Chapter 08 is where this module faces the consumer-scale long-sequence problem — PinnerFormer, Amazon Reviews 2023 lifelong-history modelling, and the strategies for choosing between fixed-window truncation, sampled encoders, linear attention, and multi-interest compression.
