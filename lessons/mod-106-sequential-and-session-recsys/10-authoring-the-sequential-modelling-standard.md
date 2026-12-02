# Authoring the Sequential-Modelling Standard

## Motivation

Chapters 02 – 09 built the sequential-recsys toolkit — session RNNs, behaviour-attention rankers, self-attentive transformers, long-sequence strategies, embedding-rotation discipline. A level-40 engineer is not just supposed to know these architectures; they are supposed to **own the organisation's choice** of which architecture plays which role in the production stack.

This chapter names the decision: *which sequential-modelling pattern does my organisation adopt as its default, on what grounds, and what is the explicit boundary to the generative-recsys line (mod-109)*. The output is a one-page standard that a staff engineer, a product manager, a data scientist, or a new hire can read and immediately know what sequence-model shape applies where. "We use DIN for display ads; SASRec for feed ranking; PinnerFormer-style cached user embedding for retrieval." A level-40 engineer who cannot write that paragraph has not yet internalised this module.

## The standard's three decisions

A sequential-modelling standard answers three questions, in order:

### 1) What is the primary sequence encoder for retrieval?

The retrieval user tower (mod-104 chapter 02) needs a *candidate-independent* sequence encoder — one whose output is a single user vector, ANN-indexable.

The candidates:

- **Pooled-embedding baseline.** Mean or max-pool of the user's recent item-id embeddings. No sequence model. The floor. Below floor.
- **GRU4Rec-style GRU over the session.** The simplest competitive baseline. Fast training, OK quality. Reach for this when you need a sequence encoder *this sprint* and have no transformer infra.
- **SASRec-style transformer.** The modern default. Parallel training, good quality on long sequences, serves well. The engineer-time choice unless there is a clear reason to downgrade.
- **BERT4Rec-style bidirectional transformer.** Theoretically richer representations; empirically inconsistent gains over SASRec with the hyperparameter tuning the Petrov & Macdonald 2022 replication study required. Reach for it only with explicit budget for the tuning.
- **S³-Rec-style pretext-pretrained transformer.** Reach for it when your items have rich attribute metadata and the pretext tasks have something to bite on. Chapter 07 named when the auxiliary tasks pay.
- **PinnerFormer-style sampled encoder.** The *serving* variant. Any of the above is the training architecture; PinnerFormer is the serving pattern — offline-train, online-cache. At consumer scale, this is the only pattern that makes a transformer-based user embedding operable.

**The standard's output.** A one-sentence answer: *"Our retrieval user tower is {GRU4Rec | SASRec | SASRec-pretrained-with-S³-Rec} served under the PinnerFormer sampled-encoder pattern with daily refresh. The item-embedding table is maintained per chapter 09."*

### 2) What is the primary sequence encoder for the ranker?

The ranker's user-side slice (mod-105 chapters 06 – 08) can be *candidate-conditional*, so a different set of architectures is on the table:

- **No sequence encoder.** Only the aggregated user features from mod-103. Below floor.
- **GRU4Rec hidden state as a user feature.** The GRU runs end-to-end into the ranker as a side-car; the final hidden state concatenates into the DLRM top MLP. Simple; retains the GRU's limitations on long sequences.
- **DIN target-attention.** Candidate-conditional attention over a fixed window. The Alibaba production shape. The right fit when the ranker can afford per-candidate attention and the surface rewards candidate-conditional personalisation.
- **DIEN interest-evolution.** Order-aware DIN. Reach for it when surfaces reward recency / order sensitivity; pay the training-hyperparameter cost.
- **SASRec encoder as a user tower, passed in as a dense feature.** The SASRec hidden state at the last position is used as a user vector; concatenated to the ranker's DLRM top MLP. The "cheap sequence encoder for a ranker" pattern. The output of strategy 2 in chapter 08 plugs in here.
- **SIM / ETA two-stage search over DIN.** At long histories; chapter 08 strategy 1.

**The standard's output.** A one-sentence answer: *"Our ranker's user slice is a {DIN target-attention | SASRec encoder passed as dense feature | SIM-GSU → DIN ESU} over the user's {last 100 events | lifetime history via SIM-GSU}."*

### 3) What is the boundary to mod-109 generative recsys?

mod-109 covers *generative* sequential recsys — TIGER, HSTU, generative retrieval — where the model *decodes* the next item token-by-token rather than scoring an existing candidate set. The architectural shape overlaps with chapters 05 – 07 (it is often the same transformer, differently used), but the *deployment pattern* differs: a generative model competes with retrieval + ranking in producing candidates, rather than feeding into either.

The standard must say explicitly:

- Are we using a generative recsys at all? (Most organisations: no, for now.)
- If yes, does it replace retrieval, augment retrieval, or score the output of retrieval?
- Who owns the training pipeline — the sequence-model team (level 40) or the broader LLM / generative-content team?

**The standard's output.** A one-sentence answer: *"Generative recsys is {not yet adopted | under evaluation in Q{N} | adopted as a retrieval augmentation only} with ownership {this team | the LLM team | shared}; mod-109 chapter {N} is the primary technical reference."*

## The four-cell decision matrix

For a given surface, the primary question is "candidate-conditional ranker attention vs. candidate-independent sequence encoder":

|                                     | Fixed-window history (≤ 200)         | Long-history (> 200)                    |
|-------------------------------------|--------------------------------------|-----------------------------------------|
| **Candidate-conditional (ranker)**  | DIN or DIEN                          | SIM / ETA → DIN / DIEN                  |
| **Candidate-independent (encoder)** | SASRec (or BERT4Rec given budget)    | SASRec + PinnerFormer sampled encoder   |

For most organisations, this matrix yields a two-model stack: *one* candidate-independent encoder (bottom-right or bottom-left), used by both the retriever and as a feature in the ranker, and *one* candidate-conditional ranker head (top-left or top-right) on top. The standard names which cell each surface uses and why.

## Worked example — a feed-ranking standard

Suppose the surface is a short-form video feed at 10⁸ MAU, average user history 500 events, latency budget 50 ms p99 end-to-end.

- **Retrieval user tower.** SASRec trained nightly over last 500 events; served under PinnerFormer sampled encoder, refresh daily. S³-Rec attribute-prediction pretext loss is added because video items have rich metadata (creator, category, duration band). Item-embedding table maintained per chapter 09: daily rotation for live catalogue, quarterly reset.
- **Ranker user slice.** DIN target-attention over last 100 events (fast path); SIM-GSU → ESU DIN over last 500 events for the heavy-persona slice of traffic (slow path; 10 % of requests). The DIN query is the candidate; the cached SASRec embedding from retrieval is appended as a dense feature to the ranker's DLRM top MLP.
- **Generative recsys.** Not adopted; mod-109 evaluation planned for the next cycle.
- **Embedding rotation.** Daily rotation; quarterly reset. Side-information tower (creator embed + title NLP embed + thumbnail CV embed) bootstraps cold-start items. Collisionless table (mod-105 chapter 10 Monolith pattern) adopted for the item id table.

Writing a paragraph like this for your surface is the exit test for this module.

## Common anti-patterns the standard forbids

- **Mixing candidate-independent and candidate-conditional without naming which is which.** A ranker that "uses SASRec and DIN" without clarifying which tower each runs in is a ranker nobody can debug.
- **Operating a transformer in production without an embedding-rotation SOP.** Chapter 09 named the failure modes; chapter 10 names that a standard without an embedding-rotation SOP is incomplete.
- **Shipping BERT4Rec without the Petrov-and-Macdonald tuning budget.** If the engineer has heard "BERT4Rec is better than SASRec" from the 2019 paper and has not read the 2022 replication study, the standard should flag that before the engineer ships.
- **Using DIN as a retriever user tower.** DIN is candidate-conditional; it cannot be ANN-indexed. If the retrieval user tower is DIN, the serving stack has silently fallen back to brute-force scoring.
- **Rolling a new sequence model without re-encoding the user-embedding cache.** The embedding drift from chapter 09; the serving team's incident waiting to happen.

## What this chapter is *not*

- A new paper or primary reference. The chapter composes chapters 02 – 09 into a decision framework; it does not introduce a new model.
- A fixed dogma. The right choice depends on your surface — latency budget, catalogue size, metadata richness, team size, LLM-adjacent capabilities. The chapter names the *questions*; the engineer answers them for their org.
- A replacement for mod-109. Generative recsys is a separate line with separate primary references. Chapter 11 of this module names the boundary.

## Summary

- The sequential-modelling standard is the one-page document a level-40 engineer writes for their organisation. It answers three questions: retrieval encoder, ranker sequence head, mod-109 boundary.
- The primary four-cell decision matrix is candidate-conditional vs. candidate-independent crossed with fixed-window vs. long-history. Most organisations end up with a two-model stack (one candidate-independent encoder + one candidate-conditional ranker head).
- Writing the standard is the exit test for the module. If the engineer cannot produce the "worked example" paragraph for their surface, chapters 02 – 09 have not yet landed.
- The standard forbids a short list of operational anti-patterns — mixing candidate shapes, operating without an embedding rotation SOP, shipping BERT4Rec without tuning budget, DIN in the retriever, model rollouts without cache re-encoding.

Chapter 11 draws the boundary to the `nlp-engineer-learning` peer (transformer-backbone depth that is consumed, not re-taught) and to mod-109 (generative recsys as a separate deployment pattern).
