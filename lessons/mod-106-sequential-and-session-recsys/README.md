# mod-106-sequential-and-session-recsys: Sequential and Session-Based Recommendation at Engineer Depth

**Estimated effort:** 16 hours

This module is where a level-40 Recommendation Systems Engineer learns to **replace the bag-of-features user representation of mod-103 / mod-105 with a sequence encoder** — a module that reads the user's ordered interaction history and produces a dense representation that captures short-run intent and long-run interest. From GRU4Rec (Hidasi et al., ICLR 2016) as the simplest competitive baseline, through the DIN / DIEN behaviour-attention family that became Alibaba's production ranker shape, into the self-attentive transformer family (SASRec, BERT4Rec, S³-Rec), up through consumer-scale long-sequence modelling (SIM, ETA, PinnerFormer, Amazon Reviews 2023 lifelong-history baselines, embedding-rotation discipline), closing on the organisation-level sequential-modelling standard and the boundary to `nlp-engineer-learning` and mod-109.

Chapter 10 is where this module's "author the standard" theme lives: the module is not just a tour of architectures but a decision framework for which one your organisation adopts where. Chapter 11 names the two large adjacent bodies of work this module deliberately does not re-teach — the transformer backbone itself (peer: `nlp-engineer-learning`, level 30) and the generative-recsys line (sibling: mod-109).

## Learning objectives

- Build session-based RNN rankers (GRU4Rec, Hidasi et al. ICLR 2016) as the simplest competitive sequential baseline.
- Build behaviour-attention rankers — DIN (Zhou et al. KDD 2018) and DIEN (Zhou et al. AAAI 2019) — with the attention-over-fixed-window behaviour pattern that became standard at Alibaba and broadly.
- Build self-attentive sequential rankers — SASRec (Kang & McAuley ICDM 2018) with causal-attention + sampled-softmax; BERT4Rec (Sun et al. CIKM 2019) with bidirectional MLM pretraining; S³-Rec (Zhou et al. CIKM 2020) with self-supervised pretext objectives.
- Engineer long-sequence modelling at consumer scale — Pinterest PinnerFormer (Pancha et al. KDD 2022) sampled-item encoder, Amazon Reviews 2023 lifelong-history modelling, SIM / ETA two-stage search (Alibaba CIKM 2020 / arXiv 2021), embedding-rotation / reset discipline — well enough to pick a strategy at 10⁸ user × 10³ history length.
- Author the sequential-modelling standard the organisation adopts (DIN-style fixed-window attention vs. SASRec / BERT4Rec-style transformer over sessions vs. the generative-recsys line covered in mod-109).
- Cite the boundary to `nlp-engineer-learning` (peer, level 30) on transformer-backbone depth that is consumed and not re-taught.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [The Sequential Recsys Contract and Taxonomy](01-the-sequential-recsys-contract-and-taxonomy.md) | Where the sequence encoder lives in the cascade; candidate-conditional vs. candidate-independent sub-contracts; the three families (RNN, behaviour-attention, self-attentive); why sequences beat aggregates; the scale constraint named up front. |
| 02 | [GRU4Rec — Session RNNs and the Sampled Loss](02-gru4rec-session-rnns-and-the-sampled-loss.md) | Hidasi et al. ICLR 2016 formally; session-parallel mini-batches; TOP1 / BPR / BPR-max sampled losses; the simplest competitive baseline. |
| 03 | [DIN — Fixed-Window Attention Over Behaviors](03-din-fixed-window-attention-over-behaviors.md) | Zhou et al. KDD 2018; target-attention over behaviours; Local Activation Unit; Dice; GAUC; the Alibaba production ranker shape. |
| 04 | [DIEN — Interest Evolution with GRU and Auxiliary Loss](04-dien-interest-evolution-with-gru-and-aux-loss.md) | Zhou et al. AAAI 2019; Interest Extractor + Interest Evolution layers; AUGRU; the auxiliary next-event loss; when order-awareness pays over DIN. |
| 05 | [SASRec — Causal Self-Attention and Sampled Softmax](05-sasrec-causal-self-attention-and-sampled-softmax.md) | Kang & McAuley ICDM 2018; causal mask + next-item prediction + sampled softmax; serving as retrieval user tower or ranker user slice; why it beats GRU4Rec on long sequences. |
| 06 | [BERT4Rec — Bidirectional MLM Pretraining](06-bert4rec-bidirectional-mlm-pretraining.md) | Sun et al. CIKM 2019; full-attention + masked-item prediction; Petrov & Macdonald RecSys 2022 replication caveat; when the bidirectional objective actually pays. |
| 07 | [S³-Rec — Self-Supervised Pretext Objectives](07-s3rec-self-supervised-pretext-objectives.md) | Zhou et al. CIKM 2020; AAP / MIP / MAP / SP tasks; InfoNCE contrastive form; related follow-ups (CL4SRec, ICLRec, DuoRec); when pretext pretraining is worth the engineering overhead. |
| 08 | [Long-Sequence Modelling at Scale](08-long-sequence-modelling-at-scale.md) | The four strategies — fixed window + SIM/ETA two-stage search, PinnerFormer sampled-item encoder, long-sequence transformers (FlashAttention / Performer / Linformer), multi-interest compression (MIND / ComiRec / SDM). How to pick at 10⁸ users × 10³ history. |
| 09 | [Embedding Rotation, Reset, and Vocabulary Churn](09-embedding-rotation-reset-and-vocabulary-churn.md) | Cold-start, zombie ids, embedding drift, collision churn; side-information bootstrap, rotation / reset cadence, version-stamping, collisionless tables (mod-105 ch. 10). The operational SOP the standard must include. |
| 10 | [Authoring the Sequential-Modelling Standard](10-authoring-the-sequential-modelling-standard.md) | The one-page decision document: primary retrieval encoder, primary ranker sequence head, mod-109 boundary. The four-cell decision matrix. Worked example. Anti-patterns the standard forbids. |
| 11 | [Boundaries — `nlp-engineer-learning` and mod-109](11-boundaries-to-nlp-engineer-and-mod-109.md) | What the NLP peer owns (transformer backbone), what this engineer consumes; what mod-109 owns (generative recsys), when to cross the boundary, standard's position on adoption. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [GRU4Rec Session Recommendation](exercises/exercise-01-gru4rec-session-recommendation.md) | 2 h |
| 02 | [DIN Behaviour-Attention on Amazon Reviews](exercises/exercise-02-din-behavior-attention-on-amazon-reviews.md) | 3 h |
| 03 | [SASRec Self-Attentive Sequential Recsys](exercises/exercise-03-sasrec-self-attentive-sequential-recsys.md) | 3 h |
| 04 | [BERT4Rec Bidirectional MLM Pretraining](exercises/exercise-04-bert4rec-bidirectional-mlm-pretraining.md) | 3 h |
| 05 | [PinnerFormer-Style Long-Sequence Walkthrough](exercises/exercise-05-pinnerformer-style-long-sequence-at-scale-walkthrough.md) | 3 h |

Exercises 01 → 05 chain: the GRU4Rec baseline in 01 is the floor every later exercise must clear; 02 adds candidate-conditional attention; 03 replaces the RNN with a causal transformer and makes the user embedding ANN-indexable; 04 switches to the bidirectional objective and measures whether it is worth the compute on the same data; 05 is the consumer-scale walkthrough — serving-time cached user embedding, embedding-rotation SOP, long-history handling.

## Structure

- `01-…md` … `11-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **mod-101** of this track — level-40 role framing and the multi-stage cascade; the sequence encoder plugs into the cascade spots named in mod-101 chapter 02.
- **mod-103** of this track — feature stores and parity. The item-id embedding table in every chapter here is the mod-103 sparse-feature hierarchy; the embedding-rotation SOP in chapter 09 extends mod-103 chapter 07's training-serving parity story.
- **mod-104** of this track — candidate generation. The retrieval user tower this module's sequence encoders plug into is the mod-104 chapter 02 two-tower; the multi-interest discussion in chapter 08 links back to mod-104 chapter 08.
- **mod-105** of this track — deep ranking. The ranker's DLRM-shape skeleton is the one into which chapters 03 – 04 plug the behaviour-attention head and chapters 05 – 07 plug the SASRec / BERT4Rec encoder. Chapter 09 of mod-105 (TorchRec sharding) and chapter 10 (collisionless embeddings) are the storage layers this module's embedding tables use.

## What comes next

- **mod-107 — Learning to rank and counterfactual evaluation.** Pointwise losses used throughout this module (BCE, sampled softmax) give way to pairwise/listwise losses and off-policy evaluation; the same sequence encoder is reused.
- **mod-108 — Bandits, RL, and exploration.** Treats this module's sequence-encoder output as the exploitation score; exploration lives on top.
- **mod-109 — LLM and generative recsys.** The sibling line — generative models that emit items rather than scoring candidates. Chapter 11 of this module names the boundary.
- **mod-110 — Evaluation and online experimentation.** A/B tests of the sequence-model ablations are evaluated under mod-110's framework.
- **mod-111 — Serving, MLOps, and continuous training.** The PinnerFormer-style sampled-encoder serving pattern (chapter 08) is operationalised here; the embedding-rotation SOP (chapter 09) runs as a scheduled job under mod-111 infra.
- **mod-112 — Fairness, diversity, and responsible recsys.** The sequence encoder is a point of leverage on representational fairness — a biased history is amplified by a history-conditioned model.
- **mod-113 — Staff-scope recsys program leadership.** Composes the per-surface sequential standards across teams.
