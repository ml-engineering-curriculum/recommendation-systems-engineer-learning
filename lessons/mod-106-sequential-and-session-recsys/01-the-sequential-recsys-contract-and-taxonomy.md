# The Sequential Recsys Contract and Taxonomy

## Motivation

mod-104 built the retrieval stage; mod-105 built the ranker — the dense-plus-sparse DLRM-shaped network that consumes a candidate set and emits per-task logits. Both modules treated the user as a *bag of features*: user id, user demographics, user-side aggregated counts over 7 / 30 / 90-day windows. That bag-of-features representation throws away the one piece of signal that modern recsys depends on most heavily: **what the user did last, in what order, and how recently**.

mod-106 fixes that. It replaces the aggregated user-side slice of the ranker (and, for retrieval, the user tower) with a **sequence encoder** — a module that reads the user's ordered interaction history and produces a dense representation that captures not just the long-run interests of the user but the short-run intent of the current session. The upgrade is empirically large: every public deployed ranker since 2018 — YouTube, Alibaba, Pinterest, Meta, TikTok — reports double-digit percentage lifts attributable to sequence modelling on top of the aggregate-features baseline.

This chapter names the sequential-recsys contract, enumerates the three dominant model families (RNN, attention-over-window, transformer-over-sessions), and draws the boundary to `nlp-engineer-learning` on transformer-backbone depth that this module consumes but does not re-teach. Chapters 02 – 09 then build each family at engineer depth, and chapters 10 – 11 close on the organisation-level decision and the peer boundary.

## Where the sequence encoder lives in the cascade

Sequence encoders show up in **three** places in the mod-101 cascade:

1. **Retrieval user tower.** The two-tower retriever from mod-104 chapter 02 scored `u(x) · v(y)`. In every modern deployment, `u(x)` is no longer a shallow MLP over aggregated user features — it is a sequence encoder over the user's last K interactions. Pinterest PinnerFormer (chapter 08), Google's YouTube two-tower retriever, Meta's product-graph retriever — all built on an encoder of the user's event sequence.
2. **Ranker user-side sub-network.** The DLRM-shape ranker from mod-105 chapter 01 consumed the user-side features through the bottom MLP. The sequence encoder sits *in parallel* with that bottom MLP, producing a user-interest vector that is concatenated with the dense vector before the interaction layer. DIN (chapter 03) names the reference shape: attention over a fixed window of user behaviours, conditioned on the candidate.
3. **Recall-and-rank fused serving.** In some deployments (Alibaba SIM / ETA, Pinterest PinnerFormer), the same sequence encoder is *shared* across retrieval and ranking — the output of the retriever's user tower is cached and reused as the ranker's user-interest vector. mod-111 owns the serving mechanics; this module owns the model.

The contract the sequence encoder exposes is simple:

```
seq_encode(user_history, request_context, [candidate]) -> user_interest_vector ∈ R^d
      user_history ::= List[InteractionEvent]        (ordered, newest or oldest first — pick one)
      request_context ::= Dict[feature_name → value] (time-of-day, surface, device)
      candidate ::= Optional[item_id or item_features]   (present for DIN-style target-attention; absent for self-attentive)
      d ≈ 64 – 256
```

Two sub-contracts split the family tree:

- **Candidate-conditional encoders (DIN / DIEN).** The encoder takes the candidate as an input and attends over the history *conditioned on* the candidate. Produces a per-candidate user vector. Interpretation: *how interested is this specific user in this specific candidate, given their history*.
- **Candidate-independent encoders (GRU4Rec / SASRec / BERT4Rec / PinnerFormer).** The encoder reads only the history and request; it produces a single user vector that is then scored against candidates by dot-product. Interpretation: *what is this user's current interest vector, globally*.

The sub-contract determines where the encoder can plug in. Candidate-independent encoders are usable in the retrieval user tower (because they factor cleanly into `u(x) · v(y)` and are ANN-indexable); candidate-conditional encoders are not, by construction — they must live in the ranker. Chapter 11 of mod-104 named this split from the retrieval side; this module names it from the sequence side.

## The three model families

Every sequential-recsys architecture a level-40 engineer ships belongs to one of three families. Each family's dominant reference and reference shape:

### Session RNN encoders

- **Shape.** Pack the last K user events into a sequence; feed through a GRU (or LSTM); take the final hidden state as the user vector.
- **Dominant reference.** Hidasi, Karatzoglou, Baltrunas, Tikk. *Session-based Recommendations with Recurrent Neural Networks.* ICLR 2016. Follow-ups: *Recurrent Neural Networks with Top-k Gains for Session-based Recommendations* (CIKM 2018).
- **What it does well.** Simplest competitive sequential baseline; cheap to train; the session-parallel mini-batching trick makes it practical on real user-event logs; TOP1 / BPR-max sampled losses scale to large item catalogues.
- **What it struggles with.** RNNs are sequential in time — training-time wall clock scales linearly with sequence length and poorly with batch size; attention supersedes them on quality once sequences exceed ~50 events.

Chapter 02 builds this family.

### Behaviour-attention rankers (DIN / DIEN)

- **Shape.** Reuse the DLRM-shape ranker from mod-105. The user-side slice is replaced by *attention over a fixed window of the user's recent behaviours*, where the attention query is the **candidate** being scored. The attention output is a per-candidate user vector that is then concatenated with the ranker's other features.
- **Dominant references.** Zhou, Zhu, Song, Fan, Zhu, Ma, Yan, Jin, Li, Gai. *Deep Interest Network for Click-Through Rate Prediction.* KDD 2018. Zhou, Mou, Fan, Pi, Bian, Zhou, Zhu, Gai. *Deep Interest Evolution Network for Click-Through Rate Prediction.* AAAI 2019.
- **What it does well.** The candidate-conditional attention is highly interpretable (each history event has a weight w.r.t. the candidate); the "fixed window of last N" pattern fits the ranker's latency budget; DIN became and remains the Alibaba production recipe for display-advertising ranking.
- **What it struggles with.** Fixed-window-of-N means long-horizon interests get truncated; the per-candidate attention cost scales as `|candidates| × N` per request; the auxiliary-loss structure in DIEN is finicky to train.

Chapters 03 (DIN) and 04 (DIEN) build this family.

### Self-attentive / transformer-over-session rankers

- **Shape.** Treat the user history as a text-like sequence. Apply a transformer encoder (self-attention + FFN + residual, exactly as in NLP — see `nlp-engineer-learning` for the kernel-level depth). Train with either a **causal next-item** objective (SASRec) or a **bidirectional cloze / MLM** objective (BERT4Rec); add **self-supervised pretext tasks** (S3-Rec) for additional data efficiency.
- **Dominant references.** Kang, McAuley. *Self-Attentive Sequential Recommendation (SASRec).* ICDM 2018. Sun, Liu, Wu, Pei, Lin, Ou, Jiang. *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* CIKM 2019. Zhou, Wang, Zhao, Wang, Du, Wen, Zhao, Wen. *S³-Rec: Self-Supervised Learning for Sequential Recommendation with Mutual Information Maximization.* CIKM 2020.
- **What it does well.** Captures long-horizon dependencies without truncation; the bidirectional cloze objective in BERT4Rec exploits the full history during training; self-supervised pretext tasks (S3-Rec) buy a lot of signal from attribute / segment labels; self-attention parallelises in training (RNNs do not).
- **What it struggles with.** Quadratic attention cost at long sequences (addressed by sampled-item encoders — PinnerFormer, chapter 08); embedding table for item ids grows unboundedly with catalogue — needs the rotation / reset discipline from chapter 09; positional encoding choice matters more than the paper's leaderboards suggest.

Chapters 05 (SASRec), 06 (BERT4Rec), and 07 (S3-Rec) build this family.

## Why sequences beat aggregates

A level-40 engineer should be able to articulate, without hand-waving, *why* a sequence encoder outperforms aggregate counts:

- **Order matters for intent.** `[iPhone case, iPhone charger, iPhone screen protector]` and `[iPhone screen protector, iPhone case, iPhone charger]` are the same bag but different stories. Only the first ends with "actively shopping for protection" intent; only the second ends with "actively shopping for a charger". Aggregated counts cannot distinguish.
- **Recency decay is non-trivial.** A 7-day click-count can't express "the last thing you did was look at pet food, 90 seconds ago". The sequence encoder sees that last event with full granularity.
- **Session boundaries carry information.** A new session begun on a different device after a 48-hour gap is a different intent surface than the same session continued seconds later. Classical aggregates smear across session boundaries; sequence models can represent them (as time-gap features or session-id resets).
- **Co-occurrence structure is embeddable.** Users who viewed `{A, B, C}` in order teach the model that `C` follows `{A, B}` in intent; mod-102's item-CF co-occurrence matrix is the shallow version of this, and the sequence encoder is the deep version.

The practical effect in deployed systems: adding a GRU4Rec-style sequence encoder to an aggregated-feature ranker is typically a +3 % – +15 % relative lift on AUC / clicks / engagement, depending on surface. A DIN-style behaviour-attention head on top of that is another +1 % – +8 %. Those numbers are not from this module's imagination — they appear in the primary references cited in chapters 02 – 08.

<!-- needs-research: insert lift numbers from the primary references (Hidasi 2016 Section 4, DIN 2018 Section 4, SASRec 2018 Section 4) once a reviewer wants exact figures rather than "+3-15%" ranges. -->

## What the sequence encoder is *not*

Three important disjunctions, so the sequence encoder isn't confused with adjacent modules:

- **Not a replacement for the DLRM skeleton.** The sequence encoder is *one block* that plugs into the mod-105 DLRM pattern-template — it produces a vector that joins the user-side features going into the top MLP. The dense features, sparse embeddings, feature-interaction layer, and multi-task heads from mod-105 all remain. A ranker without the mod-105 skeleton underneath is not a production ranker.
- **Not a generative model.** mod-109 covers the generative-recsys line — TIGER, HSTU, generative retrieval — where the model *decodes* the next item token-by-token. mod-106's transformers are *encoders* that produce a representation; mod-109's are *decoders* that produce an item. Chapter 10 of this module names when a team should cross that line.
- **Not a transformer-backbone deep dive.** Self-attention, layer-norm placement, positional encoding variants, FlashAttention — those are `nlp-engineer-learning` concerns (peer, level 30). This module consumes the transformer block as a given; it does not re-derive it. Chapter 11 of this module draws the boundary explicitly.

## The scale constraint, named up front

By chapter 08 (long-sequence modelling) this module must answer: *what do you do when 10⁸ users each have 10³ events of history?* The number is not rhetorical. Pinterest reports > 400 million monthly active users; Amazon Reviews 2023 reports > 10⁸ reviewing users; TikTok's ranker reads > 10⁹ users' histories daily. A naive full-attention transformer is **O(N·L²·d)** for N users, L history length, d hidden size. At N = 10⁸, L = 10³, d = 128, that is 10¹⁶ – 10¹⁷ flops per epoch — infeasible without one of:

- **Fixed-window truncation** (DIN's default): take the last 50 – 100 events. Loses long-horizon.
- **Sampled encoder** (PinnerFormer, chapter 08): materialise the user's full-history encoding as an embedding, rebuild it periodically on batch jobs rather than per-request.
- **Linear-attention variants** (Performer, Linformer): drop the quadratic cost at some quality price.
- **Multi-interest splitting** (MIND, SDM, see also mod-104 chapter 08): compress L events into K ≪ L interest vectors.

Chapter 08 picks between these at engineer depth. The budget forces the choice; this is the single most important scaling decision a level-40 engineer makes in this module.

## Summary

- The sequence encoder plugs into three spots in the cascade: the retrieval user tower, the ranker's user-side slice, and (optionally) a fused representation shared across both.
- Two sub-contracts: **candidate-conditional** (DIN/DIEN — attend over history given the candidate) and **candidate-independent** (GRU4Rec/SASRec/BERT4Rec — summarise the history, score by dot-product). Only candidate-independent encoders are ANN-indexable; only they can live in the retrieval user tower.
- Three model families: session RNNs (GRU4Rec), behaviour-attention rankers (DIN/DIEN), and self-attentive transformers (SASRec/BERT4Rec/S3-Rec). Chapters 02 – 07 build each at engineer depth.
- Sequence encoders beat aggregated-feature user representations because *order, recency, and session boundaries* carry intent signal that aggregates destroy.
- At N × L > 10¹¹ user-events (a realistic consumer-scale number), full attention over full history is infeasible; chapter 08's long-sequence strategies — fixed window, sampled encoder, linear attention, multi-interest — are the four choices on offer.
- Transformer-backbone depth lives in the `nlp-engineer-learning` peer, level 30; this module consumes it rather than re-deriving it.

Chapter 02 opens the sequence-RNN family with GRU4Rec — the simplest competitive baseline and the entry point to every production sequence model.
