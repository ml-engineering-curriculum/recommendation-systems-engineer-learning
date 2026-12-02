# The Canonical Multi-Stage Recommendation Architecture

## Motivation

Across the consumer platforms that invented this role — YouTube, Netflix, Pinterest, LinkedIn, Spotify, TikTok, Airbnb, DoorDash, Instacart, Meta — the production recsys stack converges on the same shape. The reason is physical, not stylistic: the item catalog is 10⁶–10¹⁰ items and the latency budget per request is 100–500 ms end-to-end. No single model can score every item with a deep network inside that budget, so the work is split into a cascade of stages that trade recall for precision as the candidate set shrinks.

This chapter is the canonical shape. The next chapter, `03-canonical-industry-references.md`, shows how specific company stacks instantiate it.

## The pipeline, left to right

```
┌──────────────┐    ┌──────────────┐    ┌───────────────────┐    ┌───────────────┐    ┌──────────────┐    ┌───────────────┐    ┌───────────────┐
│  Event       │ →  │  Feature     │ →  │  Candidate        │ →  │  Coarse       │ →  │  Fine        │ →  │  Reranking    │ →  │  Policy /     │
│  logging     │    │  store       │    │  generation       │    │  ranking      │    │  ranking     │    │  (diversity,  │    │  serving      │
│              │    │  (online +   │    │  (retrieval)      │    │  (pre-rank)   │    │  (full       │    │  fairness,    │    │               │
│              │    │   offline)   │    │                   │    │               │    │  features)   │    │  calibration, │    │               │
│              │    │              │    │                   │    │               │    │              │    │  business     │    │               │
│              │    │              │    │                   │    │               │    │              │    │  rules)       │    │               │
└──────┬───────┘    └──────┬───────┘    └─────────┬─────────┘    └───────┬───────┘    └──────┬───────┘    └───────┬───────┘    └───────┬───────┘
       │                   │                      │                      │                   │                    │                    │
   10^6-10^10         online: ms         k = 10^3-10^4 items     k = 10^2-10^3        k = 10-10^2         k = ~size of           request
   events/day         access;            per request            per request           per request         slate                  payload
                      offline:
                      batch
```

The counts (k) are illustrative and surface-specific; the *shape* is universal. Each stage has a job:

- **Event logging.** Captures the user actions (impressions, clicks, dwell, completes, skips, saves, purchases, refunds, returns, abuse reports) that both train the models and compute the online/offline metrics. Owned by `ai-data-engineer`; contract authored by you in mod-103.
- **Feature store.** Materialises user, item, and context features for both training (point-in-time correct) and serving (low-latency lookups). Feast, Tecton, Uber Michelangelo, SageMaker Feature Store, and Vertex AI Feature Store are the common implementations. Online/offline parity is the invariant that breaks silently if nobody owns it — mod-103.
- **Candidate generation (retrieval).** Shrinks the catalog to a few thousand candidates in a few milliseconds. Modern stacks use multiple parallel retrievers: two-tower neural retrieval (Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019) with ANN serving (FAISS, ScaNN, HNSW), graph retrieval (Pinterest PinSage), lexical / BM25 fall-back, user-history retrieval (recent items, similar-item expansion), and rule-based (new / trending / editorial). Depth in mod-104.
- **Coarse ranking (pre-rank).** Cheap scorer that trims thousands to hundreds using a small subset of features — typically a small MLP or distilled model. Not every stack has an explicit coarse stage; compact catalogs skip it.
- **Fine ranking.** The expensive scorer with the full feature set. Modern fine rankers are deep multi-task models — DLRM (Naumov et al., 2019), DCN v2 (Wang et al., WWW 2021), Wide & Deep (Cheng et al., DLRS 2016), DeepFM / xDeepFM, MMoE / PLE / ESMM for multi-task. Depth in mod-105 and mod-106.
- **Reranking.** Operates on the ranked slate. Enforces **diversity** (MMR, DPP), **exposure fairness** (Singh & Joachims, *Fairness of Exposure in Rankings*, KDD 2018), **calibration** (Steck, *Calibrated Recommendations*, RecSys 2018), position-aware adjustments, and business rules (dedup, cold-start promotion, editorial guarantees, policy filters). Depth in mod-112.
- **Policy / serving.** The serving layer that executes the above with 10–50 ms P99 budgets, applies the exploration policy (contextual bandits, mod-108), logs the serve-time context, and emits the data that closes the loop. Serving stacks include Triton, TorchServe, TF-Serving, ONNX Runtime, Vespa for retrieval+ranking, and NVIDIA Merlin HPS for embedding-table sharding. Depth in mod-111.

## Why the cascade exists

Three constraints force the shape:

1. **Latency.** Scoring 10⁹ items with a deep ranker at 10 ms per item is 10⁷ seconds. Even trivial MLPs are too slow at that scale. ANN retrieval reduces the set to thousands before the expensive scorer runs.
2. **Signal quality.** Candidate generation is trained on positive signal only (what the user engaged with) and must be high-recall. Fine ranking has both positives and negatives (impressed-not-clicked) and is trained to discriminate. The objectives are different enough that one model does not serve both well.
3. **Separation of concerns.** Different stages are updated on different cadences — candidate generation and fine ranking often retrain daily or hourly, while reranking policies change on days / weeks under governance review, and business rules change by PR within hours.

## Training signals per stage

Each stage is trained against a different label and loss, which is why the stack has multiple training jobs rather than one:

| Stage | Typical label(s) | Typical loss | Notes |
|---|---|---|---|
| Candidate generation (two-tower) | Positive-only engagement (click, play, purchase) with in-batch negatives | Sampled softmax with log-correction (Yi et al. 2019) | Popularity correction is essential; in-batch negatives bias toward popular items |
| Coarse ranking | Impressed-clicked vs impressed-not-clicked (subset of fine-rank data) | Logistic (binary cross-entropy) | Distilled from the fine ranker is common |
| Fine ranking | Click, dwell, complete, save, purchase, refund, return, abuse — often multi-task | Logistic / Poisson / MTL combinations (MMoE, PLE, ESMM) | Delayed-feedback handling is a known pitfall |
| Reranking | Slate-level listwise objectives + hard constraints | Listwise LTR (mod-107), DPP log-prob, or constrained optimisation | Rarely a single-objective loss |
| Policy / exploration | Online reward | Bandit (LinUCB, Thompson sampling) or off-policy RL | Sits on top of ranker scores |

## Shape variations you will see in the wild

The canonical pipeline above is a reference; real stacks vary in well-understood ways:

- **Compact catalog, no coarse stage.** A music short-form carousel with ~10⁴ eligible items may skip pre-rank and run the fine ranker directly on retrieval output.
- **Many parallel retrievers, blended.** Most consumer feeds run 5–20 retrievers in parallel (embedding, graph, recent-history, trending, cold-start, editorial) and merge candidates with per-source quotas before coarse ranking.
- **Multi-objective fine ranker.** Multi-task learning (MMoE, PLE, ESMM) is the default at platforms that rank against several business metrics (watch time, satisfaction, retention proxy).
- **Reranking owns the policy surface.** Diversity, fairness, calibration, and business rules concentrate in reranking because this is the stage product, legal, and governance can read and audit.
- **Generative / semantic-ID shortcuts.** Recent research (TIGER, HSTU, P5, PinnerFormer) collapses retrieval + ranking into one trillion-parameter generative model. These stacks exist in production at the largest consumer platforms today; the canonical cascade is still the broader industry baseline. Depth in mod-109.

Which shape fits your surface depends on catalog size, latency budget, slate size, cold-start pressure, number of objectives, and regulatory exposure — a level-40 decision, not a level-30 one.

## The hand-off view

Zooming out, the same pipeline looks like a chain of hand-offs:

- `ai-data-engineer` → **event log** → feature store
- `ai-infra-ml-platform` + `recsys` → **feature store contract** (point-in-time, online/offline parity, freshness SLO) → training + serving
- `training-pipeline-engineer` → **training cluster + TorchRec** → trained artifacts
- `ai-infra-performance` → **serving kernels + embedding-table sharding** → serving fleet
- `ai-infra-mlops` → **release pipeline** → shadowed → canary → prod
- `nlp-engineer` + `computer-vision-engineer` → **content embeddings** → feature store
- `fine-tuning-engineer` → **LLM-side post-training** → feature store / generative retriever
- `ai-risk-engineer` + `ai-privacy-engineer` → **governance evidence contract** → audit trail

`04-cross-peer-handoff-contracts.md` fleshes out each of these hand-offs. Exercise 02 asks you to diagram the pipeline above for one real surface in a product you know; Exercise 03 asks you to write the hand-off contracts.

## Summary

- The canonical multi-stage recsys pipeline is **event logging → feature store → candidate generation → coarse ranking → fine ranking → reranking → policy / serving**, trading recall for precision as the candidate set shrinks.
- Three constraints force the shape: latency, signal-quality differences between stages, and separation of concerns across training cadences.
- Each stage has its own label, loss, cadence, and set of peer dependencies. Level-40 scope is to design the composition, not any single stage in isolation.
- Real stacks vary by surface — catalog size, slate size, number of objectives, regulatory exposure — in well-understood ways.
- The next chapter maps the canonical shape onto specific industry stacks so the vocabulary becomes concrete.
