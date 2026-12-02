# The Ranking Stage and the DLRM Pattern-Template

## Motivation

The mod-101 cascade is `events → feature store → retrieval → coarse rank → fine rank → rerank → policy`. mod-104 built the retrieval stage. This module owns the **ranking** stage — the stage whose job is to score the few hundred to few thousand candidates retrieval produced and return them to the re-ranker as an ordered list with per-item logits. Where retrieval optimises *recall under tight compute*, ranking optimises *predicted relevance under a richer compute budget*. Every cross-feature between the user and a candidate, every multi-task head, every expensive embedding lookup happens here.

The ranker is where **cross-features earn their keep**. Retrieval cannot score `user × item` jointly, because factorising the score into `u(x) · v(y)` is the price of ANN indexability (mod-104 chapter 02). The ranker is no longer under that constraint — it sees a bounded candidate set, so it can afford to run a cross-network that reads `(user, item, context)` together. This chapter names the ranking-stage contract — inputs, outputs, cost model, latency budget — and then introduces **DLRM** (Deep Learning Recommendation Model; Naumov et al., *Deep Learning Recommendation Model for Personalization and Recommendation Systems*, arXiv:1906.00091, 2019) as the *pattern-template* the rest of the module specialises.

Every production ranker shipped since ~2017 — DeepFM, xDeepFM, DCN v2, Wide & Deep, MMoE, PLE, ESMM, and their many derivatives — is a specialisation of one skeleton: **dense features → bottom MLP; sparse features → embedding tables; feature-interaction layer; top MLP → head(s)**. DLRM is the paper that named that skeleton, and TorchRec is the open-source library that implements its scale-out (chapter 09). The pattern is the thing a level-40 engineer learns; the individual papers are its parameters.

## The ranking-stage contract

The ranker is a function:

```
rank(candidates, request, feature_snapshot) -> List[(item_id, logit, task_scores)]
                                               |candidates| ∈ [hundreds, low thousands]
                                               ordered by overall_score desc
```

Four invariants hold at every production deployment:

1. **Candidate-set size.** The ranker reads `|candidates|` ≈ 200 – 2,000 items from retrieval (mod-104 chapter 01). That number is the single most consequential system parameter — it sets the per-request compute budget. Larger candidate sets buy recall from the retrieval stage but burn compute in ranking.
2. **Latency budget.** On a typical 50 ms p99 end-to-end surface, ranking gets **10 – 30 ms p99** — strictly more than retrieval (5 – 15 ms) because of the per-candidate cross-feature work, strictly less than the total budget because re-rank and policy need their own slices.
3. **Cross-features are the point.** The ranker reads features the retriever cannot — `user × item` interaction features (how often this user interacts with this creator, this category, this price band), `user × context` features (time-of-day sensitivity), `item × item` features (relatedness to recently-engaged items). Chapter 02 shows how DLRM composes them.
4. **Multi-head output.** Modern rankers are multi-task — one network, several heads: `p(click)`, `p(play>30s)`, `p(like)`, `p(save)`, `p(conversion)`. The business cares about a weighted combination of these; chapters 06–08 own the multi-task family.

## Why the ranker is a distinct stage

A one-stage retriever-only system — "just return retrieval's output ordered by dot-product" — fails for three reasons:

- **Cross-features.** Retrieval cannot read features of the form `f(x, y)` (chapter 02 of mod-104). The ranker is where `user-clicked-this-category-k-times`, `time-since-last-exposure-to-this-creator`, and `item-and-user-same-locale` features turn `argmax u(x) · v(y)` into a correctly-calibrated prediction.
- **Business-metric calibration.** Dot-product is monotonic in predicted relevance but *uncalibrated*. The business wants `p(click)` ∈ [0, 1] with a stable base rate so that downstream (ad bidding, policy, re-rank) can combine it with other signals. The ranker's BCE / multi-task head delivers calibrated probabilities; retrieval does not.
- **Multi-task.** Retrieval has one objective (surface-the-relevant-item). Ranking has as many objectives as the business has engagement signals. mod-101 chapter 05's business-metric contract is operationalised here.

## The three ranker families

Every ranker a level-40 engineer ships belongs to one of three families:

### DLRM-family rankers

- **Shape.** Dense features → bottom MLP → dense vector; sparse features → embedding lookups → embedding vectors; `pairwise-dot-product(dense_vec, embedding_vec_1, …)` → interaction vector; concatenate with dense vector → top MLP → logit(s).
- **Dominant reference.** Naumov et al., *Deep Learning Recommendation Model for Personalization and Recommendation Systems*, arXiv:1906.00091, 2019. TorchRec is the PyTorch reference implementation (chapter 09); NVIDIA HugeCTR is the comparator (chapter 10).
- **What it does well.** Scales to trillions of sparse features (TorchRec + FBGEMM kernels); the pairwise-dot-product interaction captures second-order crosses cheaply; dense + sparse split cleanly maps onto the mod-103 feature hierarchy.
- **What it struggles with.** Only second-order interactions out of the box — higher-order crosses need the cross-network variant (DCN v2, chapter 05) or the CIN variant (xDeepFM, chapter 04).

Chapter 02 builds this family. Every other ranker in this module is essentially *DLRM-plus-this-extra-interaction-primitive*.

### Explicit-feature-interaction rankers

- **Shape.** Same bottom structure as DLRM; the interaction layer is replaced by an *explicit* higher-order crosser — a cross-network (DCN / DCN v2), a CIN (xDeepFM), or an FM-plus-deep composition (DeepFM).
- **Dominant references.** Wang et al., *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*, WWW 2021; Guo et al., *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction*, IJCAI 2017; Lian et al., *xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems*, KDD 2018.
- **What they do well.** Explicitly model high-order feature interactions in a controllable way, without relying on MLP depth to discover them. On tabular CTR data with many sparse features, they consistently beat a deep MLP alone.
- **What they struggle with.** More hyperparameters than a plain MLP; the interaction primitives (`cross-net`, `CIN`) need careful implementation because naive versions are numerically unstable or quadratic in feature count.

Chapters 03 (Wide & Deep, the ancestor), 04 (DeepFM, xDeepFM), and 05 (DCN v2) build this family.

### Multi-task rankers

- **Shape.** One backbone (DLRM or DLRM-plus-cross-net), several task-specific heads, and an architectural mechanism for reducing *negative transfer* between the tasks — MMoE's gated mixture of experts, PLE's task-shared vs task-specific expert split, or ESMM's entire-space factorisation.
- **Dominant references.** Ma, Zhao, Yi, Chen, Hong, Chi, *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts*, KDD 2018; Tang, Liu, Zhao, Zeng, Lin, Jiang, *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations*, RecSys 2020 (Best Paper); Ma, Zhao, Hao, Guo, Xu, Gai, *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate*, SIGIR 2018.
- **What they do well.** Share representation across correlated tasks (CTR, dwell, like) without catastrophic negative-transfer loss on any one task; ESMM specifically handles the CVR data-sparsity + sample-selection-bias problem in e-commerce.
- **What they struggle with.** Hyperparameter sensitivity (number of experts, gate temperature, task-weight combination); opacity of which expert is doing what; harder to debug a regression in one task without touching the rest.

Chapters 06 (MMoE), 07 (PLE), and 08 (ESMM) build this family.

## The DLRM pattern-template, named

Every model in this module decomposes into five blocks. Name them once, and the rest of the module is "which block did this paper change":

```
                       ┌──────────────────────────────────────┐
dense features ──────▶ │  Bottom MLP (dense → dense vector)   │─────┐
                       └──────────────────────────────────────┘     │
                                                                    ▼
                       ┌──────────────────────────────────────┐    ┌────────────────────┐
sparse feature 1 ────▶ │  Embedding table 1                   │──▶ │  Interaction layer │
sparse feature 2 ────▶ │  Embedding table 2                   │──▶ │                    │
...                    │  ...                                 │    │  (DLRM: pairwise   │
sparse feature K ────▶ │  Embedding table K                   │──▶ │   dot-product;     │
                       └──────────────────────────────────────┘    │   DCN: cross-net;  │
                                                                   │   xDeepFM: CIN;    │
                                                                   │   DeepFM: FM;      │
                                                                   │   W&D: wide cross) │
                                                                   └─────────┬──────────┘
                                                                             │
                                                                             ▼
                                                              ┌─────────────────────────────┐
                                                              │  Top MLP (interaction →     │
                                                              │  logit or per-task logits)  │
                                                              └─────────────────────────────┘
                                                                             │
                                                                             ▼
                                                              ┌─────────────────────────────┐
                                                              │  Multi-task heads (MMoE,    │
                                                              │  PLE, ESMM) — optional      │
                                                              └─────────────────────────────┘
```

The blocks:

1. **Dense features** — continuous numerical features from mod-103 chapter 01 (counts, rates, recencies, durations, prices). Pass through a shallow MLP (the "bottom MLP" in Naumov's paper) that normalises them to the same dimension as the sparse embeddings.
2. **Sparse feature embeddings** — categorical / id features from mod-103 chapter 01 (user id, item id, category, creator, locale, device). Each gets its own embedding table; the row count dominates memory (chapters 09–10).
3. **Feature-interaction layer** — the block that distinguishes DLRM from DeepFM from DCN v2 from xDeepFM. In DLRM, pairwise dot-product between every (dense vector, sparse-embedding vector) pair. In DeepFM, an FM over the sparse embeddings. In DCN v2, a cross-network. In xDeepFM, a CIN. In Wide & Deep, a wide manually-crossed linear model.
4. **Top MLP** — takes the interaction output and the original dense vector, produces the logit(s).
5. **Multi-task heads (optional)** — one head per task (CTR, dwell, like, save). Everything above the interaction layer branches into per-task sub-networks; MMoE / PLE / ESMM are different architectures for the branching.

Chapter 02 fills in the DLRM specifics — the exact shapes of blocks 1, 2, 3, 4. Chapters 03–05 vary block 3. Chapters 06–08 add block 5. Chapters 09–10 scale blocks 2 and 3. Chapter 11 is case studies of real-world specialisations.

## The ranker's feature inputs

The ranker reads the richest slice of the mod-103 feature hierarchy. Three categories of inputs are production-standard:

- **User-side features.** User id (sparse), demographic features (sparse: locale, device, platform), behavioural features (dense: counts of interactions by category, by creator, by time-window; aggregates over the last 7 / 30 / 90 days), sequence features (sparse: last-N interacted item ids — see mod-106 for the sequence-encoder depth).
- **Item-side features.** Item id (sparse), item categoricals (category, creator, brand, locale), item dense features (age, engagement rates, price, duration), item content embeddings (NLP title/description embedding; CV thumbnail embedding — frozen or fine-tuned, see mod-103 chapter 05).
- **Cross / context features.** The signals retrieval could not see: user-item historical interaction counts, user-category affinity, user-creator affinity, time-of-day, device-context, request-id-correlated A/B assignment.

Cross features are often prepared as *pre-computed dense statistics* (fetched from the feature store) rather than computed inside the model, because computing them in-model would need both sides of the pair as inputs to the same bottom MLP — exactly the scalability trap retrieval was engineered to avoid. Chapter 02's DLRM paper is explicit about this: the model consumes *already-materialised* cross features as part of the dense input; the interaction layer discovers *further* crosses on top.

## Multi-task is the default, not a feature

An important framing shift from mod-104 to mod-105: **retrievers are almost always single-objective; rankers are almost always multi-task**. A retriever returns candidates that satisfy "is this item plausibly relevant"; a ranker scores them against every engagement signal the business cares about and combines the scores into a single ordering.

A production ranker trained on a single engagement signal (say, clicks) will reliably optimise that signal at the cost of everything else — click-bait items will dominate the ranking even when watch-time, like-rate, and retention collapse. The classical fix is multi-task: train heads on `p(click)`, `p(watch>30s)`, `p(like)`, `p(save)`, and combine with learned or hand-tuned weights. The architectural question — "how do the shared and task-specific parts of the network interact" — is chapters 06–08's subject. The business question — "what does the final combined score look like" — is mod-110's.

Chapter 08 names the special case: in e-commerce, `p(conversion)` is extremely sparse (most clicks don't convert) and biased (only clicked items can convert). ESMM is the architecture that fixes the sample-selection-bias problem by training on `p(click) × p(conversion | click)` end-to-end on the entire-space (all impressions), not just the sub-space of clicks. Every recommend-to-buy surface in e-commerce — Taobao, Lazada, Amazon, Instacart, DoorDash — uses either ESMM or a derivative.

## The cost model

A level-40 engineer reasons about ranker cost along five axes. Chapters 09 and 10 go deep on the first three.

- **Embedding memory.** Sparse embedding tables dominate the ranker's static memory. A production CTR model has 10 – 10,000 sparse features; at 10⁷ – 10⁹ unique ids per feature × 32 – 128 dimensions × 4 bytes/float, the tables run 10 GB – 1 TB. This is why sharding (TorchRec, HugeCTR) and collisionless storage (Monolith) matter.
- **Embedding lookup bandwidth.** Each training step reads millions of rows from the embedding tables in a wide all-to-all gather. On modern hardware (A100 / H100 clusters), embedding-table I/O dominates the step time of a ranker, not matmul.
- **MLP flops.** The top MLP + interaction layer runs at fixed cost per sample. Small compared to the embedding bandwidth at training; dominant at serving (when the embeddings are cached in the on-device embedding store).
- **Per-request cross-feature compute.** Features derived from the current `(user, candidate)` pair (last-engagement-timestamp, affinity count) must be read or computed per candidate at serving — mod-103 chapter 01's online-store budget.
- **Throughput.** Measured in samples/sec at training, QPS at serving. Training throughput is a TorchRec / FBGEMM concern (chapter 09); serving throughput is a mod-111 concern.

The level-25 peer (`training-pipeline-engineer`) owns axes 1, 2, 5; the level-30 peer (`ai-infra-performance`) owns axes 2 and 3. The level-40 ranker owner owns axis 4 and the *choice* of model that determines all of them. Chapter 12 makes this split explicit.

## What this chapter has not covered

- The **DLRM paper itself** — architecture, Criteo benchmark, MLPerf, TorchRec reference. Chapter 02.
- The **explicit-feature-interaction family** — W&D, DeepFM / xDeepFM, DCN v2. Chapters 03–05.
- The **multi-task family** — shared-bottom, MMoE, PLE, ESMM. Chapters 06–08.
- The **embedding-scale infra** — TorchRec sharding, FBGEMM kernels, Monolith, HugeCTR HPS. Chapters 09–10.
- The **industry case studies** — Airbnb, DoorDash, Instacart, LinkedIn, Spotify. Chapter 11.
- The **peer boundaries** — what the training-pipeline peer owns, what the ai-infra-performance peer owns. Chapter 12.

## Summary

- The ranking stage scores a bounded candidate set from retrieval under a 10 – 30 ms latency budget, reads the richest feature slice (including user × item cross features retrieval could not see), produces calibrated per-task probabilities, and is the point in the cascade where cross-features earn their keep.
- Every production deep ranker since 2017 is a specialisation of one skeleton — the **DLRM pattern-template**: dense → bottom MLP; sparse → embedding tables; feature-interaction layer; top MLP → per-task heads.
- The three ranker families — DLRM-style, explicit-feature-interaction (W&D / DeepFM / xDeepFM / DCN v2), and multi-task (MMoE / PLE / ESMM) — are all read as "which block of the template did this paper change".
- Multi-task is the default. A ranker trained on a single engagement signal reliably over-optimises it and regresses every other signal; the business-metric contract from mod-101 chapter 05 lives here.
- Cost dominates on embedding memory and lookup bandwidth, not matmul. Chapters 09–10 explain why, and the peer boundaries in chapter 12 explain who owns the fix.

Chapter 02 builds DLRM itself — the paper, the architecture, the Criteo + MLPerf benchmark, and the TorchRec + FBGEMM reference stack. Every chapter after that is a specialisation.
