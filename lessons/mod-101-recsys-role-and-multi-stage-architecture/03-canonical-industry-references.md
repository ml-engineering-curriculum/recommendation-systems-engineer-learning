# Canonical Industry References — How Real Stacks Instantiate the Cascade

## Motivation

The canonical pipeline in `02-the-multi-stage-architecture.md` is a reference shape. Every claim it makes is grounded in a published description of a real production stack. This chapter walks through nine of those references so the vocabulary becomes concrete, and so you have a mental index when you read the next deployed-ranker blog post or paper.

For each reference, we point to **what the primary source actually says** and **which stage(s) in the canonical cascade it instantiates**. Nothing here invents a detail that is not in the cited source; where a well-known claim lacks a citable primary reference, the text uses `<!-- needs-research: ... -->`.

## 1. Covington, Adams, Sargin — *Deep Neural Networks for YouTube Recommendations* (RecSys 2016)

- **What it is.** The founding modern reference for the **two-stage deep recsys cascade**: a *candidate generation* deep network scores a learned user embedding against a learned item embedding and uses approximate nearest neighbour to retrieve hundreds of candidates; a separate *ranking* deep network scores the retrieved candidates with a much richer feature set.
- **Which stages.** Candidate generation + fine ranking. Does not detail a separate coarse stage or a reranking stage; those are later evolutions.
- **Why read it.** The split-objective argument — retrieval trained with sampled softmax over the full item vocabulary, ranking trained as a weighted logistic / ordinal regression — is the earliest widely-cited articulation of why one model does not serve both stages.
- **Source.** [Covington, Adams, Sargin, *Deep Neural Networks for YouTube Recommendations*, RecSys 2016](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45530.pdf).

## 2. Gomez-Uribe & Hunt — *The Netflix Recommender System* (TMIS 2015)

- **What it is.** The programmatic description of Netflix's homepage recommender at the time of writing. Frames the homepage as a *portfolio* of algorithms (PVR personalized video ranker, Top-N, trending, continue-watching, because-you-watched, video-video similarity, page generation) rather than a single ranker.
- **Which stages.** Shows the full cascade — candidate sources, per-row rankers, and a *page generation* step that is effectively reranking at the surface level.
- **Why read it.** It is the canonical reference for framing a recsys team's work as a **business-metric contract** rather than a single-metric optimisation — the paper explicitly walks through retention / member value as the long-horizon north star and discusses why offline-metric wins can fail to move it.
- **Source.** [Gomez-Uribe & Hunt, *The Netflix Recommender System*, TMIS 2015](https://dl.acm.org/doi/10.1145/2843948).

## 3. Ying et al. — *PinSage: Graph Convolutional Neural Networks for Web-Scale Recommender Systems* (KDD 2018)

- **What it is.** Pinterest's production graph-convolutional retrieval model: a GraphSAGE-style GNN that produces item embeddings for pins from the user-pin-board graph, trained with hard-negative sampling and MapReduce feature pre-computation.
- **Which stages.** Candidate generation (graph-based) feeding downstream rankers.
- **Why read it.** It is the canonical reference for **graph-based retrieval** at web scale, and it documents the engineering choices (MapReduce inference, importance-weighted sampling, curriculum of hard negatives) that make graph retrieval tractable.
- **Source.** [Ying et al., *PinSage*, KDD 2018](https://arxiv.org/abs/1806.01973).

## 4. LinkedIn feed — engineering blog corpus

- **What it is.** LinkedIn's member-feed ranking stack is described across a long series of engineering blog posts rather than a single paper. Known publicly: a multi-stage ranking pipeline with first-pass ranking, second-pass ranking, and a diversification / re-ordering step; multi-objective labels across reactions, comments, shares, and long-dwell; GLMix-style personalisation combined with deep models; an online A/B framework (XLNT / T-REX) for staged rollout.
- **Which stages.** End-to-end — candidate sources, first-pass + second-pass ranking, diversification, and a serving-layer policy.
- **Why read it.** The LinkedIn engineering blog is the best public reference for how a *professional-network* feed balances creator-side fairness, member-side relevance, and long-horizon connection / engagement signals. Specific posts to anchor on are catalogued in `resources.md`; the exact architectural diagram at any point in time is <!-- needs-research: current public LinkedIn feed-ranking diagram as of 2026-12 — the stack is described piecemeal across blog posts and evolves; pin the most recent authoritative description when writing this section for teaching -->.
- **Source.** [LinkedIn Engineering Blog](https://engineering.linkedin.com/blog).

## 5. Liu et al. — *Monolith: Real Time Recommendation System With Collisionless Embedding Table* (ByteDance, 2022)

- **What it is.** ByteDance's description of the recommendation-system platform behind TikTok and other properties. Two headline design decisions: **collisionless embedding tables** (no hash-mod collisions in sparse ID embeddings) and **online learning** with near-real-time parameter updates from streaming event logs.
- **Which stages.** Platform-wide — the paper is primarily about the training + serving substrate that underlies candidate generation and ranking, rather than a specific ranker architecture.
- **Why read it.** Monolith is the public primary source for the "online-everything" school of ranker design — the opposite extreme from a nightly-batch retrain pipeline. The trade-offs it describes (parameter drift, freshness vs stability, serving-side synchronisation) are a template for level-40 design calls on freshness.
- **Source.** [Liu et al., *Monolith*, 2022](https://arxiv.org/abs/2209.07663).

## 6. Haldar et al. — *Applying Deep Learning to Airbnb Search* (KDD 2019)

- **What it is.** Airbnb's walk-through of the multi-year transition from GBDT search ranking to deep learning, plus the follow-on paper on *Real-time Personalization using Embeddings for Search Ranking at Airbnb* (KDD 2018, Grbovic & Cheng). Documents the sequence of models that beat the previous baseline (shallow NN → LambdaRank-NN → attention-based) and — critically — the many architectures that **did not** beat it.
- **Which stages.** Fine ranking + embedding-based personalisation feeding retrieval.
- **Why read it.** It is the canonical reference for **honest failure reporting** in applied recsys — the paper is as much about architectures that regressed metrics as about the one that shipped. It is also a template for how to structure an experiment log a staff recsys engineer can read.
- **Source.** [Haldar et al., *Applying Deep Learning to Airbnb Search*, KDD 2019](https://arxiv.org/abs/1810.09591); [Grbovic & Cheng, *Real-time Personalization using Embeddings for Search Ranking at Airbnb*, KDD 2018](https://astro.temple.edu/~tua95067/kdd2018.pdf).

## 7. DoorDash — engineering-blog personalisation stack

- **What it is.** DoorDash's consumer-facing recommendation surfaces (store carousels, cross-category recommendations, item-level carousels) are described on the DoorDash engineering blog. Known publicly: a multi-stage pipeline with embedding-based retrieval, a learning-to-rank layer, and business-rule reranking that enforces constraints such as store-open status and delivery-radius eligibility.
- **Which stages.** End-to-end for an on-demand marketplace.
- **Why read it.** Marketplace recsys (DoorDash, Instacart, Uber Eats) is a distinct sub-class — availability, ETA, and inventory are first-class features and reranking enforces hard feasibility constraints. The DoorDash blog is the best public teaching source for this sub-class.
- **Source.** [DoorDash Engineering — Personalization](https://doordash.engineering/2022/07/28/personalized-cross-category-recommendations/).

## 8. Instacart — engineering-blog personalisation stack

- **What it is.** Instacart's grocery personalisation is described across a series of tech-blog posts. Known publicly: deep models combining user-purchase history, item-content features, and real-time inventory state; multi-objective ranking against order-completion and basket-value outcomes.
- **Which stages.** End-to-end, with heavy emphasis on candidate generation from user re-order patterns and inventory-constrained reranking.
- **Why read it.** It is the canonical reference for **repeat-purchase / habit-shaped** recsys, which behaves very differently from a discovery feed (the same items should often be recommended again, up to a freshness constraint).
- **Source.** [Instacart Tech Blog — Personalization](https://tech.instacart.com/personalized-recommendations-at-instacart-27d0a5fa38fa).

## 9. Spotify — research corpus (home feed, Discover Weekly, Daily Mix)

- **What it is.** Spotify's recommendation surfaces (home feed, Discover Weekly, Daily Mix, Radio) are described across Spotify Research publications. Public artefacts include work on content-based audio embeddings, neighbourhood models, exploration (contextual bandits) for homepage shelves, and off-policy evaluation.
- **Which stages.** Different Spotify surfaces instantiate different parts of the cascade — Discover Weekly is a recall-heavy weekly batch, home feed is a low-latency slate, Radio is sequential.
- **Why read it.** Spotify's recsys engineering is unusually well-documented on the exploration / bandit / off-policy-evaluation axis, which is where mod-108 builds. It is also the clearest public reference for **surface-level variation** — the same underlying stack powering surfaces with very different latency, recall, and freshness constraints.
- **Source.** [Spotify Research](https://research.atspotify.com/).

## Reading these together

When you read a new deployed-ranker blog post or paper, two habits help:

1. **Map it onto the canonical cascade.** Which stages does the paper describe in detail? Which does it gloss over? Which stages are not present at all (e.g. no coarse ranking in compact-catalog surfaces, no explicit reranking in surfaces where diversity is baked into retrieval)?
2. **Note the deltas from the canonical shape.** Monolith is "online-everything." PinSage is "graph retrieval." Airbnb is "LambdaRank-NN after many failures." Netflix is "portfolio of algorithms." Over time this builds a library of **variations** you can reach for when designing or auditing a stack.

The paper- and blog-reading cadence in `06-paper-and-blog-reading-cadence.md` turns this into a weekly habit.

## Summary

- Nine canonical references — Covington / Netflix / PinSage / LinkedIn / Monolith / Airbnb / DoorDash / Instacart / Spotify — collectively cover every stage of the canonical cascade.
- Each reference biases the cascade differently: online-everything (Monolith), graph retrieval (PinSage), honest failure reporting (Airbnb), portfolio-of-algorithms (Netflix), marketplace feasibility (DoorDash / Instacart), surface-level variation (Spotify), multi-objective feed (LinkedIn), the founding cascade (Covington).
- Reading new references with the canonical shape in mind is how a level-40 engineer stays current without re-architecting on every new paper.
- Resources are catalogued in `resources.md`.
