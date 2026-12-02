# Patterns from Public Tech-Blog Rankers

## Motivation

Chapters 02 – 10 built the ranker's architectural + infrastructural vocabulary. This chapter turns the vocabulary around: given a real surface (Airbnb homes, DoorDash restaurants, Instacart grocery items, LinkedIn feed posts, Spotify home shelves), which pieces of the vocabulary did the shipping team pick, and *why*? The industry blog posts and KDD / RecSys papers these teams published are the richest source of applied-pattern evidence a level-40 engineer has.

Three framings for reading this chapter:

1. **Pattern extraction**, not reproduction. The goal is not to re-implement Airbnb's model but to recognise "this is an Airbnb-shaped problem" when you see one and reach for the right pattern.
2. **Domain shape over technique.** Each surface's ranker shape is driven by the domain: Airbnb is a two-sided thin-marketplace (low inventory, high heterogeneity); DoorDash is a geographically-constrained cross-category matcher; Instacart is a cart-augmentation / shopping-list problem; LinkedIn is a feed; Spotify is a music-content surface with fast consumption. Technique follows shape.
3. **The architecture is the smaller half.** Every one of these teams reports that getting the loss function, feature pipeline, and negatives strategy right dominates the architectural choice. You will see this repeatedly.

This chapter walks five surfaces. For each: the problem shape, the ranker architecture, and the pattern a level-40 engineer should carry away.

## Airbnb — thin-inventory two-sided marketplace

Two primary papers:

- Grbovic, Cheng, *Real-time Personalization using Embeddings for Search Ranking at Airbnb*, KDD 2018.
- Haldar, Abdool, Ramanathan, Xu, Yang, Duan, Zhang, Fang, Wang, Xu, Davidson, Liu, Zhao, Yang, Ye, Lan, Chao, Han, Tsai, Thommes, Yi, Legrand, *Applying Deep Learning To Airbnb Search*, KDD 2019.

Plus a sustained series of Airbnb Engineering blog posts (listing-embedding evolutions, market-aware search, booker-side vs host-side).

### The problem shape

- **Thin inventory.** A city might have 1,000 – 100,000 listings, and the user is searching for one trip's worth of nights. No two listings are identical; no listing can be re-used for another user at the same time. This is the opposite of e-commerce "many copies of the same SKU".
- **Two-sided.** Both hosts (sellers) and guests (buyers) have preferences and matching constraints. A ranker that over-indexes on guest click rate produces unbookable listings or listings that hosts reject.
- **Session-driven search.** A user's query starts with hard constraints (city, dates, guest count) and soft preferences (price, amenities, listing style). Session-level intent evolves within minutes.

### The architecture

Airbnb's ranker evolved through four generations the 2019 paper documents:

1. **GBDT baseline.** Gradient-boosted decision trees over hand-engineered features. Used through 2018.
2. **DNN (feed-forward MLP).** A deep ranker that matches GBDT quickly; then the real work begins.
3. **Lambda-rank DNN.** The deep ranker trained with LambdaRank loss (pairwise listwise objective, mod-107 territory) instead of pointwise BCE. Significant lift.
4. **Two-tower DNN with listing-listing embeddings** (from Grbovic & Cheng 2018). The search ranker plus a retrieval-side listing-embedding model pre-trained on guest-session click sequences.

The listing-embedding training is the Airbnb-specific contribution:

- Train word2vec-style skip-gram on sequences of listings viewed in a booking session.
- A booked listing is a *global context* — added to every negative sampling window in the session.
- Negative samples drawn both uniformly and from the same market, with the same-market negatives capturing competitive substitutes.
- Learned embeddings seed the retrieval model's listing tower.

### The pattern

**Pre-train embeddings on session-level event sequences with booked-listing-as-global-context and market-aware negatives.** This is the "Airbnb trick" pattern. It generalises to any marketplace with session-level intent and a sparse conversion signal:

- Session click/view sequence → skip-gram training data.
- Conversion events (booking, purchase) → global-context positive.
- Negatives from the competitive set (same market, same category, same geo) → market-aware negatives.

Where you would reach for this pattern: thin-inventory marketplaces, long-consideration surfaces (real estate, high-ticket retail), any surface where "searching, comparing, choosing" is a multi-minute session.

Where you would not: fast-consumption surfaces (videos, songs) — the "booking as global context" mechanism assumes a slow decision cadence.

## DoorDash — cross-category delivery marketplace

Primary source: DoorDash Engineering blog posts on personalisation and ranking (e.g., *How DoorDash Rebuilt Its Recommendation System*, *Personalized Store Recommendations at DoorDash*).

### The problem shape

- **Geographically constrained.** A user in San Francisco cannot order from a restaurant in Oakland (delivery radius constraints). The candidate set is pre-filtered to reachable restaurants.
- **Cross-category discovery.** Users switch between categories — sushi for dinner, coffee for morning, groceries for pantry restock. The ranker must handle a category-mixed candidate set where Italian restaurants and bubble-tea shops compete for the same ranking slot.
- **Time-of-day and recency sensitive.** A user's preferences at 8 am are very different from 8 pm. The ranker must blend session-time context with long-term user preference.
- **Thin-head item distribution.** Most users order from 2 – 5 restaurants repeatedly; the business goal is simultaneous "satisfy the repeat preference" and "introduce discovery."

### The architecture

DoorDash blog posts describe (across multiple generations) a multi-head multi-task ranker approximately matching this shape:

- **Shared backbone** of the DLRM family (dense features + sparse embeddings + feature interaction layer, often cross-net or FM-style).
- **Task-specific heads** for `p(order)`, `p(long-dwell)`, `p(repeat-order)`, and category-specific variants. Multi-task architecture is MMoE or a PLE-like variant.
- **Explicit cross features** between user and restaurant-category — the time-of-day affinity feature, the category-rotation feature, the recent-order recency feature.
- **Freshness-aware signals.** Time-since-last-order-from-this-restaurant and signals that temper repeat-recommendation strength are first-class features.

DoorDash also publishes a series of posts about **personalised ranking of products within a store** — a secondary ranking pass for item-level personalisation inside a chosen restaurant / store. That secondary ranker reuses the same backbone pattern with store-local embeddings.

### The pattern

**Multi-task ranker with explicit user × category cross-features and freshness-aware signals.** This pattern applies to any cross-category marketplace with session-level time-of-day sensitivity:

- The user × item interaction cannot be captured by a two-tower retrieval; the ranker must read explicit cross-features (time-of-day, recent-order recency).
- Multi-task is required because "order" is the headline target but "dwell" captures discovery and "repeat" captures loyalty — three partially-anti-correlated signals.
- Explicit freshness features prevent over-recommending the user's one favourite restaurant.

Where you would reach for this pattern: food delivery, local services, retail with small product catalogs per store, travel category-aggregators.

## Instacart — grocery with shopping-list structure

Primary source: Instacart Engineering blog posts (e.g., *Personalizing Recommendations for a Learning User*, *Recommendations at Instacart*).

### The problem shape

- **Shopping list, not single-item search.** Users build a basket of 20 – 60 items per order. The ranker is less about picking *one* item and more about surfacing the right next-few-items given the partial basket.
- **High recurrence.** Most grocery orders consist of ~80 % repeat purchases. The ranker must weight repeat-purchase likelihood heavily without crushing discovery.
- **Substitutability.** Milk and alternative milks are substitutable; mayo and mustard are not. The ranker reads substitute / complement features.
- **Weekly purchase cycle.** The temporal structure is weekly (a user does their big shop once a week); the model needs cycle-aware features.

### The architecture

Instacart's published descriptions emphasise:

- **Separate "replenishment" and "discovery" modes.** The ranker has two-ish objectives: predict items the user will replenish, and surface novel items. Different heads / different models for the two modes, mixed at the serving layer.
- **Basket-aware features.** The current basket is a feature. The next-item-to-recommend depends on what's already in the basket (user has milk, consider cereal).
- **Session features over weekly cycles.** Last-7-days, last-30-days, cycle-based features.
- **Multi-task heads** for `p(add-to-cart | shown)`, `p(replenish-from-last-order)`, and category-specific targets.

The feature engineering is where Instacart invests most of the published effort — fewer architecture surprises, more feature-pipeline innovation around basket representations, week-over-week cycle representation, and substitute-complement graph features.

### The pattern

**Basket-aware multi-task ranker with explicit replenishment vs discovery heads.** This pattern applies to repeat-shopping surfaces:

- The current session (basket contents, cart state) is a first-class ranker input.
- Multiple partially-independent tasks (replenish, discover) are modelled with explicit heads to avoid one dominating the other.
- Weekly or cycle-based temporal features are more informative than raw recency.

Where you would reach for this pattern: grocery, pharmacy, routine-replenishment commerce.

## LinkedIn — professional feed

Primary sources: LinkedIn Engineering posts on feed ranking (e.g., *Introducing an improved feed ranking model*, *Ranking relevance in LinkedIn's Feed*), and academic publications from LinkedIn authors on uncertainty-aware ranking.

### The problem shape

- **Feed context.** Each item (post, article, repost) is surfaced to the user in a time-ordered-ish feed. The ranker's job is to pick the *next-most-valuable* item from a diverse candidate set.
- **Multiple engagement actions.** React, share, comment, follow, apply (for job posts), save. Weighted business combination is complex.
- **Creator incentives.** LinkedIn is a creator surface too; engagement with small creators (and professional content) is desirable even when it costs short-term ranker AUC.
- **Uncertainty matters.** New items and new creators have very little data; the ranker must know when it is uncertain and expose the item anyway for exploration (overlaps with mod-108 territory).

### The architecture

LinkedIn's published ranker architectures include:

- **DLRM-shaped backbone** with dense + sparse features and feature-interaction via DCN or a learned cross layer.
- **Multi-task heads** for the engagement actions (react / share / comment / follow / apply), with a weighted combination for the final rank score.
- **Uncertainty-aware ranking.** Specifically, LinkedIn researchers have published on models that produce both a prediction *and* an uncertainty estimate, which are blended into an exploration-weighted score for new creators and new content (an upper-confidence-bound style framing from mod-108).
- **Fairness-aware constraints** on creator exposure (mod-112 territory).

The multi-task architecture (MMoE / PLE-style) and the uncertainty-aware head are the two features most distinct to LinkedIn's deployment.

### The pattern

**Multi-task ranker with uncertainty-aware scoring on new content.** This pattern applies to feed surfaces with a strong exploration-of-new-creators need:

- A ranker that produces `p(engagement)` plus `σ(engagement)` (uncertainty) rather than a single scalar.
- A score combination that boosts items with high uncertainty when exploration is budgeted.
- Business-metric-weighted multi-head output for the different engagement types.

Where you would reach for this pattern: social feeds (LinkedIn, Twitter / X, Threads, Reddit), creator-marketplace surfaces (YouTube, TikTok, Twitch) where new-creator discovery is business-critical.

## Spotify — music / podcast home ranking

Primary sources: Spotify Research publications and Engineering blog posts on home personalisation and shelf ranking (e.g., *Introducing Natural Language Search for Podcast Episodes*, Research papers on Spotify's home-page personalisation).

### The problem shape

- **Shelf-based UI.** The surface is a stack of horizontal shelves ("Made for you", "New releases", "Jump back in"), each of which has its own candidate pool and its own small ranking problem.
- **Fast consumption.** Songs are consumed in minutes; podcast episodes in 20 – 40 minutes. The engagement signal cadence is high.
- **Completion matters.** "Listened to all of it" vs "skipped after 10 seconds" is a strong signal; so is "added to library" or "played on repeat".
- **Content modality.** Audio content has rich content embeddings (from audio encoders); text (titles, descriptions, transcripts) provides a complementary signal.

### The architecture

Spotify's published architectures suggest:

- **Hierarchical ranking.** A shelf-selection model picks which shelves to show; each shelf has its own item-ranker, sometimes a specialised model.
- **Multi-task heads** for `p(play)`, `p(long-listen)`, `p(skip)`, `p(save)`, often trained jointly.
- **Content-tower features.** Audio-embedding and text-embedding features from frozen encoders (mod-103 chapter 05 territory) are first-class ranker inputs.
- **Session-aware user representations.** Last-N tracks played, current-session genre statistics, time-since-session-start.

The sequential / session-aware user encoder is a strong signal here — the next chapter 06 (sequential recsys in mod-106) builds this depth.

### The pattern

**Hierarchical ranker: shelf selection + per-shelf item ranker, with content-embedding features from frozen audio/text encoders.** This pattern applies to media surfaces:

- The surface is organised by shelves, carousels, or sections; the ranker has to pick what to show *within* and *across* sections.
- Content-modality features (audio, visual, text) are substantial inputs.
- Fast-consumption signals (play, skip, complete) are strong supervisory signals.

Where you would reach for this pattern: music, video, podcast, short-form video (TikTok, Reels) with shelf-based UI.

## Cross-cutting pattern: the feature-pipeline is bigger than the architecture

Reading all five case studies together, a cross-cutting pattern repeats: **each team spends more engineering on feature pipelines and labels than on architecture**. The architectures converge on the DLRM template (chapter 02) with explicit interaction (chapter 05) and multi-task heads (chapters 06 – 08). What differs across these teams is:

- **Which features are extracted and how they are computed.** (Session features, cycle features, basket features, content embeddings — each surface's distinctive engineering investment is here.)
- **Which labels are used and how they are weighted.** (Replenish vs discover, booker vs guest-view, play vs skip, apply vs react.)
- **Which negatives are mined.** (Market-aware negatives at Airbnb, basket-complementarity at Instacart, time-of-day at DoorDash.)

The level-40 engineer who reads architecture papers obsessively will build the wrong mental model of what matters in production. The level-40 engineer who studies these companies' *feature-pipeline* and *label-definition* work will build a ranker that actually ships.

## Reading list — what to read next for each pattern

- **Airbnb pattern.** Haldar et al. 2019 for the full paper; Grbovic & Cheng 2018 for the embeddings. Also: Airbnb Engineering's "Machine Learning-Powered Search Ranking of Airbnb Experiences" series.
- **DoorDash pattern.** DoorDash Engineering blog's personalisation posts; particularly their *How DoorDash Rebuilt Its Recommendation System* series.
- **Instacart pattern.** Instacart Engineering and `tech.instacart.com` posts on grocery personalisation; look for ones on basket-aware recommendations.
- **LinkedIn pattern.** LinkedIn Engineering's feed-ranking posts; LinkedIn research papers on uncertainty-aware learning (searchable on their research page).
- **Spotify pattern.** Spotify Research's home-personalisation papers; Engineering blog posts on shelf ranking.

## When a case-study pattern does not apply

A failure mode in applying these patterns is wholesale copying without matching the domain. Three concrete anti-patterns:

- **Airbnb's booked-as-global-context negative** on a video platform. Works only when the conversion signal (booking) is very sparse and the sessions are long. On YouTube, the conversion signal (watch-time) is abundant and the sessions are short; the Airbnb trick adds complexity without benefit.
- **ESMM (chapter 08)** on a social feed. ESMM solves the specific CTR × CVR with sample-selection-bias problem. On a social feed where every impression has engagement labels, ESMM's factorisation adds complexity with no bias to correct.
- **PLE (chapter 07)** on a two-task problem with high correlation. If the only tasks are CTR and click-through-dwell-time (highly correlated), PLE's explicit shared vs task-specific partition is over-engineered. Shared-bottom or MMoE is enough.

**The decision rule**: match the pattern to the surface's problem shape, not to its brand. "We should use the Airbnb approach" is a smell; "this surface has thin inventory, long sessions, and a sparse booking signal, so we should pre-train embeddings on session sequences with booking as global context" is the right framing.

## What this chapter has not covered

- **Case studies of generative / LLM-shaped rankers.** mod-109's territory.
- **Case studies of learning-to-rank and counterfactual-eval deployments.** mod-107.
- **Case studies of bandits / exploration.** mod-108.
- **Case studies of fairness interventions.** mod-112.

This chapter is specifically about *deep-ranking* case studies — the mod-105 shape.

## Summary

- **Airbnb**: thin-inventory marketplace. Pattern = pre-train session-level listing embeddings with booking-as-global-context and market-aware negatives; ranker on top.
- **DoorDash**: cross-category delivery. Pattern = multi-task ranker with explicit user × category cross-features and freshness-aware signals.
- **Instacart**: basket-aware grocery. Pattern = multi-task with replenishment vs discovery heads, basket-state as a feature, cycle-aware temporal features.
- **LinkedIn**: professional feed. Pattern = multi-task ranker with uncertainty-aware scoring on new content for creator exploration.
- **Spotify**: media shelves. Pattern = hierarchical ranker (shelf selection + per-shelf item ranking) with content-modality embedding features.
- **Cross-cutting**: all five teams converge on the DLRM template with multi-task heads; the differentiating engineering is in feature pipelines, label definitions, and negatives strategies — *not* architecture.
- A level-40 engineer's job is to match the pattern to the *problem shape*, not the brand. The anti-pattern is copying an architecture wholesale without matching the surface's engagement structure.

Chapter 12 names the peer boundaries — what the training-pipeline-engineer and the ai-infra-performance peer own that this role depends on but does not implement.
