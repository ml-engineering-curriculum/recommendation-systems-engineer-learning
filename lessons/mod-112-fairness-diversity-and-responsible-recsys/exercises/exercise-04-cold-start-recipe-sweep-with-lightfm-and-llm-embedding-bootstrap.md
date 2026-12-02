# exercise-04: Cold-Start Recipe Sweep with LightFM and LLM-Embedding Bootstrap

**Estimated effort:** 2.5 hours

## Objective

Build and compare three cold-start recipes from chapter 06 — content-based (TF-IDF), LightFM-style hybrid, and LLM-generated-embedding bootstrap — on a dataset with a controlled cold-start split. The deliverable is a comparison table on cold-item and cold-user scenarios plus a short write-up naming which recipe wins and why.

## Prerequisites

- Chapter 06 of this module.
- mod-109 of this track for the LLM-embedding recipe (familiarity with off-the-shelf embedding APIs).
- Python 3.10+, `numpy`, `pandas`, `scikit-learn`, `lightfm` (or `implicit`), `sentence-transformers` (or an API key for OpenAI / Anthropic / Cohere embeddings).
- **Amazon Reviews** (Books or a similar text-rich subset) or **MovieLens with IMDb-plot synthesis** or another dataset with rich textual item metadata. Must have explicit item-arrival timestamps for the cold-start split.

## Problem statement

1. Construct a cold-item split: items that appear only after a time-cutoff T are in the cold set; items before T are "warm."
2. Optionally construct a cold-user split: users whose first interaction is after T.
3. Train / configure three recipes:
   - **Recipe 1**: TF-IDF over item metadata + user-mean item-vector.
   - **Recipe 2**: LightFM with item features and user features.
   - **Recipe 3**: Off-the-shelf text embedding of item metadata + user-mean item-vector.
4. For each recipe, evaluate recall@10, NDCG@10 separately on cold items and warm items.
5. Report the comparison and defend the winner.

## Requirements

### Part A — data preparation

1. Pick a text-rich dataset. Suggested: Amazon Reviews Books subset (titles + descriptions) or the MovieLens-20M with the TMDB plot overviews fetched externally.
2. **Time-split**: items introduced after date T are cold. Pick T so cold items are 10 – 20% of the catalog.
3. **Hold out the cold items' interactions**. The training split contains interactions on warm items only; the test split contains interactions on cold items only.
4. Report split statistics: #warm items, #cold items, #users with ≥1 cold-item interaction, #interactions in each split.

### Part B — Recipe 1: TF-IDF content-based

1. Concatenate item title + description into a text document per item.
2. Fit `sklearn.feature_extraction.text.TfidfVectorizer` on *warm-item* text (do not use cold-item text to fit the vocabulary — this would leak).
3. For each user, compute the user's TF-IDF vector as the (weighted) mean of their engaged items' TF-IDF vectors.
4. Score each item with cosine similarity `user_tfidf · item_tfidf`.

### Part C — Recipe 2: LightFM hybrid

1. Install `lightfm` and construct:
   - User-feature matrix: user demographics (if any) and / or "is a new user" indicator.
   - Item-feature matrix: item category, genre, publisher, and (optionally) a binned TF-IDF.
2. Train `LightFM(loss='warp', ...)` for a reasonable number of epochs.
3. For cold items, use the item feature matrix to score (per chapter 06 recipe 2).

### Part D — Recipe 3: LLM-embedding bootstrap

1. For each item, compose a representation prompt: `"{title}. {description}. Category: {category}."` (format flexibly for your dataset).
2. Embed each prompt with one of:
   - A local sentence-transformers model (`sentence-transformers/all-mpnet-base-v2`, `BAAI/bge-large-en-v1.5`, etc.).
   - An API-based embedding (OpenAI's `text-embedding-3-large`, Cohere `embed-english-v3.0`, Nvidia `nv-embed`).
3. Cache embeddings to disk (they're expensive to recompute).
4. For each user, compute user embedding as the (L2-normalised) mean of engaged items' embeddings.
5. Score each item with cosine similarity.

### Part E — evaluation

Under `exercises/exercise-04/your-work/eval.py`:

1. For each recipe, score top-100 items per user restricted to (a) cold items only, (b) warm items only, (c) all items.
2. Compute recall@10, NDCG@10 against the held-out test set.
3. Also report two baselines:
   - **Popularity** on cold items: cold items ranked by catalog-level popularity (number of interactions in the first X days of availability).
   - **Random** on cold items.

Compile a table:

| recipe | cold recall@10 | cold NDCG@10 | warm recall@10 | warm NDCG@10 |

### Part F — write-up

Under `exercises/exercise-04/your-work/report.md`:

1. Dataset + split description.
2. The results table.
3. **Winner argument**: 1 – 2 paragraphs naming which recipe wins for cold items, which wins for warm items (likely different), and the dataset property that explains the result (text richness, item-feature sparsity, catalog size).
4. **Serving cost consideration**: for each recipe, estimate per-request serving cost (embedding lookup, model inference). Compare.
5. **A note on responsible-recsys**: does the chosen recipe exhibit popularity-bias on cold items? Report the ARP (average recommendation popularity) for each recipe's cold-item top-10 and compare.

## Starter guidance

- **Beware of vocabulary leakage** in Recipe 1: fit TF-IDF on warm-item text only. Fitting on the union includes cold-item signal and inflates Recipe 1 unfairly.
- **Cache LLM embeddings aggressively.** An API-based embedding sweep over the full Books subset can cost several dollars; cache by item_id and only re-embed when the item text changes.
- **LightFM hyperparameters**: start with `no_components=64, learning_rate=0.05, loss='warp'`. Overfit is a real risk on small datasets; watch train vs. validation AUC.
- **Popularity on cold items** is tricky: a 1-day-old item has had limited exposure. A fair popularity baseline uses the item's popularity in a trailing window since arrival, not cumulative popularity.

## Acceptance criteria

- All three recipes run end-to-end.
- Results table present and shows cold+warm metrics for each recipe.
- Report names the winner with a defensible argument.
- Popularity-bias note present (ARP for each recipe's cold-item top-10).

## Stretch goals

- Add a **MeLU / meta-learning** Recipe 4 (chapter 06 recipe 4). This is heavier engineering; do it if you want to understand the gap.
- Implement the **chapter-02 exposure-fairness check** on the cold-item recommendations: does Recipe 3 give the brand-new items a fair exposure, or does it still concentrate on a few lucky cold items? Report the exposure gap.
- Build a **cascade**: Recipe 3 for items with zero interactions, Recipe 2 for items with 1 – 100 interactions, warm CF for items with > 100. Evaluate the cascade vs. each recipe alone.
- Measure **group-fairness on cold users**: if the dataset has protected-attribute signal (or an imputed proxy), is the cold-start winner different for different user groups? Chapter 03's measurement discipline applies.
- Reproduce on a **second dataset** (e.g., a news-recommendation dataset like MIND) and name whether the recipe-ranking is dataset-specific.
