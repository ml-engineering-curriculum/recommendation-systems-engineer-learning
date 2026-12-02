# LightFM Hybrid Baselines and the Cold-Start Problem

## Motivation

Every model in chapters 02–06 learns an embedding **per ID** — one vector per user, one vector per item. That is fine for warm users and warm items but fails for cold ones: a brand new item with zero interactions has no training signal to attach to its embedding, so its vector is initialised random noise and stays random noise. On most consumer platforms, a non-trivial fraction of the catalog (and of the daily-active user population) is cold at any moment — new products, newly-listed properties, newly-published videos, newly-signed-up users.

The classical fix is **hybrid collaborative filtering + content** — replace the per-ID embedding with a sum of embeddings over the IDs **and** the content / metadata features attached to the entity. Kula, *Metadata Embeddings for User and Item Cold-start Recommendations* (CBRecSys 2015), introduced **LightFM**, which is still the canonical open-source implementation of this idea. The thesis: an item has an embedding that is the sum of per-feature embeddings, so an unseen item still has a non-trivial embedding built from its known content features.

LightFM also happens to be the simplest model in this module that handles **both** CF and content, with a single training loss and a single API surface. It is the natural way to introduce cold-start reasoning before mod-112 (fairness, diversity, responsible recsys) picks up the responsibility-side implications.

## Core concept: embeddings as sums over features

LightFM parameterises user and item embeddings as sums over feature embeddings:

$$
P_u = \sum_{f \in F_u} e_f^{(u)}, \quad Q_i = \sum_{g \in F_i} e_g^{(i)}
$$

- $F_u$ is the set of features describing user $u$. By default this includes the one-hot "user indicator" feature — so a user with no side-info still has the familiar per-ID embedding, as in MF.
- $F_i$ is the set of features describing item $i$ — one-hot "item indicator" plus content attributes (genres, tags, author, brand, categorical metadata).
- $e_f^{(u)}, e_g^{(i)}$ are learnable embeddings per feature.

The score is the familiar dot product:

$$
\hat r_{ui} = P_u \cdot Q_i + b_u + b_i
$$

Biases are similarly summed over features. Training is one of three losses — logistic (binary CE), BPR (pairwise, chapter 04), or WARP (Weighted Approximate-Rank Pairwise, Weston et al., *WSABIE: Scaling Up to Large Vocabulary Image Annotation*, IJCAI 2011) — all tuned via SGD / adagrad.

## Why this gives you cold-start for free

- **Cold item.** A new item has the one-hot "item 42" feature (random-init embedding) plus its content features (genres, brand, category tags) whose embeddings are learned from *every other item sharing those features*. The item's total embedding is dominated by the content features and gives a sensible score before any interaction arrives.
- **Cold user.** Symmetrically — a new user with known demographics / onboarding preferences gets an embedding built from those features. As they interact, their per-ID feature's embedding fills in.
- **Pure-CF special case.** If you pass only the user-indicator and item-indicator features, LightFM degenerates to BPR / logistic MF. This is the comparison point — hybrid is useful when it beats this pure-CF baseline, and only then.

## A reference LightFM pipeline on MovieLens

```python
from lightfm import LightFM
from lightfm.data import Dataset
from lightfm.evaluation import precision_at_k, recall_at_k, auc_score

dataset = Dataset()
dataset.fit(users=user_ids, items=item_ids, item_features=all_genres)
(interactions, weights) = dataset.build_interactions(
    ((u, i, 1.0) for (u, i) in train_pairs)
)
item_features = dataset.build_item_features(
    ((item_id, genres_of[item_id]) for item_id in item_ids)
)

model = LightFM(no_components=64, loss="warp", learning_rate=0.05, item_alpha=1e-6, user_alpha=1e-6)
model.fit(interactions, item_features=item_features, epochs=30, num_threads=8)

print("P@10:", precision_at_k(model, test_interactions, item_features=item_features, k=10).mean())
print("R@10:", recall_at_k(model, test_interactions, item_features=item_features, k=10).mean())
print("AUC :", auc_score(model, test_interactions, item_features=item_features).mean())
```

Three operational notes:

1. **`loss="warp"` is the LightFM default** and in practice beats `"bpr"` and `"logistic"` on most datasets by a small but consistent margin — WARP samples negatives dynamically to bias toward hard examples.
2. **`item_features` must include the one-hot item indicator** unless you want a pure content-based model. By default, `Dataset.build_item_features` adds it; passing `normalize=True` (the default) scales rows to sum to 1, which can hurt quality on long content-feature lists — pass `normalize=False` to keep the raw count-based encoding.
3. **Cold items appear in the model as rows in `item_features` that are not referenced in `interactions`.** The model will still produce a score for them because their content features' embeddings are learned from the warm items sharing those features.

Docs: <https://making.lyst.com/lightfm/docs/home.html>. Source: <https://github.com/lyst/lightfm>.

## Evaluating cold-start specifically

A pure in-matrix split (take 20 % of the interactions at random) will not expose cold-start quality — the items being evaluated are already warm in the training set. To measure cold-start recommendation, the evaluation protocol must **hold out items entirely**:

1. Pick a cold-item holdout set $I_\text{cold}$ (e.g., the 10 % of items with the most recent first-interaction timestamps).
2. Remove **all** interactions on $I_\text{cold}$ from the training set.
3. Evaluate recall / precision / NDCG of $I_\text{cold}$ items in the top-k for users who did interact with them in the held-out period.
4. Compare the hybrid LightFM to:
   - **Pure CF** (LightFM with only user/item indicators). This should score near zero on cold items by construction.
   - **Content-only popularity.** Rank cold items by how often their content features appear in the warm catalog — a naïve baseline that is surprisingly hard to beat on some datasets.
   - **Content-only nearest neighbour.** Represent a cold item by its content features; find the nearest warm item in content space; recommend the users who liked that warm item.

Reporting the hybrid's lift over both the pure-CF baseline (expected: ≫ 0) and the content-only baseline (not guaranteed) is the honest comparison.

## WARP loss and why it is the LightFM default

WARP (Weston et al., IJCAI 2011) is a pairwise loss designed for implicit feedback at scale. Per positive $(u, i)$ it draws random negatives $j$ until it finds one that scores *higher* than $i$ (i.e., the ordering is violated), then applies a gradient with a weight that approximates the rank of $i$ among all items. The weight has a floor and is capped by the number of draws.

- **Why "weighted": harder violations (needed many draws) get larger gradient**. The quality implication is prioritising fixing cases the model is close to getting right.
- **Why "approximate rank": the number of draws needed to find a violation is monotone in the true rank**. The loss approximates optimising rank-sensitive metrics (MAP, NDCG) without computing them directly.
- **Trade-off against BPR.** WARP tends to beat BPR when the catalog is large and most negatives are easy, exactly the setting where BPR wastes updates. For small catalogs or heavily-balanced datasets, BPR remains competitive.

## Where hybrid MF sits in the cascade

- **As a cold-start retrieval tower.** Serve a hybrid LightFM alongside a warm-only two-tower retriever (mod-104); the hybrid supplies cold items the warm retriever cannot see. Most consumer feeds run multiple parallel retrievers with per-source quotas.
- **As a cold-start fallback inside reranking.** Promote cold items via the hybrid score when the warm retriever returns none.
- **As the sanity-check model for a new surface.** If LightFM with content features cannot beat popularity on a new surface, the surface either has no useful content signal or the data program is broken (mod-103).
- **As the engineering representation for fairness-constrained exposure.** Cold-item exposure is one of the lever points the fairness-of-exposure framework (Singh & Joachims, KDD 2018; mod-112) operates on.

## Content features that actually help

Not every content feature improves a hybrid model; some actively hurt. Heuristics:

- **Low-cardinality categorical features** (genres, top-level categories, countries) tend to help because they generalise across many items.
- **High-cardinality categorical features without reuse** (per-item unique tags) do not — they are equivalent to the item ID and add no new signal.
- **Free-text metadata** (titles, descriptions) should be pre-embedded with a sentence encoder (mod-104's semantic retrieval chapter) and the embedding fed in as a dense feature, *not* one-hot tokens.
- **Image / video features** should come from a CV backbone whose embedding is the feature (the `computer-vision-engineer` hand-off, mod-101).
- **Features computed online at serve time** (recent-session-genre, recent-country) must have online/offline parity (mod-103) or the model trains on one distribution and serves another.

## Common pitfalls

- **Treating LightFM as a drop-in for a deep ranker.** It is a retrieval / cold-start baseline. Expect to add a deep fine ranker on top.
- **Omitting the one-hot indicator feature.** The model collapses to content-only and loses the CF signal; quality on warm items drops.
- **Over-normalising the content features.** The default `normalize=True` divides each row of `item_features` by its sum, which can make high-value content signals look washed-out when items have many tags. Try `normalize=False` and compare.
- **Evaluating cold-start on an in-matrix split.** You will measure the warm-item quality of the hybrid and claim it is the cold-item quality. Hold out *items*, not *interactions*.
- **Confusing WARP with a listwise loss.** WARP is still pairwise; it samples smarter negatives than BPR. True listwise losses (LambdaRank, mod-107) are a different family.

## Summary

- LightFM (Kula, CBRecSys 2015) parameterises user and item embeddings as sums over per-feature embeddings — the same model handles pure-CF, content-only, and hybrid regimes in one API.
- A new item or user with known content / metadata features inherits an embedding from those features, which is the simplest classical cold-start fix.
- The WARP loss (Weston et al., IJCAI 2011) is LightFM's default and typically beats BPR on large catalogs by sampling hard negatives dynamically.
- Cold-start quality must be evaluated with an item-hold-out protocol; an in-matrix split hides the cold-start problem rather than measuring it.
- LightFM is the natural **cold-start retrieval tower** in the cascade and the bridge to the fairness / diversity / cold-start discussion in mod-112.
- Exercise 06 asks you to train a hybrid LightFM on MovieLens-25M with genre and year features, run an item-hold-out cold-start evaluation, and compare against pure-CF LightFM and a content-only baseline.
- Chapter 08 picks up the question of **how to benchmark everything in this module honestly** with RecBole and Cornac.
