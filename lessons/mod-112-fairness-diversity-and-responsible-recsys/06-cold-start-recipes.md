# Cold-Start Recipes — Content, LightFM, LLM-Embedding Bootstrap, Meta-Learning

## Motivation

Every recommender has to answer a question it has almost no data for: *what do we show this user, or this item, right now?* The user may be brand new (user cold-start), the item may have been uploaded this morning (item cold-start), or both at once (system cold-start, which is the entire first six months of a new product surface). Collaborative filtering fails outright for cold-start — with no interaction history there is no latent factor to compute. The responsible-recsys angle: cold-start is not just a model-quality problem; it is also where popularity bias is most severe (chapter 07), where exposure fairness is most fragile (chapter 02), where group-fairness gaps open widest (chapter 03), and where mis-matched recommendations do the most damage to a user's first-impression retention.

Four canonical recipes exist and this chapter walks each. None is strictly dominant; which wins is a function of (a) which metadata you have, (b) how much interaction data exists on comparable entities, (c) your serving latency budget, and (d) what the surface's "first ten recommendations" promise is. The Camacho-Alves survey (*Information Processing & Management* 2023) is the organising reference for the full literature.

## The two cold-start cases

- **Item cold-start**: new items arrive with metadata (title, description, image, taxonomy) but no interaction. The recommender must score them without any CF signal. Dominant in UGC content, marketplaces, news feeds.
- **User cold-start**: new users arrive with no engagement history. The recommender must pick a *starter list* using whatever sign-up signals exist (declared preferences, demographics, inferred signals from device / region). Dominant on consumer onboarding flows.
- **System cold-start**: both at once — a brand-new surface. Discussed in the final section; the engineering answer is a specific combination of recipes.

The four recipes below address item cold-start directly and user cold-start via symmetry (swap user and item in the formulations).

## Recipe 1 — Content-based

The oldest recipe, still ubiquitous. Score items by feature-vector similarity to the user's historical preferences.

```
user_profile(u) = (weighted) average of content_features(items the user engaged with)
score(u, i) = similarity( user_profile(u), content_features(i) )
```

Content features: hand-engineered taxonomic features (TF-IDF over text, one-hot genre, image histogram), or learned content embeddings (an item encoder trained on content without interactions). The user profile is typically a weighted average of the user's engaged items' content vectors.

Strengths:

- Works for cold *items* immediately (if the item has metadata and a working encoder, the item has a content vector).
- Interpretable — "we recommended this because it looks like these three things you liked."
- No bootstrapping cost for new items.

Weaknesses:

- Fails for cold *users* who have no engagement history at all.
- "Content" is only as informative as the metadata. Sparse-metadata domains (short-form video with no transcription, user-generated marketplace listings) have anaemic content signals.
- Tends to over-concentrate on the user's historical modal taste (the calibration failure of chapter 05 is worst in content-based recommenders).

Content-based is the right default for early-days item cold-start where the metadata is rich (news, long-form video with transcripts, marketplace with structured listings).

## Recipe 2 — Hybrid factorisation, LightFM-style

Rendle and successors unified matrix-factorisation CF with content-feature factorisation. LightFM (Kula, RecSys 2015 workshop; subsequent library) is the canonical open-source implementation:

```
score(u, i) = ( Σ_{f ∈ user_features(u)} e_f + b_user ) ·
              ( Σ_{g ∈ item_features(i)} e_g + b_item )
```

The user embedding is the sum of per-feature embeddings over the user's feature set (demographics, device, geographic, declared preferences); the item embedding is the sum of per-feature embeddings over the item's feature set (taxonomy, text embedding, image embedding tokens). Training is on the same implicit-feedback objective as CF (BPR, WARP, logistic) but the parameters are shared across all users with the same feature and all items with the same feature.

The cold-start property: a brand-new user or brand-new item that shares *any* feature with a previously-seen entity gets a non-zero embedding. New users with the same demographic + region as 10,000 previous users get a reasonable starting profile; new items with the same genre + topic + publisher as 500 previous items get a reasonable starting embedding.

Strengths:

- Handles both item and user cold-start.
- Smoothly interpolates between content-based (new entity with no interactions) and CF (entity with many interactions).
- Still a shallow-model recipe that trains in minutes on mid-sized catalogs; cheap to re-train.

Weaknesses:

- Shallow; does not capture complex feature interactions.
- Feature engineering cost is non-trivial — you need to design the feature sets.

LightFM is the right default for mid-sized catalogs with structured user and item metadata. The library is widely used in production (Spotify, Twitch, several commerce vendors) and the training recipe is well-trodden.

## Recipe 3 — LLM-generated-embedding bootstrap (bridging mod-109)

mod-109 of this track treated LLM-era recsys in depth. For cold-start specifically, the LLM-embedding recipe is:

1. For each item, compose a *representation prompt* from the item's metadata: title, description, category, provider, reviews. The prompt is a natural-language rendering of the item.
2. Pass the prompt through an off-the-shelf embedding model (text-embedding-3, nvidia/nv-embed, bge-large, snowflake-arctic — the specific choice matters less than that the model has been trained on web-scale text that overlaps the item domain).
3. Use the resulting embedding as the item's content vector.
4. Score cold items either by (a) content-based similarity to a user's past engaged items' embeddings or (b) a trained hybrid layer that combines the LLM embedding with the user embedding (as in Recipe 2).

The empirical result that drives interest in this recipe: on domains with rich textual metadata (books, articles, long-form video, podcasts), LLM-generated content embeddings transfer in a way that simple TF-IDF or trained-from-scratch content encoders do not. The LLM already knows that "space opera" and "science fiction" overlap, that "jazz fusion" is adjacent to "progressive rock", that "veganism" and "plant-based diet" are nearly synonymous. Encoding domain priors in the embedding space without training on in-domain data is the win.

Strengths:

- Zero-shot works on genuinely new items without needing any historical data.
- Captures semantic similarity far beyond lexical match.
- Transfers across language and across sub-domains.

Weaknesses:

- Adds serving-time embedding cost; typically engineers pre-compute and cache item embeddings once at ingestion.
- Embedding model drift (as foundation models update) requires re-embedding the whole catalog periodically.
- Rich-metadata domain assumption; sparse-metadata items still produce low-signal embeddings.
- Hallucination risk: LLM embeddings can place items in semantically nonsensical positions if the metadata is ambiguous; a human-review spot-check at ingestion is a healthy habit.

This recipe is the default for text-rich 2024-and-later recsys launches. mod-109 covers the full LLM-era recsys curriculum; this chapter composes with it for the cold-start slice.

## Recipe 4 — Meta-learning cold-start

Meta-learning (model-agnostic meta-learning, MAML; or task-specific variants) treats cold-start as "learn a good initialisation that a few-shot gradient update specialises per-user-or-per-item quickly." The canonical recsys formulation is *MeLU* (Lee et al. KDD 2019) and the follow-ups (Lin et al. ICDE 2021, several others).

Setup:

- Each user is a "task" at meta-training time. The task has a support set (the user's first-k interactions) and a query set (the user's next-m interactions).
- The meta-learner trains a *shared initial model* and a per-task fine-tune step that adapts the model to the user's support set.
- At test time, for a brand-new user, the recommender fine-tunes the shared initial model on whatever few interactions they have (typically from a signup flow or early session) and scores items with the fine-tuned model.

Strengths:

- Explicitly models "fast adaptation" as the goal; works well on surfaces where the first 5 – 10 interactions carry strong signal.
- Composes with content-feature recipes — the meta-learned initialisation can include content-feature embeddings.

Weaknesses:

- Added training complexity (second-order gradients in true MAML; first-order approximations reduce but don't eliminate cost).
- Serving-time fine-tune step (or its amortised approximation) adds latency.
- Harder to debug when results regress; the meta-learning literature is less settled than the hybrid-factorisation one.

Meta-learning is the right choice when (a) you have a lot of historical users to meta-train on, (b) new users arrive at a rate that makes the compute worth it, and (c) the surface's onboarding flow surfaces enough early-session signal to make few-shot adaptation meaningful.

## Recipe-selection decision flow

```
have rich textual metadata? → LLM-embedding bootstrap (Recipe 3)
   fallback: content-based with hand-engineered features (Recipe 1)

have structured user/item features and mid-sized catalog? → LightFM (Recipe 2)

have a large meta-training user base with signal-rich onboarding? → Meta-learning (Recipe 4)

system cold-start (brand-new surface, no data)? → start with Recipe 1 or 3; evolve
   to Recipe 2 once you have a few weeks of interaction data; consider Recipe 4
   when the catalog and user base cross a few hundred thousand entries.
```

The decision is not "pick one." On most mature surfaces, the production cold-start path is a *cascade*: LLM-embedding for brand-new items in their first hour, LightFM for items with a few hundred interactions, full CF/deep ranker for items with thousands. The engineering question is how to make the transitions smooth.

## The responsible-recsys angle on cold-start

Three failure modes specific to cold-start that intersect with earlier chapters:

### Popularity-collapse on the starter list

For a brand-new user with no history, the next-click ranker often falls back on a popularity prior. The starter list is "the top-10 most-engaged items across all users." That is *correct* as a next-click prediction (popular items have high prior P(click)) but *wrong* as a responsible-recsys starter list: it concentrates exposure on the few most-popular items, excludes the long tail completely, and may regress group-fairness and exposure-fairness metrics on the first-impression surface. Chapter 07's debiasing techniques, and chapter 02's exposure-fair reranker, apply on cold-start surfaces with extra weight.

### Group-fairness gap widens for new users

If the LightFM / meta-learned initialisation is dominated by the majority group's historical patterns, new users who match the majority group's features get a good initial recommendation and new users who match the minority group get a poor one. Audit the group-disaggregated NDCG on the first-week-of-interaction cohort separately from the overall audit (chapter 03 pattern applies).

### The exposure cold-start problem for *items*

New items can be invisible forever: with no interactions, they get a low CF score, so they are rarely exposed, so they accumulate no interactions, so they stay invisible. The exposure-fairness framing of chapter 02 is the structural fix: Singh & Joachims' LP with a "minimum guaranteed exposure for new items" constraint, or an explicit exploration budget (mod-108 of this track covers the exploration-vs-exploitation framing in depth). On marketplaces, exposure-cold-start is the single most impactful provider-fairness issue.

## Evaluation on cold-start

Three measurement discipline points:

1. **Use a time-based split.** Train on data before time T, evaluate on users/items that appear only after T. A random train/test split *leaks* cold-start signal because a random split makes "items with some test-set interactions" appear in training.
2. **Report metrics at k small.** NDCG@5 and recall@10 are far more informative than NDCG@100 for cold-start, because the first few recommendations carry disproportionate weight on new-user retention.
3. **Compare against popularity and random baselines.** Both have surprising strength on cold-start — popularity is the de-facto hard-to-beat baseline, and random is the sanity floor. A cold-start recipe that fails to beat popularity by 10% is not yet ready to ship.

## Reference datasets

Three public datasets with known cold-start splits:

- **MovieLens-1M** with time-split on new users or new items.
- **Amazon reviews** (various subsets) with new-product-cold-start splits.
- **Yelp Open Dataset** with new-business-cold-start splits.

The Camacho-Alves 2023 survey enumerates a broader set; these three are the most-run.

## Summary

- Cold-start is the regime with no interaction data; four canonical recipes exist.
- **Content-based**: user profile averages engaged-item content vectors; classical, ubiquitous, failure mode is modal-taste collapse.
- **LightFM-style hybrid**: factorises over both user features and item features; handles both cold-user and cold-item cases and smoothly degrades to full CF as data accumulates.
- **LLM-generated-embedding bootstrap** (bridging mod-109): off-the-shelf text embeddings capture semantic similarity on text-rich catalogs; default for 2024+ launches with rich metadata.
- **Meta-learning (MeLU and successors)**: explicit few-shot adaptation; wins on surfaces with strong early-session signal and a large meta-training user base.
- Responsible-recsys angle: popularity-collapse on starter lists, group-fairness gaps on cohorts of new users, invisible-item exposure cold-start — chapter 02, 03, 07's machinery applies with extra urgency.
- Evaluate with time-based splits, small-k metrics, and explicit baselines (popularity, random). Exercise 04 runs the recipe sweep.

Chapter 07 covers the debiasing side — popularity bias, selection bias, exposure bias — grounded in Chen et al.'s *Bias and Debias in Recommender Systems* survey.
