# Embedding Rotation, Reset, and Vocabulary Churn

## Motivation

Every architecture in chapters 02 – 08 is built on top of an **item-id embedding table** — one row per item in the catalogue, from which each behaviour embedding is looked up at training and at serving. Chapters 02 – 08 reasoned about the model architecture and training objective. This chapter reasons about what happens to the embedding table over time.

In a static benchmark (MovieLens, Amazon-Beauty) the catalogue does not change. In production it changes constantly:

- **New items arrive.** A content platform adds thousands of new items per day. Each needs an embedding slot. Where does it come from?
- **Old items die.** Items go out of stock, get deleted, get taken down. Their embedding rows become dead weight.
- **Ids drift.** Hashing-based ids collide and get re-hashed; id-space migrations happen across launches. A row trained for item X six months ago may now represent item Y.
- **Embedding meaning shifts.** Even for items whose id survived, the model's representation of that item at day T may not match the representation at day T + 90 — because the model has been retrained since. A user-history embedding trained at T + 30 and applied to representations at T + 90 is operating on inconsistent semantics.

The **embedding rotation / reset discipline** is the set of operational practices for managing this churn. Chapter 09 names the four failure modes, four remediations, and the **three-way interaction** between sequential models, the mod-105 chapter 10 collisionless-embedding infra, and the mod-111 continuous-training serving story.

## The four failure modes

### 1) Cold-start — new ids with no training signal

A new item id appears in production. Its embedding row is either zero, randomly initialised, or absent. The sequence model has never seen it in training; downstream, every user-history embedding that includes this item is corrupted.

**Observable.** CTR on new items plummets below floor; staff experiments show that the model treats the new id as "the average item" or worse. Content creators complain of "the algorithm not surfacing new content".

### 2) Zombie ids — dead-item rows accumulating

Items have been removed from the catalogue but their embedding rows remain in the table. Over months-to-years the table grows monotonically; memory cost grows linearly with lifetime catalogue size, not current catalogue size.

**Observable.** Table size in GB grows faster than the live catalogue. At the limit, the table fills memory with rows for items the serving stack will never retrieve.

### 3) Embedding drift — same id, different meaning over time

A model is retrained monthly. The embedding of item X at the end of month 1 points one direction; the embedding at the end of month 2 points another. User histories recorded during month 1 reference item X under month-1 semantics; applied to a month-2 model, they map to the wrong intent.

**Observable.** AUC degrades when the serving model is older than the user-history store, or vice versa. "Training-serving skew" alarms fire from mod-103 chapter 07's infrastructure.

### 4) Collision churn — hash-based tables rehashing and shuffling ids

Hash-based tables (fixed-size with modulo-hash, as covered in mod-105 chapter 09) occasionally resize. When they resize, every item's hash slot changes. A sequential model trained against the pre-resize table cannot read a post-resize table correctly; the mapping is semantic nonsense.

**Observable.** Massive AUC regression immediately after a hash-table resize; a model-retrain is required to restore quality.

## The four remediations

### 1) Side-information embeddings for cold-start

Rather than random-initialising a new item's embedding, derive its initial embedding from side information that *does* exist for it: the item's category, brand, title (via NLP embedding from `nlp-engineer-learning`), thumbnail (via CV embedding), creator, locale. Standard shape:

```
E_initial(item) = MLP([
    cat_embed(item.category),
    text_embed(item.title),
    img_embed(item.thumbnail),
    ... other side features
])
```

This is a **content tower** in the two-tower sense, used as a cold-start prior. The S³-Rec Associated Attribute Prediction task (chapter 07) is a related mechanism — it forces the item embedding to be predictable from its attributes, so a new item can be embedded by its attributes alone.

A level-40 engineer should recognise this shape: it is a two-tower in miniature (content tower for cold-start, trained embedding for warm items), and it is the recsys-specific instance of what the broader ML community calls "foundation-model initialisation".

### 2) Rotation / reset — periodic rebuilds with careful warm-start

**Rotation.** On a fixed cadence (daily, weekly), prune dead rows (items not seen in the last D days), add rows for new items, and continue training. Does not force a full retrain; does keep the table bounded in size.

**Reset.** On a less frequent cadence (quarterly, or triggered by hash-table resize), rebuild the embedding table from scratch under a new vocabulary, warm-start from the old table where possible via content-tower initialisation, and retrain.

The question "how often to reset" is a trade — more often means more compute and more training-serving skew during cutover; less often means more zombie rows and stale drift.

### 3) Embedding-version stamping for consistent reads

Every stored embedding is **stamped with the model version** that produced it. User-history embeddings cached during model-version v1 are either (a) re-encoded under v2 when the model advances, or (b) stamped so the serving layer refuses to mix them with v2 at request time. mod-103 chapter 07's training-serving-parity story owns this mechanism.

For sequential models, this means: when the serving model advances from v1 to v2, the cached user-embedding store (from strategy 2 in chapter 08) must be re-encoded under v2 before the new model is routed traffic. Pinterest's PinnerFormer paper discusses this cutover directly.

### 4) Collisionless tables — chapter 10 of mod-105

The Monolith paper (chapter 10 of mod-105) names the collisionless embedding table — a cuckoo-hash variant that never rehashes incoherently. For sequential models, collisionless storage removes failure mode 4 entirely: every id has a stable, unique slot that survives table resizes. This is the strongest remediation but costs more memory and engineering than a fixed-size hashed table.

The decision to adopt a collisionless table is a mod-105 chapter 10 decision. The chapter 09 point here: **if your sequence model operates on hashed ids, you are coupled to the hash-collision regime. Decide whether that coupling is acceptable before deploying a long-sequence model.**

## A note on the sequential-model-specific amplification

The embedding-table hygiene problems above exist for *any* recsys model. They are *worse* for sequential models for three reasons:

- **User histories are long-lived artefacts.** A user's history stores items from months-to-years ago. Even if your current catalogue is churning well, the historical slice of the sequence references items from arbitrarily far back. Zombie rows and side-information embeddings matter for the *tail* of the history, not just the current event.
- **The temporal dependency chains errors.** An error in the embedding of item at `t − 100` propagates through 100 transformer / RNN steps. Bag-of-features models (mod-105) only see the current snapshot; a sequence model sees the full timeline of errors.
- **Embedding drift corrupts user representations silently.** A user's inferred interest vector drifts every retraining cycle. Downstream caches (strategy 2 in chapter 08) become stale on a schedule that is not visible to the serving stack unless version-stamping (remediation 3) is in place.

Concretely: at Pinterest, Meta, and ByteDance scale, the sequential-model team spends as much engineering effort on embedding-table hygiene as on the model architecture itself. The chapter-10 standard a level-40 engineer writes must include an embedding-table-hygiene SOP — rotation cadence, reset trigger, version-stamping mechanism, cold-start side-information path.

## A minimal operational SOP (template)

A level-40 engineer should be able to produce something like the following for their organisation's sequence-recsys stack:

```
Embedding-table rotation SOP (v1.0):

  Daily job:
    - Prune rows for items not seen in the live catalogue in the last 30 days.
    - Add rows for all items appearing in the live catalogue; initialise from
      side-information tower (category + text + image embed).
    - Snapshot the current table to {bucket}/embeddings/{model_version}/{yyyy-mm-dd}.

  Weekly job:
    - Retrain the side-information tower against the current embedding table.
    - Run A/B to confirm no quality regression from the rotation.

  Quarterly job:
    - Full reset — new id vocabulary, warm-start from side-information for all
      items, retrain the model to convergence.
    - Re-encode the user-embedding store (strategy 2 in chapter 08).

  Trigger (any time):
    - Hash-table resize in the sparse-feature storage layer:
      stop training, re-encode affected tables, bootstrap new model.
    - Major id-space migration (e.g., catalogue vendor change):
      stop training, bootstrap new model from side information only.
```

The exact numbers (30 days, weekly, quarterly) are organisation-dependent. The *mechanism* is the thing to own.

## Boundaries — who owns what

- **The sequence-model team (this module's level-40 engineer).** Owns the model architecture, the side-information tower, the side-info-to-main-embedding initialisation path, and the version-stamping of user-side artefacts.
- **The ranker team (mod-105 level-40 engineer).** Owns the embedding-table storage layer — whether to use a fixed-hash table, a collisionless table, TorchRec sharding. Interfaces through the item-id vocabulary contract.
- **The feature-store team (mod-103 level-40 engineer).** Owns the training-serving parity and version stamping on *features*. Sequence models' embedding stamping plugs into this story.
- **The serving team (mod-111 level-40 engineer).** Owns the cutover orchestration — rolling model deploys, embedding-store re-encoding, rollback on regression.

## Summary

- The item-id embedding table is a long-lived shared resource that churns: new ids arrive, old ones die, meanings drift, hashes rehash. A sequence model is more sensitive to this churn than a bag-of-features model because its errors chain through history.
- Four failure modes: cold-start (new ids with no signal), zombie ids (dead rows accumulating), embedding drift (same id, different meaning), collision churn (hash resizes scrambling the table).
- Four remediations: **side-information embeddings** for cold-start, **periodic rotation / reset** for liveness, **embedding-version stamping** for consistent reads, **collisionless tables** (mod-105 chapter 10) for hash stability.
- Sequential models amplify embedding-table pathologies because user histories reference old items, errors chain temporally, and drift is silent. The chapter-10 standard a level-40 engineer writes must include a rotation SOP.
- Boundaries: sequence-model team owns architecture + cold-start initialisation; ranker team owns embedding storage; feature-store team owns parity + versioning; serving team owns cutover.

Chapter 10 pulls together chapters 02 – 09 into the organisation-level decision: *which sequential-modelling pattern do we adopt as the standard, and on what grounds?*
