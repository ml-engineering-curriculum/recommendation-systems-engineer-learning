# exercise-05: PinnerFormer-Style Long-Sequence at Scale Walkthrough

**Estimated effort:** 3 hours

## Objective

Build a **PinnerFormer-style sampled-item encoder** (chapter 08, strategy 2) on a long-history dataset — Amazon Reviews 2023 or a long-history slice of ML-25M — and operate it in the *offline-trained, online-served* serving pattern the paper (Pancha et al., KDD 2022) describes. Produce a working pipeline that (a) trains a transformer encoder over long user histories, (b) materialises a user-embedding store from the trained encoder, (c) serves candidate retrieval from the store via ANN. Round out with (d) an **embedding-rotation SOP** per chapter 09 — how you would operate this in production over a 90-day cycle.

This exercise is less about model quality and more about **the serving pattern**. A level-40 engineer should leave with an understanding of why PinnerFormer is the dominant pattern at consumer scale — not a specific SOTA number.

## Prerequisites

- All of chapters 05, 08, and 09 of this module.
- Exercises 01 and 03 as background (GRU4Rec, SASRec).
- Python 3.10+, PyTorch 2.x, FAISS, GPU.
- Amazon Reviews 2023 (McAuley lab release — large, long histories) **or** MovieLens-25M with the standard "lifelong-history" protocol (last K events per user retained — stretch to 500+ per user).

## Problem statement

Design and partially implement a production-representative sequential-recsys serving stack:

1. **Train** a SASRec-style (or BERT4Rec-style) user encoder over long histories (L up to 500 – 1000 events).
2. **Materialise** the user embeddings in a key-value store — simulated with a pickle or sqlite database.
3. **Serve** retrieval queries: given a user id, look up the stored embedding; ANN-query candidates from a FAISS index on the item embeddings; return top-K.
4. **Plan** the embedding-rotation SOP per chapter 09: how often to refresh user embeddings, how to handle new items, when to reset the full table, how to version-stamp.

You are *not* expected to actually run a production serving stack — this is a *walkthrough* — but each step must produce a real artefact (trained model, stored embeddings, working ANN query, written SOP).

## Requirements

### Part A — long-history data preparation

1. Load the dataset. For Amazon Reviews 2023, pick a vertical with long user histories (Books, Electronics — reviewing users often have 30 – 500 reviews). For ML-25M, filter to users with ≥ 100 ratings.
2. Build per-user chronological sequences. Target max length `L = 500` (or 1000 if your GPU permits). Users with longer histories are **truncated to the last L** per the PinnerFormer pattern.
3. Standard split: last 1 interaction per user is test; second-to-last is validation; rest is train.
4. Report `|users|`, avg history length, max history length. Expect avg ≥ 100 at this scale.

### Part B — long-history encoder training

1. Reuse your SASRec from exercise 03 but with:
   - `max_len = 500` (or 1000).
   - **Rotary positional embedding (RoPE)** or **ALiBi** instead of learned absolute embeddings — absolute embeddings do not extrapolate to long sequences well. Use the `nlp-engineer-learning` peer's implementation (or `torch.nn.functional.scaled_dot_product_attention` with the appropriate flag).
   - **FlashAttention** enabled (via PyTorch 2.x's SDPA) for the training-time speedup.
2. Add the **dense all-action objective** gesture from PinnerFormer: in addition to the standard next-item loss, add positive labels for *every* kind of engagement (every review becomes a positive across its rating-weighted score). If your dataset has only one engagement type (binary review), the plain next-item loss suffices.
3. Train on a moderate budget (an hour or two of GPU time). The goal is *a working user encoder*, not SOTA.

### Part C — user-embedding materialisation

1. After training, iterate over **all users** in the dataset. For each, run the encoder forward on their full history and store `f_L` (the last-position hidden state) along with:
   - `user_id`
   - `embedding` (float32, dim = model hidden dim)
   - `model_version` — a string / integer version tag (chapter 09, remediation 3)
   - `encoded_at_timestamp` — when the embedding was produced
   - `history_length_used` — how many events of history fed in
2. Store the result in a **simulated KV store** — pickle, shelve, or sqlite. The point is to physically separate training time from serving time.

### Part D — ANN-based retrieval serving

1. Build a **FAISS flat (or IVF) index** over the *item embeddings* `E` from the trained model. Save it to disk.
2. Write a `serve.py` script that accepts a `user_id`, looks up the embedding from the KV store, queries FAISS for the top-100 nearest items, and returns them with distances.
3. **Measure latency.** On random queries, measure p50 and p99 of (KV-lookup + ANN-query + output-format). You should see a few ms total on commodity hardware. Compare with the hypothetical "run the transformer forward at serve time" option, estimating what that would cost.
4. **Evaluate quality.** On the test set, for each test user, retrieve top-100 from FAISS and check whether the held-out positive is in the top-100. Report **Recall@100**.

### Part E — the embedding-rotation SOP

Write a **1-page operational SOP** (not code) in `sop.md` that specifies:

1. **User-embedding refresh cadence.** How often will you re-run step C across the user base? Daily, weekly, on-demand? Justify.
2. **New-item handling.** When a new item appears in the catalogue after training, how does it get an embedding? Trained from the content tower? Zero-initialised and updated when retrained? State the choice.
3. **Model-version rollout.** When `model_version` advances from v1 to v2, what happens to the KV store? Re-encoded all at once (stop-the-world)? Re-encoded gradually with routing? State the procedure and the quality / serving-consistency trade-off.
4. **Dead-item pruning.** What triggers pruning the embedding table (items not seen in the catalogue for D days)? How is the surviving item space reindexed if ids are compact?
5. **Full-reset trigger.** What would trigger a full embedding-table reset (new item-id scheme, hash-table resize, catalogue-vendor change)? What is the recovery path?

The SOP should be the kind of document you could hand to the mod-111 serving team for operationalisation.

### Part F — deliverables

Under `lessons/mod-106-sequential-and-session-recsys/exercises/exercise-05/your-work/`:

1. `data.py`, `model.py` (long-history SASRec/BERT4Rec), `train.py`.
2. `materialize.py` — the user-embedding dump into the KV store.
3. `serve.py` — KV-lookup + FAISS query + top-K response.
4. `faiss_index.py` — the FAISS index builder.
5. `sop.md` — the embedding-rotation SOP.
6. `results.md` — Recall@100 numbers, serving-latency numbers, 3 – 5 sentences on what "offline-train online-serve" buys over "run the transformer at request time".

## Starter guidance

- **Scope the ambition.** This is a walkthrough. A working end-to-end pipeline with Recall@100 modestly above popularity baseline is the bar; SOTA is not.
- **FAISS flat is enough.** At ~10 K – 100 K items, flat (brute-force on GPU) is fast. Build an IVF index only if you push to > 1 M items.
- **Measure, don't claim.** The "serving latency" story in `results.md` should include real numbers — "p99 = X ms" — not adjectives. Measure with `time.perf_counter()` across 1000 random queries.
- **Keep the model small.** The point is the *pattern*, not the quality lift. A 2-block, 64-dim SASRec is fine.
- **Write the SOP as if a real team will run it.** Avoid vague "we should refresh often". Say "daily batch job at 03:00 UTC that re-encodes 10 % of the user base, rotating through the full base in 10 days". Specifics force the thinking the chapter wants.

## Acceptance criteria

- All six deliverables present.
- The KV store contains an embedding for every user in the training set, each with model-version + encoded-at metadata.
- `serve.py` returns top-100 candidates for a random user in **< 20 ms p99** on CPU (flat FAISS). This is the "fast at serve" property.
- Recall@100 is strictly above the item-popularity baseline on the test set.
- `sop.md` addresses all five SOP sub-questions (refresh cadence, new-item handling, version rollout, dead-item pruning, full-reset trigger) with specific cadences and procedures — not platitudes.
- `results.md` explicitly compares "offline-train online-serve" (your pattern) against the alternative "transformer at serve time", with concrete latency numbers.

## Stretch goals

- Replace the flat FAISS index with an **IVF-PQ** index and measure the latency / quality trade (chapter 04 of mod-104 covers the trade-off in depth). You should see sub-millisecond ANN query with a small Recall@100 regression.
- Implement **model-version rollout** in code: run the encoder under version v1, dump embeddings; then re-train, run under v2, dump again. Show a serving path that routes requests to v1 or v2 by canary flag.
- Implement a **cold-start item** path: content-tower initialisation for new items (category + text + title embedding). Add a new item, verify it gets a non-zero embedding in the FAISS index without retraining the whole model.
- **SIM / ETA pre-filter at serve.** Chapter 08 strategy 1: before ANN'ing against the full item space, pre-filter candidates by matching category/attributes with the user's recent history. Measure the latency and quality delta.
- Run the full exercise on **Amazon Reviews 2023 Books** at > 10⁵ users and > 10⁴ items. Observe where memory / latency breaks and what you would do about it; write it up in `results.md` as a scaling note.
