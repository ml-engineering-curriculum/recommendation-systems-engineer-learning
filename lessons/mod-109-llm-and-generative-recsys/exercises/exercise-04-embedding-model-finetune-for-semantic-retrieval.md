# exercise-04: Embedding Model Fine-Tune for Semantic Retrieval

**Estimated effort:** 3 hours

## Objective

Fine-tune one of the reference text-embedding models (Sentence-Transformers / E5 / BGE / GTE / Nomic) on a recsys corpus and measure the retrieval-metric lift against the stock checkpoint. The deliverable is a runnable repo, a per-slice metrics report, and an explicit launch-vs-don't-launch recommendation that names the operational cost of adopting the new encoder.

The point is not to maximise the MTEB number. The point is to move the *retrieval* metric on *your* recsys surface — especially on cold-start and tail — and to prove that the lift is worth the operational cost of carrying a bespoke encoder in production.

## Prerequisites

- Chapter 04 of this module.
- Mod-104 on retrieval and ANN serving (enough to understand Recall@K and NDCG at the retrieval stage).
- Working PyTorch / `sentence-transformers` / Hugging Face environment and ~1 GPU-hour on a consumer card.
- A recsys dataset with item text available: Amazon Reviews 5-core *Beauty* / *Books* / *Toys and Games*, MovieLens with titles + genres + tags, Yelp reviews with business names and categories, or any public catalog you can mine positive pairs from.

## Steps

1. **Pick a backbone (~5 min).** Start from one stock checkpoint — `bge-base-en-v1.5` or `e5-base-v2` are strong defaults. Document the exact commit / revision you downloaded. Smaller (Sentence-Transformers `all-MiniLM-L6-v2`) is acceptable if GPU budget is tight; larger is acceptable if you have the budget.
2. **Mine positive pairs (~45 min).** Build 50K–500K positive text pairs from at least two sources:
   - *Co-engagement:* `(item_A.text, item_B.text)` where the same user engaged with both within a session or a short window. Weight by signal strength if available.
   - *Taxonomy or query-to-item:* `(item.text, item.category_description)` or `(query.text, engaged_item.text)` if the dataset has search logs.
   Deduplicate aggressively. Downsample pairs whose items are both in the top-N most popular (popularity-bias filter).
3. **Mine hard negatives (~30 min).** For each positive pair, mine 1–3 hard negatives. Pick one approach:
   - BM25 top-10 items per positive, filtered to items the user did not engage with.
   - Nearest neighbours under the *stock* encoder, filtered to items the user did not engage with.
   Save `(anchor, positive, hard_negatives)` triples to disk.
4. **Fine-tune with contrastive loss (~45 min).** Use `sentence-transformers`' `MultipleNegativesRankingLoss` or an equivalent InfoNCE implementation. In-batch negatives + 1–3 hard negatives per anchor. Batch size as large as the GPU allows (larger batch = more in-batch negatives = stronger training signal). 1–3 epochs is usually enough; watch validation retrieval metric and stop when it plateaus.
5. **Evaluate against the retrieval objective (~30 min).** Build two ANN indices: one from the stock encoder, one from the fine-tuned encoder. On a held-out set of users (or queries), retrieve top-100 items with each encoder and compute Recall@10, Recall@100, NDCG@10, MRR@100. **Report per-slice:** overall, head (top-10% most-popular items), torso, tail (bottom-50%), cold-start (items with 0–1 engagements in train).
6. **Measure cost (~15 min).** Record:
   - Encoder forward-pass latency per item (CPU + GPU) and memory footprint.
   - ANN index rebuild wall-clock.
   - Approximate incremental infra cost of keeping the fine-tuned encoder in production vs serving the stock checkpoint (the latter can often be CPU-hosted; the former may need GPU).
7. **Write the launch recommendation (~20 min).** A one-page markdown deliverable:
   - Per-slice metric table, stock vs fine-tuned, with the delta column.
   - Cost table (training + ongoing serving + index rebuilds).
   - Explicit launch / don't-launch / ship-behind-shadow recommendation with a one-paragraph defence.
   - Named rollback plan: how does the ranker get served against the previous encoder version without a code change?
   - Named drift monitor: what metric, on what slice, on what cadence, with what alert threshold.

## Starter guidance

- The MTEB number is not your target. A stock encoder that is #1 on MTEB can still underperform a fine-tuned encoder that is #30, on *your* retrieval objective. Trust your per-slice metrics.
- The single biggest lever on retrieval metrics is *hard-negative quality*. If your fine-tune is not moving the needle, the first thing to check is the hard negatives: are they actually hard (lexically close but behaviourally different) or are they easy (random in-batch negatives in disguise)?
- Do not report cosine similarity on held-out pairs as the primary metric. Report retrieval metrics against the ANN index — that is what the recsys stack consumes.
- Encoder versioning is a mod-111 problem that starts here. Pin the fine-tuned encoder's version in the output metadata; your downstream ranker needs that pin to defend parity. Mod-103 handles the parity tests.

## Acceptance criteria

- A runnable repo or notebook with a one-command "reproduce" entry point.
- Documented positive-pair and hard-negative mining strategies, with source counts.
- Per-slice metrics (overall, head, torso, tail, cold-start) for stock vs fine-tuned encoder, under a retrieval evaluation (not a cosine-similarity-on-pairs evaluation).
- Cost table: training, inference, index rebuild, incremental production cost.
- Launch recommendation of one of {launch, don't launch, ship-behind-shadow} with explicit defence and rollback plan.
- Named drift monitor: metric, slice, cadence, threshold.
- Any benchmark number you did not measure yourself is annotated with `<!-- needs-research: ... -->`.

## Stretch goals

- Repeat the exercise with a second encoder family and reconcile the recommendation. E.g. fine-tune both `bge-base` and `e5-base` on the same triples; compare per-slice metrics and launch cost. Is the family choice load-bearing?
- Ablate the hard-negative source (BM25 vs stock-encoder NN vs self-mined with the currently-trained checkpoint). Report which source moved the metric the most.
- Train a LoRA adapter on a larger backbone (`bge-large`, `e5-large-v2`, or an `nomic-embed-text-v1.5`-shape model) and compare training cost and inference cost vs fully fine-tuning the smaller backbone. Which is cheaper per unit of retrieval-metric lift?
- Instrument the "drift monitor" step with a week-over-week eval on a fresh-engagement holdout; report whether the fine-tuned encoder's lift decays, stays, or grows as time passes.
