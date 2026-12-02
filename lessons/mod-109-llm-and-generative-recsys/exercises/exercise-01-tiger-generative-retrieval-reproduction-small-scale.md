# exercise-01: TIGER Generative Retrieval Reproduction — Small Scale

**Estimated effort:** 3 hours

## Objective

Reproduce the core TIGER pipeline (Rajput et al., NeurIPS 2023) on one Amazon Reviews split at a scale that fits on a single GPU, and get within striking distance of the paper's reported Recall@10 or NDCG@10 on that split. The deliverable is a short write-up plus a runnable repo that:

- Builds semantic IDs over the catalog with an RQ-VAE.
- Trains a small seq2seq transformer on sequential-recommendation triples over those semantic IDs.
- Serves retrieval via trie-constrained beam search and maps generated tuples back to catalog items.
- Reports Recall@10 and NDCG@10 under a **full-rank** evaluation protocol (not sampled).

The goal is not to beat the paper. The goal is to see where the pipeline is fragile, to internalise why semantic IDs matter, and to produce artefacts you can defend at a staff design review.

## Prerequisites

- Chapter 01 of this module.
- Chapter 02 of mod-101 (the multi-stage cascade) and mod-104 (retrieval-stage depth) for baselining vocabulary.
- Working PyTorch / transformers environment and ~1 GPU-hour on a consumer card (any ~8–16 GB class card is sufficient at the scale below).
- Familiarity with sequential-recsys benchmarks — SASRec, BERT4Rec — at the "read the readme and run eval" level.

## Dataset

Pick one of:

- Amazon Reviews 5-core *Beauty* (McAuley group, UCSD) — ~12K users, ~12K items, ~200K interactions. Fast to iterate on.
- Amazon Reviews 5-core *Toys and Games* or *Sports and Outdoors* — comparable scale.
- MovieLens-1M if you prefer a different domain; note that TIGER's reported numbers are on Amazon, so the comparison is less direct.

Use the standard leave-one-out split: last item in each user's sequence is test, second-to-last is validation, the rest is train.

## Steps

1. **Build content embeddings.** For each item, concatenate title + description + category path. Encode with a frozen off-the-shelf sentence encoder (`all-mpnet-base-v2` or `bge-base-en-v1.5` are fine). Cache embeddings to disk; this is the slow step.
2. **Train an RQ-VAE.** Implement or adapt an RQ-VAE with `L = 4` codebooks of `K = 256` codes each over the content embeddings. Budget ~1000 training steps; most of the learning happens fast on this scale. Verify that reconstruction loss is going down and that codebook utilisation across the four levels is non-degenerate (no codes wildly over- or under-used).
3. **Assign semantic IDs.** Encode every item to its `L`-tuple; resolve collisions by appending a short disambiguation suffix per bucket. Save the semantic-ID table and its inverse (tuple → item) to disk.
4. **Build sequential training data.** For each user, construct `(semantic_id_prefix, semantic_id_target)` training pairs by sliding over the user's sequence. Pad or truncate prefixes to a fixed length.
5. **Train the seq2seq model.** A small T5-shape model (encoder + decoder, ~4–6 layers each, hidden dim 256–512) is plenty at this catalog size. Train with standard causal cross-entropy. Watch train and val loss on a holdout; stop when val loss plateaus.
6. **Serve with trie-constrained beam search.** Build a trie from the full set of valid semantic-ID tuples. Implement a `prefix_allowed_tokens_fn` that masks non-catalog continuations at each decoding step. Decode with beam width `B = 50`.
7. **Evaluate under full-rank protocol.** For each test user, generate top-10 candidates; compute Recall@10 and NDCG@10 against the held-out target over the **full catalog** (no sampling of 100 negatives). Report per-slice metrics: overall, head (top-10% most-popular items), tail (bottom-50% items), cold-start (items with < 5 interactions in train).
8. **Write up.** A short markdown report: what you ran, what numbers you got, how they compare to the paper's reported numbers, three things that are fragile in the pipeline (yours and in general), and the staff-altitude takeaway for your reading of the paper.

## Starter guidance

- The RQ-VAE is the most bug-prone piece. Common failures: codebook collapse (one code gets all assignments), straight-through-estimator gradient issues, and training with too-small batch size. Watch codebook utilisation and perplexity-per-level; both should move during training.
- The trie-constrained beam search is the second most bug-prone. Verify with a small test: decode a prefix that was in the train set and confirm the model predicts the known target in the top beam.
- Report **wall-clock** numbers. Minutes to build semantic IDs, minutes to train the seq2seq, milliseconds per retrieval request. Chapter 06 scores architectures partly on cost; you should know your own numbers.

## Acceptance criteria

- Runnable repo or notebook, with a one-command "reproduce" entry point.
- RQ-VAE reports codebook utilisation across all four levels; no level has codebook collapse (max code use < 50% of all assignments).
- Trie-constrained decoding verified on a sanity-check example (known prefix recovers a known target in the top beam).
- Recall@10 and NDCG@10 reported under full-rank evaluation, per slice (overall, head, tail, cold-start).
- Written comparison to the paper's reported numbers on the same split — state the delta, name likely causes (model size, training budget, codebook size, dataset version).
- Any benchmark number you cannot verify from your own run is annotated with `<!-- needs-research: ... -->`.

## Stretch goals

- Compare against a SASRec baseline you train on the same split and same evaluation protocol. Report delta per slice.
- Ablate the content-encoder choice: swap `all-mpnet-base-v2` for `bge-base-en-v1.5` or `e5-base-v2`, keep everything else fixed, report the metric delta. This is the empirical shape of chapter 04's "pick-an-encoder" decision.
- Run the pipeline on a second Amazon split without re-tuning hyperparameters. Report the metric transfer; hyperparameter fragility across splits is a known pattern in this literature.
- Measure decoder inference latency vs beam width, and sketch the retrieval-cost crossover with an ANN two-tower baseline on the same catalog.
