# exercise-03: Wide & Deep Reproduction and Critique

**Estimated effort:** 2 hours

## Objective

Reproduce **Wide & Deep** (Cheng et al. 2016; chapter 03) on the Criteo pipeline from exercises 01 – 02, then write a **critique** comparing it to the modern explicit-interaction models from exercise 02. The output is a trained Wide & Deep model, its AUC + log-loss numbers, a side-by-side comparison with DLRM / DeepFM / DCN v2 from exercise 02, and a one-page critique that identifies exactly where Wide & Deep's weaknesses motivated the follow-up architectures.

This exercise is primarily a **historical-ancestry** exercise. You are not expected to beat state-of-the-art AUC; you are expected to understand why Wide & Deep was a 2016 state-of-the-art and why it is no longer in 2026.

## Prerequisites

- Chapters 03 (Wide & Deep) and 04 (DeepFM / xDeepFM) and 05 (DCN v2) of this module.
- Exercises 01 and 02 of this module — the trained DLRM / DeepFM / xDeepFM / DCN v2 ablation runs.
- Python 3.10+, PyTorch 2.x, TorchRec (reused from exercise 01).

## Problem statement

Implement Wide & Deep on the Criteo pipeline, train it under the same training protocol as exercise 02's ablations, and write a critique comparing it to the explicit-interaction family.

## Requirements

### Part A — Wide & Deep architecture

1. **Deep stream.** Reuse the embedding backbone from exercise 01 (`EmbeddingBagCollection`). Concatenate the dense features + flattened sparse embeddings as the deep-stream input. A 3-layer MLP `[1024, 512, 256]` (per the paper's Google Play deployment), ending with a single linear projection.
2. **Wide stream.** A linear model over:
   - Raw one-hot sparse-feature indicators (equivalent to an embedding-dim-1 lookup on each sparse feature).
   - Hand-engineered **cross-product features** on 5 – 10 pairs of sparse features that you choose and justify. Example candidate pairs on Criteo: `(C17, C19)`, `(C14, C23)`, `(C6, C7)` — pick based on single-feature AUC lift (the 5 features with the highest single-feature AUC are a reasonable starting place).
3. **Joint head.** `sigmoid(y_wide + y_deep)` — one sigmoid over the sum of the two streams' pre-activation logits. Not a sum of two sigmoids.
4. **Split optimiser.** Follow the paper — wide stream optimised with **FTRL** (`torch.optim`-compatible implementations exist in `torchrec.optim` or implement manually); deep stream optimised with **AdaGrad** or SGD. Document whichever you use.
5. **Loss.** BCE on the single CTR target.

### Part B — training protocol

1. Same training recipe as exercise 02 (same batch size, mixed precision, seeds).
2. Train for the same number of epochs / steps as exercise 02's ablations.
3. Log the two streams' individual logit magnitudes over training so you can see which stream is contributing most.

### Part C — evaluation and comparison

1. Report AUC + log-loss on the test set.
2. Produce a comparison table extending exercise 02's ablation table with Wide & Deep as a new row:

| Model | AUC | Log-loss | Train step (ms/batch) | # params |
|---|---|---|---|---|
| Wide & Deep (this exercise) | | | | |
| DLRM (exercise 01) | | | | |
| DeepFM (exercise 02) | | | | |
| DCN v2 (exercise 02) | | | | |
| xDeepFM (exercise 02) | | | | |

3. Ablate the two streams: train (a) the wide stream alone and (b) the deep stream alone with the same recipe, and add both rows to the table. The point: compare the joint model against each of its parts.

### Part D — critique (one page)

Write a one-page critique answering:

1. **Where did Wide & Deep succeed?** On Criteo, does the joint model beat each individual stream? By how much? If yes, the "memorisation + generalisation" claim holds on this dataset.
2. **Where was it superseded?** Compare its AUC to the exercise 02 explicit-interaction models. Which one(s) beat it and by how much?
3. **Which weakness does each successor fix?**
   - DeepFM fixes: ______ (name the weakness explicitly).
   - DCN v2 fixes: ______.
   - xDeepFM fixes: ______.
4. **Would you ship Wide & Deep today on a new surface?** Argue yes or no, citing: production-maintenance cost of the hand-engineered wide features, the AUC gap to a DCN v2 recipe, the operational complexity difference.

### Part E — deliverables

1. `model_wide_and_deep.py` — the implementation, sharing the embedding backbone with exercise 02's models.
2. `train.py` — trains the full joint, the wide-alone, and the deep-alone variants.
3. `critique.md` — the one-page critique.
4. `results.md` — the extended comparison table.
5. A `README.md` describing how to reproduce.

## Starter guidance

- **Justify your cross-product pairs.** Picking cross-product features randomly will produce a weak wide stream and an unfair comparison. Pick pairs based on single-feature AUC or domain reasoning, and document the choice.
- **FTRL on the wide stream is specifically important.** The wide stream has many sparse features, most of which have very few examples. SGD on the wide stream under-weights the rare features; FTRL handles them correctly.
- **Sum logits, not probabilities.** `sigmoid(y_wide + y_deep)` ≠ `sigmoid(y_wide) + sigmoid(y_deep)`. If your joint AUC is close to the best of the two streams alone, verify you're summing in logit space.
- **Observe the two streams' logit magnitudes.** Early in training the deep stream usually dominates the signal; later the wide stream's hand-crossed features kick in for the memorisation-heavy slices.
- **Don't over-engineer the wide stream.** Tempting to add 50 cross-product features; resist. The paper used ~10; many more becomes feature-engineering, not architecture.

## Acceptance criteria

- Wide & Deep trains to completion with the same recipe as exercise 02.
- The comparison table includes Wide & Deep, DLRM, DeepFM, DCN v2, xDeepFM, wide-alone, deep-alone — a 7-row table.
- The joint Wide & Deep AUC is ≥ `max(wide-alone AUC, deep-alone AUC)`. If it isn't, something is wrong with the joint-sum logic — fix before claiming the result.
- The critique names three specific weaknesses, one per successor architecture, with evidence from the table.
- The "would I ship this today" answer is argued, not asserted.
- Reproducibility: a reader can run `train.py` and reproduce the table within ε = 0.001 AUC.

## Stretch goals

- Implement the wide stream as an **inverted-index lookup** for serving simulation. Report per-request serving latency for both streams.
- Add a **per-feature crossed-vocabulary size analysis** — count the cardinality of each cross-product feature you added and report the sparsity.
- Train with and without FTRL on the wide stream and measure the AUC delta attributable to FTRL specifically. (Spoiler: on Criteo it's small but nonzero.)
- Run an ablation where you progressively add cross-product features (1, 3, 5, 10) and plot AUC vs feature count — the "how much hand engineering pays" curve.
- Compare a **Wide & Deep + DCN v2 deep stream** (replace the deep MLP with a DCN v2 cross-net) with pure DCN v2. Does the wide stream still add value on top of a stronger deep stream? (This is a real production question, not a gotcha.)
