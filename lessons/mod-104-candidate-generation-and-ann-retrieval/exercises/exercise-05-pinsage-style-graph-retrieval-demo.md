# exercise-05: PinSage-Style Graph Retrieval Demo

**Estimated effort:** 3 hours

## Objective

Build a small-scale PinSage-flavoured graph retriever using PyTorch Geometric (PyG) or Deep Graph Library (DGL), compare its retrieval quality against the exercise-01 two-tower baseline on the same held-out positives, and write a one-page analysis of *when* a graph retriever would be worth the operational burden on the surface.

The exercise is deliberately scoped to a *small-scale demo*, not a reproduction of the Pinterest paper. The point is to feel the graph machinery and to produce a defensible side-by-side comparison, not to beat PinSage at web scale.

## Prerequisites

- Chapter 06 (PinSage and graph retrieval) of this module.
- Exercise 01 — a trained two-tower baseline exists on the same dataset.
- Python 3.10+; one of:
  - **PyTorch Geometric** (`torch_geometric`) — recommended for the heterogeneous-graph API.
  - **DGL** (`dgl`) — the Pinterest-cited library; fine if the reader prefers.
- A dataset small enough for in-memory graph training: MovieLens-25M, Amazon Reviews 2023 one-category, or a Yelp city subset. Not a web-scale corpus.
- CPU is sufficient for a demo; GPU accelerates by ~5–10×.

## Problem statement

Build a two-layer GraphSAGE / PinSage-flavoured item encoder on a bipartite user-item interaction graph. Train with sampled neighbourhoods and a max-margin loss over positive and negative edges. Materialise item embeddings. Compare recall@K against the exercise-01 two-tower on the same held-out positives.

## Requirements

### Part A — the graph

1. Build the bipartite user-item graph from the training-split interactions of exercise 01.
2. Attach node features:
   - `item.x`: category / genre embedding + item-popularity bucket + (if available) a frozen text embedding of the title (sentence-transformers or an off-the-shelf encoder). Keep the item feature dim ≤ 64.
   - `user.x`: a small user feature vector — demographic / long-term stats, matching the exercise-01 user-tower inputs.
3. Store as `HeteroData` (PyG) or equivalent DGL heterograph.
4. Persist the graph to disk once; load for training.

### Part B — the model

Two-layer GraphSAGE-flavoured encoder on the item side:

```
h_v^(1) = σ ( W_1 · [h_v^(0); MEAN({h_u^(0) : u in N(v)})] )
h_v^(2) = σ ( W_2 · [h_v^(1); MEAN({h_u^(1) : u in N(v)})] )
```

L2-normalise the output. Embedding dim `d = 32 or 64` to match exercise 01.

Optionally — and nicely PinSage-flavoured — implement **random-walk-sampled neighbourhoods**:

- Sample `T` random walks of length `L` starting at each node.
- The neighbourhood of a node is the top-`N` most-visited nodes across its walks.
- Weight neighbours in the aggregation by visit frequency.

If random walks are too much scaffolding for the time budget, use PyG's `LinkNeighborLoader` with fixed fan-out `[25, 10]` as the simpler analogue.

### Part C — training

1. **Positive pairs.** User-item edges from the training split.
2. **Negative sampling.** Random items not interacted with by the user. 1:1 pos:neg ratio.
3. **Loss.** Max-margin ranking loss with `margin = 0.1`:
   ```
   L = max(0, s(u, i_neg) - s(u, i_pos) + margin)
   ```
   where `s(u, i) = u_vec · item_encoder(i).` For the user vector, either (a) run a small user MLP on `user.x` (simpler) or (b) aggregate the user's neighbourhood of interacted items through a second GraphSAGE encoder (more PinSage-faithful).
4. Train to convergence; log loss and held-out recall@100 per epoch.

### Part D — evaluation and comparison

1. Materialise `item_embeddings_graph.parquet` — one embedding per item from the trained graph encoder.
2. For each held-out user, compute top-100 by dot product against both:
   - The exercise-01 two-tower item embeddings.
   - The graph item embeddings.
3. Report `recall@10`, `recall@50`, `recall@100`, and catalog coverage at K=100 for both models.
4. **Per-popularity-decile recall @100** for both models — the diagnostic for whether the graph retriever wins on the long tail (chapter 06's claim).
5. **Per-category recall@100** — for each item category, report recall for both models. The graph retriever is expected to win on categories with dense neighbourhood structure.

### Part E — the analysis

`analysis.md` with:

1. The two models' side-by-side recall numbers.
2. The per-decile and per-category plots.
3. A one-page discussion of **when a graph retriever beats a two-tower** on this surface — tied to chapter 06's conditions (item-features-weak, dense-neighbourhoods, side-info-poor cold-start). Does your experiment support the claim?
4. **The operational burden you observed** — graph construction time, training time per epoch, memory. A cost column against the two-tower.
5. A recommendation: on this dataset, is a graph retriever worth adopting, or is the two-tower sufficient?

## Starter guidance

- **Start from PyG's example.** PyG ships a `link_prediction` example using `HeteroData` + `LinkNeighborLoader` that is 80 % of what you need. Don't start from scratch.
- **Keep the graph small.** A 1 M-edge graph is already slow to train on CPU; sub-sample if needed. The point is the comparison, not scale.
- **Normalise the item encoder outputs.** Without L2-norm, the margin loss is ill-conditioned and training diverges.
- **Match the training-step budget to exercise 01.** Comparing a 100-epoch graph model to a 5-epoch two-tower is meaningless. Equalise wall-clock or step count.
- **Don't over-engineer the walks.** The random-walk sampler is clean conceptually but operationally fiddly. `LinkNeighborLoader` with a fan-out tuple is a reasonable substitute for the demo.
- **Plot per-category recall.** The aggregate number hides where graph retrieval wins. The per-category plot is the exercise's most interesting output.

## Acceptance criteria

- A runnable PyG or DGL graph pipeline that trains a two-layer GraphSAGE item encoder on the exercise-01 dataset.
- `item_embeddings_graph.parquet` materialised and comparable in shape to the two-tower output.
- Side-by-side recall@K numbers for the graph model vs the two-tower on the same held-out set.
- Per-decile and per-category plots that cleanly show (or disprove) the "graph beats two-tower in some slices" hypothesis.
- `analysis.md` includes the operational-burden column (training-time, memory) and a defended recommendation.
- Reviewers can reproduce via `python train_graph.py && python eval_compare.py` with no manual setup beyond `pip install -r requirements.txt`.

## Stretch goals

- **LightGCN baseline.** Implement LightGCN (He et al. SIGIR 2020) on the same graph and compare against the GraphSAGE variant. Does the simplified GCN match or beat the fuller one on your data? (Dacrema-Cremonesi-Jannach's reproducibility warning applies — check carefully.)
- **Random-walk sampler.** Build a proper random-walk-with-restart sampler as in PinSage; compare recall to the `LinkNeighborLoader` fan-out baseline. Measure the extra compute cost.
- **Multi-partite graph.** Add a third node type (e.g., `creator` or `brand` or `genre`). Train a hetero-GCN that aggregates through the new node type. Compare recall on cold-start items specifically.
- **Inductive test.** Hold out 5 % of items from training entirely; evaluate the graph model's ability to produce useful embeddings for them from their side-info only (cold-start). Two-tower should degrade more gracefully; measure the gap.
- **Fan-in with the two-tower.** Compose the graph retriever and the two-tower via RRF; measure the hybrid's recall vs each individually. Demonstrates chapter 01's fan-in theme on a proper experiment.
