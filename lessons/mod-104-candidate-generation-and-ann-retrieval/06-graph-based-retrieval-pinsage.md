# Graph-Based Retrieval — PinSage and When a Graph Retriever Beats a Two-Tower

## Motivation

The two-tower from chapter 02 encodes an item from the item's *own* features (id, category, text, image). A graph-based retriever encodes an item from its *neighbourhood* in the user-item interaction graph — "the items that have been saved by users who also saved this one". The two approaches are complementary: two-tower is cheap and generic; a graph retriever is expensive but captures structure that no per-item feature can see directly.

Pinterest's PinSage (Ying, He, Chen, Eksombatchai, Hamilton, Leskovec, *Graph Convolutional Neural Networks for Web-Scale Recommender Systems*, KDD 2018) is the canonical web-scale graph retriever. It trains on the Pinterest pin-board bipartite graph (~2 B pins at the time) with a GraphSAGE-style convolution (Hamilton, Ying, Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS 2017), sampled random-walk neighbourhoods, and importance-weighted aggregation. The output is a per-pin embedding served through an ANN index exactly like the two-tower's.

A level-40 engineer needs to be able to (a) explain PinSage from first principles, (b) reproduce a small-scale demo on an open dataset, and (c) *name the regime* in which a graph retriever beats a two-tower. This chapter covers all three.

## The interaction graph

Recsys data can always be cast as a bipartite graph:

- **Nodes.** Users on one side, items on the other.
- **Edges.** User-item interactions (click, save, purchase, play ≥ 30 s). Edges are often weighted by action strength or time-decayed.

Many surfaces have *more* than two node types. Pinterest adds *boards* (the pins a user organises into). A marketplace adds *sellers / creators*. A music service adds *albums* and *artists*. The graph is a multi-partite view of the recsys world.

Two reasons this view is useful:

- **Message passing captures structure.** An item's representation aggregates information from its neighbours — users who interacted with it, items those users also interacted with, and so on. Items in the same "neighbourhood" end up with similar embeddings even if they share no textual features.
- **The side-feature propagation is explicit.** A text or image embedding attached to a pin propagates to the boards that contain it, and (through the graph) to similar pins that share boards. A two-tower would need the item-tower to learn this correlation indirectly.

## Graph convolutional networks, in one paragraph

A graph convolutional network (GCN) is a function on graphs whose core operation is:

```
h_v^(k+1) = σ ( W^(k) · AGGREGATE({h_u^(k) : u ∈ N(v)}) + B^(k) · h_v^(k) )
```

The embedding of node `v` at layer `k+1` is a non-linear function of (a) its own layer-`k` embedding and (b) an aggregate of its neighbours' layer-`k` embeddings. Stacking `K` layers lets information propagate up to `K` hops. `AGGREGATE` can be a sum, a mean, a weighted sum, or an attention-weighted pool.

The seminal references are Kipf & Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR 2017 (vanilla GCN); Hamilton, Ying & Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS 2017 (GraphSAGE, which replaces the full-graph Laplacian with sampled neighbourhoods); Veličković et al., *Graph Attention Networks*, ICLR 2018 (attention-weighted aggregation).

**PinSage is GraphSAGE with three production-engineering changes** that let it scale to 2 B nodes.

## PinSage — the three engineering ideas

### 1. Random-walk-sampled neighbourhoods

Rather than aggregating over *all* neighbours of a node (impossible on a 2 B-node graph), PinSage samples neighbourhoods via **random walks with restart**. For a node `v`, run many short random walks starting at `v`; the aggregated visit counts of other nodes define `v`'s *importance-weighted* neighbourhood. Take the top-`T` most-visited neighbours as `N(v)` for the convolution.

Two effects:

- **Fixed neighbourhood size.** Every node has exactly `T` neighbours for aggregation, independent of degree. This is essential for batching on GPUs.
- **Importance weighting.** The aggregate is weighted by walk-visit probability — frequently-visited neighbours contribute more. This is the "anisotropic" analogue of GraphSAGE's uniform-sample baseline.

The random walks are a preprocessing step; at training time, the neighbourhood of each node is a cached sample.

### 2. MapReduce-style batched training on a producer-consumer pipeline

PinSage trains with:

- Producer: a MapReduce (Hadoop / Spark at Pinterest) pipeline that samples training examples — positive `(q, i)` pairs where user interacted with pin `i` on board `q` — and prefetches their random-walk neighbourhoods.
- Consumer: a GPU trainer that runs the convolution and loss on prefetched batches.

This separation is what makes the whole thing run on commodity hardware at web-scale. The graph itself never enters the GPU; only the sampled neighbourhoods do. The paper reports training on ~3 billion examples on a 32-GPU cluster.

### 3. Hard-negative curriculum

Positive pairs come from pin-board co-occurrence. Negatives are mined in three tiers:

- **Easy negatives.** Random pins — almost always from a different category.
- **Medium negatives.** Pins from items retrieved by the current model but not highly ranked.
- **Hard negatives.** Pins that the current model ranks *close* to the positive but are not the actual positive.

The curriculum anneals from mostly-easy to mostly-hard over training. This is the chapter-03 hard-negative recipe applied in the graph setting.

## PinSage's loss

Max-margin ranking loss:

```
L = max( 0, s(q, n) − s(q, i) + Δ )
```

where `q` is the query (the board / user context), `i` is the positive item, `n` is a negative, `s` is the dot-product of the GCN-encoded embeddings, and `Δ` is the margin. Softmax variants work too; the field has mostly converged to cross-entropy with sampled negatives (chapter 03), but PinSage's max-margin was the paper's choice.

## Serving PinSage

At serving time:

1. **Offline — produce the final pin embeddings.** Run the trained GCN over the full graph (with cached random-walk neighbourhoods) to emit one `d`-dim vector per pin.
2. **Build an ANN index.** FAISS `IndexIVFPQ` at Pinterest scale.
3. **Online — compute the query embedding.** The query is typically "find pins similar to this pin" (a related-pins surface) — so the query embedding is a pin's own embedding, looked up from the embedding store. For user-conditioned retrieval ("home feed"), the user embedding is aggregated from recent interacted pins.
4. **Online — ANN query.** Exactly the same shape as the two-tower from chapter 02.

Notice that from the *serving* perspective PinSage looks identical to the two-tower. The only difference is upstream: the item embeddings come from a GCN, not a two-tower MLP. Everything in chapters 04 and 05 about ANN indices and operation applies verbatim.

## A compact PyG example — the shape, not the scale

A PinSage-style demo on a small graph (MovieLens, Amazon Reviews) in PyTorch Geometric:

```python
import torch
from torch_geometric.nn import SAGEConv
from torch_geometric.data import HeteroData
from torch_geometric.loader import LinkNeighborLoader

# Build a HeteroData graph:
data = HeteroData()
data["user"].x = user_features        # [num_users, d_u]
data["item"].x = item_features        # [num_items, d_i]
data["user", "interacts", "item"].edge_index = edge_index   # [2, num_edges]

# Two-layer GraphSAGE encoder on the item side (bidirectional for aggregation):
class ItemGNN(torch.nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hid_dim)
        self.conv2 = SAGEConv((-1, -1), out_dim)

    def forward(self, x_dict, edge_index_dict):
        x = self.conv1(x_dict, edge_index_dict).relu()
        x = self.conv2(x, edge_index_dict)
        return torch.nn.functional.normalize(x, dim=-1)

# Neighbor sampler (the random-walk analogue in the small-scale demo):
loader = LinkNeighborLoader(
    data,
    num_neighbors=[25, 10],                              # 2-hop fan-out budget
    neg_sampling_ratio=1.0,                               # 1:1 pos:neg
    edge_label_index=(("user", "interacts", "item"),
                      data["user", "interacts", "item"].edge_index),
    batch_size=512,
    shuffle=True,
)
```

Training loop: encode positive and negative pairs, max-margin loss, step. The *shape* of a production PinSage is this plus (a) sampling via random walks, not `NeighborLoader`; (b) mini-batch prefetching on a MapReduce pipeline; (c) much deeper feature engineering on the item-side `x`. Exercise 05 is this demo on a small open dataset.

## When a graph retriever beats a two-tower

The answer the paper gives, repeated across follow-up work (Eksombatchai et al., *Pixie: A System for Recommending 3+ Billion Items to 200+ Million Users in Real-Time*, WWW 2018; Shi et al., *MGCN: Multi-Granular Semantic Mining for Graph-Based Retrieval*, generic graph retrieval literature), is: **when the item-level features are weak and the graph structure is rich**.

Concretely:

### Favourable to graph retrieval

- **Items with sparse / absent side information.** On Pinterest, many pins are visual-only with minimal text; the image embedding is strong but one-dimensional; the *graph* carries the semantic context. A two-tower with the same image embedding alone misses the "what people save alongside this" signal.
- **Dense neighbourhood structure.** Items that are co-engaged in characteristic patterns — recipe ingredients, playlist cliques, product bundles — benefit from message-passing because the co-engagement is informative.
- **Multi-partite graphs with shared side info.** When boards / playlists / collections exist as intermediate nodes, GCNs let their aggregated taste signal flow to member items. Two-towers would need explicit features engineered for this.
- **Long-tail items that share neighbours with popular items.** A new item with few interactions but a few interactions from highly-engaged users can inherit meaningful structure through the graph. A two-tower needs enough direct interactions on the item itself to train the embedding.

### Favourable to two-tower

- **Items with strong individual features** (text descriptions, taxonomy, structured attributes). A two-tower's item-tower can extract these directly. The graph contribution is marginal.
- **Fast catalog turnover.** The graph is a materialised artefact; adding new nodes requires re-sampling walks and (in some variants) re-training. A two-tower only needs to run the new item through its tower. On a surface with hourly new items, two-tower freshness is simpler.
- **Lower operational budget.** A graph retriever requires the graph infra, the walk sampler, the training pipeline, and the ANN serving. That is substantially more infrastructure than a two-tower.
- **When embeddings must be produced from side info only.** For cold-start — zero-interaction items — only the item-tower side has any signal. GCNs reduce to it anyway on zero-degree nodes.

### The composition answer

The most common production answer in 2026 is: **run both**. A two-tower is cheap enough that even a weak two-tower is worth including in the fan-in. A graph retriever is operated as a specialised retriever for the regimes it dominates (neighbourhood-heavy categories, side-info-poor items). Chapter 07's hybrid fan-in composes them along with the lexical retriever.

## LightGCN, SGC, and the "is-the-non-linearity-necessary" debate

He, Deng, Wang, Li, Zhang, Wang, *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*, SIGIR 2020, argues that for recommendation-style GCNs the non-linearity and feature transform in each layer are unnecessary — the useful signal is the graph propagation itself. LightGCN removes the non-linearity, stacks only neighbourhood-average operations, and reports competitive-or-better results than NGCF on MovieLens-style benchmarks.

This has become a widely-cited design-choice in the literature. Two caveats a level-40 engineer should know:

- Dacrema, Ferrari Dalla Negra, Jannach & Cremonesi, *A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research*, ACM TOIS 2021, finds that many deep-recsys baselines (including some GCN variants) are frequently beaten by tuned shallow models. Reproduce before adopting.
- LightGCN's benchmark setting is small-scale academic datasets. At Pinterest-scale, the production variants retain feature-transform layers because the side-info is important enough to warrant it.

Use LightGCN as a *small-scale* baseline in exercise 05; use PinSage-style feature-transform GCNs at web scale.

## Operational burden — be honest about it

A graph retriever demands:

- **A materialised graph.** Nodes, edges, edge weights, node features — stored in a graph-friendly format (DGL / PyG on top of Parquet, or a dedicated graph database like TigerGraph / Nebula / Neptune).
- **A walk sampler.** A preprocessing job that emits sampled neighbourhoods per training-node — large (petabyte-class for web-scale) but recomputable from the graph.
- **A GPU training cluster.** PinSage is reported on ~32 GPUs; smaller scales fit on a handful. Multi-GPU distributed training via DGL-DistGraph or PyG.
- **An embedding materialisation job.** Analogous to the two-tower's item-tower materialisation, but operating over sampled neighbourhoods rather than independent items.
- **An ANN serving fleet.** Identical to chapter 05's.

That is roughly 2–3× the engineering investment of a two-tower retriever. Many surfaces do not justify the cost. **Start with a two-tower; add a graph retriever only after measuring the regime where the two-tower's recall is bounded by the signal it can't see.**

## What the chapter has not covered

- **GraphSAGE's full training recipe** beyond the sampled-neighbourhood core. See the paper.
- **Streaming / inductive graph updates.** Adding nodes/edges incrementally to a trained GCN is a harder operational problem than the two-tower equivalent.
- **Heterogeneous GCNs** (HGT, HAN, HeCo) that handle multi-type nodes richly. Pinterest's own successors to PinSage (e.g., *Graph-Based Retrieval for Recommendations*, Pinterest Engineering posts) extend in this direction.
- **Graph-attention retrievers.** Veličković et al. GAT replaces mean-aggregation with attention; in retrieval this is the direction recent industry blog posts describe.

Each of those is a direction to go *after* a vanilla two-tower + PinSage composition is operationalised.

## Summary

- A graph-based retriever encodes each item from its *neighbourhood* in the interaction graph via a GCN. PinSage (KDD 2018) is the canonical web-scale instance.
- The three engineering ideas: **random-walk-sampled neighbourhoods**, **MapReduce producer-consumer training**, **hard-negative curriculum**.
- Serving is identical to a two-tower's: offline embeddings materialised; online ANN query; the chapter 05 lifecycle applies verbatim.
- A graph retriever beats a two-tower when **item features are weak and graph structure is rich** — side-info-poor items, dense neighbourhood signal, multi-partite graphs with side information, long-tail items near popular items. A two-tower beats a graph retriever when **item features are strong and the catalog turns over fast**.
- The production answer is usually **composition** — run both, fan in through chapter 07's hybrid layer.
- LightGCN simplifies the recipe for academic benchmarks; retain feature-transform layers at web scale.
- Operational burden is 2–3× a two-tower's. Measure the gap before investing.

Exercise 05 is a PinSage-flavoured demo on a small dataset. Chapter 07 composes the output into the hybrid lexical + dense stack.
