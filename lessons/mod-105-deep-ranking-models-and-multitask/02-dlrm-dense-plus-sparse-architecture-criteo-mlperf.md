# DLRM — Dense-Plus-Sparse Architecture, Criteo, MLPerf

## Motivation

Chapter 01 named the pattern-template; this chapter builds the paper that named it. **DLRM** (Deep Learning Recommendation Model; Naumov et al., *Deep Learning Recommendation Model for Personalization and Recommendation Systems*, arXiv:1906.00091, 2019) is Meta's open-source reference implementation of the dense-plus-sparse ranker skeleton. It is the model that MLPerf's recommendation benchmark adopted, the model that TorchRec was built to scale, and the model that every ranker in chapters 03–08 is a variant of.

Three claims make this chapter's case for DLRM-first:

1. **Reference implementation.** DLRM is open source (`facebookresearch/dlrm`) with a training recipe published for Criteo-1TB and MLPerf-DLRM.
2. **Scale-out backbone.** TorchRec (`pytorch/torchrec`) and FBGEMM-GPU (`pytorch/FBGEMM`) are the production-grade sharded-embedding + fused-kernel stack built around DLRM-shaped models; they are also the production-grade stack around every ranker in this module.
3. **Pattern-template.** The dense-plus-sparse split is universal. Papers that followed — DeepFM, xDeepFM, DCN v2, MMoE, PLE, ESMM — all slot into the same five-block skeleton. Build DLRM once, specialise it everywhere.

This chapter walks the architecture formally, builds the model in PyTorch + TorchRec, pins the Criteo + MLPerf recipe, and names FBGEMM's role.

## The DLRM paper, in three sentences

Naumov et al. 2019 proposes a specific neural network for click-through-rate (CTR) and conversion-rate (CVR) prediction on tabular data with both dense (continuous) and sparse (categorical) features. The network passes dense features through a bottom MLP, looks up each categorical feature in its own embedding table, computes **pairwise dot products** between the resulting vectors as an explicit second-order interaction, and feeds the interaction output plus the dense vector into a top MLP that produces the logit. The scale-out contribution is as important as the architecture: embedding tables with up to billions of rows are **sharded** across nodes, with hybrid model-parallel + data-parallel execution.

## The architecture, formally

Let:

- `x_d ∈ R^{n_d}` be the dense feature vector (continuous features).
- `x_s = (s_1, s_2, …, s_K)` be the sparse feature indices, one per categorical feature.
- `W_k ∈ R^{|V_k| × d}` be the embedding table for feature `k`, where `|V_k|` is the vocabulary (unique id count) and `d` is the embedding dim (same for all tables by convention).

The network computes:

```
# 1. Bottom MLP over dense features
h_d = BottomMLP(x_d)                        # h_d ∈ R^d

# 2. Sparse embedding lookups
e_k = W_k[s_k]  for k = 1 … K               # e_k ∈ R^d, one per sparse feature

# 3. Pairwise dot-product interaction
Z = stack([h_d, e_1, e_2, …, e_K])          # Z ∈ R^{(K+1) × d}
I = Z Z^T                                   # I ∈ R^{(K+1) × (K+1)} — pairwise dot products
i = upper_triangle(I, offset=1)             # i ∈ R^{(K+1)(K)/2} — unique pairs only

# 4. Concatenate with dense vector
r = concat(h_d, i)

# 5. Top MLP → logit
ŷ = sigmoid(TopMLP(r))
```

Three design decisions distinguish this from a generic MLP ranker:

- **Pairwise dot-product interaction.** The interaction layer is *parameter-free* — it's just `Z Z^T`. The intent is to explicitly model second-order feature interactions without burning parameters on them; the MLPs on either side can then focus on nonlinear transformations rather than discovering second-order crosses.
- **Dense features bypass the interaction.** `h_d` is concatenated into the top MLP's input alongside the interaction vector, not only into the pairwise product. The MLP sees the raw dense representation and the pair-interaction output together.
- **Upper triangle only.** The pairwise matrix is symmetric (`Z Z^T`), so DLRM only takes the upper-triangular entries excluding the diagonal. The diagonal (`||z_i||²`) is dropped because the model would have access to the per-feature magnitude trivially; the symmetric lower triangle is a duplicate.

### What DLRM *doesn't* model

- **Higher-order interactions.** Pairwise dot-product is strictly second order. If the signal lives in `(user_id, category, device, time_of_day)` four-way interactions, DLRM has to learn them in the top MLP — slower and less sample-efficient than an architecture with explicit higher-order primitives. Chapter 05 (DCN v2) and chapter 04 (xDeepFM) are the direct responses to this.
- **Feature-specific weighting of pairs.** All feature pairs contribute equally to the interaction vector. If some pairs matter much more than others, DLRM has to learn to down-weight them inside the top MLP. Attention-based interaction layers (AutoInt, Song et al., CIKM 2019) are the well-known response; they are not in DLRM but are worth knowing exist.

Despite those limitations, DLRM is a strong baseline because the explicit pairwise interaction gives it a sample-efficiency edge over a plain MLP on sparse tabular data, and its *shape* maps cleanly onto the embedding-table scale-out that is the bottleneck in production.

## Loss, calibration, metrics

The standard DLRM training loss is **binary cross-entropy** on the single CTR target:

```
L(ŷ, y) = -[ y log ŷ + (1 - y) log (1 - ŷ) ]
```

Averaged over the mini-batch. For multi-task DLRM variants (chapter 06), each task has its own BCE head and the final loss is a weighted sum.

The standard evaluation metric for CTR models is **AUC** (area under the ROC curve) on a held-out set. DLRM's paper and the MLPerf benchmark both report AUC. On Criteo-1TB, state-of-the-art AUC is 0.80 – 0.81 for well-tuned DLRM variants; a reference DLRM hits ~0.803 in MLPerf's rules. Deltas worth noticing are in the third decimal place — this is why the ablations in chapters 03–05 report four-decimal AUC.

A second metric that matters at production: **log-loss** (equivalently, `mean BCE`). AUC measures ordering; log-loss measures calibration. A model with AUC 0.803 and log-loss 0.120 is better-calibrated than one with AUC 0.803 and log-loss 0.125 even though they order identically — the second will mis-predict `p(click)` in absolute terms, which breaks downstream weighted-combination logic.

## The Criteo-1TB and MLPerf benchmarks

### Criteo-1TB

The dataset: 24 days of click logs from Criteo (an ad-tech company), roughly 4 billion impressions, 26 categorical features and 13 dense features per impression, released for research in 2013. The full dataset is ~1 TB uncompressed; a smaller Criteo-Kaggle variant (~11 GB, 7 days) is the standard subset for research-scale work.

- **Features.** 13 dense features (purpose-anonymised, log-transformed in the standard DLRM pipeline) + 26 sparse features. The sparse features' vocabularies run from ~10³ to ~10⁸ unique ids; the biggest ones (likely `user_id`-like features) are the reason you need embedding-table sharding.
- **Target.** Binary click.
- **Splits.** The MLPerf and Naumov et al. 2019 recipe uses the first ~22 days for training, the next ~1 day for validation, the last ~1 day for test (a time-respecting split, not random).
- **Preprocessing.** Dense features: `log(x + 1)` clipped. Sparse features: id hashing to a fixed vocab size (`2^16` or `2^20` per feature in the reference) OR exact-vocab ids with pre-computed frequency tables. The hash-based pipeline is simpler; the exact-vocab pipeline is a stand-in for the collisionless production variant chapter 10 covers.

### MLPerf recommendation benchmark

MLPerf (ML Commons' benchmark suite) adopted DLRM as its recommendation benchmark in MLPerf Training v0.5 (2019). Two generations:

- **MLPerf DLRM-v1** (2019 – 2021). The original DLRM over Criteo-1TB; the throughput target is "reach AUC 0.8025 as fast as possible". Reference implementations in PyTorch and TensorFlow; the NVIDIA-submitted entry runs on multi-GPU + HugeCTR.
- **MLPerf DLRM-dcnv2** (2022 – present). Replaces the pairwise dot-product interaction with a DCN v2 cross-network (chapter 05) over the same Criteo-1TB data; the throughput target is "reach AUC 0.80275 as fast as possible". This change tracks the industry's move toward explicit high-order interactions. The benchmark-of-record now uses this variant.

For a level-40 engineer, MLPerf matters for two reasons: it fixes a training recipe you can diff against (hyperparameters, learning-rate schedule, seed discipline), and it is the benchmark NVIDIA, Google, and Intel optimise their recsys stacks against — the numbers a vendor cites in a datasheet are MLPerf-DLRM numbers unless they say otherwise.

## The reference stack: PyTorch, TorchRec, FBGEMM-GPU

The DLRM implementation lives at `facebookresearch/dlrm` (the original 2019 reference) and has since been subsumed by TorchRec — `pytorch/torchrec` — which is the production scale-out library for DLRM-shaped models. TorchRec is the subject of chapter 09; here we build a minimal single-GPU DLRM in PyTorch to show the shape.

### Minimal PyTorch DLRM

```python
import torch
import torch.nn as nn


def mlp(sizes, activation=nn.ReLU, final_activation=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        is_last = i == len(sizes) - 2
        if not is_last:
            layers.append(activation())
        elif final_activation is not None:
            layers.append(final_activation())
    return nn.Sequential(*layers)


class DLRM(nn.Module):
    def __init__(
        self,
        dense_in,                 # e.g. 13 for Criteo
        bottom_mlp_sizes,         # e.g. [13, 512, 256, 128]
        sparse_vocab_sizes,       # list of |V_k| for each sparse feature
        emb_dim,                  # d, e.g. 128 — must equal bottom_mlp_sizes[-1]
        top_mlp_sizes,            # e.g. [..., 1024, 512, 256, 1] — see below for the input dim
    ):
        super().__init__()
        assert bottom_mlp_sizes[-1] == emb_dim, "bottom-MLP output must match embedding dim"
        self.bottom_mlp = mlp(bottom_mlp_sizes)
        self.embeddings = nn.ModuleList(
            [nn.EmbeddingBag(v, emb_dim, mode="sum") for v in sparse_vocab_sizes]
        )
        # Interaction output dim: all upper-triangular pairs of (K+1) vectors, excluding the diagonal.
        k_plus_1 = len(sparse_vocab_sizes) + 1
        interaction_dim = k_plus_1 * (k_plus_1 - 1) // 2
        # Top MLP input: dense vector || interaction output
        self.top_mlp = mlp([emb_dim + interaction_dim] + top_mlp_sizes[1:])

    def forward(self, dense, sparse_offsets, sparse_values):
        # dense: (B, dense_in)
        # sparse_offsets, sparse_values: per-feature EmbeddingBag inputs (B, ragged)
        h_d = self.bottom_mlp(dense)                                   # (B, d)
        embs = [
            emb(sparse_values[k], sparse_offsets[k])
            for k, emb in enumerate(self.embeddings)
        ]                                                              # list of (B, d)
        Z = torch.stack([h_d] + embs, dim=1)                           # (B, K+1, d)
        # Pairwise dot-product interaction, upper triangle only
        I = torch.bmm(Z, Z.transpose(1, 2))                            # (B, K+1, K+1)
        k_plus_1 = Z.size(1)
        tri_idx = torch.triu_indices(k_plus_1, k_plus_1, offset=1)     # pairs (i, j) with i < j
        interaction = I[:, tri_idx[0], tri_idx[1]]                     # (B, K+1 choose 2)
        r = torch.cat([h_d, interaction], dim=1)                       # (B, d + pairs)
        logit = self.top_mlp(r)                                        # (B, 1)
        return logit.squeeze(-1)
```

Two production-grade details worth marking:

- `EmbeddingBag` instead of `Embedding` because real-world sparse features are **variable-length** (a `user_recent_clicks` feature has a different number of ids per user). `EmbeddingBag(mode="sum")` reads the ragged list of ids for one example and sums their embedding vectors into one `d`-dim vector. The DLRM paper uses sum pooling; mean pooling is the other standard option.
- The interaction layer uses `torch.bmm` on the stacked matrix, not a Python loop over pairs. This is the single hottest line in the whole model at training time, and benefits enormously from FBGEMM's fused-interaction kernel.

### TorchRec in one page

TorchRec extends the PyTorch DLRM with:

- **Sharded embedding tables.** `EmbeddingBagCollection` with a `ShardingPlan` that distributes rows across GPUs.
- **Communication primitives.** `all_to_all` to gather the sparse lookups across ranks; `all_reduce` on the dense gradients.
- **Partially fused kernels** from FBGEMM-GPU for embedding bag + optimizer updates.
- **Planner.** `EmbeddingShardingPlanner` that picks the sharding strategy (table-wise, row-wise, column-wise) per table based on vocab size, dim, and the available HBM.

Chapter 09 builds the TorchRec DLRM recipe in detail. For now, the shape of the TorchRec API:

```python
from torchrec.models.dlrm import DLRM  # TorchRec's DLRM implementation
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection

eb_configs = [
    EmbeddingBagConfig(
        name=f"table_{k}",
        embedding_dim=128,
        num_embeddings=vocab_size,
        feature_names=[f"cat_{k}"],
    )
    for k, vocab_size in enumerate(sparse_vocab_sizes)
]
ebc = EmbeddingBagCollection(tables=eb_configs, device=torch.device("meta"))

model = DLRM(
    embedding_bag_collection=ebc,
    dense_in_features=13,
    dense_arch_layer_sizes=[512, 256, 128],
    over_arch_layer_sizes=[1024, 1024, 512, 256, 1],
)
```

The `device=torch.device("meta")` instantiation creates the tables as *meta tensors* — no memory is allocated until the sharder places them on specific GPUs. This is how TorchRec handles tables that are too large to fit on any single GPU.

### FBGEMM-GPU — what it buys

FBGEMM-GPU (`pytorch/FBGEMM`) is Meta's CUDA kernel library for embedding-table operations. For DLRM-shaped models it provides:

- **Fused embedding-bag lookup + pooling.** One CUDA kernel reads a ragged batch of ids, gathers the rows, and pools them (sum / mean / max). On modern GPUs this is memory-bound (embedding tables are huge); FBGEMM-GPU keeps the kernel as close to HBM-peak bandwidth as possible.
- **Fused embedding-bag + optimizer update (TBE).** Table-batched embedding (TBE) packs multiple embedding tables' lookups into one kernel launch, which is a 5–10× speedup on small-table workloads where kernel-launch overhead dominates.
- **Int8 / INT4 quantised lookups.** For serving, the embedding tables can be stored in INT8 or INT4 formats (one-sided rowwise quantisation) and the fused kernel dequantises on the fly. Chapter 10 revisits this.
- **Jagged tensor primitives.** Operations over ragged tensors (variable-length sparse features) that don't force padding to a dense rectangle.

Chapter 09 builds the TorchRec + FBGEMM stack end-to-end; chapter 10 extends it with the production-grade variants for collisionless tables.

## The DLRM training recipe (Criteo-1TB reference)

The hyperparameters pinned by the MLPerf DLRM-v1 reference and the Naumov et al. 2019 paper. A level-40 engineer should be able to reproduce these from memory — they are the baseline every ablation in chapters 03–05 diffs against.

| Hyperparameter | Value | Notes |
|---|---|---|
| Embedding dim `d` | 128 | Same for all 26 tables |
| Bottom MLP | `[13, 512, 256, 128]` | Final layer dim must equal `d` |
| Top MLP | `[*, 1024, 1024, 512, 256, 1]` | Input dim = `d + (K+1)(K)/2` |
| Optimizer | SGD | Plain SGD, not Adam — the original recipe |
| Learning rate | 24.0 (effective with LAMB adjustment in MLPerf) | Large because embedding lookups have very sparse gradient |
| LR warmup | 2.75 k steps linear | Start at ~0, ramp to full |
| LR decay | Polynomial, `poly_power = 2.0` | Decayed over most of training |
| Batch size | 2048 – 65536 | Larger batches with larger LR; Meta's internal DLRM uses batch sizes in the millions |
| Loss | BCE on single CTR target | |
| Precision | FP32 for embeddings, FP16/BF16 for MLPs | Mixed precision; embedding gradients are too sparse to benefit from FP16 |
| Target AUC | 0.8025 (MLPerf DLRM-v1) | On the 23-day Criteo-1TB test split |

Two subtleties behind the numbers:

- **Why SGD, not Adam?** Embedding tables receive gradient updates only on the rows corresponding to the current batch's ids. Adam's running-average state (`m`, `v`) would need to be sparse too — doubling the memory footprint of the biggest tables. Plain SGD avoids this. Variants like SparseAdam or EXP-Adagrad mitigate; FBGEMM-GPU supports rowwise Adagrad / RowWiseAdagrad with the running variance stored as one scalar per row.
- **Why batch sizes so large?** Embedding-bandwidth-bound training is limited by HBM throughput, not matmul. A larger batch amortises the fixed kernel-launch and all-to-all costs across more samples. This is why TorchRec recipes often report batch sizes of 32k – 1M, far larger than ImageNet-scale CV training.

## Common failure modes

A non-exhaustive list of production DLRM bugs, grouped by block:

- **Dense-feature scaling mismatch.** The bottom MLP's output `h_d` has to be on the same scale as the embedding outputs for the pairwise dot-product to be well-conditioned. A common bug: dense features are not log-normalised, the bottom MLP output grows large, and the interaction layer is dominated by `dense × dense` pairs. Fix: log-transform the dense features, plus/minus a per-feature scale factor.
- **Embedding-bag padding leak.** If `EmbeddingBag` is called with offsets that include padding (zero-id entries representing missing values), and the padding id is mapped to a learned embedding, the model will treat "missing" as a real signal and overfit to it. Fix: reserve id 0 for missing and either use `padding_idx=0` or make sure the zero row is excluded from gradient updates.
- **Mis-sized interaction output.** The top-MLP input dim depends on the number of sparse features. A dynamic feature-set change (adding a feature, removing one) will silently break the first linear layer of the top MLP. Fix: compute the interaction dim programmatically from the actual feature count, and assert in the model init.
- **Training-serving skew on hash buckets.** If the training pipeline uses `hash(id) % 2^20` for feature `k`, the serving pipeline must use the *exact same* hash function with the same modulus. Any discrepancy — different hash seed, different modulus per host, even a locale-dependent string hash — is the mod-103 chapter 07 incident waiting to happen.

## What this chapter has not covered

- **The scale-out details** — sharding plans, all-to-all, mixed-precision embedding gradients, TorchRec's planner. Chapter 09.
- **The collisionless-table alternative** to hashing, from ByteDance Monolith. Chapter 10.
- **The explicit-feature-interaction variants** that replace the pairwise dot-product. Chapters 03–05.
- **Multi-task extensions** of DLRM. Chapters 06–08.
- **Industry case studies** of DLRM-shaped rankers. Chapter 11.

## Summary

- DLRM (Naumov et al. 2019) is the reference deep-ranking model: dense → bottom MLP; sparse → embedding tables; pairwise dot-product interaction; top MLP → logit; BCE loss.
- The pairwise dot-product gives it a sample-efficiency edge over a plain MLP on tabular CTR data while costing zero parameters at the interaction layer.
- Criteo-1TB is the open-source benchmark; MLPerf DLRM-v1 and DLRM-dcnv2 are the industry-standard training targets. Target AUC 0.8025 (v1), 0.80275 (dcnv2).
- The production stack is PyTorch + TorchRec + FBGEMM-GPU. TorchRec shards the embedding tables; FBGEMM provides the fused embedding-bag + optimizer kernels.
- The training recipe is distinctive: SGD (not Adam) with very large batch sizes and a polynomial-decay LR schedule, mixed precision with FP32 embeddings and FP16/BF16 MLPs.
- Common failure modes are at the embedding boundary: dense/sparse scale mismatch, padding leak, dynamic feature-set drift, training-serving hash-bucket skew.

The rest of this module is specialisations of this skeleton. Chapter 03 is the direct ancestor (Wide & Deep); chapters 04 and 05 are the explicit-interaction variants; chapters 06–08 add multi-task; chapters 09–10 scale the sparse side.
