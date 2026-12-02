# Neural Collaborative Filtering and the Reproducibility Critique

## Motivation

Neural Collaborative Filtering (He, Liao, Zhang, Nie, Hu, Chua, *Neural Collaborative Filtering*, WWW 2017) is the paper that is most commonly cited as the moment classical MF handed off to deep ranking for pure user-ID × item-ID collaborative filtering. The architecture — one tower for element-wise products of embeddings (GMF), one tower for a user-and-item MLP, a fusion head — is not more expressive than FM, and in many benchmarks it is not better than well-tuned MF or BPR. But it is the paper that taught the recsys community to **think of the user–item score as a learnable neural function**, and every two-tower retrieval model, every DLRM-style ranker, and every contrastive recommender since inherits that framing.

The second reason to read NCF is as the setup for the **Dacrema-Cremonesi-Jannach critique** — *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches* (Dacrema, Cremonesi & Jannach, RecSys 2019 Best Paper) — which showed that on controlled splits, most published deep recsys models (including several NCF variants) fail to beat properly-tuned neighborhood and MF baselines. For a level-40 engineer, that critique is a **guard rail** against adopting the next published paper without verifying.

This chapter covers NCF's architecture, its training, the reproducibility critique, and the operational implications for building classical-baseline comparisons that are actually fair.

## Core concept: NCF's three heads

NCF proposes three related architectures that share the same input.

Given user $u$ and item $i$, embed them into $k$-dimensional vectors $p_u, q_i$. Then:

### GMF — Generalised Matrix Factorization

$$
\hat y_{\text{GMF}}(u, i) = \sigma\left( h^\top (p_u \odot q_i) \right)
$$

- Element-wise product followed by a linear projection $h \in \mathbb{R}^k$ and a sigmoid.
- Reduces to plain MF when $h = \mathbf{1}$ and the sigmoid is replaced by the identity.

### MLP — Multi-Layer Perceptron over concatenation

$$
\hat y_{\text{MLP}}(u, i) = \sigma(\text{MLP}([p_u; q_i]))
$$

- Concatenate the two embeddings, push them through a stack of fully connected layers with ReLU, finish with a sigmoid.
- Expressive enough in principle to approximate any user–item interaction function.

### NeuMF — fusion

$$
\hat y_{\text{NeuMF}}(u, i) = \sigma\left( h^\top \big[ p_u^{\text{GMF}} \odot q_i^{\text{GMF}} ; \text{MLP}([p_u^{\text{MLP}}; q_i^{\text{MLP}}]) \big] \right)
$$

- Keeps **separate** embeddings for the GMF and MLP sides (not shared), concatenates the two branch outputs, and projects to a single scalar.
- The paper recommends pretraining the GMF and MLP branches separately, then initialising NeuMF with their embeddings and fine-tuning.

All three are trained with **binary cross-entropy against implicit feedback** (1 = interaction, 0 = sampled negative). Default negative sampling is uniform random, 4 negatives per positive.

## A reference PyTorch implementation

```python
import torch
from torch import nn

class NCF(nn.Module):
    def __init__(self, num_users, num_items, k_gmf=16, k_mlp=16, mlp_layers=(64, 32, 16)):
        super().__init__()
        self.P_gmf = nn.Embedding(num_users, k_gmf)
        self.Q_gmf = nn.Embedding(num_items, k_gmf)
        self.P_mlp = nn.Embedding(num_users, k_mlp)
        self.Q_mlp = nn.Embedding(num_items, k_mlp)

        mlp = []
        in_dim = 2 * k_mlp
        for out_dim in mlp_layers:
            mlp += [nn.Linear(in_dim, out_dim), nn.ReLU()]
            in_dim = out_dim
        self.mlp = nn.Sequential(*mlp)
        self.head = nn.Linear(k_gmf + mlp_layers[-1], 1)

    def forward(self, u, i):
        gmf = self.P_gmf(u) * self.Q_gmf(i)
        mlp = self.mlp(torch.cat([self.P_mlp(u), self.Q_mlp(i)], dim=-1))
        return torch.sigmoid(self.head(torch.cat([gmf, mlp], dim=-1))).squeeze(-1)
```

Training is standard binary cross-entropy with BCE loss on (positive, negative) pairs. Cornac's `NCF` implements the same architecture inside its benchmark harness.

## Where NCF sits on the classical → deep spectrum

- **GMF** is almost identical to logistic MF (chapter 02). The only new piece is the learnable linear head $h$.
- **MLP** is the simplest "throw a deep net at the user and item embeddings" model and the direct ancestor of the two-tower + cross architectures.
- **NeuMF** is the first canonical "deep recsys" model to combine a dot-product-style path with an MLP-style path — the same structural idea that later shows up in Wide & Deep, DeepFM, DCN v2, and the two-tower-plus-ranker split in mod-104 and mod-105.

Reading NCF is how you turn the "there's a bunch of deep recsys models" blob into the structural pattern "there's always a dot-product-style interaction path and a deep nonlinear path, and the ranker is some way of combining them."

## The Dacrema-Cremonesi-Jannach reproducibility critique

Dacrema, Cremonesi & Jannach, *Are We Really Making Much Progress?* (RecSys 2019, Best Paper), examined 18 top-tier deep-recsys papers published 2015–2018 and attempted to reproduce their claimed improvements on the same datasets with the same splits. The headline findings:

- **Only 7 of 18 papers** could be reproduced at all — code, data, and splits were often missing or inconsistent.
- **For the 7 reproducible papers, 6 were beaten by at least one well-tuned classical baseline** — item-KNN, user-KNN, popularity-based scoring, SLIM (Ning & Karypis, ICDM 2011), or Matrix Factorization.
- **NCF specifically** was examined and showed no consistent improvement over item-KNN once the baseline was tuned per dataset.
- The authors released a reproducibility framework now continued as **RecBole** (Zhao et al., CIKM 2021) which is the environment chapter 08 picks up.

Three root causes they identified:

1. **Untuned baselines.** Classical baselines reported with fixed, non-tuned hyperparameters while the deep model is tuned extensively. The right thing is to tune both with equal budget.
2. **Different splits or evaluation protocols.** Leave-one-out vs leave-random-out vs time-based vs random 80/20 give very different numbers, and papers often do not state which they used.
3. **Sampled negatives at eval time.** The Krichene-Rendle critique (chapter 08). Evaluating NDCG@k by sampling 100 random negatives per user grossly overstates ranking quality vs full-catalog evaluation.

The follow-up by Rendle, Krichene, Zhang, Anderson, *Neural Collaborative Filtering vs. Matrix Factorization Revisited* (RecSys 2020), isolated NCF specifically: a well-tuned dot-product MF model matches or beats NeuMF on MovieLens and Pinterest datasets under identical evaluation. The paper does *not* say NCF is wrong; it says the interaction function matters less than the training procedure, the data, and the evaluation protocol.

## Operational implications for a level-40 engineer

The reproducibility critique is not a reason to refuse to adopt deep models. It is a reason to adopt them **with discipline**. Four habits:

### 1. Tune baselines with the same budget as the proposed model

If the deep model gets a 100-trial Bayesian hyperparameter sweep, the MF, BPR, and item-KNN baselines get the same 100-trial sweep. Report both sweeps.

### 2. Fix the split and protocol before training anything

- Pick leave-last-out, leave-random-out, or time-based split. Document it.
- Pick a candidate-set definition (full catalog, catalog minus history, specific candidate pool). Document it.
- **Full-catalog evaluation** is the default; any sampled-metric number is a budget-driven approximation whose bias must be reported (chapter 08).
- Fix the metrics: Recall@10, NDCG@10, MAP@10, MRR. Resist the urge to switch metrics after seeing the numbers.

### 3. Report at least three classical baselines per experiment

- Popularity (TopPop). Takes five minutes to implement. Many "improvements" are below TopPop.
- Item-KNN. Tune similarity, k, and the user-mean subtraction.
- MF (biased) or implicit ALS. Tune factors, regularisation, confidence.

Many published "wins" vanish against a single tuned classical baseline. Three tuned baselines make the comparison stable.

### 4. Publish code, data splits, and hyperparameter values

The correct unit of a recsys experiment is a **repo**: dataset version, preprocessing script, split files (actual lists of held-out IDs), hyperparameter configs, trained artefacts, and the eval script. Without this, your result is unreproducible and therefore not convincing to a staff engineer evaluating whether to ship it.

## Where NCF shows up downstream

- **Two-tower retrieval (mod-104).** Replace the classification head with a dot product, train with sampled softmax, and NCF becomes the two-tower retriever.
- **Deep fine ranking (mod-105).** DLRM / DCN v2 / DeepFM extend the NCF idea to the full feature palette (FMs, chapter 05) with multiple MLP layers.
- **Reproducibility as a design constraint.** Every build-vs-adopt decision at level 40 should start with "is this model reproduced on the datasets I care about by someone not the original authors?" The Dacrema-Cremonesi-Jannach / RecBole / Rendle-Krichene line is the reason that question has a published answer for most popular models.

## Common pitfalls

- **Using NCF with shared embeddings between GMF and MLP branches.** The original paper is specific: GMF and MLP use **separate** embedding tables, and NeuMF concatenates both. Many open-source implementations silently share them, which is not the paper's model.
- **Leaving default hyperparameters.** The NCF paper reports $k = 16$ embedding dim and a $64 \to 32 \to 16$ MLP; most datasets want more capacity. Tune.
- **Ignoring the pretraining step.** The NCF paper pretrains GMF and MLP separately, then initialises NeuMF with the pretrained embeddings. Skipping this costs a few points of NDCG.
- **Reporting only HR@10 and NDCG@10 with 99 sampled negatives.** The exact protocol the Krichene-Rendle critique targets. Full-catalog evaluation changes the ordering of models.

## Summary

- Neural CF (He et al., WWW 2017) is three architectures — GMF, MLP, NeuMF — trained on binary cross-entropy with random negative sampling. It is the first model widely read as "deep collaborative filtering."
- Structurally, NCF introduced the two-path idea (dot-product-like path + MLP path) that every subsequent deep recsys ranker inherits.
- The Dacrema-Cremonesi-Jannach reproducibility study (RecSys 2019 Best Paper) showed that most published deep-recsys gains vanish under well-tuned classical baselines, equal hyperparameter budgets, consistent splits, and full-catalog evaluation. Rendle et al. (RecSys 2020) confirmed the specific case against NCF vs tuned MF.
- The operational response for a level-40 engineer is discipline: tune baselines with equal budget, fix the split and protocol first, publish three baselines per experiment, ship a reproducible repo with every result. The RecBole framework (chapter 08) is the tooling.
- NCF's descendants — two-tower retrieval (mod-104), DeepFM / DCN v2 / DLRM (mod-105), contrastive and sequential recommenders (mod-106) — all inherit the user-and-item-embedding-into-a-learnable-score pattern. Reading NCF is how you make that lineage legible.
- Exercise 05 implements NCF and runs the reproducibility check: three classical baselines, equal tuning budget, fixed split, full-catalog evaluation.
