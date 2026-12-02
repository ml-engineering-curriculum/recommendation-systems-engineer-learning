# Bayesian Personalized Ranking and Pairwise Learning

## Motivation

Chapter 03's implicit ALS treats the problem as weighted regression against the preference matrix — fit $P_u \cdot Q_i$ to 1 for interactions, to 0 for non-interactions, weighted by confidence. Rendle, Freudenthaler, Gantner & Schmidt-Thieme pointed out in **Bayesian Personalized Ranking from Implicit Feedback** (UAI 2009) that this is not what you care about: a recsys is scored by **ranking** quality, not by how close $\hat r_{ui}$ is to any number. What matters is that an item the user interacted with ranks *above* an item they did not.

**BPR** is the direct expression of that objective. It trains on *ordered pairs* — for every (user, interacted item, non-interacted item) triple, push the score of the positive above the score of the negative. The loss has no regression target. It is the ancestor of every pairwise-ranking method a recsys engineer will meet downstream — LambdaRank (mod-107), triplet-margin losses in two-tower retrieval (mod-104), and most contrastive-learning objectives applied to recommendation.

This chapter covers the BPR objective, the SGD training procedure, the sampling choices that matter, and the practical note that in most benchmarks BPR and implicit ALS are within a hair of each other — which is itself a Dacrema-Cremonesi-Jannach moment.

## Core concept: the pairwise objective

For user $u$, let $I_u^+$ be the items $u$ has interacted with and $I_u^- = I \setminus I_u^+$ be the rest. BPR assumes that for every $i \in I_u^+$ and $j \in I_u^-$, user $u$ prefers $i$ over $j$:

$$
i >_u j \quad \text{for all } (u, i, j) \text{ with } i \in I_u^+, j \in I_u^-.
$$

Note that this is an **assumption**, not a measurement. Users have not told you they prefer $i$ over $j$ — they simply have not interacted with $j$, which under the implicit-feedback ambiguity could mean they never saw $j$. BPR adopts this assumption anyway as the training heuristic; chapter 07 (counterfactual eval, mod-107) and chapter 08 (sampled metrics) revisit the consequences.

Given the preference triples, BPR maximises the posterior of the parameters under a Gaussian prior:

$$
\mathcal L_{\text{BPR}} = \sum_{(u, i, j)} \ln \sigma(\hat x_{uij}) - \lambda \|\Theta\|^2
$$

where $\hat x_{uij} = \hat r_{ui} - \hat r_{uj}$ is the score difference and $\Theta$ are the model parameters.

Three important properties:

- **Generic scorer.** BPR does not fix the model — $\hat r_{ui}$ can be MF ($P_u \cdot Q_i$), a Factorization Machine (chapter 05), or any deep model. The loss is a wrapper around any score.
- **Monotone in the gap.** The sigmoid of the score difference is a smooth approximation of the 0/1 "positive ranked above negative" indicator. Items whose score gap is already large contribute small gradient; items close to the decision boundary dominate the update.
- **No regression target.** Unlike ALS, there is no "0 for non-interacted" target that the model must fit to. BPR cares only about the *order*. This is why pairwise ranking methods often generalise better to long-tail items than regression-style MF.

## The gradient (BPR-MF variant)

For the MF scorer $\hat r_{ui} = P_u \cdot Q_i$, the per-triple gradient is:

$$
\frac{\partial \mathcal L}{\partial P_u} = (1 - \sigma(\hat x_{uij})) \cdot (Q_i - Q_j) - \lambda P_u
$$

$$
\frac{\partial \mathcal L}{\partial Q_i} = (1 - \sigma(\hat x_{uij})) \cdot P_u - \lambda Q_i
$$

$$
\frac{\partial \mathcal L}{\partial Q_j} = -(1 - \sigma(\hat x_{uij})) \cdot P_u - \lambda Q_j
$$

One SGD step touches three vectors: the user, the positive item, the negative item. This is both the strength (very fast per-step) and the operational quirk (total convergence depends heavily on the negative-sampling distribution).

## Sampling the negatives

The algorithm iterates **triples** $(u, i, j)$, not matrix entries. How you draw $j$ is the single most impactful implementation choice after the scorer.

### Uniform random negative sampling

The textbook default: for each training step, pick a positive $(u, i)$ uniformly from the interaction log, then pick $j$ uniformly from $I \setminus I_u^+$.

- Simple, reproducible, no bias toward popular items on the negative side.
- Weakness: most uniform negatives are long-tail items the user would never have seen anyway, so they are already ranked below $i$ and produce near-zero gradient. Convergence is slow because most triples teach the model nothing.

### Popularity-weighted negative sampling

Draw $j$ with probability proportional to $|U_j|^\beta$ (number of users that interacted with $j$, to some power $\beta \in [0, 1]$).

- Addresses the "all-negatives-are-long-tail" weakness by biasing toward popular items the user *could* plausibly have engaged with but did not.
- Introduces its own bias: the model learns to down-rank popular items, which can hurt popular-content recall. Tune $\beta$.

### Dynamic / hard-negative mining

Score a small candidate batch of negatives with the current model and keep the ones that score closest to the positive. Used in two-tower retrieval (mod-104) and in Rendle & Freudenthaler's follow-up *Improving Pairwise Learning for Item Recommendation from Implicit Feedback* (WSDM 2014).

- Dramatically improves sample efficiency because every triple contributes gradient.
- Expensive because it requires an inference step per training step.

## Training in practice

### `implicit.bpr.BayesianPersonalizedRanking`

The simplest production-style BPR trainer. Source: <https://github.com/benfred/implicit>.

```python
from implicit.bpr import BayesianPersonalizedRanking
from scipy.sparse import csr_matrix

model = BayesianPersonalizedRanking(factors=128, learning_rate=0.01, regularization=0.01, iterations=100)
model.fit(interactions_sparse)

user_factors = model.user_factors   # shape (|U|+1, k+1); last column is user bias
item_factors = model.item_factors   # shape (|I|+1, k+1); last column is item bias
```

- Samples one random negative per positive per step.
- GPU-optional via `use_gpu=True`.

### Cornac `BPR`

Cornac's `BPR` sits inside the comparative-benchmark harness alongside WMF, MF, PMF, NCF, FM — which is where BPR lives most comfortably in teaching, because its wins and losses are most visible against ALS and MF on the same split.

### Spark MLlib

Spark MLlib does **not** ship a canonical BPR implementation. For Spark-scale pairwise ranking, the open-source route is either (a) hand-written on top of `pyspark.ml` or (b) stepping up to a GPU training framework (TorchRec, Merlin) with a BPR-style loss head.

### PyTorch reference implementation

For a from-scratch reference you can inspect:

```python
import torch
from torch import nn

class BPRMF(nn.Module):
    def __init__(self, num_users, num_items, k):
        super().__init__()
        self.P = nn.Embedding(num_users, k)
        self.Q = nn.Embedding(num_items, k)
        nn.init.normal_(self.P.weight, std=0.01)
        nn.init.normal_(self.Q.weight, std=0.01)

    def forward(self, u, i, j):
        pu = self.P(u)
        qi = self.Q(i)
        qj = self.Q(j)
        return (pu * (qi - qj)).sum(dim=-1)   # score difference x_{uij}

def bpr_loss(x_uij, reg, params):
    bce = -torch.log(torch.sigmoid(x_uij) + 1e-10).mean()
    l2 = sum(p.pow(2).sum() for p in params) * reg
    return bce + l2
```

This is the one-screen implementation every exercise that implements BPR from scratch builds from.

## Hyperparameters

Four knobs govern BPR quality:

1. **Learning rate.** Classical value is 0.01 for Adam; 0.05 for SGD. Too high diverges; too low never converges in a reasonable number of steps.
2. **Regularisation $\lambda$ (or per-side).** 0.0001 / 0.001 / 0.01. BPR is typically **less** regularised than regression-MF because there is no 0-target that encourages collapse.
3. **Latent factors $k$.** Same 32 / 64 / 128 / 256 sweep as every other MF; past 256 you overfit.
4. **Number of training triples (epochs × batches per epoch).** BPR converges slowly under uniform sampling; count epochs in *passes over the positive set*, not steps. 100–300 epochs is typical on MovieLens.

A fifth, often-ignored knob: **the number of negatives per positive**. Classical BPR is one negative per positive. Multiple negatives per positive (as in SRRS / negative-sharing variants) can be a cheap quality win with hard-negative mining.

## BPR vs implicit ALS

In almost every published benchmark where both are tuned, BPR and implicit ALS land within a few percent of each other on Recall@k / NDCG@k. The reasons:

- Both learn dot-product scorers over the same (user, item) IDs — the hypothesis class is identical.
- ALS's confidence term and BPR's negative sampling both encode the implicit-feedback ambiguity, just in different places (the loss weighting vs the sample distribution).
- The actual ranking quality is dominated by the data, the preprocessing, and the evaluation protocol — not by which of the two losses you chose.

Dacrema-Cremonesi-Jannach (chapter 06) showed this cleanly: many published deep-model results fail to beat a tuned BPR-MF or ALS baseline on MovieLens. The right mental model is "BPR and implicit ALS are both strong classical baselines. If a new deep model does not reliably beat both, under the same split, with each tuned by the same effort, it has not been shown to work."

## Where BPR shows up downstream

- **Two-tower retrieval (mod-104).** The in-batch sampled softmax used in Yi et al. 2019 is a soft generalisation of the BPR objective — positive vs many implicit negatives (the other items in the batch). BPR is the simplest member of this family.
- **Learning to rank (mod-107).** LambdaRank, RankNet, and listwise losses are all generalisations of pairwise ranking. BPR is where the family starts.
- **Contrastive learning for recommendation.** SimCLR-style, InfoNCE-style, and triplet-margin losses all share the "pull positives, push negatives" shape.
- **Diffusion / autoregressive generative recsys (mod-109).** Even recent generative models frequently include a pairwise-ranking auxiliary head on top of their next-item prediction.

## Common pitfalls

- **Testing a BPR-trained model with RMSE.** BPR optimises nothing that maps to RMSE. Use Recall@k / NDCG@k / MAP@k.
- **Not holding out time-ordered splits.** Uniform random train/test splits on implicit data leak future interactions into the training set when the data is temporally structured. Chapter 08 and mod-107 cover temporal splits.
- **Treating "unsampled negative" and "true negative" as equivalent.** BPR's training assumption that $i >_u j$ for every non-interacted $j$ is wrong for items the user never saw. Hard-negative mining partially fixes this; off-policy evaluation (mod-107) is the fuller story.

## Summary

- BPR (Rendle et al., UAI 2009) trains on ordered triples $(u, i^+, j^-)$ and maximises $\sum \ln \sigma(\hat r_{ui^+} - \hat r_{uj^-}) - \lambda \|\Theta\|^2$. The loss is scorer-agnostic — MF, FM, deep, all plug in.
- Negative sampling choice (uniform / popularity-weighted / hard-mined) dominates convergence quality.
- `implicit.bpr.BayesianPersonalizedRanking` is the fast single-machine trainer; Cornac `BPR` sits in the benchmarking harness; Spark has no native BPR.
- In practice BPR and implicit ALS land within a few percent of each other on tuned benchmarks. If you cannot beat both with a new deep model, you cannot claim to have improved on the classical baseline.
- BPR is the ancestor of in-batch sampled softmax, listwise LTR, and contrastive learning — most of the pairwise machinery that shows up later in the track.
- Exercise 03 walks through a from-scratch BPR training loop with uniform and popularity-weighted negative sampling. Chapter 05 generalises the scorer under the loss to Factorization Machines.
