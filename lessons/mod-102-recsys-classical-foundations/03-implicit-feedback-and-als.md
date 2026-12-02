# Implicit Feedback and Alternating Least Squares

## Motivation

Chapter 02 assumed every entry in $R$ was an explicit rating — a number the user typed. Most production stacks do not have that luxury. Clicks, plays, purchases, and dwell-time events are **implicit feedback**: the user either interacted or did not, and a missing entry could mean "did not like" or "never saw." The dominant classical algorithm for this setting is **Hu-Koren-Volinsky implicit ALS** (ICDM 2008, *Collaborative Filtering for Implicit Feedback Datasets*). Every modern implicit-feedback library — Spark MLlib ALS, Ben Frederickson's `implicit`, Cornac's WMF — traces back to that paper.

A level-40 engineer must know:

- Why missing entries in implicit feedback are *ambiguous* rather than zero, and how to encode that ambiguity into the loss.
- Why **alternating least squares** became the dominant trainer rather than SGD for implicit feedback.
- When Spark MLlib ALS vs `implicit` vs Cornac is the right tool at a given data size.
- The engineering knobs — confidence scaling, negative sampling vs full-matrix ALS, regularisation, factor count — that matter in practice.

## Core concept: implicit feedback is not zero

For implicit data, redefine the matrix:

- $p_{ui} = 1$ if user $u$ interacted with item $i$, else $0$. This is the **preference**.
- $c_{ui}$ is a **confidence** in that preference. Confidence is high when the signal is strong (many plays, a purchase, a completed watch) and low when it is weak (one click, one short play).

Hu-Koren-Volinsky's canonical confidence schedule is:

$$
c_{ui} = 1 + \alpha \cdot r_{ui}
$$

where $r_{ui}$ is a raw count (plays, purchases, view seconds, whatever makes sense for the surface) and $\alpha$ is a tunable hyperparameter (defaults around 10–40 in the original paper). The "+1" is critical: it gives *every* user–item pair, interacted or not, a non-zero weight in the loss. That is how the algorithm learns that *not interacting* is also information.

A log variant,

$$
c_{ui} = 1 + \alpha \log(1 + r_{ui} / \epsilon),
$$

is also common and is less sensitive to heavy-tailed counts (one user watching one show 500 times).

## The implicit-feedback loss

The full objective is a **weighted least-squares** over the entire user–item matrix:

$$
\min_{P, Q} \sum_{u, i} c_{ui} \cdot (p_{ui} - P_u \cdot Q_i)^2 + \lambda (\|P\|_F^2 + \|Q\|_F^2)
$$

Two things are different from chapter 02:

1. The sum is over **every** $(u, i)$, not just the observed ones. Missing entries contribute $c_{ui} \cdot p_{ui}^2 = 1 \cdot 0 = 0$ residual but a non-zero weight.
2. The weight $c_{ui}$ is not uniform — the many non-interactions each count for 1, and the interactions count for $1 + \alpha r_{ui}$.

With $|U| \sim 10^7$ and $|I| \sim 10^6$, the full matrix has $10^{13}$ entries. You cannot SGD over all of them.

## Why ALS, not SGD

Alternating least squares exploits the fact that if you **hold $Q$ fixed, the problem in $P$ decomposes into $|U|$ independent weighted linear regressions**, each of which has a closed-form solution.

For a given user $u$:

$$
P_u = (Q^\top C_u Q + \lambda I)^{-1} Q^\top C_u p_u
$$

where $C_u = \text{diag}(c_{u1}, c_{u2}, \ldots, c_{u|I|})$ and $p_u$ is $u$'s preference vector.

The naive form is $O(|I| \cdot k^2 + k^3)$ per user — still infeasible at $|I| \sim 10^6$. The Hu-Koren-Volinsky trick rewrites it using the fact that $C_u - I$ is non-zero only on items $u$ actually interacted with:

$$
Q^\top C_u Q = Q^\top Q + Q_{I_u}^\top (C_{I_u} - I) Q_{I_u}
$$

$Q^\top Q$ is $k \times k$ and computed **once** per ALS sweep (not per user). The user-specific correction $Q_{I_u}^\top (C_{I_u} - I) Q_{I_u}$ touches only $|I_u| \ll |I|$ items. Per-user cost is now $O(|I_u| \cdot k^2 + k^3)$ — tractable.

Symmetrically for items.

Each ALS iteration alternates: solve for all $P_u$ with $Q$ fixed, then solve for all $Q_i$ with $P$ fixed. Convergence is typically 10–30 sweeps.

Three consequences:

- **Embarrassingly parallel.** Each user's solve is independent of other users' solves. Spark MLlib ALS shards users and items across the cluster trivially.
- **No learning rate.** Unlike SGD, there is no hyperparameter drift from a bad step size. ALS is uniformly stable at the cost of per-iteration compute.
- **Large memory footprint.** The $k \times k$ Gram matrix and the dense factor matrices live in RAM. On a single machine, $|U| + |I| = 10^8$ with $k = 128$ is ~100 GB of float32. Spark pays that cost across the cluster; `implicit` keeps it on one machine and relies on the catalog being bounded.

## Three implementations: Spark MLlib, `implicit`, and Cornac

### Spark MLlib ALS

The Spark ALS implementation is *the* scale-out trainer in the open-source world. Meng et al., *MLlib: Machine Learning in Apache Spark* (JMLR 2016) is the citable reference. The key API:

```python
from pyspark.ml.recommendation import ALS

als = ALS(
    userCol="user_id", itemCol="item_id", ratingCol="count",
    implicitPrefs=True,
    rank=128,
    maxIter=15,
    regParam=0.05,
    alpha=40.0,
    coldStartStrategy="drop",
    seed=42,
)
model = als.fit(interactions_df)
user_recs = model.recommendForAllUsers(100)   # top-100 per user
```

- `implicitPrefs=True` switches the loss to the Hu-Koren-Volinsky form.
- `alpha` is the $\alpha$ in $c_{ui} = 1 + \alpha r_{ui}$. A common pitfall is leaving the explicit-feedback default and wondering why quality is bad.
- `recommendForAllUsers` runs top-k retrieval across every user × item combination in parallel; cap it with `.limit()` for exploratory work or it will spawn a very expensive job.
- Docs: <https://spark.apache.org/docs/latest/ml-collaborative-filtering.html>.

### `implicit` (Ben Frederickson)

For single-machine implicit-feedback training at MovieLens-25M scale, `implicit` is faster and simpler than Spark. It implements ALS, logistic MF, BPR (chapter 04), and item-KNN with the same API. Source: <https://github.com/benfred/implicit>.

```python
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

# interactions_sparse: csr_matrix of shape (|U|, |I|) with raw counts
model = AlternatingLeastSquares(factors=128, regularization=0.05, alpha=40.0, iterations=15)
model.fit(interactions_sparse)

user_factors = model.user_factors
item_factors = model.item_factors
recs = model.recommend(userid=0, user_items=interactions_sparse[0], N=100)
```

- `fit` takes the raw-count matrix; the library applies the $1 + \alpha r$ confidence transform internally.
- The library ships CUDA kernels; passing `use_gpu=True` (or using the `cuvs` extras) gives 10–100× speedups for large catalogs.
- The default `AlternatingLeastSquares` is a near-literal implementation of Hu-Koren-Volinsky. `LogisticMatrixFactorization` is the Spotify Johnson 2014 variant.

### Cornac

Cornac (chapter 02) wraps implicit-feedback MF under the name `WMF` (Weighted Matrix Factorization) and lets you benchmark it against BPR, NCF, and FM on the same split. This is the right environment for the Dacrema-Cremonesi-Jannach-style comparative study the module ends at.

## Hyperparameters that matter

For implicit ALS on a catalog you have never trained on before, the sweep order is:

1. **$\alpha$ (confidence multiplier).** The paper's default of 40 is often too high for sparse datasets and too low for dense ones. Try 1, 10, 40, 100. On MovieLens-25M treated as implicit (any rating ≥ 1 is a positive), $\alpha$ in the 10–40 range is typical.
2. **Latent factors $k$.** 32 / 64 / 128 / 256. Past ~256, overfitting on noisy long-tail items dominates.
3. **Regularisation $\lambda$.** 0.01 / 0.05 / 0.1 / 0.5. Note Spark's `regParam` scales with the number of observations per user / item (the "als-weighted-lambda-regularization" variant of Zhou et al. 2008); `implicit`'s `regularization` does not. Comparing results across libraries without accounting for this is a classic foot-gun.
4. **Iterations.** 10–30 ALS sweeps. Plot training loss per sweep and stop when the per-sweep delta falls below ~1 %.
5. **Preprocessing — minimum interactions per user / item.** Drop users with < 5 interactions and items with < 5 interactions, exactly once, before training. MovieLens-25M, Amazon Reviews 2023, and Yelp each have long tails where this filter changes offline NDCG by 5–20 %.

## Negative sampling vs full-matrix ALS

ALS as described sums over the full $|U| \times |I|$ grid. Two alternative training regimes show up in the implicit-feedback literature and are worth naming so you recognise them:

- **Sampled BCE / logistic MF with random negatives.** Instead of summing over all non-interactions, draw $k$ negative items uniformly per positive and train with binary cross-entropy. This is what two-tower neural retrieval (Yi et al., RecSys 2019, mod-104) generalises. It is faster per step but introduces **sampling bias** that the Yi et al. paper corrects for.
- **BPR (chapter 04).** A pairwise loss that only requires ordering positive > negative; no explicit negative weighting.

For classical implicit MF on bounded catalogs ($|I| \lesssim 10^7$), full-matrix ALS is usually the right choice. Past that, sampled losses dominate.

## Evaluating implicit-feedback models

Because missing entries are ambiguous, **rating-error metrics (RMSE, MAE) do not apply**. Implicit-feedback evaluation is **ranking-based**: for each user, hold out the last $k$ interactions, rank the full catalog (or a sampled subset — carefully! see chapter 08) by predicted score, and report:

- **Recall@k**: fraction of held-out items that appear in the top-k.
- **Precision@k**: fraction of top-k that are held-out.
- **NDCG@k**: discounted-cumulative-gain variant that rewards higher ranks.
- **MAP@k**: mean average precision.
- **MRR**: mean reciprocal rank of the first held-out item.

Choice of k, choice of hold-out protocol (leave-last-out vs leave-random-out vs time-based split), and *whether the evaluation ranks against the full catalog or a sampled subset* all swing the numbers substantially. Krichene & Rendle, *On Sampled Metrics for Item Recommendation* (KDD 2020 Best Paper), is the canonical read; chapter 08 gives the operational translation.

## Where implicit ALS sits in the cascade

- **As a retrieval model.** The output $P$ and $Q$ factor matrices are dense embedding tables. `model.recommend(userid, user_items, N)` is literally top-k retrieval. Serving at scale means putting $Q$ into FAISS / ScaNN / HNSW and scoring the user vector against the ANN index — the same shape mod-104 covers for two-tower neural retrieval. Implicit ALS was (and in many stacks still is) the first production retrieval model.
- **As a feature extractor.** The user and item embeddings are useful downstream inputs to fine rankers.
- **As a diagnosis tool.** Running implicit ALS against a new surface is a cheap way to see whether the data has any learnable signal at all. If ALS cannot beat popularity, no deep model will either — the problem is upstream (bad logging, wrong label definition, cold-start-dominated audience, mod-103).

## Common pitfalls

- **Forgetting the confidence term.** Running ALS on the raw count matrix *without* the $1 + \alpha r$ transform silently falls back to explicit-feedback MF and gives bad implicit-feedback rankings.
- **Not filtering the training set against the eval set.** A user's held-out items must be absent from the training matrix. Many "surprising" early results from MovieLens come from accidentally leaving ground truth in the training interactions.
- **Comparing Spark `regParam` to `implicit`'s `regularization` as if they were the same scale.** They are not — Spark applies Zhou's weighted-lambda normalisation; you must sweep each library's regulariser in its own grid.
- **Using RMSE on implicit data.** It does not measure what you care about. Use Recall@k, NDCG@k, MAP@k.
- **Ranking against a sampled candidate set and calling it full-catalog evaluation.** Chapter 08.

## Summary

- Implicit-feedback MF treats missing entries as ambiguous, weighting the loss by a confidence $c_{ui} = 1 + \alpha r_{ui}$ (Hu, Koren & Volinsky, ICDM 2008).
- Alternating least squares is the dominant trainer because each half of the alternation decomposes into $|U|$ or $|I|$ independent closed-form solves; no learning rate; embarrassingly parallel.
- Spark MLlib ALS scales to hundreds of millions of interactions; Ben Frederickson's `implicit` is the fast single-machine choice (GPU-optional); Cornac `WMF` is the benchmarking slot.
- Four hyperparameters matter: $\alpha$, $k$, $\lambda$, and iterations. Regularisation scales differ across libraries — do not compare apples to oranges.
- Evaluation is ranking-based (Recall, NDCG, MAP, MRR). RMSE does not apply. The Krichene-Rendle sampled-metrics critique governs how you report. Exercise 02 is where you internalise all of this.
- Chapter 04 introduces BPR — the pairwise ranking loss that drops the $|U| \times |I|$ full-matrix cost by learning from ordered pairs instead.
