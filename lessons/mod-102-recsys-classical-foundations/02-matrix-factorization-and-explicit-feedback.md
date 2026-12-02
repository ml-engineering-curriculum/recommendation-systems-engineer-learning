# Matrix Factorization and Explicit-Feedback Latent-Factor Models

## Motivation

The scale-vs-coverage wall at the end of chapter 01 says the user–item matrix is too big and too sparse to work with directly. Matrix factorization (MF) is the answer every modern recsys inherits from: **compress the matrix into dense low-rank factors so prediction is a dot product**. The $|I|$ score computation per user collapses from "scan $|I_u|$ similar items with sparse weights" to "one matrix-vector product with a dense factor matrix."

The breakthrough that put MF on the production map was the Netflix Prize (2006–2009). Simon Funk's 2006 blog post "Netflix Update: Try This at Home" proposed the SGD-trained factorization that the eventual BellKor's Pragmatic Chaos solution built on. Koren, Bell & Volinsky's *Matrix Factorization Techniques for Recommender Systems* (IEEE Computer, 2009) is the citable survey; Koren, *Factorization Meets the Neighborhood* (KDD 2008) and *Collaborative Filtering with Temporal Dynamics* (KDD 2009) are the primary research papers. On explicit-feedback datasets (MovieLens, Yelp ratings, Amazon Reviews 2023 ratings), MF is still a credible baseline.

This chapter covers the explicit-feedback MF family — SVD (classical), FunkSVD, PMF, biased MF, and logistic MF. Implicit-feedback MF and ALS get chapter 03. BPR gets chapter 04.

## Core concept: the rank-k approximation

MF assumes the rating matrix is approximately low-rank:

$$
R \approx P Q^\top, \quad P \in \mathbb{R}^{|U| \times k}, \quad Q \in \mathbb{R}^{|I| \times k}
$$

- $P_u$ is the latent user vector (user embedding).
- $Q_i$ is the latent item vector (item embedding).
- The predicted rating is $\hat r_{ui} = P_u \cdot Q_i$.
- $k$ is the latent dimension, typically 16–512 for classical MF, 32–256 in production stacks.

The claim is that a $k \sim 100$ representation captures most of what matters for ranking in a 10⁴–10⁶-item catalog. Empirically on MovieLens and Netflix this is true up to a precision / recall plateau; past $k \sim 200$ you overfit the residual noise.

## Why "SVD" in recsys is not quite SVD

Classical linear algebra's singular-value decomposition is defined on a **fully observed** matrix. The user–item matrix is 99.9 %+ missing, so vanilla SVD does not apply — imputing zeros into the missing entries biases the solution toward predicting "no interaction" everywhere, which is wrong for explicit feedback (missing ≠ zero star rating).

The algorithms recsys calls "SVD" are matrix factorizations trained **only on observed entries**:

$$
\min_{P, Q} \sum_{(u, i) \in \text{observed}} (r_{ui} - P_u \cdot Q_i)^2 + \lambda (\|P\|_F^2 + \|Q\|_F^2)
$$

This is a non-convex optimisation (bilinear in $P, Q$). Two families of training procedures dominate.

### FunkSVD (SGD)

Simon Funk's original formulation trains with stochastic gradient descent, one observed rating at a time:

```python
# One SGD step for observation (u, i, r_ui)
err = r_ui - P[u] @ Q[i]
P[u] += lr * (err * Q[i] - reg * P[u])
Q[i] += lr * (err * P[u] - reg * Q[i])
```

- **Learning rate (`lr`)** typically starts at 0.005–0.01 with decay.
- **L2 regularisation (`reg`)** is critical; without it, the latent vectors grow unbounded on heavy users / popular items.
- **Order of updates** matters — Funk's original trained one latent dimension at a time ("greedy per-factor fitting"); modern implementations jointly train all dimensions and tune with early stopping on a validation split.

The reference Python library is Nicolas Hug's **Surprise** (`surprise.SVD`), which implements FunkSVD-with-biases out of the box. The implementation lives at <https://github.com/NicolasHug/Surprise>.

### Probabilistic Matrix Factorization (PMF, Salakhutdinov & Mnih, NeurIPS 2007)

PMF places a Gaussian prior on $P_u, Q_i$ and treats observed ratings as noisy Gaussian draws. The MAP estimate is identical to FunkSVD's L2-regularised objective — so PMF is often read as the "why does L2 make sense here" probabilistic story for FunkSVD rather than a different algorithm. Where it matters: PMF makes the uncertainty explicit, which Mnih & Salakhutdinov's follow-up *Bayesian Probabilistic Matrix Factorization using MCMC* (ICML 2008) then uses for active learning and better long-tail predictions.

## Biased matrix factorization — the Koren upgrade

User and item biases dominate the rating signal. Some users rate everything one star higher; some movies get a half-star bump from every rater. The biased-MF form (Koren 2008, 2009) absorbs these as explicit terms:

$$
\hat r_{ui} = \mu + b_u + b_i + P_u \cdot Q_i
$$

- $\mu$ is the global mean rating.
- $b_u, b_i$ are user / item biases (scalars).
- The latent dot product $P_u \cdot Q_i$ now captures only the residual interaction effect.

Training adds the biases to the same SGD / least-squares objective with their own regularisers. On MovieLens 10M, biased MF beats plain MF by a non-trivial RMSE margin without any change in latent dimension — the biases alone carry 20–30 % of the explainable variance. Every production MF baseline you will see adds these biases; omitting them is a tell that the baseline was not tuned.

Koren's *Factorization Meets the Neighborhood* (KDD 2008) and the SVD++ extension further add a "user implicit-feedback" term that sums over the items the user has rated regardless of value, which captures the information that *rating-at-all* is informative. SVD++ is what the BellKor team used in the final Netflix Prize solution.

## Logistic matrix factorization — when ratings are binary

For binary explicit signals (thumbs up / down, saved / not saved) the squared-error loss is wrong — you want a probability. **Logistic matrix factorization** (Johnson 2014, Spotify) replaces the dot product with a logistic:

$$
P(r_{ui} = 1) = \sigma(P_u \cdot Q_i + b_u + b_i)
$$

trained with binary cross-entropy. Johnson's paper, *Logistic Matrix Factorization for Implicit Feedback Data* (NIPS 2014 Workshop on Distributed ML and Matrix Computations), is the Spotify reference; the model is also one of the baselines in **benfred/implicit**'s `LogisticMatrixFactorization` class.

Logistic MF is also the bridge to Neural CF's GMF head (chapter 06) and to the two-tower dot-product retrieval model (mod-104): both share the "dense user and item embeddings, dot product, logistic loss" shape.

## Training in practice: Surprise, Cornac, Spark MLlib

Three open libraries cover the explicit-feedback MF space. Pick the one that matches your data size.

### Surprise — small single-machine datasets (≤ a few M ratings)

```python
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate

reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(df[["userId", "movieId", "rating"]], reader)

algo = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02, biased=True)
cross_validate(algo, data, measures=["RMSE", "MAE"], cv=5, verbose=True)
```

- `SVD` is FunkSVD-with-biases. `SVDpp` is SVD++ (Koren 2008). `NMF` is non-negative MF. All are strong classical baselines on MovieLens-sized data.
- Docs: <https://surpriselib.com/>.

### Cornac — explicit comparative benchmarking

Cornac (Salah, Truong, Lauw; JMLR 2020) is the comparative benchmarking framework the Preferred Networks and Lazada groups maintain for classical and deep recsys. Docs at <https://cornac.readthedocs.io>.

```python
import cornac
from cornac.eval_methods import RatioSplit
from cornac.models import MF, PMF, BPR, WMF, NCF

ratio_split = RatioSplit(data=rating_tuples, test_size=0.2, rating_threshold=4.0, seed=42)
models = [MF(k=50), PMF(k=50), WMF(k=50), BPR(k=50)]
cornac.Experiment(eval_method=ratio_split, models=models,
                  metrics=[cornac.metrics.RMSE(), cornac.metrics.NDCG(k=10)]).run()
```

Cornac is the first library that reads the **Krichene-Rendle sampled-metrics critique** (chapter 08) cleanly — it has an explicit `BaseMethod` / `RatioSplit` API that lets you run full-catalog evaluation without accidentally falling into the "sample 100 items for every user" trap.

### Spark MLlib ALS — explicit-feedback MF at the hundreds-of-millions scale

Spark's ALS (`pyspark.ml.recommendation.ALS`) is the scale-out implementation. It runs the alternating-least-squares variant (chapter 03 covers the ALS algorithm in depth; it works for explicit feedback too, with `implicitPrefs=false`):

```python
from pyspark.ml.recommendation import ALS

als = ALS(
    userCol="userId", itemCol="movieId", ratingCol="rating",
    rank=100, maxIter=15, regParam=0.05,
    implicitPrefs=False, nonnegative=False,
    coldStartStrategy="drop",
)
model = als.fit(train_df)
predictions = model.transform(test_df)
```

- `coldStartStrategy="drop"` is the correct choice for evaluation; `"nan"` propagates NaN for cold users / items at serve time and breaks downstream metric computation.
- Docs: <https://spark.apache.org/docs/latest/ml-collaborative-filtering.html>.

## Hyperparameters that matter

Four knobs dominate MF quality on explicit feedback:

1. **Latent dimension $k$.** Sweep 16 / 32 / 64 / 128 / 256. Watch for the plateau.
2. **Regularisation $\lambda$ (or per-side $\lambda_P, \lambda_Q, \lambda_{b_u}, \lambda_{b_i}$).** Grid over 0.005, 0.02, 0.05, 0.1. Under-regularised MF overfits heavy users; over-regularised MF collapses to popularity.
3. **Learning rate and decay (SGD variants).** Often the single biggest knob for stability; a constant 0.005 with early stopping is a reasonable default.
4. **Epochs.** With early stopping on a validation split the number is self-selecting; without it, 20–30 epochs is a reasonable default on MovieLens-25M.

Dacrema-Cremonesi-Jannach (chapter 06) is specifically about teams that reported deep-model gains on MovieLens using untuned MF baselines. Tune these four knobs first, or do not publish the comparison.

## Where latent factors sit in the cascade

Explicit-feedback MF is rarely the production ranker on modern consumer surfaces — the fine ranker is a deep multi-task model (mod-105). But **the user and item embedding tables that MF produces often *are* used in production**, in two places:

- **As retrieval.** A trained MF is a two-tower model in disguise: dense user and item embeddings, dot-product scoring. Serving the top-k items by user-vector × item-matrix is exactly what ANN retrieval does at scale (mod-104). Spotify's logistic MF in Johnson 2014 ships in this shape.
- **As features into a deep ranker.** The MF-learned embeddings are useful inputs to a deep fine ranker, either frozen or fine-tuned, especially when no explicit two-tower retrieval is yet in place. Pinterest's PinSage (mod-101, chapter 03) uses graph-learned embeddings this way.

The bridge is the same in both cases: MF gives you the dense embedding tables that the rest of the cascade can plug in.

## Summary

- Matrix factorization replaces $O(|I|^2)$ neighborhood similarity with a rank-$k$ dot product, which is the idea the two-tower retriever (mod-104) inherits.
- The "SVD" the recsys literature calls SVD is **FunkSVD / PMF / biased MF** trained on observed entries only, not the linear-algebra SVD of a fully observed matrix.
- Biases ($\mu, b_u, b_i$) and SVD++ (Koren 2008) are non-negotiable on explicit-feedback baselines — leaving them out is a tell that the baseline was not tuned.
- Logistic MF (Johnson 2014) is the binary-feedback form and the bridge to Neural CF and two-tower.
- Surprise covers single-machine MovieLens-sized data; Cornac is the clean comparative-benchmark framework; Spark MLlib ALS scales to hundreds of millions of ratings.
- Four hyperparameters — $k$, $\lambda$, learning rate, epochs — carry the quality signal. The Dacrema-Cremonesi-Jannach critique (chapter 06) is largely a story about untuned baselines.
- Chapter 03 picks up the thread for implicit feedback, where the meaning of "missing entry" changes and the loss surface changes with it.
