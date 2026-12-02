# Neighborhood Collaborative Filtering and the Scale-vs-Coverage Wall

## Motivation

Before latent-factor models, deep rankers, two-tower retrieval, or generative recommenders, there was one algorithm that shipped: **neighborhood collaborative filtering**. Amazon's 2003 paper *Item-to-Item Collaborative Filtering* (Linden, Smith & York, IEEE Internet Computing 2003) is the production reference — item-KNN powered Amazon's homepage and email recommendations at a time when the catalog and traffic already exceeded what user-KNN could serve. GroupLens's 1994 *An Open Architecture for Collaborative Filtering of Netnews* (Resnick et al., CSCW 1994) is the earlier academic reference for user-KNN.

A level-40 Recommendation Systems Engineer still needs these models cold. Three reasons:

1. **They are the canonical baseline.** Every serious benchmark in the Dacrema-Cremonesi-Jannach reproducibility study — and every RecBole / Cornac report — leads with item-KNN. If your new deep model does not beat item-KNN on the same evaluation, you have not shown progress.
2. **They shape your intuitions about similarity, sparsity, and popularity bias** in a way that transfers directly to two-tower retrieval and ANN serving in mod-104.
3. **They force you to feel the scale-vs-coverage wall that motivated matrix factorization**, which is the subject of chapter 02.

## Core concept: the user–item interaction matrix

All classical collaborative filtering starts from the same object — a sparse matrix $R \in \mathbb{R}^{|U| \times |I|}$ where rows are users, columns are items, and entries are feedback values.

- **Explicit feedback.** Entry $r_{ui}$ is a user-provided rating (MovieLens 1–5 stars, Yelp 1–5 stars, Amazon Reviews 2023 1–5 stars). Missing entries are genuinely missing: the user did not rate the item.
- **Implicit feedback.** Entry $r_{ui}$ is a derived signal of interaction (clicked, played ≥ 30 s, purchased, added to cart). Missing entries are *ambiguous*: the user may have never seen the item or may have seen it and ignored it. This ambiguity is the subject of chapter 03.

Sparsity is extreme. MovieLens-25M has ~25 M ratings across ~162 K movies and ~162 K users, which is a density of ~10⁻³. Amazon Reviews 2023 (Hou et al., 2024; released on HuggingFace) is denser in reviews but far sparser *per user × category*. Yelp is sparser still outside dense metro areas. Every algorithm in this module is one strategy for making predictions from a matrix that is 99.9 %+ empty.

## User-KNN: the GroupLens formulation

User-KNN predicts an unknown rating $\hat r_{ui}$ by averaging over the most similar users who *did* rate item $i$:

$$
\hat r_{ui} = \bar r_u + \frac{\sum_{v \in N_k(u) \cap U_i} \text{sim}(u, v) \cdot (r_{vi} - \bar r_v)}{\sum_{v \in N_k(u) \cap U_i} |\text{sim}(u, v)|}
$$

- $N_k(u)$ is the top-k most similar users to $u$.
- $U_i$ is the set of users who rated $i$.
- $\bar r_u$ is user $u$'s mean rating (centres out user-level bias — some users rate everything 4 stars, others everything 3 stars).
- $\text{sim}(u, v)$ is a user–user similarity metric (next section).

The intuition is Reddit-at-scale: *people who agreed with me in the past will agree with me in the future*. GroupLens shipped it on Usenet news in 1994.

## Item-KNN: the Amazon formulation

Item-KNN predicts $\hat r_{ui}$ by averaging over items similar to $i$ that $u$ has rated:

$$
\hat r_{ui} = \frac{\sum_{j \in N_k(i) \cap I_u} \text{sim}(i, j) \cdot r_{uj}}{\sum_{j \in N_k(i) \cap I_u} |\text{sim}(i, j)|}
$$

- $N_k(i)$ is the top-k most similar items to $i$.
- $I_u$ is the set of items $u$ has rated.

Linden-Smith-York's 2003 paper is the canonical reference: Amazon switched to item-KNN because the item-similarity table ($|I| \times |I|$) can be **precomputed offline** and served online with a table lookup, whereas user-KNN requires finding similar users at request time against a user population that is both larger than the catalog and changing faster.

That architectural difference — compute similarity once, serve many times — is the reason item-KNN was the industry default for a decade and is still a serious baseline at Amazon-sized catalogs.

## Similarity metrics

Four similarity metrics show up in every classical recsys toolkit. The algebra differs; the trade-offs differ more.

### Cosine similarity

$$
\text{sim}_{\text{cos}}(u, v) = \frac{\sum_{i \in I_u \cap I_v} r_{ui} \cdot r_{vi}}{\sqrt{\sum_{i \in I_u} r_{ui}^2} \sqrt{\sum_{i \in I_v} r_{vi}^2}}
$$

- Treats the rating vector as geometry. No centering.
- Dominant when $r_{ui} \in \{0, 1\}$ (implicit feedback): cosine on binary vectors is the Jaccard-like measure item-KNN libraries default to.
- Pitfall for explicit ratings: a user who rates everything 4 looks maximally similar to a user who rates everything 5, because the vectors are collinear.

### Pearson correlation

$$
\text{sim}_{\text{pearson}}(u, v) = \frac{\sum_{i \in I_u \cap I_v} (r_{ui} - \bar r_u)(r_{vi} - \bar r_v)}{\sqrt{\sum (r_{ui} - \bar r_u)^2} \sqrt{\sum (r_{vi} - \bar r_v)^2}}
$$

- Cosine after mean-centering each user. Fixes the "rates everything 4" pathology above.
- Correlations are only computed on co-rated items $I_u \cap I_v$. When overlap is small, Pearson is noisy — hence the significance-weighted variant (Herlocker et al., SIGIR 1999) that shrinks similarities toward zero for low-overlap pairs.

### Adjusted cosine (for item-KNN)

$$
\text{sim}_{\text{adj}}(i, j) = \frac{\sum_{u \in U_i \cap U_j} (r_{ui} - \bar r_u)(r_{uj} - \bar r_u)}{\sqrt{\sum (r_{ui} - \bar r_u)^2} \sqrt{\sum (r_{uj} - \bar r_u)^2}}
$$

- Subtracts **user** means (not item means) when computing **item–item** similarity. Sarwar et al., *Item-Based Collaborative Filtering Recommendation Algorithms* (WWW 2001) showed this beats plain cosine and plain Pearson on MovieLens for explicit ratings. It is the default for `Surprise`'s `KNNWithMeans` with item-based mode.

### Jaccard (for implicit feedback)

$$
\text{sim}_{\text{jac}}(i, j) = \frac{|U_i \cap U_j|}{|U_i \cup U_j|}
$$

- Set overlap of users who interacted with each of two items. The simplest baseline for implicit feedback; still competitive on short-session catalogs.

## A concrete item-KNN implementation on MovieLens

The scikit-learn + SciPy pipeline is small enough to read end-to-end. This is the shape every exercise in this module builds from.

```python
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

# ratings.csv from MovieLens-25M: userId, movieId, rating, timestamp
ratings = pd.read_csv("ratings.csv")
user_ids = ratings["userId"].astype("category")
item_ids = ratings["movieId"].astype("category")

R = csr_matrix(
    (ratings["rating"].values,
     (user_ids.cat.codes, item_ids.cat.codes)),
    shape=(user_ids.cat.categories.size, item_ids.cat.categories.size),
)

# Mean-centre by user for adjusted cosine.
user_means = np.asarray(R.sum(axis=1)).ravel() / np.asarray((R != 0).sum(axis=1)).ravel()
R_centered = R.copy().astype(np.float32)
R_centered.data -= user_means[R_centered.nonzero()[0]]

# Item–item similarity: normalize columns (items), then multiply.
R_norm = normalize(R_centered.tocsc(), axis=0)        # L2-normalize each item column
S = (R_norm.T @ R_norm).toarray()                      # dense |I|×|I| similarity; ~105 GB at |I|=162k
np.fill_diagonal(S, 0.0)                               # an item is not its own neighbour
```

The last line is the problem. $|I| = 1.6 \times 10^5$ gives a dense $|I|^2$ matrix of ~26 B float32 cells, which is already larger than a workstation's RAM. Catalog growth to $10^6$ makes this physically impossible.

This is where the scale wall lands.

## The scale-vs-coverage wall

Neighborhood CF has two scaling problems that drive the move to latent-factor models.

### Scale

- **Full item-similarity precomputation is $O(|I|^2 \cdot \bar d)$** where $\bar d$ is the average number of users per item. At $|I| = 10^6$, this is intractable without cutoffs.
- **Standard mitigations.** Shingle / minhash for Jaccard (Broder, *On the Resemblance and Containment of Documents*, 1997). Locality-sensitive hashing for cosine (Charikar, STOC 2002). Truncation to top-k neighbours per item. Sparse matrix tricks (keep only items with at least $n$ ratings).
- **Serving.** Even with the similarity matrix precomputed, request-time scoring is $O(|I_u| \cdot k)$ per request. At $|I_u| \gg 10^3$ for power users, the item-KNN serve-time cost becomes competitive with — and often worse than — a shallow neural ranker.

### Coverage

- **Cold-start items never enter the similarity table.** An item added in the last hour has zero interactions, so no user is similar to anyone through it, and no item is similar to it except through metadata.
- **Cold-start users have empty neighbourhoods.** No neighbours means no predictions. Sites that run item-KNN fall back to popularity / editorial / rules for cold starts (mod-112).
- **Long-tail coverage is poor.** Items with few interactions sit in mostly-noisy rows / columns and are de-facto invisible to item-KNN. This is where latent-factor models (chapter 02) and hybrid models (chapter 07) earn their keep.

Together, the two problems force an engineering choice at a certain catalog size: either invest heavily in neighborhood engineering (approximate similarity, sharded top-k tables, hybrid fallback) — which is still what very large catalogs do for their *lexical* retrieval path — or **compress the matrix into dense low-rank factors** and score by dot product. The latter is matrix factorization. Chapter 02 picks it up.

## Reading the baseline honestly

Two habits save you from embarrassing yourself with neighborhood baselines when you report results:

- **Report exactly which similarity, which k, which pre-filter (minimum interactions per item / user), and which train / test split.** Dacrema, Cremonesi, Jannach (RecSys 2019) show that many published 'improvements' over item-KNN disappear once the baseline is tuned on the same split. If you do not tune item-KNN, you cannot claim to have beaten it.
- **Report popularity baselines alongside.** TopPop (recommend the most-interacted item regardless of user) is sometimes competitive with item-KNN on sparse catalogs and very often competitive with poorly-tuned deep models. It takes five minutes to implement and prevents many wasted months. Chapter 08 and the Krichene-Rendle critique come back to this.

## Summary

- Neighborhood CF comes in two shapes — user-KNN (GroupLens, 1994) and item-KNN (Amazon, 2003) — and still anchors the baseline table of every serious recsys benchmark.
- The similarity metric matters: cosine, Pearson, adjusted cosine (Sarwar et al., WWW 2001), and Jaccard each fix a different pathology. Report which one and which k.
- Full item-similarity is $O(|I|^2)$, which hits a physical wall at $|I| \sim 10^5$–$10^6$ and forces the move to latent-factor methods. Approximate similarity, truncation, and hybrid fallback are the mitigations.
- Cold-start items and users are silently invisible to pure neighborhood CF. The hybrid models in chapter 07 and the fairness / cold-start discussion in mod-112 pick this thread up.
- The baseline must be tuned on the same evaluation protocol as the model you want to beat; otherwise you cannot claim to have beaten it. Exercise 01 is where you internalise this.
