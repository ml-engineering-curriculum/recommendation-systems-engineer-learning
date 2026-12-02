# mod-102-recsys-classical-foundations: Classical Recsys Foundations — CF, Matrix Factorization, FM, BPR, NCF, and Hybrid Baselines

**Estimated effort:** 14 hours

This module is the classical-recsys foundation on which every subsequent module in the track rests. It takes the reader from neighborhood collaborative filtering through matrix factorization, implicit-feedback ALS, BPR pairwise ranking, Factorization Machines, Neural CF, and hybrid CF + content models — ending with a disciplined benchmarking harness and the reproducibility critiques that keep a level-40 engineer honest.

Chapter 09 names the boundaries to the adjacent tracks (`ml-engineer-learning` level 20 and `ai-data-engineer-learning` level 25) so that prerequisite material is not re-taught.

## Learning objectives

- Build neighborhood CF (item-KNN + user-KNN with cosine / Pearson / adjusted-cosine) baselines and explain the scale-vs-coverage trade-off that drives the move to latent-factor models.
- Train matrix factorization (SVD / FunkSVD / PMF / BPR / logistic MF / ALS) with explicit vs. implicit feedback shaping on MovieLens-25M, Amazon Reviews 2023, and Yelp — using Spark MLlib ALS, Benfred `implicit`, Surprise, Cornac, and LightFM as the canonical open libraries.
- Build Factorization Machines (Rendle 2010) and understand why FMs became the foundation of DeepFM / xDeepFM / DLRM feature-interaction layers.
- Build Neural CF (NCF: GMF + MLP) as the bridge from classical MF to deep ranking — and read the Dacrema-Cremonesi-Jannach reproducibility critique so the engineer knows which published 'improvements' are stable.
- Build a hybrid content + CF baseline with LightFM so cold-start can be reasoned about (bridges to mod-112).
- Benchmark the baselines with RecBole and Cornac using the Krichene-Rendle sampled-metrics critique in mind (mod-110 operationalises).
- Cite the boundary to `ml-engineer-learning` (level 20) on classical-ML / `sklearn` fundamentals that are not re-taught, and to `ai-data-engineer-learning` (peer, level 25) on the upstream data program.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [Neighborhood CF and the Scale-vs-Coverage Wall](01-neighborhood-cf-and-the-scale-wall.md) | Item-KNN (Amazon 2003) and user-KNN (GroupLens 1994). Cosine, Pearson, adjusted cosine, Jaccard. Why $O(\lvert I \rvert^2)$ precomputation drives the move to latent factors. |
| 02 | [Matrix Factorization and Explicit-Feedback Latent-Factor Models](02-matrix-factorization-and-explicit-feedback.md) | FunkSVD / PMF / biased MF / SVD++ / logistic MF. Surprise, Cornac, Spark MLlib ALS for explicit feedback. |
| 03 | [Implicit Feedback and Alternating Least Squares](03-implicit-feedback-and-als.md) | Hu-Koren-Volinsky implicit ALS, confidence $c_{ui} = 1 + \alpha r_{ui}$, Spark MLlib ALS and `implicit`. Ranking metrics, not RMSE. |
| 04 | [BPR and Pairwise Ranking](04-bpr-and-pairwise-ranking.md) | Rendle et al. 2009 pairwise loss. Negative-sampling strategies. BPR vs implicit ALS in practice. |
| 05 | [Factorization Machines and the Bridge to Deep Feature Interaction](05-factorization-machines-and-the-deep-bridge.md) | Rendle 2010 FM, the linear-time identity, Field-aware FMs, and how DeepFM / xDeepFM / DCN v2 / DLRM inherit the core. |
| 06 | [Neural CF and the Reproducibility Critique](06-neural-cf-and-the-reproducibility-critique.md) | NCF (GMF / MLP / NeuMF, He et al., WWW 2017). The Dacrema-Cremonesi-Jannach (RecSys 2019) and Rendle-Krichene-Zhang-Anderson (RecSys 2020) critiques. |
| 07 | [LightFM Hybrid Baselines and the Cold-Start Problem](07-lightfm-hybrid-and-cold-start.md) | Kula 2015 LightFM. Feature-embedding sums. WARP loss. Cold-item evaluation protocol. Bridges to mod-112. |
| 08 | [Benchmarking with RecBole and Cornac, and the Sampled-Metrics Critique](08-benchmarking-recbole-cornac-and-sampled-metrics.md) | RecBole (Zhao et al., CIKM 2021) and Cornac (Salah et al., JMLR 2020). Krichene-Rendle sampled-metrics critique (KDD 2020). The level-40 benchmarking discipline. |
| 09 | [Track Boundaries and Where Classical Baselines Fit in the Cascade](09-boundaries-and-where-classical-baselines-fit.md) | Prerequisites from `ml-engineer-learning` (L20) and `ai-data-engineer-learning` (L25). Where each classical model sits in the mod-101 cascade. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [Item-KNN and User-KNN From Scratch on MovieLens](exercises/exercise-01-item-knn-and-user-knn-from-scratch-on-movielens.md) | 2 h |
| 02 | [ALS Matrix Factorization With Implicit Feedback](exercises/exercise-02-als-matrix-factorization-with-implicit-feedback.md) | 2 h |
| 03 | [BPR Training and Pairwise Loss](exercises/exercise-03-bpr-training-and-pairwise-loss.md) | 2 h |
| 04 | [Factorization Machines with libFM or PyTorch](exercises/exercise-04-factorization-machines-with-libfm-or-pytorch.md) | 2 h |
| 05 | [Neural CF and the Dacrema Reproducibility Check](exercises/exercise-05-neural-cf-and-the-dacrema-reproducibility-check.md) | 2 h |
| 06 | [LightFM Hybrid CF + Content Baseline](exercises/exercise-06-lightfm-hybrid-cf-content-baseline.md) | 2 h |

## Structure

- `01-…md` … `09-…md`: lecture chapters.
- `exercises/`: per-exercise prompts. Solutions live in the paired `-solutions` repo.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: curated primary references.

## Prerequisites

- **`ml-engineer-learning` (level 20)** — PyTorch, `scikit-learn`, SciPy sparse matrices, SGD, regularisation, cross-validation. Chapter 09 names the exact boundary.
- **mod-101 of this track** — level-40 role framing and the canonical multi-stage cascade vocabulary.

## What comes next

- **mod-103 — Features, feature stores, and online/offline parity.** The content-feature palette from chapter 05 (FM) and chapter 07 (LightFM) is reused there at feature-store scale.
- **mod-104 — Candidate generation and ANN retrieval.** Two-tower retrieval is the direct descendant of implicit ALS (chapter 03), logistic MF (chapter 02), and NCF-GMF (chapter 06).
- **mod-105 — Deep ranking models and multi-task.** DLRM / DeepFM / xDeepFM / DCN v2 extend the FM pattern (chapter 05).
- **mod-107 — Learning to rank and counterfactual evaluation.** BPR (chapter 04) is the simplest member of the pairwise LTR family.
- **mod-110 — Evaluation and online experimentation.** Operationalises the benchmarking + reproducibility discipline introduced in chapter 08.
- **mod-112 — Fairness, diversity, responsible recsys.** Picks up cold-start exposure (chapter 07) and popularity bias (chapters 01, 04).
