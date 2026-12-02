# Sampled Metrics and the Krichene-Rendle Critique

## Motivation

Between roughly 2016 and 2019, the neural recommender-systems literature produced a steady stream of papers reporting large improvements on HR@10 and NDCG@10 on MovieLens, Pinterest, and Amazon product-review benchmarks. Several of these papers were presented at RecSys, CIKM, SIGIR, and WWW. A level-40 engineer joining a team in 2020 and attempting to adopt those "improvements" into a production surface would discover something uncomfortable: the gains did not replicate, and the re-implemented baselines (ItemKNN, pure SVD, well-tuned BPR) often matched or beat the published neural results.

Walid Krichene and Steffen Rendle's **"On Sampled Metrics for Item Recommendation"** (KDD 2020, Best Paper) is the paper that explained why: those benchmarks were using a **sampled evaluation protocol** — for each held-out positive item, score it against a small random sample of 100 negatives and report HR@10 and NDCG@10 of the positive within that sample of 101 — rather than ranking against the full item catalogue. The authors proved mathematically and demonstrated empirically that *the sampled metric is not a consistent estimator of the full metric* — it does not even preserve the relative order of models. A model that beats a baseline on sampled HR@10 can easily lose on the full HR@10, and vice versa.

The practical implication for the level-40 engineer:

- **Any paper or internal report that evaluates on sampled negatives should be treated as unverified** until the metric is recomputed on the full catalogue or the sampled-metric correction (chapter section below) is applied.
- The team's own evaluation harness must evaluate on the full catalogue by default, and must call sampled-eval "sampled-eval", not HR@10 or NDCG@10.
- The reproducibility discipline in chapter 03 (Dacrema-Cremonesi-Jannach) is the answer to "how do we never ship this failure into our organisation again".

## What sampled metrics are, exactly

In the implicit-feedback top-K setting, the canonical full-catalogue evaluation protocol is:

1. For each held-out `(user, positive_item)` pair, rank **every item in the catalogue** by the model score for that user.
2. Compute HR@K / NDCG@K / MRR of the positive within the full ranked list.
3. Average over users.

With a catalogue of `|I| = 1 M` items, this is `|U_test| × |I|` scoring operations per evaluation — which, for a transformer or two-tower retrieval model, can take hours. The **sampled protocol** attempts to cut this cost:

1. For each held-out `(user, positive_item)` pair, sample `n − 1` negatives uniformly from the catalogue (standard `n = 100`, so 99 negatives). Combine with the positive to get a list of `n` candidates.
2. Rank the `n` candidates by model score.
3. Compute HR@K / NDCG@K / MRR of the positive *within this n-list*.
4. Average over users.

The cost drops from `O(|U_test| × |I|)` to `O(|U_test| × n)`. For `|I| = 1 M, n = 100`, this is a `10 000×` speedup. In 2016 this was tempting; in 2020 Krichene-Rendle showed what the shortcut actually cost.

## Why it is wrong — the rank-inconsistency theorem

### Intuition

Consider two models. Model A is very good at distinguishing the true positive from the 99-most-similar items in the catalogue. Model B is good at the same job on average, but struggles with those particular 99-most-similar items. On the full catalogue, Model A ranks the positive in the top 10 more often than Model B (higher HR@10). But in the **sampled** protocol, where the 99 negatives are uniformly random, Model A's near-neighbour strength is wasted — the 99 random negatives are almost never the hard ones. Model B, which is better at the easier job of distinguishing the positive from random negatives, now outperforms Model A on sampled HR@10.

This is not a hypothetical. The paper shows the effect on multiple real datasets with multiple real models (MF, NeuMF, VAE-CF, popularity, random). Model rankings under sampled HR@10 systematically differ from model rankings under full HR@10; in several cases even the direction of difference flips.

### The formal result

Krichene & Rendle prove that for any monotone top-K metric `M` and any two policies `π_A`, `π_B`:

```
E_{sample}[ M_sampled(π_A) ] − E_{sample}[ M_sampled(π_B) ]
  is NOT a monotone function of
M_full(π_A) − M_full(π_B)
```

in general. Expectation is taken over the sampling of negatives. Concretely: the expected sampled-metric difference can have the opposite sign from the full-metric difference. The sampled metric is biased — but worse than that, the bias depends on properties of the model (how its score distribution interacts with the catalogue) in a way that makes cross-model comparisons unsafe.

The paper also quantifies the effect: on standard benchmarks (MovieLens-1M, Pinterest), the Pearson correlation between sampled and full HR@10 across a bank of models is as low as `0.3 – 0.5`. In other words, sampled HR@10 is roughly a `0.3 – 0.5` correlation proxy for full HR@10 — barely above noise.

## The fingerprints of sampled-metric drift

A level-40 engineer should be able to recognise sampled-metric drift from a glance at a paper or internal report. The fingerprints:

- **HR@10 or NDCG@10 values that are suspiciously high.** On MovieLens-1M with full-catalogue evaluation, HR@10 for a well-tuned model is around `0.15 – 0.25`. On MovieLens-1M with `n = 100` sampled evaluation, HR@10 for the same model is often `0.5 – 0.8`. If a paper reports HR@10 of `0.65` on an item-recommendation task and does not disclose evaluation negatives, assume sampled.
- **Explicit "we sample N negatives" sentences in the paper.** Often buried in the evaluation section. Search for "negative sampl" and "N−1 negatives".
- **Protocol references to NeuMF (He et al. WWW 2017).** NeuMF introduced the specific "1 positive + 99 negatives" protocol that propagated through the subsequent literature.
- **Comparison tables where multiple models fall in a narrow range (e.g., 0.62 – 0.68)** on a dataset where full-catalogue HR@10 would span `0.10 – 0.25`. Compression into the top of `[0, 1]` is a sampled-metric sign.
- **Code that scores only against a fixed pre-computed negative set during evaluation.** The negative set is typically a `test_negatives.txt` file with 99 random items per test row.

## Correcting sampled metrics — what Krichene-Rendle recommend

The paper does not just diagnose; it proposes two corrections. Neither restores the sampled metric to full-catalogue parity, but they reduce the bias enough to make sampled evaluation partially usable.

### Correction A — the Bernoulli correction

Given the sampled rank `r_sampled ∈ {1, ..., n}` and the sample size `n` and catalogue size `|I|`, estimate the full catalogue rank by:

```
r̂_full  =  ((r_sampled − 1) / (n − 1)) · (|I| − 1) + 1
```

This linearly scales the sampled rank into the full rank's range. Then compute HR@K, NDCG@K, MRR on `r̂_full`. The intuition is "if the positive was at rank `r_sampled` out of `n`, we estimate it would be at the same relative position in the full catalogue". Simple, scale-invariant, better than naive sampled.

### Correction B — the unbiased estimator

The paper's preferred estimator is a bias-corrected weighted version. For a metric `M(r)` where `r` is the item's rank:

```
M̂_full  =  Σ_{r' = 1..|I|}  M(r') · P̂(r_full = r' | r_sampled, n, |I|)
```

where `P̂(r_full = r' | ...)` is the posterior over the full rank given the sampled rank, assuming the `n − 1` negatives are a uniform-random sample without replacement. For HR@K specifically, this reduces to a closed-form expression the paper gives as Equation (10). The estimator is unbiased in expectation; variance is higher than naive sampled but much lower than the model-ranking error induced by the biased sampled metric.

### When the correction is enough

The corrections make sampled metrics acceptable for **within-model progress tracking** (e.g., "is my model's HR@10 going up across training epochs?") and for **rough model-family comparisons**. They are **not** enough for publishable claims or launch-gate decisions. For those, the slate's rule is: **evaluate on the full catalogue**. Modern retrieval libraries (ScaNN, Faiss, inverted indices) make full-catalogue scoring tractable on catalogues up to `10⁷ – 10⁸` items; the "sampled is the only affordable option" argument is largely gone post-2020.

## The reading itself — what to extract

The Krichene-Rendle paper is short (10 pages) and worth reading end-to-end. The level-40 engineer should be able to state:

- **The theorem** (Section 2 / 3): sampled metrics are not consistent estimators of full metrics, and model rankings are not preserved.
- **Table 1 of the paper**: on MovieLens-1M across six models, the sampled-NDCG@10 ranking disagrees with full-NDCG@10 ranking at multiple pairwise comparisons.
- **Figure 1**: the per-model scatter of sampled vs. full HR@10 with weak Pearson correlation.
- **Equations (8) – (10)**: the bias-corrected estimator.

The paper has been cited thousands of times since publication; it is by far the most influential offline-evaluation methodology paper in recent recommender history. A level-40 engineer who cannot cite it by title and year should treat that as a gap to close before claiming "I know how to evaluate recsys".

## Historical fallout — what this changed

Three downstream consequences of Krichene-Rendle:

### Re-evaluation of neural-recsys claims

The Dacrema-Cremonesi-Jannach *"Are We Really Making Much Progress?"* (RecSys 2019 Best Paper, chapter 03) had already identified that many neural recsys models fail to beat well-tuned classical baselines. Krichene-Rendle provided a mechanistic explanation for part of the gap: the "improvements" were partially artefacts of the sampled evaluation protocol that neural and classical baselines happened to interact with differently. After both papers, the consensus in the community shifted — a 2019 paper's "+15 % HR@10 vs. ItemKNN" is now routinely assumed to be an artefact until re-evaluated on full-catalogue.

### Benchmark protocol standardisation

RecBole (chapter 04) and other reproducibility-focused frameworks adopted full-catalogue evaluation as the default. Sampled evaluation is still supported but is now gated behind an explicit flag and warning. Papers submitted to RecSys, SIGIR, and WWW are increasingly expected to either evaluate on full-catalogue or justify sampled with bias correction.

### Internal-launch-gate standards

Teams that read Krichene-Rendle in 2020 – 2021 updated their internal launch gates to require full-catalogue evaluation of candidate rankers. The mod-107 chapter 10 gate's "check 1 — training-time health" line about "validation NDCG@K vs. production" implicitly assumes full-catalogue NDCG; a team that passed its gate with sampled NDCG was passing a different, biased gate.

## Pitfalls specific to this chapter

- **Confusing sampled evaluation with sampled training.** In-batch negatives (mod-104, mod-105) are a training-time construct that is well-understood and unbiased for the training loss. Sampled evaluation is a different construct — sampling at test time with a tiny `n` — and the bias comes from `n`'s smallness. A model can train with 10 000 in-batch negatives and still be mis-evaluated on `n = 100` sampled evaluation.
- **Negative-sampling popularity bias.** If the eval negatives are not uniform but are drawn from the training-negative-sampling distribution (popularity-weighted, etc.), the bias is even stronger — the sampled metric becomes a mixture of model quality and popularity fit. If the team uses popularity-weighted negatives for training, the eval-time negatives should either be uniform-random or the full catalogue; never the training negatives themselves.
- **"Full catalogue" with filters.** Some teams define "full-catalogue" to mean "all items currently in the serving index", which itself excludes cold items, content-policy-removed items, etc. This is a reasonable product-aligned eval but should be documented in the slate — it is not literally all items the model could score, it is the serving-eligible subset.
- **Over-correction.** Applying the Bernoulli or unbiased correction and then reporting the corrected number as "full HR@10" is wrong. Report it as "corrected sampled HR@10" with the sample size and correction type. A reader has to be able to tell corrected from true full.

## Exercise preview

Exercise 02 of this module is the hands-on replication: on MovieLens-1M (small enough that full-catalogue is feasible on a laptop in minutes), train three models (popularity, BPR, a simple two-tower), evaluate each with (a) sampled HR@10 at `n = 100`, (b) bias-corrected sampled HR@10, and (c) full-catalogue HR@10. Report the pairwise model rankings under each protocol. The expected result replicates the paper's finding: rankings disagree.

## Summary

- Sampled evaluation (one positive + ~99 random negatives) was the dominant evaluation protocol in the 2016 – 2019 neural-recsys literature. It is a biased estimator of the true full-catalogue metric and *does not preserve model rankings*.
- Krichene & Rendle (KDD 2020 Best Paper) proved this and proposed two bias corrections. The corrections reduce bias but do not restore the metric to full parity.
- The engineering default is **full-catalogue evaluation**. Modern retrieval libraries make this tractable up to `10⁷ – 10⁸` items.
- If sampled evaluation is unavoidable (very large catalogues, tight compute budgets), apply the Krichene-Rendle bias correction and report the result as "corrected sampled HR@K", not as full HR@K.
- Historically, sampled-metric drift contributed to the "many neural recsys papers don't replicate" problem the Dacrema-Cremonesi-Jannach paper surfaced; chapter 03 picks up this thread.
- Fingerprint of sampled metrics: HR@10 values in the `0.5 – 0.8` range where full would be `0.1 – 0.25`; a "1 pos + 99 neg" sentence; narrow-range leaderboard values compressed into the top of `[0, 1]`.

Chapter 03 turns this failure mode into a positive standard: the Dacrema reproducibility rules — ablations, matched baselines, matched hyperparameter search, matched data splits — as the floor for any recsys launch recommendation.
