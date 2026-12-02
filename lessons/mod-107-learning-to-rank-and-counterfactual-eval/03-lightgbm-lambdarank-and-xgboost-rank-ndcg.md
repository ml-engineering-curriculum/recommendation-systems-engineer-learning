# LightGBM `lambdarank` and XGBoost `rank:ndcg` — The Production GBDT LTR Workhorse

## Motivation

Chapter 02 derived LambdaMART. This chapter ships it. The point of the chapter is not the *algorithm* — Burges (2010) and chapter 02 already did that — but the *engineering reality* of training, tuning, serialising, and serving a GBDT LTR model in production. The two libraries that matter are **LightGBM** (Ke et al. NeurIPS 2017) and **XGBoost** (Chen & Guestrin KDD 2016). Both implement LambdaMART-style LTR as a first-class training objective; both ship predictors that are a few hundred kilobytes of model binary and serve in single-digit milliseconds on CPU. There is a reason this pair has stayed at the top of the open LTR benchmarks for a decade: on tabular LTR features (dense numeric + categorical) they are hard to beat with anything neural, and they are much cheaper to operate.

By the end of this chapter the level-40 engineer can stand up an LTR pipeline end-to-end on MSLR-WEB10K or Yahoo LTR, hit published-baseline NDCG, and name the five hyperparameters that actually matter and the dozen that don't.

## The two libraries, at the API level

### LightGBM `lambdarank`

```python
import lightgbm as lgb

dtrain = lgb.Dataset(
    X_train,                 # (sum(group), n_features)
    label=y_train,           # integer relevance grades 0..4
    group=group_train,       # one int per query = size of that query
)
dvalid = lgb.Dataset(
    X_valid, label=y_valid, group=group_valid, reference=dtrain,
)

params = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [5, 10, 20],
    "lambdarank_truncation_level": 20,     # NDCG@K truncation inside the gradient
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 50,
    "max_depth": -1,                       # unbounded; num_leaves controls shape
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 5,
    "verbose": -1,
}

model = lgb.train(
    params,
    dtrain,
    num_boost_round=2000,
    valid_sets=[dvalid],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50)],
)
```

Three things to notice:

1. **`group` is mandatory.** It is a Python list / numpy array of per-query sizes; `sum(group) == len(X)` is enforced. If you pass a wrong-shape `group`, LightGBM raises; if you pass `None`, it silently trains pointwise on `label` regression — the single most common LTR bug, named in chapter 02.
2. **The loss is `lambdarank`**, not `rank_xendcg` or `xendcg`. LightGBM has multiple ranking objectives; `lambdarank` is the LambdaMART one. `rank_xendcg` (Bruch, Han, Bendersky, Najork, 2020) is a cross-entropy variant that trades off differently; chapter 02's decision matrix defaults to `lambdarank`.
3. **`lambdarank_truncation_level`** controls the position cut-off inside the `|ΔNDCG|` weighting. Setting it to 10 tells the gradient to care about the top 10; setting it to the full query size weighs every pair. For a top-10 surface, 20 is the sensible default (slightly larger than the surface so boundary swaps are still weighted).

### XGBoost `rank:ndcg` / `rank:pairwise`

```python
import xgboost as xgb

dtrain = xgb.DMatrix(X_train, label=y_train)
dtrain.set_group(group_train)        # list of per-query sizes
dvalid = xgb.DMatrix(X_valid, label=y_valid)
dvalid.set_group(group_valid)

params = {
    "objective": "rank:ndcg",        # or "rank:pairwise" (RankNet-style) or "rank:map"
    "eval_metric": ["ndcg@5", "ndcg@10", "ndcg@20"],
    "eta": 0.05,
    "max_depth": 8,
    "min_child_weight": 50,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "tree_method": "hist",           # fast histogram backend
    "lambdarank_pair_method": "topk",
    "lambdarank_num_pair_per_sample": 8,
}

model = xgb.train(
    params,
    dtrain,
    num_boost_round=2000,
    evals=[(dvalid, "valid")],
    early_stopping_rounds=100,
    verbose_eval=50,
)
```

XGBoost's three ranking objectives, in order of what the engineer should actually reach for:

- **`rank:ndcg`** — LambdaMART-style with NDCG weighting. The default.
- **`rank:pairwise`** — RankNet-style with no metric weighting. Simpler, slightly worse on NDCG; occasionally useful as a baseline.
- **`rank:map`** — LambdaMART with MAP weighting. Use only if MAP is the product metric.

The `lambdarank_pair_method` + `lambdarank_num_pair_per_sample` params (added in recent XGBoost releases) subsample pairs per item for scalability — `mean` samples uniformly, `topk` prefers pairs involving top-ranked items. For very large queries (thousands of candidates each) this is the knob that keeps training wall-clock bounded.

## Datasets to train on

Three public benchmarks the engineer should recognise:

- **MSLR-WEB10K and MSLR-WEB30K** (Microsoft Learning to Rank Datasets). 10K and 30K queries from a Bing-like web-search corpus, 136 features each, relevance grades 0 – 4. The de facto open LTR benchmark; every LambdaMART paper reports on this.
- **Yahoo! Learning to Rank Challenge C14A / C14B**. ~20K and ~6K queries from Yahoo's search corpus, 519 and 596 features. Chapelle & Chang, 2011, *Yahoo! Learning to Rank Challenge Overview*. The second-most-cited benchmark.
- **Istella LETOR**. Dato et al., 2016 / Istella 2018. ~33K queries from the Istella Italian search engine; 220 features. Smaller than MSLR but a more recent collection.

All three have canonical train/valid/test splits. For teaching purposes MSLR-WEB10K is the right starting point — large enough to see interesting dynamics, small enough to train LambdaMART on a laptop in under an hour.

**Public web benchmarks are not recsys logs.** The relevance grades on MSLR / Yahoo come from paid editorial judges; they are "ideal" labels free of position bias. A recsys engineer who only trains on MSLR will miss the position-bias / counterfactual story that dominates chapters 05 – 10. Chapter 09's KuaiRec is the recsys-native complement to these web-search benchmarks.

## The hyperparameters that matter

### The five you must tune

Both libraries expose dozens of knobs; empirically five move NDCG:

1. **Number of leaves** (`num_leaves` LightGBM / `max_depth` XGBoost). Governs per-tree capacity. 31 – 255 is the usable range for LTR; LightGBM's default 31 is too small for a 136-feature MSLR problem, 127 – 255 is the sweet spot. XGBoost's `max_depth` counterpart is `6 – 10` (XGBoost grows symmetric trees so depth is a different unit).
2. **Minimum samples per leaf** (`min_data_in_leaf` / `min_child_weight`). The main regulariser. Too small overfits, too large underfits. 50 – 500 is a typical range depending on dataset size.
3. **Learning rate** (`learning_rate` / `eta`). 0.05 is a safe default; 0.1 trains faster at some quality cost; 0.01 + more trees + early stopping is the "squeeze the last 1 %" recipe.
4. **Number of trees** (`num_boost_round`). Always set with early stopping; the right value is "whatever the validation NDCG@K plateau says".
5. **Feature / bagging fraction** (`feature_fraction`, `bagging_fraction` / `colsample_bytree`, `subsample`). 0.8 – 1.0; adds the stochasticity that regularises a GBDT.

Everything else — tree growing strategy (leaf-wise vs. level-wise), histogram bin count, GOSS vs. plain gradient, DART dropout — is second-order and optional.

### The lambdarank-specific knobs

- **`lambdarank_truncation_level`** (LightGBM) / position cut-off inside the gradient. Match to your surface — top-10 → 20, top-100 → 100.
- **`label_gain`** (LightGBM) — the `2^grade − 1` gain curve. The default matches NDCG; if your "grades" are actually continuous dwell times or revenues, you may want a linear gain.
- **`lambdarank_norm`** (LightGBM) / `lambdarank_normalization` (XGBoost) — divides each query's gradient contribution by its size; prevents large queries from dominating. Usually leave at default.

## The evaluation protocol

### Compute the metrics yourself

Library-reported NDCG can lag the official-benchmark NDCG by small amounts (chapter 02 pitfall #4). The discipline: always compute NDCG yourself from the saved `(qid, score, grade)` tuples, with one explicit formula, and use that as the gold metric. The library's eval metric is for early-stopping and sanity-checking only.

```python
import numpy as np

def dcg_at_k(grades, k):
    grades = np.asarray(grades)[:k]
    gains = (2.0 ** grades) - 1
    discounts = 1.0 / np.log2(np.arange(len(grades)) + 2)
    return float((gains * discounts).sum())

def ndcg_at_k(grades, scores, k):
    order = np.argsort(-np.asarray(scores))
    ranked_grades = np.asarray(grades)[order]
    ideal_grades = -np.sort(-np.asarray(grades))
    idcg = dcg_at_k(ideal_grades, k)
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked_grades, k) / idcg

def mean_ndcg(qid, grades, scores, k):
    import pandas as pd
    df = pd.DataFrame({"qid": qid, "grade": grades, "score": scores})
    return df.groupby("qid").apply(
        lambda g: ndcg_at_k(g["grade"].values, g["score"].values, k)
    ).mean()
```

### Published baselines to clear

As a sanity check, *approximate* published numbers for LambdaMART on the standard benchmarks (treat these as targets, not pass/fail; exact numbers depend on preprocessing and library version):

- MSLR-WEB10K, LambdaMART: NDCG@10 in the 0.44 – 0.48 range is typical.
- Yahoo! LTR C14A, LambdaMART: NDCG@10 in the 0.78 – 0.80 range is typical.

<!-- needs-research: lock the exact NDCG@10 figures from a canonical benchmark run (TF-Ranking 2019 or XGBoost documentation) once a reviewer wants a tighter pass/fail band rather than a typical-range. -->

If your first run is dramatically below the lower end of those ranges, check `group` first, then the learning-rate × num-leaves × num-trees interaction, then feature preprocessing (NaN handling, categorical encoding).

## From public benchmark to production recsys pipeline

The piece MSLR / Yahoo *don't* teach: how to wire a GBDT LTR model into a real recsys serving stack. Three concrete differences.

### Feature store

In production the LTR training `X` is produced by joining:

- Online-tier numeric features (from the feature store — see mod-103) — user × item cross-features, item CTR priors, per-user aggregates.
- Upstream retriever scores (from mod-104) — two-tower dot-product, popularity scores, item embeddings reduced to a few summary numerics.
- Upstream ranker scores (from mod-105) — DLRM logit, per-task heads.
- Request-time features — hour of day, device, session recency.

The LTR model's job is to compose these. It does **not** typically ingest raw ids directly — GBDTs handle categoricals via target-encoding or hash buckets rather than embedding tables. The upstream deep models feed the GBDT; the GBDT is often the *final* ranking layer in the cascade.

### Group / qid construction

A production query is `(user_id, request_id, request_timestamp)`. All candidates for that request form one group. The `group` vector is produced by `groupby(request_id).size()` in a fixed order. The training sample is flattened and the GBDT eats the `(X_flat, y_flat, group)` triple.

Two things break here and the engineer should preempt both:

- **Row order must be stable within group.** If `X_flat[0:group[0]]` and `y_flat[0:group[0]]` are misaligned (shuffled differently), the within-query label structure is destroyed.
- **Requests with 0 or 1 candidate** must be filtered out. A query of size 1 produces zero pairwise training signal and crashes some library versions.

### Model serialisation and serving

- **LightGBM** → `model.save_model("m.txt")` → plain-text model (a few hundred KB) → load in Python / C++ / Go / Rust predictors. The `lightgbm.Booster.predict` call runs in 1 – 5 µs per row on modern CPU.
- **XGBoost** → `model.save_model("m.ubj")` → binary → same loading options.

Neither needs a GPU to serve. For a recsys serving tier where a typical request has 100 – 1000 candidates, a LambdaMART model adds ~1 ms of total latency — negligible against the downstream feature-fetch cost. Chapter 03 of mod-105 named GBDTs as "the mod-102 baselines you must clear"; this module shows they are also, for a huge fraction of surfaces, the right final layer.

## What breaks and how to tell

Four symptom-cause pairs a level-40 engineer should recognise:

- **Validation NDCG@10 is suspiciously high (> 0.9) on the first epoch.** Almost always a leakage bug — a feature correlates with the label (e.g., the current ranker's score is an input *and* the label was produced by the current ranker). Audit features.
- **Validation NDCG@10 plateaus very early.** Insufficient model capacity (`num_leaves` too small) or a `group` vector mismatch silently reducing effective pair count. Smoke-test by halving `min_data_in_leaf` and doubling `num_leaves`; if NDCG moves, capacity was the bottleneck.
- **Training NDCG@10 ≫ validation NDCG@10.** Overfitting — raise `min_data_in_leaf`, lower `feature_fraction`, raise regularisation. Don't just add trees.
- **Training throughput collapses on queries of size > 1000.** Pair-enumeration is quadratic. In XGBoost, set `lambdarank_pair_method=topk, lambdarank_num_pair_per_sample=16`; in LightGBM the `lambdarank_truncation_level` controls the effective pair cost.

## Summary

- LightGBM `lambdarank` and XGBoost `rank:ndcg` are the production LTR workhorses — LambdaMART in two packaging layers.
- The `group` / `qid` vector is non-negotiable; always smoke-test that the library is actually using it.
- Five hyperparameters move NDCG: leaves, min-data-per-leaf, learning rate, number of trees (with early stopping), feature / bagging fraction. Everything else is second-order.
- MSLR-WEB10K and Yahoo LTR are the canonical public benchmarks; approximate NDCG@10 targets are in the 0.44 – 0.48 and 0.78 – 0.80 ranges respectively.
- In production the GBDT LTR sits at the top of the cascade, consuming upstream deep-ranker scores plus feature-store numerics; it is the final layer for a surprisingly large fraction of recsys surfaces.
- Compute NDCG yourself from `(qid, score, grade)`; library-reported metrics are for early-stopping only.

Chapter 04 asks the natural next question: *when does a neural ranker beat LambdaMART?* The TF-Ranking library (Pasumarthi et al. KDD 2019) is the answer's canonical shape.
