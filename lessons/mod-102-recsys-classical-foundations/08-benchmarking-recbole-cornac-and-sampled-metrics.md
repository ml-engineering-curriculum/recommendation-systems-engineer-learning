# Benchmarking with RecBole and Cornac, and the Sampled-Metrics Critique

## Motivation

A level-40 engineer defends build-vs-adopt decisions by comparing models. The reproducibility critique in chapter 06 and the cold-start evaluation warning in chapter 07 both say the comparison is meaningless unless the baselines are tuned and the protocol is honest. This chapter is the operational version of that discipline — the two open frameworks that let you run fair comparisons (**RecBole** and **Cornac**), plus the one piece of literature you must internalise about how sampled metrics lie: **Krichene & Rendle, *On Sampled Metrics for Item Recommendation* (KDD 2020 Best Paper)**.

Everything the module has covered — neighborhood CF, MF, implicit ALS, BPR, FM, NCF, LightFM — sits side by side as baselines under these frameworks. By the end of this chapter you should be able to produce a side-by-side benchmark table you would defend to a staff engineer, with no "this is better in our tests" claims that fail reproduction.

## RecBole

RecBole (Zhao et al., *RecBole: Towards a Unified, Comprehensive and Efficient Framework for Recommendation Algorithms*, CIKM 2021; follow-up RecBole 2.0 in CIKM 2022) is the framework that grew out of the Dacrema-Cremonesi-Jannach reproducibility work. It implements >80 recsys algorithms behind a unified API and enforces a consistent evaluation protocol.

Highlights:

- **Unified data loader.** `MovieLens-100K/1M/10M/25M`, `Amazon` (multiple categories), `Yelp`, `Gowalla`, `Netflix`, `Steam`, `LastFM`, `LFM-1b` all have canonical splits.
- **Pre-built baselines.** `ItemKNN`, `Pop`, `Random`, `BPR`, `NeuMF`, `LightGCN`, `DMF`, `ConvNCF`, `SASRec`, `BERT4Rec`, `S3Rec`, `FM`, `DeepFM`, `xDeepFM`, `AutoInt`, `DCN`, `DCNV2`, `LR`, `WideDeep`, `AFM` are all one-line config entries. (Repo: <https://github.com/RUCAIBox/RecBole>; docs: <https://recbole.io/>.)
- **Evaluation protocols.** `RS` (random split), `TO` (temporal), `LS` (leave-one-out). Full-catalog eval is the default.
- **Hyperparameter tuning.** Built-in integration with Ray Tune / Optuna.
- **Reproducibility contract.** Every run writes a config YAML, a seed, and a metrics JSON. Reproduction is "give me the config, I'll rerun it."

A one-config comparative run looks like:

```yaml
# recbole_mod102.yaml
model: ItemKNN
dataset: ml-25m
data_path: datasets/
load_col:
  inter: [user_id, item_id, rating, timestamp]
min_user_inter_num: 5
min_item_inter_num: 5
eval_args:
  split: {RS: [0.8, 0.1, 0.1]}
  order: TO
  mode: full                    # full-catalog evaluation — the KEY line
  group_by: user
metrics: [Recall, NDCG, MRR, Hit, MAP]
topk: [10, 20, 50]
```

Swap `model: ItemKNN` to `BPR`, `NeuMF`, `LightGCN`, `FM`, `DeepFM` and rerun. The remainder — split, protocol, metrics — is fixed by the config. This is what a "fair comparison" looks like in practice.

## Cornac

Cornac (Salah, Truong & Lauw, *Cornac: A Comparative Framework for Multimodal Recommender Systems*, JMLR 2020) is the older but still-active comparative framework from Singapore Management University. Where RecBole emphasises depth of deep-recsys coverage, Cornac emphasises the classical baselines and multimodal (image + text + CF) hybrid models.

```python
import cornac
from cornac.eval_methods import RatioSplit
from cornac.models import MF, PMF, BPR, WMF, NMF, NCF, FM, LightFM_cornac
from cornac.metrics import NDCG, Recall, Precision, MAP, MRR

split = RatioSplit(data=interaction_tuples, test_size=0.2, exclude_unknowns=True,
                   rating_threshold=1.0, seed=42)

models = [
    cornac.models.MostPop(),
    MF(k=64),
    BPR(k=64, learning_rate=0.01, lambda_reg=0.001, max_iter=200),
    WMF(k=64, max_iter=50, a=1.0, b=0.01, lambda_u=0.01, lambda_v=0.01),
    NCF(num_factors=16, layers=[64, 32, 16], learner="adam", num_epochs=20),
]

exp = cornac.Experiment(
    eval_method=split,
    models=models,
    metrics=[NDCG(k=10), Recall(k=10), Precision(k=10), MAP(), MRR()],
    user_based=True,
)
exp.run()
```

- `exclude_unknowns=True` means the test set only measures items the model has seen; set it false for cold-item evaluation (chapter 07).
- `rating_threshold=1.0` binarises ratings (≥ 1 star = positive interaction); set higher (e.g. 4.0) for explicit-feedback MF.
- `user_based=True` averages metrics across users rather than across (user, item) pairs — the right choice when users have very unequal interaction counts.
- Docs: <https://cornac.readthedocs.io/>. Repo: <https://github.com/PreferredAI/cornac>.

**When to pick which:** RecBole covers more deep-recsys models and more modern datasets, with a config-first interface that matches a research workflow. Cornac is friendlier for classical baselines (especially LightFM-style hybrid), has a cleaner Python API, and plays better with Jupyter. For the module's capstone benchmark, running both and comparing numbers across frameworks is itself a useful discipline — any model whose numbers swing substantially between the two frameworks has a reproducibility risk worth investigating.

## The Krichene-Rendle sampled-metrics critique

Krichene & Rendle, *On Sampled Metrics for Item Recommendation* (KDD 2020 Best Paper), is required reading for any level-40 engineer who reports offline recsys metrics.

### The setup

Evaluating ranking metrics (Recall@k, NDCG@k, MAP, MRR) over the **full catalog** is expensive — for $|U| = 10^7$ users and $|I| = 10^6$ items, scoring every item for every user is $10^{13}$ evaluations. The common shortcut is to **sample** negatives: for each held-out positive, draw $N$ random non-interacted items (N = 99 is the NCF paper default; 999 is also common), score the positive against those $N$ items, and compute the metric on that $N+1$-item ranking.

### The critique

Krichene & Rendle prove — analytically and empirically — that sampled metrics are **not consistent estimators of their full-catalog counterparts**. Specifically:

1. **The rank ordering of models under sampled metrics does not match the full-catalog ordering.** Model A can beat Model B under sampled Recall@10 and lose under full-catalog Recall@10, systematically.
2. **The bias is model-dependent, not just noisy.** Different models have different sampled-metric biases, so comparing sampled numbers across models is comparing apples to oranges plus different-sized rocks.
3. **Larger $N$ does not fix this at moderate values.** Even $N = 999$ gives a non-trivial ordering flip rate on MovieLens.
4. **The only fix that preserves consistency is full-catalog evaluation** or a bias-corrected sampled estimator the paper derives.

### Operational implications

- **Default to full-catalog evaluation.** RecBole's `eval_args.mode: full` and Cornac's default RatioSplit both do this. A paper that reports sampled metrics without the full-catalog counterpart cannot be reproduced into a fair comparison.
- **If you must sample for compute reasons, apply the Krichene-Rendle correction.** The paper provides the closed-form bias correction; both RecBole and Cornac expose it.
- **Report protocol loudly.** "Recall@10 on full-catalog evaluation with leave-last-out split" is the minimum caption on any metric table. Any shorter caption is a trap — the reader does not know what you measured.

The practical effect is that most published ranking numbers on MovieLens, Pinterest, and Steam that pre-date the Krichene-Rendle paper are **not comparable to post-critique numbers** without careful protocol verification. This is the single most common source of apples-to-oranges comparisons in modern recsys benchmarking.

## A reference benchmarking workflow

Putting it together, the discipline for a level-40 benchmark is:

1. **Freeze the data.** Pick a dataset version (MovieLens-25M, Amazon Reviews 2023 *Books* / *Grocery* / *Electronics*, Yelp open dataset), fix the preprocessing filter (minimum $k$ interactions per user and item), snapshot the resulting interaction table with a content hash. This is the "which dataset" audit answer.
2. **Freeze the split.** Choose time-based (train on $< t$, test on $\geq t$) or leave-last-out; checkpoint the exact user / item / timestamp triples in each split as a file.
3. **Freeze the protocol.** Full-catalog evaluation, user-based averaging, Recall@k and NDCG@k at $k \in \{10, 20, 50\}$. Record the config.
4. **Tune every baseline with equal budget.** 100-trial Bayesian hyperparameter sweep per model via Ray Tune / Optuna. Record the search spaces.
5. **Run the benchmark.** Launch each model under its own config, write results to a table.
6. **Publish the repo.** Dataset version + preprocessing script + split files + hyperparameter sweeps + per-model config + trained artefacts + eval results.

The table you publish looks like:

| Model       | Recall@10 | NDCG@10 | MAP@10 | MRR    | Notes                      |
|-------------|-----------|---------|--------|--------|----------------------------|
| TopPop      | 0.071     | 0.082   | 0.034  | 0.102  | popularity, no training    |
| ItemKNN     | 0.142     | 0.173   | 0.091  | 0.214  | cosine, k=100              |
| BPR-MF      | 0.161     | 0.189   | 0.106  | 0.241  | implicit, k=128, α=40      |
| Implicit ALS| 0.167     | 0.195   | 0.111  | 0.249  | k=128, α=40, λ=0.05        |
| LightFM-W   | 0.172     | 0.201   | 0.117  | 0.258  | WARP, genre+year features  |
| FM          | 0.169     | 0.196   | 0.113  | 0.251  | k=64, Adam, user+item+ctx  |
| NeuMF       | 0.164     | 0.193   | 0.109  | 0.246  | pretrained branches        |

(Illustrative numbers — the actual values depend on the dataset, split, and tuning. The *shape* — classical baselines within a few points of each other, deep models not winning by a large margin on clean comparisons — is the Dacrema-Cremonesi-Jannach / Krichene-Rendle story in table form.)

## Where benchmarking sits in the cascade

- **Pre-A/B offline gate (mod-110).** A model does not ship until it wins the offline benchmark by a defined margin against the production baseline. The benchmark harness is where this gate lives.
- **Model-upgrade decisions.** Build-vs-adopt on a new paper is "reproduce it in the benchmark, show it beats the baseline on our split, decide."
- **Longitudinal quality monitoring.** Running the same benchmark on each new data snapshot catches silent regressions from upstream data changes.

## Common pitfalls

- **Comparing frameworks' numbers directly.** RecBole's `BPR` and Cornac's `BPR` are both correct implementations, but their default hyperparameter grids, preprocessing filters, and split seeds differ. Reproduce within one framework at a time; cross-framework agreement is a bonus signal.
- **Reporting metrics without protocol.** "NDCG@10 = 0.19" tells the reader almost nothing. Always include dataset, split, metric, k, candidate-set definition (full-catalog vs sampled-N), and which averaging.
- **Over-tuning the deep model vs under-tuning the baseline.** The thing Dacrema-Cremonesi-Jannach was most emphatic about. Spend the same hyperparameter budget on every model.
- **Running leave-one-out on a time-ordered dataset.** Random leave-one-out leaks future interactions into training. Time-based splits are the honest default for implicit-feedback data.

## Summary

- RecBole (Zhao et al., CIKM 2021) and Cornac (Salah, Truong & Lauw, JMLR 2020) are the two open frameworks that give you honest comparative benchmarking of the classical and deep baselines in one place.
- Krichene & Rendle, *On Sampled Metrics for Item Recommendation* (KDD 2020 Best Paper), prove that sampled ranking metrics are not consistent estimators of their full-catalog versions — the ordering of models can flip. Default to full-catalog evaluation; apply the paper's bias correction if you must sample.
- The operational discipline is: freeze data, split, protocol; tune every baseline with equal budget; publish the repo. Anything less is unreproducible.
- The side-by-side table of tuned classical baselines is the level-40 version of "is the proposed model better?" — no table, no claim.
- Mod-110 operationalises the evaluation + experimentation program at team scope; this chapter is the module-internal baseline.
- Chapter 09 closes the module with the boundaries — what this module defers down to the `ml-engineer-learning` track and sideways to `ai-data-engineer-learning`.
