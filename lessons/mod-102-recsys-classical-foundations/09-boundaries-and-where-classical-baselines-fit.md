# Track Boundaries and Where Classical Baselines Fit in the Cascade

## Motivation

A level-40 curriculum is as much about *what you do not re-teach* as about what you do. This module leans on two adjacent tracks whose material is not duplicated here:

- **`ml-engineer-learning` (level 20)** — the classical-ML and `scikit-learn` fundamentals. Users / embeddings / sparse matrices / SGD / regularisation / cross-validation / logistic regression / hyperparameter search are **prerequisites**, not learning objectives, for this module. If any of those are unfamiliar, go back there before continuing.
- **`ai-data-engineer-learning` (peer, level 25)** — the upstream data program. Event logging pipelines, schema registries, offline / online parity, the feature store, and point-in-time correctness are all authored and operated **by the data-engineering peer**. This module *consumes* those artefacts and specifies the contract (chapter 04 of mod-101; mod-103 picks up depth), but does not re-derive them.

This chapter names the exact boundary — what this module expects the reader to bring, what it expects the peer's data program to deliver — and then closes the loop by placing every classical model in the module back onto the canonical multi-stage cascade from mod-101.

## Boundary to `ml-engineer-learning` (level 20)

What the reader is expected to bring from `ml-engineer-learning` to this module:

- **PyTorch fundamentals.** Tensors, autograd, `nn.Module`, optimisers, basic training loops. Chapter 04's BPR scaffold, chapter 05's PyTorch FM, and chapter 06's NCF all assume this.
- **`scikit-learn` API fluency.** `fit` / `predict` / `transform`, pipelines, cross-validation, train/test splits, feature preprocessing (`StandardScaler`, `OneHotEncoder`), similarity metrics (`sklearn.metrics.pairwise.cosine_similarity`). Chapter 01's item-KNN pipeline is built on this stack.
- **SciPy sparse matrices.** `csr_matrix`, `csc_matrix`, `lil_matrix`, elementwise multiplication, matrix-vector multiplication, slicing, and their performance implications. Every algorithm in chapters 01–04 lives in this data structure.
- **Linear algebra at a working level.** What a dot product, an L2 norm, an SVD, and a quadratic form are, and the per-operation cost shape.
- **Probability and statistics at a working level.** The difference between MAP / MLE / Bayesian posterior; what "regularisation = Gaussian prior" means (chapter 02's PMF connection).
- **Classical-ML optimisation.** Gradient descent, SGD, learning rates, regularisation, convexity. Non-convex optimisation (ALS, SGD-MF) is introduced here, but the reader is assumed to know what SGD is.

Items **explicitly out of scope** for this module that live in `ml-engineer-learning`:

- Deep-learning fundamentals (backprop derivation, CNN / RNN / Transformer basics). This module uses deep models (NCF, FM-in-PyTorch) but does not re-teach the primitives.
- MLOps engineering (model packaging, serving endpoints, CI/CD). Those land in `ai-infra-mlops`-aligned material and mod-111.
- Hyperparameter-search frameworks (Optuna, Ray Tune). Used operationally in chapter 08, not taught from first principles.
- Classical-ML algorithms outside collaborative filtering (random forests, gradient-boosted trees, SVMs). GBDTs resurface in mod-105 and mod-107 as a ranking baseline, but their fundamentals are prerequisite.

## Boundary to `ai-data-engineer-learning` (level 25)

The reader is expected to know **what a data engineer at level 25 delivers**, so that the implicit-feedback event stream, the feature store, and the training-data snapshot can be treated as inputs rather than parts of this module.

What this module consumes from the data-engineering peer:

- **An append-only event log** (impressions, clicks, dwell events, saves, purchases, etc.) with a versioned schema per event type, a request id correlating serve-time context to the training rows, and documented freshness / dedup / causal-ordering guarantees (mod-101, chapter 04, `ai-data-engineer` contract).
- **A canonical training-data snapshot** — the exact set of interactions, with timestamps, for a given dataset version. The MovieLens-25M, Amazon Reviews 2023, and Yelp datasets used in this module are public stand-ins; in a production setting the peer produces a company-internal equivalent.
- **Feature store access, offline and online.** For the hybrid-LightFM chapter and for any FM-on-tabular-features work, the content / categorical / dense features come from the feature store with point-in-time correctness (mod-103 for the depth version).

Items **explicitly out of scope** for this module that live in `ai-data-engineer-learning`:

- Kafka / Flink / Kinesis streaming-pipeline internals.
- ETL orchestration (Airflow, Dagster, Prefect) internals.
- Schema registry mechanics (Protobuf / Avro / Thrift evolution rules).
- Warehouse / lakehouse internals (BigQuery, Snowflake, Databricks, Iceberg).
- CDC pipelines, late-arriving-event handling, event-time vs processing-time.

The recsys engineer **specifies the contract** (freshness SLO, schema evolution rules, dedup guarantees — mod-101 chapter 04, mod-103). The peer **implements and operates** the pipelines that satisfy the contract. This module operates downstream of a functioning version of that contract.

## Boundary to other modules in this track

For completeness, the up-track handoffs this module sets up:

- **mod-103** — Features, feature stores, and online/offline parity. The hybrid LightFM (chapter 07) and FM (chapter 05) feature palettes here are reused there with production-scale feature-store mechanics.
- **mod-104** — Candidate generation and ANN retrieval. Two-tower is the direct descendant of implicit MF (chapter 03) and logistic MF (chapter 02); the MF embedding tables learned here are the serving shape there.
- **mod-105** — Deep ranking models and multi-task. DLRM / DeepFM / xDeepFM / DCN v2 all extend the FM idea (chapter 05); NCF (chapter 06) is the first step on that staircase.
- **mod-107** — Learning to rank and counterfactual evaluation. BPR (chapter 04) is the simplest member of the pairwise LTR family; counterfactual eval is where the "unsampled negatives are not true negatives" ambiguity in chapters 03–04 becomes rigorous.
- **mod-110** — Evaluation and online experimentation. The benchmarking harness (chapter 08) and the Krichene-Rendle critique anchor the offline side of the evaluation program.
- **mod-112** — Fairness, diversity, responsible recsys. The cold-start evaluation (chapter 07) and the popularity-bias pitfalls (chapters 01, 04) feed directly into exposure-fairness and diversity reasoning.

## The cascade view: where each classical model lives

| Model (this module)        | Canonical cascade stage(s) | Still-production use                                 |
|---------------------------|----------------------------|------------------------------------------------------|
| Item-KNN / User-KNN       | Candidate generation (lex) | Yes — co-visit / "customers also bought" tables      |
| Explicit-feedback MF      | Retrieval + feature source | Rare on consumer feeds; still used in rating surfaces|
| Implicit ALS              | Candidate generation       | Yes — many consumer catalogs still run ALS retrieval |
| Logistic MF               | Candidate generation       | Yes — Spotify historical, bridge to two-tower        |
| BPR-MF                    | Candidate generation       | Yes — compact catalogs, cold-cheap baselines         |
| Factorization Machines    | Coarse ranking, fine rank  | Yes on tabular-CTR surfaces; bridge to deep rankers  |
| Field-aware FM            | Fine ranking               | Rare in modern deep-ranker era; still Kaggle-strong  |
| Neural CF (NCF / NeuMF)   | Historical / pedagogical   | Rare — superseded by two-tower retrieval + deep rank |
| LightFM (hybrid)          | Candidate generation       | Yes — cold-start retrieval in multi-retriever stacks |

Three lessons from the table:

1. **The models you use at scale today are mostly the implicit-feedback ones** — ALS, BPR, LightFM, two-tower (mod-104). Explicit-feedback MF is a niche.
2. **Classical baselines live permanently in the retrieval stage**, often as one of several parallel retrievers, not as the production ranker. The "we replaced ALS with deep X" headline usually means "we replaced ALS in fine ranking; ALS still powers one of our five retrievers."
3. **The reason classical baselines survive is operational cost.** They train fast, serve fast, debug easily, and provide a floor of quality that is hard to accidentally regress.

## What to do when this module ends

A reader who can:

- Train and tune every model in the table above on MovieLens-25M, Amazon Reviews 2023, and Yelp,
- Produce an honest benchmark table with full-catalog evaluation under RecBole or Cornac,
- Explain why each model sits where it does on the cascade,
- Explain the Dacrema-Cremonesi-Jannach and Krichene-Rendle critiques to a peer,

is ready for mod-103 (feature stores and parity), mod-104 (two-tower retrieval and ANN), and mod-105 (deep ranking). The classical foundations are prerequisite for every module above them in this track. They are not optional, and they are not legacy.

## Summary

- `ml-engineer-learning` (level 20) teaches PyTorch / sklearn / sparse matrices / classical optimisation; this module assumes those as prerequisites and does not re-teach them.
- `ai-data-engineer-learning` (level 25) builds the event pipelines, the feature store, and the training-data snapshots this module consumes; the recsys engineer specifies the contract (mod-101 ch. 04) and does not operate the pipelines.
- Every classical model in the module has a defined place in the canonical cascade — mostly in candidate generation, sometimes in coarse ranking. The deep-ranking production fine ranker lives in mod-105, not here.
- The classical foundations are prerequisite for mod-103 through mod-108 and for most of mod-112. A level-40 engineer who cannot defend a classical baseline against a new deep model will build the wrong thing.
- Resources for every reference cited across chapters 01–09 live in `resources.md`.
