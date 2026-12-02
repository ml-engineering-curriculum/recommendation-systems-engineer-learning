# Benchmarking with RecBole, Cornac, and Elliot

## Motivation

Chapter 03 named the Dacrema reproducibility standard — matched baselines, matched budgets, matched splits, ablations. The next question is logistical: *implement all of that from scratch*, every time, on every candidate? For a team shipping a new ranker per sprint, the per-launch methodological overhead would eat the schedule. The pragmatic answer is to **adopt a benchmarking framework** that bakes the Dacrema protocol in.

Three frameworks have emerged post-2019 as credible choices: **RecBole** (He et al. CIKM 2021 and successor releases), **Cornac** (Salah, Truong, Lauw JMLR 2020), and **Elliot** (Anelli et al. SIGIR 2021). All three implement dozens of baselines and candidate models, matched hyperparameter sweeps, standard data splits, and uniform evaluation protocols. They are not interchangeable, however — each targets a different operating point in the trade-space between breadth, rigour, and reproducibility ceremony. A level-40 engineer should be able to pick the right one for the situation and defend the choice.

By the end of this chapter the engineer can:

- Name the three frameworks, their maintainers, the venue and year each published, and their design priorities.
- Pick the framework for a given task (quick internal baseline run, formal external replication, large ablation sweep).
- Compose multiple frameworks — Cornac for rapid baselining, RecBole for the big grid, Elliot for the publishable readout — rather than fighting over which is "the best".
- Recognise when none of the frameworks fit and the team must build in-house evaluation (which is more common than the framework marketing suggests).

## RecBole — breadth and sweep velocity

### What it is

**RecBole** (recbole.io, github.com/RUCAIBox/RecBole) is the broadest open-source recsys benchmarking framework. Maintained by the Renmin University of China AI Box lab, it ships:

- **100+ model implementations** spanning classical CF (BPR, ItemKNN, SVD++), neural CF (NeuMF, GCMC, LightGCN, Mult-VAE), sequential models (SASRec, BERT4Rec, GRU4Rec), knowledge-graph methods, context-aware recommenders, and more recent additions (DIN, DIEN, DeepFM, and others).
- **Unified data pipeline** with standard splits (random, leave-one-out, temporal, user-based), configurable implicit-feedback thresholding, and consistent evaluation negatives (full-catalogue or sampled, with the latter opt-in and warned about post-Krichene-Rendle).
- **Hyperparameter search** via its own config + a `hyper.ini` grid specification; integrates with Ray Tune for larger sweeps.
- **Evaluation protocol** that reports NDCG, HR, Recall, MRR, Precision across multiple K values with full-catalogue scoring as the default.

### What RecBole is for

- **The matched-baseline sweep.** You have a new candidate model; RecBole runs ItemKNN, BPR, NeuMF, LightGCN, Mult-VAE, and your model on the same split with the same evaluation protocol and the same per-model hyperparameter budget. The Dacrema checklist's "matched baselines" row populates itself.
- **Fast iteration on small-to-medium datasets.** MovieLens, Amazon subsets, Yelp, LastFM. RecBole's dataloaders are efficient and the config system makes "run the same thing 20 times with different data" cheap.
- **Mod-level reproducibility reports** attached to internal or external launch proposals. The config file + dataset fingerprint is enough to reproduce.

### Where RecBole is not the right tool

- **Your candidate model is not yet implemented in RecBole.** You will spend a week integrating with its abstractions (dataset format, model base class, trainer hooks) before you can benchmark. For a one-off candidate, this cost may not clear the bar.
- **Your evaluation protocol diverges from the defaults.** If your surface requires session-level evaluation with specific cascade-aware metrics, you will fight the framework. Bend-the-framework hours add up.
- **Very large datasets.** RecBole's in-memory dataloaders are not designed for 10⁸+ interactions or 10⁷+ items; the industrial-scale case wants a custom pipeline.

### The practical pattern

For most teams, RecBole's role is the **baseline bank**: install it, run the configured suite of 6 – 10 baselines on the target dataset once per quarter (or when the dataset changes materially), and keep the numbers as the standing comparison. Candidates are then implemented and benchmarked in the team's own training framework, and the result is compared against RecBole's baselines. This hybrid avoids the "integrate every new model into RecBole" cost while keeping the baseline side rigorous.

## Cornac — lean, extensible, research-workflow-friendly

### What it is

**Cornac** (cornac.preferred.ai, github.com/PreferredAI/cornac) is a smaller, more focused library maintained by the Singapore Management University group (Salah, Truong, Lauw JMLR 2020). It ships fewer models than RecBole (~50 at time of writing) but with a cleaner separation of concerns: data abstractions, model implementations, and evaluation metrics are decoupled so that a team can bring its own model class and plug into Cornac's evaluation.

Key design properties:

- **Pythonic API.** `cornac.data.Dataset`, `cornac.models.BPR`, `cornac.eval_methods.RatioSplit` — the shapes are small and composable.
- **Multi-modal support.** Cornac was designed around recsys that combines collaborative signals with text, image, or graph side-information; models like VBPR (visual BPR), CTR (collaborative topic regression), and ConvMF are first-class.
- **PyTorch and TensorFlow coexist.** Models can be implemented in either; Cornac does not impose a backend.
- **Clean evaluation metrics**, full-catalogue by default, with a `RankingMetric` base class that the team can subclass for a surface-specific metric.

### What Cornac is for

- **Research-flavoured iteration.** You are prototyping a new model and want a clean comparison against 3 – 5 baselines without the ceremony of a large benchmark framework. Cornac's smaller API surface is faster to learn and faster to script.
- **Multi-modal recsys.** If your candidate uses images, text, or metadata side-features, Cornac's multi-modal data abstractions are built-in; RecBole is more collaborative-filtering-centric.
- **Teaching and onboarding.** Cornac is the easiest of the three for a new engineer to read. For an internal onboarding project, this matters.

### Where Cornac is not the right tool

- **Hyperparameter sweeps at scale.** Cornac does not bundle a hyperparameter-search system; the team brings its own (Optuna, Ray Tune, manual). For the Dacrema-matched-budget discipline, this means more glue.
- **Sequential / session recsys.** Fewer sequential models shipped; if SASRec / BERT4Rec / S³-Rec benchmarking is the task, RecBole has broader coverage.

### The practical pattern

Cornac's best use is **the first 1 – 2 weeks of a new project**: train a baseline, train your candidate, compare on 3 – 5 metrics, confirm signal, then migrate to RecBole or an in-house pipeline for the formal matched-baseline sweep.

## Elliot — rigorously reproducible, config-first, publishable

### What it is

**Elliot** (github.com/sisinflab/elliot) comes out of the SisInfLab group at the Politecnico di Bari (Anelli et al. SIGIR 2021). Its design priority is **reproducibility at publishable rigour**: given a single YAML config file, Elliot deterministically runs the full pipeline from data loading, through hyperparameter search, through final evaluation and reports, with every seed and version pinned.

Key properties:

- **Config-first.** The entire experiment is described in one YAML. Models, baselines, splits, metrics, hyperparameter grids, seeds. Running the YAML produces a timestamped output directory with everything. Re-running reproduces to the digit.
- **Statistical-testing built-in.** Pairwise t-tests and Wilcoxon signed-rank tests between any two models' per-user metrics are a first-class output. The Dacrema "report CIs on the delta" discipline is default.
- **~50 models**, with coverage of recent neural CF, sequential, and context-aware approaches. Extensible via a declarative model-registration mechanism.
- **Thorough logging.** Every run writes the config, the model hyperparameters, the data split indices, the per-user metrics, and the aggregated metrics. Post-hoc analysis is trivial.

### What Elliot is for

- **Publishable or externally-audited results.** If you are writing a paper, a whitepaper, or a public benchmark post, Elliot's full-pinning plus statistical-testing defaults make reviewers' jobs easier and reduce the "replicate before trusting" overhead.
- **Formal replications of published claims.** Chapter 03's exercise (Dacrema-style reproducibility check on neural recsys claims) is exactly Elliot's design centre.
- **Team-internal reproducibility standards.** If your team commits to "every candidate's benchmark is an Elliot config in a git repo", you have the strongest possible version of the Dacrema standard with minimal process overhead per candidate.

### Where Elliot is not the right tool

- **Fast iterative prototyping.** The config-first approach is deliberate ceremony; in exchange for rigour you pay a few hours per experiment of YAML authoring. For iterative "try one idea, see the number, try the next" work, Cornac or notebook-driven RecBole is faster.
- **Production training.** Elliot is built for benchmark evaluation, not for production-grade distributed training. The team's actual training pipeline should not be Elliot.
- **Non-standard surfaces.** Session-based, slate recommendation, and specialised ranking metrics are less well-covered than the classical CF + sequential cases.

### The practical pattern

Elliot's best use is **the formal readout**: once the candidate is picked and the team is ready to write the launch proposal, re-run the comparison against the final 3 – 5 baselines in Elliot, archive the config + output, and attach the Elliot-generated statistical-testing table to the proposal. The upstream exploration doesn't have to be in Elliot; the final report should be.

## A decision matrix

| Need | Best choice | Why |
|---|---|---|
| "Run all the baselines on this new dataset and give me a leaderboard" | **RecBole** | Broadest baseline bank; matched-budget sweep configured. |
| "Prototype my candidate against 3 – 5 baselines in a week" | **Cornac** | Smallest API surface; clean integration; fastest to productive. |
| "Prepare the matched-baseline table for the launch proposal" | **Elliot** | Deterministic, config-pinned, statistical-testing built-in. |
| "Benchmark sequential / session models (SASRec, BERT4Rec)" | **RecBole** | Broadest sequential coverage. |
| "Benchmark multi-modal recsys (images + text + CF)" | **Cornac** | Multi-modal is a first-class abstraction. |
| "Formally replicate a published neural-recsys claim" | **Elliot** | Config-pinned replication is the whole point. |
| "Industrial-scale (10⁸+ interactions)" | **None — build in-house** | All three assume academic-scale datasets. |
| "Surface-specific ranking metric (cascade-aware, slate)" | **None — custom eval** | Frameworks default to NDCG / HR; surface metrics usually need custom code. |

## When to build in-house

The honest answer the frameworks won't volunteer: **most industrial teams end up with a custom evaluation harness** that implements the metric slate from chapter 01 plus the slicing, CI, and seed-variance discipline — and treats RecBole/Cornac/Elliot as *external sanity-check instruments* rather than production tools. Signs that in-house is the right call:

- **The dataset exceeds framework memory limits.** Any of the three will choke on 10⁹+ interactions; shard-aware evaluation needs a custom pipeline (Spark / Beam / Ray).
- **The evaluation metric is surface-specific.** Marketplace recommenders with revenue-weighted NDCG, ads systems with calibration-weighted metrics, and video surfaces with watch-time-weighted ranking all have metrics that are easier to implement natively than to wedge into a framework.
- **The evaluation pipeline needs to run as a CI step.** The mod-107 chapter 10 gate is intended to run on every candidate checkpoint; a 20-minute Elliot run per checkpoint is too expensive. Native evaluation with the right caching is the production shape.
- **The team has strong training infrastructure.** If the team's trainer is a well-engineered custom pipeline (as is normal at Netflix / LinkedIn / Pinterest / Meta / Google scale), evaluation lives next to it, not in a separate framework.

The right mental model: **the frameworks are for comparability with the external literature**. Your production evaluation is in-house. You use RecBole/Cornac/Elliot once per quarter to confirm that your in-house numbers match the literature's conventions and that no methodological drift has accumulated.

## Framework hazards to recognise

- **Default sample-based evaluation.** Older RecBole versions and some Cornac protocols default to sampled evaluation; Krichene-Rendle (chapter 02) says this is wrong. Check the config — `eval_neg_sampling` should be `none` or `uniform` with a very large `n`, and the Krichene-Rendle correction should be applied to report "corrected sampled HR".
- **Default random split on sequential data.** All three frameworks offer random splits; for a sequential-recommendation task you want leave-last-out with a time cutoff. Explicitly configure.
- **Silent hyperparameter-budget asymmetry.** The default grids differ across models — the Mult-VAE grid may be 60 configs and the ItemKNN grid may be 15. Match them.
- **Dataset filtering silently changing between model runs.** RecBole and Elliot filter users / items by activity threshold; make sure the filter is the same across all baselines. "ItemKNN ran on 200K users, NeuMF ran on 180K users because of a different min-interactions config" is a common bug.
- **Framework version drift.** Pin framework versions in `requirements.txt` and the Elliot config. A RecBole minor-version bump can change default seeds and move leaderboard numbers by 0.5 – 1 %.

## A worked recipe

A representative "do this end-to-end" protocol combining the three frameworks:

1. **Week 1 — scoping with Cornac.** Install Cornac, load the dataset, train ItemKNN and BPR as rough baselines, train a prototype of the candidate. Confirm the candidate shows signal (within noise of a baseline is fine at this stage).
2. **Week 2 – 3 — matched-budget sweep with RecBole.** Install RecBole, configure a `config_template.yaml` with 6 – 8 baselines (ItemKNN, SVD, BPR, NeuMF, LightGCN, Mult-VAE) + candidate. Run a 50-config Optuna sweep per model on the training set with validation-NDCG@10 as the objective. Report the final test-set results as a RecBole leaderboard.
3. **Week 4 — formal readout with Elliot.** Author an Elliot YAML that fixes the hyperparameters chosen in week 2 – 3, runs the final test evaluation with 5 seeds, and generates the per-pairwise statistical-test table. Attach this output to the launch proposal.
4. **Week 5+ — in-house re-check.** Re-run the candidate in the team's production training pipeline with the hyperparameters from the sweep. Confirm the in-house evaluation matches the Elliot numbers within noise. Proceed to the mod-107 chapter 10 OPE gate.

This recipe is heavyweight. For smaller surfaces or candidates that are obvious extensions of existing production models, the team can collapse weeks 2 – 4 into "run RecBole, attach result to proposal" without the full Elliot ceremony. The decision is a trade-off: ceremony scales with stakes.

## Summary

- **RecBole** is the broad baseline bank — 100+ models, matched-budget sweeps, best for "run everything and see the leaderboard".
- **Cornac** is the lean, research-workflow-friendly framework — fewer models, cleaner API, multi-modal-first, best for quick prototyping.
- **Elliot** is the config-pinned reproducibility-first framework — the right tool for the formal matched-baseline readout attached to a launch proposal or publication.
- All three default to full-catalogue evaluation post-2020 but still allow sampled evaluation; always verify the eval config and apply Krichene-Rendle correction if sampled is used.
- Pick by task: RecBole for breadth, Cornac for prototyping velocity, Elliot for publishable rigour. Compose rather than choose.
- Most industrial teams end up with in-house evaluation pipelines and use the frameworks as sanity-check instruments. That's the right pattern — the frameworks are for comparability with the external literature, not for production.
- Watch for version drift, default-sampled-eval, hyperparameter-budget asymmetry, and dataset-filter mismatch. Any of these invalidate a matched-baseline comparison.

Chapter 05 pivots to the online side of this module: the Kohavi-Tang-Xu *Trustworthy Online Controlled Experiments* standard — unit of randomisation, SRM detection, novelty and primacy, HTE, power / MDE, and sequential testing. Offline discipline (chapters 01 – 04) picks which candidates to A/B; online discipline (chapters 05+) says what to do with them when they get A/B traffic.
