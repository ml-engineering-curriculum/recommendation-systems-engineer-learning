# The Dacrema Reproducibility Standard

## Motivation

Chapter 02 showed that sampled-evaluation drift was a major source of unreliable claims in the neural-recsys literature. But sampled metrics were only part of the story. The deeper problem — surveyed by Maurizio Ferrari Dacrema, Paolo Cremonesi, and Dietmar Jannach in **"Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches"** (RecSys 2019, Best Paper; extended in a 2021 ACM TOIS article) — was a systematic failure of the field's evaluation discipline. The authors re-ran 18 neural-recsys papers from the top venues of 2015 – 2018 and found that for 11 of 18 the claimed improvement either (a) did not replicate at all, or (b) was matched or beaten by a simple, well-tuned classical baseline (ItemKNN, user-based KNN, pure SVD, a popularity-weighted model).

The paper's diagnosis is not "neural models are bad". It is "the evaluation discipline that produced those papers was inadequate to distinguish real improvements from artefacts". The specific discipline failures:

- **Weak or untuned baselines.** Papers compared a 10-hyperparameter-swept neural model against a baseline with default hyperparameters.
- **Unmatched hyperparameter budgets.** The neural model got 100 config runs on a validation set; the baseline got 1 default run.
- **Inconsistent data splits.** Different papers on the same dataset used different splits, so cross-paper comparisons were impossible.
- **Missing or inadequate ablations.** No table decomposing what part of the proposed architecture actually drove the gain.
- **Sampled evaluation** (chapter 02) compounded on top of all of the above.

The paper proposed a corrective **reproducibility standard** that has since become the floor for publishable and shippable recsys claims. For a level-40 engineer, this standard is the launch-gate's methodological backbone: before any A/B, before any pre-A/B offline gate (mod-107 chapter 10), a candidate model should be able to clear the Dacrema checklist. If it can't, the organisation is risking a repeat of the 2015 – 2018 literature's mistakes.

## What the standard requires

Six requirements that compose into a single practice:

### 1. Matched baselines — tune your baselines to their quality ceiling

For every candidate the team proposes, run **at least three classical baselines** on exactly the same data split, with exactly the same hyperparameter-search budget:

- **ItemKNN** (item-based k-nearest neighbours with cosine, Pearson, or asymmetric similarity). Standard k ∈ {5, 10, 25, 50, 100, 200}, normalisation on/off, shrinkage ∈ {0, 10, 100, 1000}. ItemKNN is the single baseline that most often matches or beats neural models on standard benchmarks.
- **Pure SVD / FunkSVD / MF** (plain matrix factorisation with regularised SGD or ALS). Standard d ∈ {16, 32, 64, 128}, λ ∈ {0.001, 0.01, 0.1, 1.0}.
- **A random baseline** or **a popularity baseline**. Not optimised — these are the floor. If a candidate doesn't beat popularity by a wide margin, there is nothing to discuss.

The matched-baseline rule has teeth: if your proposed model does NDCG@10 = 0.47 and your "quickly tuned" ItemKNN does NDCG@10 = 0.42, you cannot claim the +11 % improvement until a **properly tuned** ItemKNN is run and reported. Dacrema et al. showed that properly tuned ItemKNN frequently hits `0.46 – 0.48` on these benchmarks — i.e., parity with or beating the claimed-neural result.

### 2. Matched hyperparameter search — equal budgets, same protocol

The proposed model and every baseline must be tuned with the same **hyperparameter-search budget** (number of configs tried) and the **same validation protocol** (same held-out slice, same metric). "We tuned our model with 100 configs but used ItemKNN's default hyperparameters" is disqualifying. "We swept 50 configs for each" is the minimum. Bayesian-optimisation tools like Optuna, Ax, and Ray Tune make equal-budget search cheap to set up; the engineering cost is low and the methodological payoff is enormous.

For large neural models where 100 configs is genuinely infeasible, document the budget asymmetry and compute a conservative confidence bound on the baseline — e.g., "ItemKNN was tuned with 50 configs; the neural model with 20 configs; results are reported with the caveat that the baselines may be slightly under-tuned". Transparency about the gap is acceptable; silently reporting a 100-vs-1 comparison is not.

### 3. Matched data splits — reproducible, documented, time-aware

One of the paper's starker findings: multiple papers claimed improvements on MovieLens-1M but used subtly different splits (random 80/20 vs. leave-one-out, with/without warm-start user filtering, with/without implicit-feedback thresholding). Different splits produce different baseline numbers; cross-paper comparison was effectively meaningless.

The requirements:

- **Document the split protocol exactly.** "Leave-one-last-out per user with global cutoff time `T_cut`, min-interactions = 5, implicit-feedback threshold = any rating ≥ 1". Commit the split code or a seed to the repo.
- **Use the right split for the problem.** Sequential / next-item problems want **leave-last-out by user with a time-cutoff**; non-temporal collaborative-filtering can use random 80/20 with a fixed seed. **Never** mix the two.
- **Report dataset statistics after filtering.** `|U| after filter`, `|I| after filter`, interaction sparsity. These single-handedly explain many "improvement" claims — the filtered dataset was easier.
- **Publish the exact split.** Either a `splits.csv` file, a seed with deterministic generation, or a reference to an existing canonical split (e.g., KuaiRec's provided split, Open Bandit Dataset's split).

### 4. Ablations — one change at a time, with a table

Chapter 01's slate already requires ablation; the Dacrema standard makes it explicit as a launch floor. The ablation table must:

- Identify **each independent change** between the baseline and the proposed model (new feature, new loss, new backbone, new regularisation, new data).
- Report the proposed model **with each change individually disabled** and **with combinations**.
- Report the absolute metric and the delta vs. the strongest baseline.
- Include CIs on the deltas (chapter 01).

A proposed model that "only works as a whole" — i.e., every ablation shows the metric collapsing — is a warning sign. Either the architecture is a tightly-coupled improvement (acceptable, but the team must argue it) or the metric is noise-driven (likely). Interpretable ablations unlock interpretable launch decisions.

### 5. Multiple benchmark datasets — one benchmark is noise

A single benchmark result is weak evidence. The Dacrema paper's own re-evaluation used MovieLens-1M, MovieLens-20M, Pinterest, Amazon Movies-and-TV, Amazon Books, and others. Different datasets have different sparsity, different interaction distributions, different noise profiles. A model that genuinely improves on the problem should improve on ≥ 2 datasets of comparable class. A model that improves only on MovieLens-1M is dataset-specific or noise.

For the launch-gate context, "multiple datasets" means **multiple internal slices** (e.g., different surface variants, different user cohorts, different A/B markets) in addition to any public-benchmark replication. The rule of thumb: if the proposed model beats the baseline on only one of the three evaluation contexts you have access to, it is probably not shipping.

### 6. Statistical significance — CIs or bust

Chapter 01 covered this. Reports without CIs are disqualifying; single-seed reports are disqualifying; pairwise comparisons without paired bootstrap are disqualifying. The Dacrema paper is explicit: "a 0.5 % improvement without a confidence interval and without seed-variance disclosure is not evidence".

## The checklist as a launch-gate artefact

The level-40 engineer should carry the Dacrema checklist as a **machine-checkable pre-A/B artefact**. Example skeleton for a launch proposal:

```
=== Dacrema reproducibility checklist ===

[1] matched baselines
  ✓ ItemKNN tuned (50 configs, best: k=50, shrinkage=100, cosine)
  ✓ pure SVD tuned (50 configs, best: d=64, λ=0.01)
  ✓ popularity (no tuning needed)

[2] matched hyperparameter search
  ✓ candidate: 50 configs via Optuna, TPE sampler
  ✓ ItemKNN:   50 configs via Optuna, TPE sampler
  ✓ pure SVD:  50 configs via Optuna, TPE sampler

[3] matched data splits
  ✓ leave-one-last-out per user, T_cut = 2026-11-01
  ✓ min-interactions filter = 5
  ✓ split_code: scripts/splits/make_split_v3.py sha=…
  ✓ |U| = 2 148 331, |I| = 843 912, density = 1.7e-4

[4] ablation table
  ✓ 5 independent changes between candidate and production
  ✓ attached in results.md, with 95 % CIs on each row

[5] multiple evaluation contexts
  ✓ home_feed slice, search_results slice, cold_start slice
  ✓ (additionally) MovieLens-1M replication for cross-check

[6] statistical significance
  ✓ 5 seeds reported, mean ± std
  ✓ pairwise paired-bootstrap CIs vs. production and vs. ItemKNN
```

Attaching this to every launch proposal — and rejecting proposals without it — is how a team institutionalises the standard. It is also how organisations recover after a miss: a post-mortem that identifies a failed launch as "Dacrema checklist was not run" is a procedural fix, not a model-architecture debate.

## Interaction with the pre-A/B launch gate (mod-107 ch. 10)

The Dacrema checklist is a **methodological** gate; the mod-107 chapter 10 gate is an **empirical / counterfactual** gate. They compose, not substitute:

- **Dacrema asks:** "if I evaluated this model honestly, would the paper-style improvement claim hold?"
- **mod-107 ch. 10 asks:** "does this model, under off-policy evaluation with propensity weighting, improve the A/B metric we actually care about?"

A candidate must clear both. A candidate that clears Dacrema but fails off-policy evaluation has a valid offline improvement that does not transfer to the A/B metric (common: an offline-ranking-quality win that doesn't move engagement). A candidate that clears off-policy but fails Dacrema has a confidence problem — the win is suspect because the comparison methodology is not sound.

In mature teams the checklist is a step in the launch proposal's `README.md`; the OPE gate is a CI step that runs automatically on every candidate. Both outputs land in the same launch document.

## The paper's specific findings — what to take away

The Dacrema et al. paper walks through 18 specific neural recommenders (NeuMF, CDAE, Mult-VAE, Mult-DAE, CVAE, SpectralCF, ConvNCF, and others) across several benchmarks. Highlights:

- Of the 18, **11 are fully or partially beaten by well-tuned classical baselines** (ItemKNN, SVD, pure popularity). Several are beaten by `UserKNN` — a model older than most of the reviewers' graduate careers.
- The Mult-VAE (Liang et al. WWW 2018) is one of the models that **survives** the scrutiny — a properly tuned variational autoencoder for collaborative filtering is a legitimate improvement. The point is not "neural models never work" — it is "the field was not reliably distinguishing which ones work from which don't".
- In the 2021 extended version, the authors update the analysis with newer papers and find the pattern continues: a non-trivial fraction of recent neural claims fail replication under matched baselines.

The level-40 engineer should be able to cite the paper's title and year, name at least two of the 18 models that failed to beat ItemKNN, and name Mult-VAE as a model that did survive scrutiny.

## Pitfalls specific to this chapter

- **Baselines as checklist theatre.** Running an untuned ItemKNN and saying "we included baselines" misses the point; the baselines must be tuned to their ceiling. Ten minutes of Optuna on ItemKNN is a different experiment from `k=10, cosine, no shrinkage`.
- **Dataset-specific wins marketed as general.** A model that improves on MovieLens and not on Amazon or Pinterest is not a generally better model. Resist pressure to present a single-dataset win as a universal improvement.
- **Ignoring the 2021 extension.** The 2019 paper got attention; the 2021 TOIS extension refined the analysis and should be read together.
- **Over-correcting into "classical only".** Some teams, having read Dacrema, swing to "only ship ItemKNN and MF". This misses the opposite half of the paper: well-tuned neural recommenders (Mult-VAE, properly-matched two-tower retrievals, chapter 04's TF-Ranking neural rankers) are real. The standard is "evaluate honestly", not "neural models are suspect".
- **Confusing matched-budget with "equal wall-clock"**. A 100-config sweep of a 1-second ItemKNN takes 2 minutes; a 100-config sweep of a 10-hour neural model is impractical. Match the *number of validation-set configurations* and *the same early-stopping discipline*, not wall-clock.

## The exercise

Exercise 03 of this module is a two-paper reproducibility check: pick two recent neural-recsys claims (from the paper's catalogue or from a newer venue), re-implement them, run the Dacrema checklist against them (matched baselines, matched hyperparameter sweep, matched splits, ablations), and write a reproducibility report. The expected outcome is one replication (passes the checklist) and one that reveals a weakness (fails one or more items). This is practice for the level-40 engineer's actual job: being the person on the team who evaluates external claims before they are imported into the organisation's pipeline.

## Summary

- Dacrema, Cremonesi, and Jannach's RecSys 2019 Best Paper (extended in TOIS 2021) showed that a large fraction of neural recsys claims from 2015 – 2018 fail replication under honest evaluation.
- The six requirements — matched baselines, matched hyperparameter budgets, matched splits, ablations, multiple benchmarks, statistical significance — compose into a reproducibility standard that is now the methodological floor for recsys launch recommendations.
- The standard is a **machine-checkable artefact** that attaches to every launch proposal.
- It composes with mod-107's pre-A/B gate: Dacrema is the methodological gate, the OPE gate is the empirical gate; both must pass before A/B.
- Mult-VAE and well-tuned two-tower retrievals survive the critique. The point is "evaluate honestly", not "neural is bad".
- Benchmark frameworks (chapter 04) that bake the Dacrema protocol into default evaluation are the right starting point for new teams.

Chapter 04 turns this standard into tooling: the three canonical benchmarking frameworks — RecBole, Cornac, Elliot — that implement matched-baseline, matched-budget, matched-split evaluation out of the box. It names which framework earns its weight on which setting.
