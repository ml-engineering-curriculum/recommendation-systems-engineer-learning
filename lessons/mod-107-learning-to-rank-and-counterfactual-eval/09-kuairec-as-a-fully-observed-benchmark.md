# KuaiRec — A Fully-Observed Benchmark for Off-Policy Evaluation

## Motivation

Chapters 05 – 08 built click-model factorisations, propensity estimators, and off-policy evaluation estimators. Each of them is a *correction* that assumes something about the unobserved: how exposure depends on position (PBM), how examination cascades (cascade model), how the target policy's reward would compare to the logging policy's (DR). None of these corrections is *testable* on the data used to compute them — the whole point of the correction is that the ground-truth counterfactual outcome is missing.

The obvious validation move is: *find a dataset where the counterfactual is not missing*. A dataset where a sub-population of users saw essentially every item in the catalogue, so that for every `(user, item)` pair in that sub-population, you have a real observed outcome under real exposure — not a biased sample. That dataset, in 2022, became available: **KuaiRec** (Gao, Li, Xia, Wang, Pan, Chen, *KuaiRec: A Fully-observed Dataset for Recommender Systems*, CIKM 2022), a short-video-platform (Kuaishou) log with a "fully-observed" submatrix.

This chapter is about KuaiRec: what it is, why it is unique, how to use it to validate OPE estimators, and what the limits of that validation are.

## What KuaiRec contains

The dataset (Gao et al. CIKM 2022):

- **A "big matrix"** of ~12.5 M interactions between ~7 K users and ~10 K items (short videos). This is standard recsys-log shape: users engaged with some items, didn't engage with others; most of the matrix is unobserved.
- **A "small matrix"** of **~4.7 M interactions between 1 411 users and 3 327 items**. The crucial property: within this small matrix, *every one of the 1 411 users was shown essentially every one of the 3 327 items* (via a dedicated collection campaign on the Kuaishou app). The matrix is **≥ 99 % observed** — a near-complete `user × item` rating matrix.
- **Features** — user demographics, item category / tag metadata, timestamps of every interaction.
- **Rich outcome signals** — watch-ratio (fraction of the video watched), click, like, comment, share. Not just a binary click.

The "fully observed" property is what makes KuaiRec unique. On every other large-scale public recsys dataset (MovieLens, Amazon Reviews, Yahoo! Music R1 / R2, even the "random" test slice of Yahoo R3), the logged outcomes are partial — users see what the platform showed them. KuaiRec's small matrix has essentially full exposure on a small sub-population. (The exact 99.6 % density — not 100 % — is because some users had blocked certain authors; see the [KuaiRec dataset site](https://kuairec.com/) and [Gao et al. 2022](https://arxiv.org/abs/2202.10842).)

## Why "fully observed" matters for OPE validation

The standard OPE setup is:

1. Logs come from policy `π₀`.
2. You want to estimate `V(π̂)` for candidate `π̂`.
3. You use an estimator (IPS, SNIPS, DR, ...).
4. You compare the estimate to... **nothing**. The ground truth `V(π̂)` is unobservable; `π̂` was never deployed.

With a fully-observed dataset, step 4 becomes feasible:

1. Treat the fully-observed `(user × item)` matrix as **ground truth of what happens when every user sees every item**.
2. Simulate any logging policy `π₀` by **down-sampling** the fully-observed matrix: for each user, retain only the items `π₀(a | x)` would have exposed.
3. Simulate a target policy `π̂` similarly.
4. Compute `V(π̂)` **directly** from the fully-observed matrix (since every `(u, π̂(u))` pair has an observed reward).
5. Run your OPE estimator on the down-sampled "`π₀`-simulated" logs.
6. Compare the estimator's output to the ground-truth `V(π̂)`.

The comparison tells you, for a given propensity model and estimator variant, **how much error** the OPE adds compared to the oracle. That is the validation loop you can't run on any other public recsys dataset.

## A concrete validation protocol

Using KuaiRec's small matrix:

### Step 1 — define the "ground truth" reward function

Pick one outcome signal — say, **watch-ratio** (a continuous value in `[0, 1+]` where 1 means the video was watched to completion). Define the reward for `(user u, item i)` as the watch-ratio from the small matrix. Call this `r*(u, i)`.

### Step 2 — construct a target policy `π̂`

Train a candidate ranker on the big-matrix data (standard LTR training as in chapters 03 – 04). For each user, let `π̂(· | u)` be a top-K policy from the ranker.

Compute the **oracle policy value**:

```
V_oracle(π̂) = (1 / |U|) Σ_u (1/K) Σ_{i ∈ π̂(u)} r*(u, i)
```

This is only possible because of the fully-observed small matrix — in any other dataset, most `r*(u, π̂(u))` would be missing.

### Step 3 — simulate a logging policy `π₀` and down-sample

Pick a logging policy `π₀` with known propensities (e.g., stochastic top-K of a worse ranker; or a mixture with ε-greedy exploration; or a uniform-random floor). For each user in the small matrix, retain in the simulated log only items that `π₀` would have shown that user, with the observed reward `r*(u, i)`.

### Step 4 — compute OPE estimates

On the simulated log, compute IPS, SNIPS, DR, SNDR estimates of `V(π̂)`. Each estimator uses the known propensities from step 3 and (for DR) a reward model trained on the log.

### Step 5 — compare to the oracle

Report `|V̂_estimator(π̂) − V_oracle(π̂)|` for each estimator. The estimator with the lowest error — and especially the estimator whose bootstrap CI covers `V_oracle(π̂)` reliably across many choices of `π₀, π̂` — is the right one for your production launch gate (chapter 10).

This is the protocol the KuaiRec paper itself runs; follow-up OPE benchmarking papers (Saito et al. OBP) run essentially the same protocol on different datasets.

## What KuaiRec teaches

Three practical lessons from running the validation protocol:

### 1. SNIPS is dramatically more trustworthy than IPS

On realistic KuaiRec setups (logging policy with modest exploration, target policy a mild improvement over logging), IPS variance can make the 95 % CI span `[−2×V_oracle, +2×V_oracle]`. SNIPS tightens this by one to two orders of magnitude while keeping the mean within a few percent of oracle. This replicates the Swaminathan & Joachims NeurIPS 2015 claim empirically.

### 2. DR beats SNIPS when the reward model is reasonable

A DR estimator with a shallow MLP as the reward model (trained on the down-sampled log) typically has lower MSE than SNIPS, even when the reward model has substantial RMSE. The "doubly-robust" property delivers on the dataset where you can measure it.

### 3. Propensity mis-estimation hurts more than reward-model mis-estimation

If you intentionally corrupt the known propensities (multiply them by a random factor per position), IPS / SNIPS degrade quickly; DR degrades more slowly because the direct-method term is unaffected. This is important for the pre-A/B launch gate: the biggest operational risk is a propensity-estimation bug, not a reward-model bug.

These three directional findings follow from the validation experiments in the [KuaiRec paper](https://arxiv.org/abs/2202.10842); the exact numeric magnitudes depend on the propensity model, reward-model, and subset of the small matrix you use.

## Other datasets with partial counterfactual structure

KuaiRec is the dataset with the most complete fully-observed structure. Three others with *partial* structure:

- **Yahoo! R3 Music Ratings.** Has a 5 400-user MCAR (missing completely at random) test slice — users were asked to rate randomly-selected songs. Smaller than KuaiRec's small matrix and limited to the music domain, but older and cited widely.
- **Coat Shopping.** Schnabel et al. ICML 2016 constructed this: 290 users rated 24 explicitly-shown items (MCAR training) plus a sub-set of their own choice (MNAR). Tiny; good for didactic purposes, not realistic.
- **Open Bandit Dataset (OBD).** Saito et al. NeurIPS 2021. Logs from the ZOZOTOWN fashion retailer with **known logging-policy propensities** — because the log was produced by an explicitly-stochastic Thompson-sampling policy with recorded propensities. Not fully-observed but with reliable propensities, which is the second-best thing.

The level-40 engineer should recognise KuaiRec as the modern first choice, OBD as the modern second choice, and Yahoo R3 / Coat as the didactic baselines.

## The limits of KuaiRec validation

Three honest caveats:

- **The small matrix is small.** 1 411 users × 3 327 items is a *single-platform, single-vertical* sample. Validating your OPE estimator against KuaiRec gives confidence that *on this surface* your estimator is honest; it doesn't guarantee the same estimator works on a different platform. The methodology transfers; the specific numbers don't.
- **Fully-observed ≠ unconfounded.** The small matrix was collected by showing every user every item, but the *ordering* of exposures and the user state at the time of each exposure still varies. Users who saw item `A` before item `B` may have been primed differently than users who saw `B` first. KuaiRec's protocol minimises this, but a residual confounding layer exists.
- **Short-video outcomes are not click-only.** Watch-ratio is a richer signal than click, but it also has its own biases — users abandoning a boring video early produce the same watch-ratio as users who watched the first seconds attentively. Some careful outcome-definition work is needed before trusting the reward.

A level-40 engineer should run the KuaiRec protocol once as part of the module's exercises, understand the limits, and not over-generalise.

## Using KuaiRec for training, not just evaluation

Beyond OPE validation, KuaiRec is also a good *training* benchmark for recsys models that need full exposure assumptions:

- **Unbiased MF training.** The fully-observed small matrix lets you train a matrix factorisation model with "every rating observed" semantics, as a gold-standard comparator to the biased big-matrix MF.
- **Counterfactual data augmentation.** Combine big-matrix training with small-matrix oracle labels for a hybrid training signal.
- **Fairness and diversity analysis.** Because every user saw every item, bias in the recommender's choices can be attributed cleanly to the model rather than to exposure limits. mod-112 (fairness) will revisit this.

## Summary

- KuaiRec (Gao et al. CIKM 2022) contains a "small matrix" of ~1 411 × 3 327 users × items with ≥ 99 % density — the first large public recsys dataset with a fully-observed submatrix.
- The fully-observed property lets you *validate* OPE estimators: compute oracle policy value directly, then compare OPE estimates computed on simulated down-sampled logs. The error margin is the estimator's real-world trustworthiness.
- Lessons from the validation protocol: SNIPS is orders-of-magnitude lower variance than IPS; DR beats SNIPS when the reward model is reasonable; propensity mis-estimation is more damaging than reward-model mis-estimation.
- Yahoo! R3 (MCAR music ratings), Coat Shopping (ICML 2016 clean MCAR), and Open Bandit Dataset (ZOZOTOWN known-propensity logs) are the next-best choices when KuaiRec isn't the right fit.
- Caveats: small-matrix size, residual confounding, and outcome-signal subtleties. Validate once, transfer methodology not numbers.
- KuaiRec is also useful as an unbiased training benchmark, hybrid counterfactual augmentation, and fairness/diversity analysis platform (mod-112).

Chapter 10 composes everything in the second half of the module — click models, propensities, IPS-LTR, SNIPS/DR, KuaiRec-validated estimators — into the **pre-A/B offline launch gate**. That gate is the artefact chapter 01 promised and the module's deliverable.
