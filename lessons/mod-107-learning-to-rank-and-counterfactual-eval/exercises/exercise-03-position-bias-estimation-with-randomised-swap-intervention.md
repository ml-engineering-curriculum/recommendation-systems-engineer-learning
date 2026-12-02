# exercise-03: Position-Bias Estimation with Randomised-Swap Intervention

**Estimated effort:** 3 hours

## Objective

Simulate a RandPair / randomised-swap intervention on top of a known ranker policy, estimate position propensities `θ_k` from the resulting data, and cross-validate the estimates against an online-logged EM estimator run on the same data. The output is a propensity profile `θ₁, ..., θ_K` suitable for feeding into IPS-LTR (exercise 04) and SNIPS / DR (exercise 05), plus a validation report showing the two estimators agree (or disagree, honestly).

This is the exercise where chapters 05 – 06's theory becomes a working propensity pipeline. The techniques are deliberately simulated — we construct a world with a *known ground-truth* position-bias profile so you can grade your estimators — but the recipe you build transfers directly to production logs.

## Prerequisites

- Chapters 05 (PBM, cascade, trust bias) and 06 (RandPair + online-logged estimation) of this module.
- Exercise 01 of this module (LightGBM `lambdarank` on MSLR-WEB10K).
- Python 3.10+, `numpy`, `pandas`, `scipy`, `scikit-learn`. No GPU needed.
- The `train.txt` and `vali.txt` splits of MSLR-WEB10K from exercise 01.

## Problem statement

Build a simulator that:

1. Takes MSLR-WEB10K queries as the "request stream".
2. Uses the LambdaMART model from exercise 01 as the "production ranker" `π₀`, which produces a ranked top-K list per query.
3. Generates clicks under a **known ground-truth** click model (PBM with a fixed `θ_k^*` profile) applied to the editorial relevance grades.
4. Supports a RandPair intervention: on an intervention slice, swap two uniformly-random positions in `π₀`'s output before showing the list.

Then estimate `θ_k` **two ways** on this synthetic data:

- From the intervention slice using the RandPair identification (chapter 06 Wang 2018 adjacent-swap variant).
- From the whole log using EM on the PBM (chapter 06 Wang 2016 SIGIR).

Compare both estimators to the ground-truth `θ_k^*` and to each other. Report the error of each estimator, variance from bootstrap resampling, and the agreement between the two methods.

## Requirements

### Part A — the simulator

1. Load the trained LambdaMART model from exercise 01 and apply it to MSLR-WEB10K vali / test queries, producing per-query ranked lists.
2. Define a ground-truth propensity profile. Start with `θ_k^* = 1 / (1 + k/2)` for `k ∈ {1, ..., 20}` (chapter 05 suggests a `1/(a+bk)` shape is realistic). Store the array.
3. For each `(query, top-20-position)` pair the model produces, simulate a click:
   - Let `grade = editorial grade of the item shown at position k`.
   - `r = grade / 4.0` (normalised relevance, assuming graded-relevance ∈ {0,1,2,3,4}).
   - `θ_k = θ_k^*` (ground truth).
   - `click ~ Bernoulli(θ_k · r)`.
4. Define an intervention slice: `p = 2 %` of queries get the RandPair treatment (swap two uniformly-chosen positions in the top-20). Record a column `is_intervention ∈ {0, 1}` per log row.
5. Materialise the simulated log as a pandas DataFrame with columns: `qid, position_shown, item_id, grade, click, is_intervention`.

### Part B — RandPair propensity estimator

On the intervention slice only, estimate `θ_k^*` using the identity from chapter 06:

```
θ̂_k^RandPair = CTR_k / CTR_1
```

where `CTR_k = (sum of clicks at position k) / (sum of impressions at position k)` within the intervention slice.

1. Report per-position click counts, impression counts, and empirical CTR.
2. Compute the estimated `θ̂_k^RandPair` for `k ∈ {1, ..., 20}`.
3. Bootstrap-resample queries with replacement (1000 bootstrap samples) and report a 95 % CI for each `θ̂_k`.

### Part C — Online-logged EM propensity estimator

On the *full* log (both intervention slice and production slice), run the chapter-06 Wang 2016 SIGIR EM algorithm for the PBM. In outline:

1. Initialise `θ_k^{(0)}` uniform (say, `0.5` for all k) and `r_{qi}^{(0)}` as the empirical click rate of item `i` on query `q`.
2. E-step: for each log row, compute `P(relevant | clicked, position)` and `P(relevant | not clicked, position)` under the current `(θ, r)`.
3. M-step: update `θ_k` as the average examination probability over all rows at position `k`; update `r_{qi}` as the average relevance over all logged exposures of `(q, i)`.
4. Iterate until `||θ^{(t+1)} − θ^{(t)}||` < tolerance.

Report the converged `θ̂_k^EM` and compare to `θ̂_k^RandPair` and the ground-truth `θ_k^*`.

### Part D — Agreement analysis

For each `k`, compute:

- Relative error of RandPair: `(θ̂_k^RandPair − θ_k^*) / θ_k^*`.
- Relative error of EM: `(θ̂_k^EM − θ_k^*) / θ_k^*`.
- Cross-method disagreement: `(θ̂_k^RandPair − θ̂_k^EM) / θ̂_k^RandPair`.

Report these as a table and as a line plot. Discuss (in `results.md`) which estimator is more accurate, which has lower variance (using the bootstrap CIs from Part B), and what range of positions is identifiable with each method.

### Part E — sensitivity analysis

Rerun the simulator with two variations to see which estimator is more robust:

1. **Smaller intervention slice** — `p = 0.5 %` instead of 2 %. RandPair variance should blow up; EM should be relatively unaffected because it uses the whole log.
2. **Deterministic production policy** — reduce stochasticity in `π₀` by always picking the LambdaMART argmax (no position noise even across queries that share items). EM's identification should suffer; RandPair should be unaffected.

Report the two sensitivity results in the same table format as Part D.

### Part F — deliverables

Place all files under `lessons/mod-107-learning-to-rank-and-counterfactual-eval/exercises/exercise-03/your-work/`:

1. `simulator.py` — the click simulator + intervention injection.
2. `randpair.py` — the RandPair propensity estimator + bootstrap CIs.
3. `em.py` — the online-logged EM estimator.
4. `experiment.py` — runs the main comparison + the two sensitivity experiments.
5. `results.md` — the three comparison tables, two line plots, and 3 – 5 sentences of analysis.

## Starter guidance

- **Get the simulator right first.** Verify that `mean(θ_k · r)` equals empirical CTR at position `k` on the simulated log. If not, your simulator has a bug and nothing downstream will work.
- **Start the EM from multiple initialisations.** The PBM likelihood has local optima; run 5 random inits and report the spread.
- **RandPair identification requires expected relevance to be equal across swapped positions.** Verify by computing `mean(grade | position=k, is_intervention=1)` — should be approximately constant across `k`.
- **Expect EM to over-smooth at the tail.** With few observations at positions 15 – 20, EM's `θ̂_k` will drift toward the prior. Note this in your analysis.

## Acceptance criteria

- All five deliverables present under your working directory.
- RandPair relative error is **under 20 %** for `k ∈ {1, ..., 10}` on the 2 % intervention slice.
- EM relative error is **under 30 %** for `k ∈ {1, ..., 10}` on the full log.
- The bootstrap CIs on RandPair are **monotonically increasing in k** (variance grows at the tail because fewer impressions at low-propensity positions).
- The sensitivity analysis shows the expected pattern: RandPair degrades with smaller slice, EM degrades with deterministic `π₀`.
- `results.md` names at least one specific `k` where the two estimators disagree by > 20 % and offers a plausible explanation.

## Stretch goals

- Implement the **adjacent-swap** variant (Wang et al. WSDM 2018) and compare to the uniformly-random-swap variant. Does adjacent-swap identify all `θ_k` with less UX cost?
- Extend the simulator to a **trust-bias** ground truth (chapter 05) with `ε⁻_k > 0` at low positions. Rerun both estimators; confirm PBM-identification systematically over-estimates `θ_k` at the top.
- Replace the EM with **Regression EM** (Wang et al. SIGIR 2018) — use a small LightGBM reward model in place of the per-`(q, i)` latent `r`. Compare computational cost and estimate accuracy.
- Implement a **traffic-sizing calculator**: given a target 10 % relative error on `θ_20`, how large must the intervention slice be? Report the answer as a function of surface characteristics (CTR, impression volume).
- Replay the exercise on **real production logs** if you have access; compare the estimated `θ_k` profile to published web-search profiles (Joachims 2007, Chapelle 2012) and name the surface-specific shape.
