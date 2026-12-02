# The Pre-A/B Offline Launch Gate

## Motivation

A/B tests are expensive. Running one requires a traffic slice (typically 5 – 50 % per arm), infrastructure for exposure recording and randomisation, operational attention to detect regressions, and — most costly — **real users exposed to the candidate policy**. On surfaces where the candidate turns out to be worse (the normal case; most candidates are worse), those users had a degraded experience during the test window.

For recsys teams shipping dozens of candidate rankers per quarter, the A/B tax compounds: a 2 %-per-arm test on a surface serving 100 M daily users means 2 M users degraded for a week per test, and most candidates don't ship. The cost per *shipped* model is 3 – 10× the cost per tested model.

The **offline launch gate** is the artefact that reduces this tax. It is a release checklist, grounded in off-policy evaluation, that candidates must clear before they get A/B traffic. Candidates that fail the gate are killed before they reach users; candidates that clear the gate enter A/B with high prior probability of actually shipping. A well-tuned gate drops the A/B kill rate from ~70 – 80 % (what a cold-launch pipeline looks like) to ~20 – 30 % (what a mature gate delivers), and reduces per-ship cost proportionally.

<!-- needs-research: The 70-80% → 20-30% claim is directional; teams like Netflix, Pinterest, and LinkedIn have published variations of this pattern. Lock in a specific citation if a reviewer wants a hard number. -->

This chapter composes everything in the second half of the module into that gate. By the end of the chapter the engineer can author the gate for their own surface and run a candidate ranker through it.

## What the gate is and is not

**Is:** a sequence of checks a candidate ranker has to pass offline before consuming A/B traffic. Each check has a quantitative threshold; failing any check kills the candidate at that step. The checks are grounded in the techniques from chapters 05 – 09: propensity-corrected training, DR / SNIPS evaluation, fully-observed validation.

**Is not:** a substitute for A/B. It is a *filter*. A candidate that clears the gate still has to prove itself in A/B before it ships; the gate just ensures A/B's job is "does this candidate actually move the metric by the margin OPE predicted?", not "is this candidate catastrophically broken?". The level-40 engineer should resist pitches that use the gate to skip A/B entirely — the gate's trustworthiness is conditional on assumptions (chapter 08's ESS, support, bootstrap CI) that A/B validates post-hoc.

## The gate, step by step

Six checks, roughly in dependency order. Each candidate ranker runs through all six.

### Check 1 — training-time health

Before any OPE, verify basic model health:

- **Validation NDCG@K** (or equivalent ranking metric) is strictly above the production model on a held-out log slice. Threshold: at least +0.5 % relative, which is approximately the detection floor of a well-sized A/B. If the candidate doesn't clear this, it has no business in A/B.
- **Calibration drift** is bounded. Compute `(sum predicted CTR) / (sum observed CTR)` on held-out data; a candidate drifting by more than ~5 % is suspect. Even if the ranker's ordering is better, downstream economic computations (ads, revenue forecasts) will mis-estimate.
- **Feature distribution drift** vs. production. Compute KL / PSI on key features between training and held-out; alert on anomalies. This catches training-serving skew (mod-103 ch. 07) before the candidate ships.

A candidate that fails this check is almost always a broken feature pipeline, not a bad model. Fix the pipeline, not the model.

### Check 2 — propensity estimates are current and validated

Verify the per-position propensities `θ_k` used for both training (chapter 07) and evaluation (chapter 08):

- **Age.** Propensities re-estimated within the last 4 – 8 weeks, depending on surface drift speed. Stale propensities silently invalidate everything downstream.
- **Cross-method agreement.** `θ_k` from the online-logged EM estimator agrees with `θ_k` from a RandPair / randomised-swap intervention within ~20 % relative. Divergence is a red flag.
- **Monotonicity + range sanity.** `θ_k` monotonically decreasing in `k`; `θ_K / θ_1` within a surface-appropriate range (web search: ~0.05 – 0.3; feed: ~0.1 – 0.5).

If these fail, the gate itself is broken — go back to chapter 06 before running any OPE estimates.

### Check 3 — off-policy evaluation of the candidate

For the candidate policy `π̂` and the logging policy `π₀` (production):

- Compute **SNIPS(π̂)** on the held-out log.
- Compute **DR(π̂)** on the held-out log (requires a reward model trained on the log).
- Compute **oracle sanity check:** SNIPS / DR applied to the *production policy itself* should reproduce the known live metric within tolerance (chapter 08 trustworthiness check).

Threshold: SNIPS and DR both > production's observed metric by a margin that exceeds the bootstrap 95 % CI. If both agree, confidence is high; if they disagree, debug — the disagreement usually points to either a propensity bug (chapter 06) or a reward-model bias (chapter 08).

### Check 4 — variance and support diagnostics

Not just "is the point estimate positive", but "is it *reliable*":

- **Effective sample size** `ESS = (Σ w)² / Σ w²` where `w = π̂ / π₀` are the importance weights. Threshold: `ESS / N > 0.1` as a minimum; `> 0.3` is comfortable.
- **Support violation.** Fraction of target-policy action-probability on actions with `π₀ = 0`. Threshold: `< 1 %`.
- **Importance weight tail.** `max(w) < some cap` (typically 100 – 1000 depending on surface). A candidate whose top-K actions are very different from production's drives weights to extremes, and the OPE estimate is noise.
- **Bootstrap 95 % CI on SNIPS and DR** is tight enough to discriminate vs. production. If the CI spans `[−2 %, +5 %]`, the +1.5 % point estimate is not actionable.

### Check 5 — KuaiRec-style fully-observed validation

Chapter 09 named KuaiRec as the dataset that lets you validate OPE estimators against an oracle. For the launch gate:

- **For the specific surface's OPE setup**, maintain a "KuaiRec-equivalent" validation — either (a) the real KuaiRec dataset as an off-vertical sanity check, (b) a periodic small-traffic intervention that produces a locally fully-observed slice (impractical for most teams), or (c) an in-domain MCAR holdout where feasible.
- **For each quarterly recalibration** of the OPE pipeline, run the validation protocol: estimate oracle `V(π̂_dummy)` for several `(π̂_dummy, π₀_dummy)` pairs on the fully-observed data; verify SNIPS / DR error margins are within tolerance (typically < 5 % relative).
- Gate check is pass/fail on the latest recalibration; if it hasn't been run in 90 days, treat the gate as untrusted.

### Check 6 — safety / responsible-recsys guardrails

Before shipping, verify the candidate doesn't violate guardrails that OPE doesn't cover:

- **Fairness and diversity constraints** (mod-112). Sub-group SNIPS / DR estimates should not regress a protected sub-group's experience.
- **Content-policy constraints.** Candidate's output distribution on sensitive categories doesn't drift.
- **Latency budget.** The candidate meets the serving-tier latency SLO (mod-111). A model that wins SNIPS by +3 % but adds 50 ms of serving latency usually isn't a net win.
- **Explainability / governance.** Model card updated, feature set audited, approval signatures from mod-103 chapter 08's model-card framework.

A level-40 engineer should recognise checks 1 – 5 as the *technical* gate and check 6 as the *organisational* gate. Both are necessary; neither is sufficient alone.

## The gate as a release artefact

### Format

The gate's output is a **release checklist document** attached to every ranker launch proposal. Each check has a pass/fail/debug status and the raw numbers behind the decision. Example skeleton (abbreviated):

```
candidate:        ranker-v47 (trunk @ sha a3f28e1)
surface:          home_feed
baseline:         ranker-v46 (production since 2026-09-15)
evaluation window: 2026-11-15 to 2026-11-30 (held-out)

check 1 — training health
  ✓ val NDCG@10: candidate 0.4721 vs. baseline 0.4674 (+1.00 %, p < 0.001)
  ✓ calibration drift: 0.998  (within ±5 %)
  ✓ feature PSI: all features < 0.1

check 2 — propensity status
  ✓ θ_k age: 23 days  (window: ≤ 56)
  ✓ RandPair vs. EM: max relative diff 11 %  (threshold: 20 %)
  ✓ monotonic, range 0.11 – 1.0  (surface expectation)

check 3 — OPE estimates
  ✓ SNIPS(candidate) = 0.3421  (production live: 0.3294; +3.9 %, 95 % CI [+2.1 %, +5.5 %])
  ✓ DR(candidate)    = 0.3387  (+2.8 %, 95 % CI [+1.5 %, +4.2 %])
  ✓ SNIPS(production replay) = 0.3301  (within tolerance of live 0.3294)

check 4 — variance / support
  ✓ ESS / N = 0.42
  ✓ support violation = 0.14 %
  ✓ max importance weight = 84
  ✓ both bootstrap CIs tight

check 5 — fully-observed validation
  ✓ last recalibration: 2026-10-22 (41 days ago)
  ✓ DR error vs. oracle (KuaiRec-equivalent): 3.1 %
  ✓ SNIPS error vs. oracle: 4.8 %

check 6 — safety / responsible
  ✓ no sub-group regression (SNIPS stratified by user-segment, item-category)
  ✓ p99 serving latency: +0.8 ms  (budget: +5 ms)
  ✓ model card updated, approvals present

recommendation: proceed to 10 % A/B
```

### Alternatives when a check fails

Not every failure means "kill the candidate". Specific recoveries:

- **Check 3 disagreement** (SNIPS and DR point different directions). Debug propensities and reward model separately on an intervention slice. Often the answer is "SNIPS is right, DR's reward model is overfitting" or vice versa.
- **Check 4 low ESS.** Candidate is too different from production. Either shrink the candidate toward production (interpolate the policy) or accept a wider A/B and tighter stopping rule.
- **Check 5 stale recalibration.** Re-run the fully-observed validation before promoting any new candidates.

### What the gate costs to build

Three roughly sequential phases:

- **Phase 1 (1 – 2 engineer-weeks).** Build the propensity estimator (chapter 06), the SNIPS and DR estimators (chapter 08), and the training-health checks (chapter 1 of this list). Ship the gate for one surface with a hand-authored checklist.
- **Phase 2 (2 – 4 engineer-weeks).** Add the KuaiRec-equivalent validation (chapter 5) and automate the gate as a CI step on every candidate launch PR.
- **Phase 3 (ongoing).** Integrate check 6 with the organisation's model-governance framework (mod-112). Periodically re-benchmark the gate against observed A/B outcomes to calibrate the thresholds.

A team that has done phases 1 – 2 is already past the industry median. Phase 3 is where teams differentiate.

## The gate and continuous training

mod-111 (serving, MLOps, continuous training) will cover the serving side of this. One handoff worth naming now: in a continuous-training pipeline, the gate runs on **every candidate checkpoint**, not just on explicit "launch proposals". Checkpoints that fail the gate are not promoted to serving; checkpoints that pass get rolled out gradually with monitoring. The gate becomes an **automated promotion filter**, not just a release checklist.

This changes the engineering reality: the gate must be *cheap enough* to run on every checkpoint (say, every 6 – 24 hours). That is why DR with a cached reward model, SNIPS computed on a sampled log slice, and propensity estimates re-used from the previous week are standard optimisations. A gate that takes 6 hours to run on a nightly training pipeline is fine; a gate that takes 3 days is dead on arrival.

## Failure modes of the gate itself

Three organisational pitfalls:

- **Overfitting the gate.** If every candidate ranker is trained with awareness of the gate's exact thresholds, teams start gaming the gate — e.g., training to maximise SNIPS directly while ignoring DR's divergent signal. Rotate held-out slices; compute the gate's metrics on data the training pipeline has not seen.
- **Gate-vs-A/B divergence.** Gate predicts +3 %, A/B shows −1 %. This happens; the appropriate response is a post-mortem on which check failed to catch the divergence (usually propensity mis-estimation or reward-model bias). Divergence is a *gate-improvement* signal, not a reason to distrust OPE in general.
- **Over-trusting the gate.** The single-largest mistake a team can make is to shrink A/B down (or skip it) because the gate "has been reliable for six months". A/B is the ground truth; the gate is an approximation. Shrink A/B when you have months of gate-A/B alignment data, not before.

## Summary

- The offline launch gate is a release checklist, grounded in OPE, that candidates must clear before consuming A/B traffic.
- Six checks in order: training health → propensity currency → SNIPS / DR estimates → variance & support diagnostics → fully-observed validation → safety / responsibility guardrails.
- Each check has a quantitative threshold; failing any check kills the candidate at that step; the whole gate outputs a release checklist with raw numbers.
- A well-tuned gate drops the A/B kill rate from ~70 – 80 % (cold launch) to ~20 – 30 % (mature gate). The savings compound across quarters.
- The gate's technical foundation is chapters 05 – 09: PBM / cascade / trust-bias click models, propensity estimation, IPS-LTR, SNIPS / DR / POEM estimators, and KuaiRec-style fully-observed validation.
- Phase 1 – 2 of the gate is 3 – 6 engineer-weeks to stand up; phase 3 is ongoing calibration against observed A/B outcomes.
- The gate does not replace A/B. It filters candidates so A/B's job is "verify the margin" rather than "kill the catastrophes". Keep A/B as ground truth; shrink it only after sustained gate-A/B alignment.

Chapter 11 draws the boundary to the `model-evaluation-engineer-learning` peer: what methodology-of-methodology depth lives there, and what mod-107 consumes rather than re-teaches.
