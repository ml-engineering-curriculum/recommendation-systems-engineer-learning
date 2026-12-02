# exercise-04: A/B Power, MDE, and SRM

**Estimated effort:** 2 hours

## Objective

Build the three pre-A/B and during-A/B health checks a trustworthy A/B experiment requires: (a) a **power / MDE calculator** that answers "given this traffic and this expected effect, is the experiment powered?", (b) a **Sample Ratio Mismatch (SRM) detector** that flags contaminated experiments at launch, and (c) a **simulation harness** that demonstrates what happens to the false-positive rate when a team peeks at a fixed-horizon test.

By the end you should have a small `ab_tools.py` module that your team's launch-proposal template can import, plus an end-to-end demo that walks through what each tool catches.

## Prerequisites

- Chapter 05 of this module (Trustworthy A/B Experiments).
- Exercise 01 of this module (CI module; reuse Wilson CI and bootstrap).
- Python 3.10+, `numpy`, `scipy.stats`, `statsmodels` (optional, for `power` module cross-checks), `matplotlib`.

## Problem statement

### Part 1 — power / MDE calculator

Implement `ab_tools.power.py` with:

1. `required_n_per_arm(p_control, delta_relative, alpha=0.05, power=0.80) -> int` for Bernoulli outcomes (click rate, conversion). Compute from:
   ```
   p_treat = p_control * (1 + delta_relative)
   σ² ≈ p_control * (1 − p_control) + p_treat * (1 − p_treat)
   n = ((z_{α/2} + z_β)² * σ²) / (p_treat − p_control)²
   ```
2. `mde_for_n(p_control, n_per_arm, alpha=0.05, power=0.80) -> float` — inverse: given `n`, what's the smallest relative delta detectable at 80 % power?
3. `required_n_per_arm_continuous(sigma, delta_absolute, alpha=0.05, power=0.80) -> int` for continuous outcomes.
4. `mde_for_n_continuous(sigma, n_per_arm, alpha=0.05, power=0.80) -> float` — inverse for continuous.
5. Verify your implementations against `statsmodels.stats.power` or published reference values (e.g., for `p_control=0.1, delta=0.05, alpha=0.05, power=0.8`, expected `n ≈ 6279` per arm).

Package all four as a single CLI: `python -m ab_tools.power mde --p-control 0.1 --n-per-arm 50000` returns the MDE in absolute and relative percent.

### Part 2 — SRM detector

Implement `ab_tools.srm.py` with:

1. `srm_chi_square(observed_counts: dict, expected_ratios: dict) -> (chi2, p_value)` — standard chi-square goodness-of-fit for arm allocation.
2. `srm_alert(observed_counts, expected_ratios, threshold=0.0005) -> bool, msg` — returns `(fired, human-readable message)` with the chi-square statistic, degrees of freedom, p-value, observed vs. expected counts.
3. Unit tests covering: (a) clean 50/50 at large `n` → p ≈ 1; (b) 50.1/49.9 at `n = 10K` per arm → p > 0.0005 → no alert; (c) 50.3/49.7 at `n = 1M` per arm → p < 0.0005 → alert fires; (d) 50/25/25 three-arm with 50/50/25 expected → p very small → alert.

The alert message should be formatted like:

```
❌ SRM ALERT
   chi² = 15.42, df = 1, p = 8.6e-05 (threshold: 5e-04)
   observed arms:    control = 500 230 (50.02%), treatment = 499 770 (49.98%)
   expected ratios:  control = 50.0%,            treatment = 50.0%
   action: DO NOT READ THIS EXPERIMENT. Debug the pipeline for asymmetric filtering.
```

Make the output usable directly in a dashboard or Slack bot.

### Part 3 — peeking-rate simulation

Build `ab_tools.peek_sim.py`:

1. `simulate_fixed_horizon_type1(n_total, n_per_arm_at_each_checkpoint, true_delta=0, trials=10000) -> float` — simulates `trials` A/B experiments under the null (no effect, `true_delta=0`). At each checkpoint, the analyst peeks and stops if `p < 0.05`. Returns the empirical Type I error rate.
2. `simulate_bonferroni_correction(n_total, n_per_arm_at_each_checkpoint, k_checkpoints, trials=10000) -> float` — same but with Bonferroni correction (`α / k`). Confirm Type I rate ≈ 0.05.
3. `simulate_always_valid(n_total, n_per_arm_at_each_checkpoint, trials=10000) -> float` — use an mSPRT or always-valid p-value implementation (you can use `statsmodels` or a small hand-roll based on Johari et al. KDD 2017's formula). Confirm Type I rate ≈ 0.05 regardless of stopping time.

Produce a plot showing Type I rate as a function of number of peeks for: naive fixed-horizon, Bonferroni, always-valid. The naive line should climb from ~0.05 at 1 peek to ~0.30 at 10 peeks; the other two should stay flat at 0.05.

### Part 4 — composite demo

Build `demo.ipynb` or `demo.py` that walks a hypothetical launch proposal through all three tools:

1. **Launch planning.** Team wants to run an A/B on a ranker change. Historical CTR is 10 %. Available traffic is 50 K users per arm over 2 weeks. Expected effect from the pre-A/B gate is +1 % relative lift. Compute: is this powered? What's the MDE? (Expected: `n = 50 K, p_c = 0.10, delta_rel = 0.01` → MDE ≈ 0.5 %; a +1 % expected lift is comfortably above MDE.)
2. **During experiment.** After day 7, observed allocation is 50 300 vs. 49 700. Run SRM check. (Expected: p-value borderline; use the checker to decide.)
3. **Post-experiment analysis.** Observed CTR is 10.08 % (control) vs. 10.18 % (treatment) — a +0.99 % relative lift. Compute the standard two-sample test p-value and the Wilson-based confidence interval on the rate difference. Compare to the pre-registered MDE threshold.
4. **The peeking cautionary tale.** Show, via the Part 3 simulation, what the false-positive rate would have been if the team had been peeking daily throughout.

### Part 5 — deliverables

Place all files under `lessons/mod-110-evaluation-and-online-experimentation/exercises/exercise-04/your-work/`:

1. `ab_tools/power.py` — Part 1.
2. `ab_tools/srm.py` — Part 2.
3. `ab_tools/peek_sim.py` — Part 3.
4. `tests/` — unit tests for each.
5. `demo.ipynb` or `demo.py` — Part 4.
6. `results.md` — 1 page: the computed MDE for the hypothetical launch; the SRM diagnostic; the peeking Type I rates with the plot embedded; 3 – 5 sentences of analysis on why these tools belong in the launch standard.

## Starter guidance

- **The z-score constants are standard.** `z_{0.975} = 1.959964...`, `z_{0.80} = 0.841621...`. Hard-coding them to 4 decimals is fine; use `scipy.stats.norm.ppf` for exactness.
- **Bernoulli power formula has multiple variants.** The one in chapter 05 uses `σ²_c + σ²_t` separately; a slightly more conservative version uses `2 · p̄ · (1 − p̄)` with the pooled rate. Document which you implement; both are standard and agree to within a few percent.
- **Chi-square for two arms: df = 1.** For three arms, df = 2. The `scipy.stats.chisquare` function handles this; verify against hand-computed values.
- **SRM edge cases.** `expected_ratios` must sum to 1. If one arm has 0 observed users (bug territory), the chi-square is undefined; the detector should return a clear diagnostic message, not crash.
- **mSPRT implementation.** Johari-Pekelis-Walsh KDD 2017 gives the formula. For a difference-of-proportions test:
  ```
  R_t = exp( (t · (δ)² / (2σ²)) − (δ · S_t / σ²) )
  ```
  where `δ` is the alternative effect size, `S_t` is the cumulative treatment-control difference, `σ²` is the known / estimated variance, and `R_t` is the running likelihood ratio. Reject the null when `R_t > 1/α`. This is more complex than fixed-horizon; a simpler alternative is the always-valid confidence sequence from Howard et al. — pick whichever you can implement cleanly in ~20 lines.
- **Type I simulations should be fast.** `trials = 10 000` of a Bernoulli-outcome A/B at `n = 10 K` is a few seconds in vectorised NumPy. Avoid per-trial Python loops; generate all trials in a single matrix.

## Acceptance criteria

- All four power functions in Part 1 implemented and cross-verified against `statsmodels.stats.power` or published values within 1 %.
- SRM detector produces correct alerts on all four Part 2 test cases.
- Peek simulation reproduces the expected pattern: naive Type I rate climbs with peek count; Bonferroni and always-valid stay near `α`. Plot attached.
- Demo walks through planning, SRM, analysis, and peeking caution.
- `results.md` connects the tools to the launch standard — why each belongs in the pre-A/B and during-A/B protocol.

## Stretch goals

- Add cluster-randomised power analysis: given `k` clusters per arm, within-cluster variance `σ²_within`, and between-cluster variance `σ²_between`, compute the required `k` for a given MDE. This foreshadows chapter 07.
- Add sequential-testing power analysis: given `k_max` checkpoints with alpha-spending function (Pocock, O'Brien-Fleming), compute the per-check thresholds and the final effective `n`.
- Add a "post-hoc power" calculator and write 2 – 3 sentences on why post-hoc power is methodologically fraught (hint: it's a function of observed effect, which recovers from significance; not useful for inference).
- Simulate an experiment with asymmetric novelty (treatment arm has +5 % day-1 novelty bump decaying to +1 % by day 14). Show what the day-3 and day-7 reads say vs. the day-14 truth.
- Extend SRM detection to handle *post-filter* ratios (log the pre-filter and post-filter counts separately; the two chi-square tests catch different bugs).
- Integrate with a real experiment-platform output format (CSV from an A/B dashboard) and build the health check as a GitHub Action that runs on every experiment-report PR.
