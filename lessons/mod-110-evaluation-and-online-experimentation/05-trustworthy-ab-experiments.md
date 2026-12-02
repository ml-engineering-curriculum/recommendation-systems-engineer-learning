# Trustworthy A/B Experiments — Kohavi-Tang-Xu

## Motivation

Once offline evaluation has narrowed the set of candidates to one or two that look worth real traffic, the launch-decision work moves online. A/B testing is the method: route a fraction of users to the candidate, compare the outcome metric between arms, decide to ship or kill. This chapter grounds the practice in the standard reference — Ron Kohavi, Diane Tang, and Ya Xu's **"Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing"** (Cambridge University Press, 2020), drawing on Microsoft's two decades of experiment-platform work and the KDD / WWW / KDD-ExP methodological literature.

Running an A/B test is easy. Running a **trustworthy** A/B test is not. The failure modes the chapter catalogues — wrong unit of randomisation, sample-ratio mismatch (SRM), novelty and primacy effects, heterogeneous treatment effects, under-powered designs, p-hacking via peeking — each silently invert the launch decision in a non-trivial fraction of experiments. Microsoft's internal data, reported in the Kohavi-Tang-Xu book, estimates that at any mature experimentation organisation, roughly **~1/3 of ideas that look promising offline move the online metric; roughly ~1/3 are flat; roughly ~1/3 are actively harmful**. Trustworthy design is what lets the team separate these three outcomes from each other — and from statistical noise — reliably.

By the end of this chapter the engineer can:

- Choose the unit of randomisation for a given surface (user, device, session, request) and defend the choice.
- Design an A/B with the right sample size and the right Minimum Detectable Effect (MDE), given the available traffic and the expected standard deviation.
- Detect and diagnose a Sample Ratio Mismatch — the single most common sign that an experiment is contaminated.
- Recognise novelty and primacy effects and name the mitigation (ramp-up, run longer, user-level warm-up).
- Decompose top-line results into Heterogeneous Treatment Effects by user segment.
- Apply sequential-testing rules (not just "stop when p < 0.05") correctly.

## Unit of randomisation — the first design decision

### What it is

The **unit of randomisation** is the atomic entity that is independently assigned to treatment or control. Every event, metric, and downstream analysis is grouped by this unit. The right choice depends on the surface and the metric:

- **User.** The dominant choice for consumer products. Every user is assigned a permanent treatment group (control or treatment) at first-touch or via a hash of the user ID. Every event the user generates is counted toward their arm's metric. Right when the metric is user-level (DAU, retention, user-week sessions, 30-day return rate) and when within-user correlation matters.
- **Device / cookie.** For products where users are not reliably identified (logged-out web, pre-login retail, some content sites), device or cookie is the randomisation unit. Introduces noise from multi-device users but is often the only option.
- **Session.** Used when the product is intrinsically session-based (one-off visits, search queries from logged-out users) or when the treatment is a per-session mechanism. Session-level is also the default for interleaving experiments (chapter 06).
- **Request / impression.** Finest grain. Right for low-stakes UI changes where between-user variance would dominate (button colour, latency-tier experiments). Wrong for recommender-quality experiments because the treatment "leaks" between requests from the same user and violates independence.

### Why the choice matters

Consider two candidate rankers on a feed surface. A per-request randomisation would give user U some requests from ranker A and some from ranker B. The user's feed experience is now a stochastic mixture; they may click less because the feed looks incoherent. The experiment measures the **mixture effect**, not the pure effect of either ranker. User-level randomisation is the right choice: every user experiences one ranker consistently for the whole experiment window.

The reverse direction also fails. For a very fine-grained latency experiment (measuring the effect of a 10 ms serving-tier change on CTR), user-level randomisation wastes power — the within-user variance in CTR is enormous and the between-user variance is dominant. A per-request design would be more powerful and the independence violation is small because a 10 ms latency change doesn't correlate with user behaviour.

### The rule

- **Recommender-quality / ranking experiments:** randomise at the user (or device) level. Full stop.
- **Low-stakes mechanism experiments (latency, UI chrome):** can randomise at a finer level, but only when the treatment effect is independent across units.
- **Marketplace / network-effect experiments:** user-level randomisation is *not* enough; use cluster or switchback designs (chapter 07).

## Sample size and Minimum Detectable Effect (MDE)

### The power formula

For a two-sided test at significance `α` and power `1 − β`, comparing two rates `p_c` (control) and `p_t` (treatment):

```
n_per_arm  =  ((z_{α/2} + z_β)² · (σ_c² + σ_t²)) / Δ²
```

For a Bernoulli outcome (click rate, retention, conversion) with `p_c ≈ p_t = p`:

```
n_per_arm  ≈  ((z_{α/2} + z_β)² · 2 p (1 − p)) / Δ²
```

Standard `α = 0.05` (two-sided), `β = 0.20`, giving `z_{α/2} = 1.96, z_β = 0.84`, so `(z_{α/2} + z_β)² ≈ 7.85`.

For continuous outcomes (revenue per user, watch time per session) with standard deviation `σ`:

```
n_per_arm  ≈  (7.85 · 2 σ²) / Δ²
```

The **Minimum Detectable Effect (MDE)** is the effect size the experiment is powered to detect:

```
MDE  =  (z_{α/2} + z_β) · sqrt(2 σ² / n_per_arm)
```

For given traffic `n`, the MDE is the smallest true effect that will be detected with 80 % probability. For a given desired MDE, `n_per_arm` is computed up front — not after the data comes in.

### Why this matters

A/B designs that are run without MDE analysis are effectively "run until something looks significant". Two common failure modes:

- **Under-powered design.** Team designs an experiment with 1 % of traffic per arm (10 K users per arm per day over a week = 70 K per arm). Expected effect is +0.5 % CTR. Standard deviation at `p = 0.1` is `≈ 0.3`. MDE is approximately `(2.8) · sqrt(2 · 0.09 / 70 000) ≈ 0.005 = 0.5 %`. The expected effect is *at* the MDE; the experiment has ~50 % chance of detecting a real +0.5 % effect even if one exists. The team runs the experiment, sees a flat result, concludes "no effect", and kills a candidate that was actually a +0.5 % win.
- **Over-powered design.** Team runs a 20 % / 20 % split for six weeks to detect a +0.05 % effect. 40 % of traffic was degraded (or at best unchanged) for six weeks to measure a smaller gain than the business meaningfully cares about. Expensive.

### How to actually compute

Before any A/B launch, compute (a) the historical standard deviation of the outcome metric from a comparable past period, (b) the expected effect size from the offline pre-A/B gate, and (c) the available traffic. Solve for either `n` or MDE. If `MDE > expected_effect`, the experiment is under-powered — either increase `n`, extend the window, or reduce variance (chapter 06's CUPED).

The rule of thumb: **plan for `MDE ≤ 0.5 × expected_effect`**. At parity between MDE and expected effect, you have ~50 % detection probability. At MDE = 0.5× expected effect, you have ~80 %+.

## Sample Ratio Mismatch (SRM)

### What it is

Sample Ratio Mismatch is the condition where the observed arm allocation deviates from the designed allocation. If the design is 50/50 and the observed is 50.3/49.7 at `n = 10⁶` users per arm, this is a highly statistically significant deviation (chi-square p < 10⁻⁸) and it means **something is wrong with the experiment that invalidates the metric reads**.

The paper the community cites is Fabijan et al.'s *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments* (KDD 2019), which catalogues the causes.

### Why it matters

SRM does not usually mean "the randomiser is broken". It usually means that a **downstream filter** is treating arms asymmetrically. Possible causes:

- **Logging filter applies differently.** Treatment arm's logs include a new field that fails a schema check and the row is dropped; control's rows are preserved. Treatment's count is systematically lower.
- **Timeout / latency filter.** Treatment adds 50 ms of serving latency; a 500 ms global timeout kicks in for a few percent of treatment requests; those users' sessions are truncated and their metrics are not counted. Treatment's tail users are missing.
- **Bot / fraud filter.** Treatment ranker surfaces more low-reputation items; the fraud filter removes those sessions preferentially.
- **Caching asymmetry.** Control arm hits a warm cache; treatment arm builds the cache on-the-fly for the first few hours; early users in treatment are in a cold-cache regime that affects their metrics.

In each case, the control and treatment arms are no longer **comparable populations**. Even if the point estimate looks positive, the number is a mixture of the treatment effect and the asymmetric filtering effect; the launch decision is invalid.

### How to detect

Compute the chi-square statistic for the observed vs. designed allocation at each experiment ramp:

```
χ²  =  Σ_i  (observed_i − expected_i)² / expected_i
```

With 2 arms, 1 degree of freedom; p-value from the chi-square distribution. Alert on `p < 0.0005` as the standard tight threshold — SRM is *always* a problem, so the false-positive cost of a stricter threshold is just "investigate one more time per quarter"; the false-negative cost is "shipping a bad result".

### How to debug

When SRM fires:

1. **Partition by time.** Is the SRM constant or did it start at a specific wall-clock moment? A step change points to a config deploy or a cache invalidation.
2. **Partition by funnel step.** Where in the request pipeline does the ratio diverge? Compare raw assignment, post-first-event, post-login, post-metric-computation. The step where ratio goes from 50/50 to 50.3/49.7 is the culprit.
3. **Partition by segment.** If one user segment has clean 50/50 and another has 48/52, the segment-specific logic is at fault.
4. **Never debug by re-running the experiment.** Resuming a SRM-contaminated experiment and waiting for "the counts to balance" is wishful thinking; fix the root cause first.

The Microsoft Experimentation Platform's internal data suggests that roughly 5 – 10 % of experiments at mature organisations fire SRM alerts on first analysis. The team's response discipline — never ship on an SRM-contaminated result — is a primary indicator of experimentation maturity.

## Novelty and primacy effects

### Novelty — users click new things

When a candidate ranker changes the visible items on a feed in a user-noticeable way (new layout, dramatically different items, new content types), users initially click more just because the surface is novel. The treatment effect at day 1 is **not** the long-run treatment effect — it is the long-run effect plus a transient novelty bump.

### Primacy — users dislike new things

The symmetric failure: when a candidate changes the layout in a way that disrupts user habits (moved the save button, changed the navigation), users initially click less because they are confused. The day-1 effect is the long-run effect minus a transient confusion dip.

Both effects decay over days to weeks as users habituate. A A/B that reads at day 3 sees a value that is a mixture of the true effect and the novelty/primacy transient; the mixture is misleading.

### Mitigation

- **Run the experiment long enough for the transient to decay.** For feed and ranker experiments, 2 weeks is a standard minimum; 4 weeks is comfortable. For experiments that change a prominent UI element, even longer.
- **Report rolling-window metrics.** Compute the 7-day-rolling average starting from each day of the experiment. Watch whether the metric stabilises; the asymptote is the true effect.
- **Report by user-cohort day since first exposure.** For each user, define `day_0` as their first day in the experiment. Compute the metric at `day_0`, `day_1`, ..., `day_14`. The curve's flat tail is the effect; the slope near `day_0` is the novelty transient.
- **For large UI changes, ramp up gradually.** Start at 1 % / 1 %, ramp to 5 % / 5 % at day 3, 20 % / 20 % at day 7. New entrants into the experiment at day 7 get a surface whose other users have already stabilised, reducing the collective-novelty effect.

### When novelty effects are the launch signal

Not all novelty is a confound. For some surfaces — editorial / content — the fact that "new is better than old" is a genuine product property. For those, the launch decision is more nuanced: is the effect sustained enough to justify the operational cost? Run longer and decide on the stabilised value, not the peak.

## Heterogeneous Treatment Effects (HTE)

### Why top-line is not enough

Chapter 01's slice discipline applies to A/B results, not just offline. A +1 % top-line CTR win might decompose into:

- Heavy users: +0.3 % (small lift on a large base — real).
- Light users: +4.5 % (large lift on a small base — real, exciting).
- New users: −3.2 % (large regression on a small base — alarming).

The top-line averages these into +1 %, but the new-user segment is being hurt. Shipping this candidate degrades new-user acquisition and risks a growth incident. HTE analysis makes this visible.

### The segments to slice on

The same as chapter 01 (user activity, item popularity, temporal) plus **experiment-specific segments**:

- **Pre-period activity.** Users who had `0`, `1 – 5`, `6 – 50`, `50+` actions in the 4 weeks before the experiment. Treatment effects almost always vary strongly with pre-period activity.
- **Platform.** iOS / Android / Web / mobile-web. Treatment effects can differ across platforms for no interesting reason (iOS loads differently, Android has a different user demographic).
- **Country / locale.** Especially for teams running internationally; a ranker that wins in US-English can lose in a locale where content distribution differs.
- **Day / hour of exposure.** Treatment effects often vary across weekday vs. weekend, business hours vs. evening.

### The HTE analysis

- Compute the top-line and the slice-level deltas with paired bootstrap CIs (chapter 01).
- Report as a slice table with (control mean, treatment mean, Δ, 95 % CI, N per arm in the slice).
- **Flag any slice where the sign is opposite to top-line and the slice is business-critical.** A new-user regression in a growth-stage product is a blocker even if the top-line is positive.
- **Correct for multiple comparisons.** When you slice on 15 dimensions, some slice-level differences will be "significant" by chance. Apply Bonferroni or Holm correction to the slice p-values, or use a formal HTE method (causal forests, meta-learners — the methodology-of-methodology depth lives in `model-evaluation-engineer-learning`).

### The decision rule

A candidate ships when (a) top-line is positive and significant AND (b) no critical sub-segment has a significant regression. "Positive top-line, no slice regressions" is the standard; "positive top-line, some slice regressions but net business value positive" requires explicit senior sign-off with a documented trade.

## Sequential testing and the peeking problem

### What peeking is

Running an A/B and checking the p-value every day, then stopping as soon as `p < 0.05`, inflates the Type I error dramatically. The reason is that a fixed-horizon `p < 0.05` test assumes exactly one analysis at the planned endpoint; running `k` analyses at ever-later points gives `k` independent chances to falsely reject the null. For `k = 10` daily checks, the actual false-positive rate under the null is closer to **~20 – 30 %**, not 5 %.

Teams that peek without correction will systematically ship false-positive candidates. Over hundreds of experiments per year, this is a measurable business-impact problem.

### Sequential testing methods

The literature offers several principled sequential designs:

- **Bonferroni over fixed checkpoints.** If you plan `k` interim analyses, use `α / k` at each. Simple, conservative. OK for small `k`.
- **Alpha-spending functions** (Pocock, O'Brien-Fleming boundaries). Classical clinical-trial approach; the error budget is spent across the trial according to a chosen function. More powerful than naive Bonferroni.
- **Always-Valid Inference / sequential p-values** (Johari, Pekelis, Walsh KDD 2017, "Always Valid Inference"). Modern approach used at Optimizely and other platforms. Produces a p-value that is valid regardless of when you stop looking. More conservative at any single stopping point than a fixed-horizon test, but allows unlimited monitoring.
- **Mixture Sequential Probability Ratio Test (mSPRT).** The underlying method behind several always-valid inference products.
- **e-values and e-processes** (Shafer, Vovk and subsequent work — Ramdas, Grünwald, Howard, de Heide). The modern successor to sequential-testing p-values; composable, anytime-valid, fits the "I want to monitor forever and stop when I'm confident" use case. Still niche in recsys practice but worth knowing the name.

### The pragmatic approach

Most recsys teams at mature organisations pick one of:

1. **Fixed-horizon design.** Declare the duration up front (e.g., 2 weeks). Analyse only at the end. Simplest; wastes some time in experiments that are clearly winning or losing early.
2. **Always-valid p-values.** Switch the significance test to a sequential one (mSPRT or always-valid inference library). Monitor continuously. Accept a modest power penalty in exchange for the ability to stop early.
3. **Alpha-spending at planned interim checks.** For experiments with built-in ramp-ups (day 3, day 7, day 14), use O'Brien-Fleming boundaries at each check.

The absolutely wrong approach is to run a fixed-horizon test and peek anyway — this is the dominant form of p-hacking in industry.

### Early-stopping for harm

One asymmetric use of sequential testing: **always allow early-stopping to kill a candidate that is harming a critical metric**. If the treatment arm is causing a 5 % drop in conversions or a crash spike, stop immediately regardless of significance. This is not p-hacking; it is risk management. The statistical pattern is: use conservative sequential boundaries for *shipping* decisions but accept any-time *killing* decisions for safety metrics.

## The experimentation standard — what this chapter builds toward

The practices in this chapter — unit of randomisation, power analysis, SRM detection, novelty mitigation, HTE decomposition, sequential testing — are the building blocks of the **online experimentation standard** the engineer will author in chapter 08. They are not separable; a team that gets unit-of-randomisation right but peeks freely will still ship bad candidates. The standard is the composite practice.

## Pitfalls specific to this chapter

- **Confusing randomisation unit with analysis unit.** Randomisation is "who gets which arm". Analysis is "what's the unit the metric is computed over". These should match (user randomisation → per-user metrics); mismatched analysis (user randomisation, but requests-per-arm counts) can either inflate false positives or damage power depending on direction.
- **Short-circuit "launch at p < 0.05 on day 3".** Don't. Either run to the designed endpoint or use sequential inference properly.
- **Ignoring SRM because "the effect is positive anyway".** SRM contaminates the effect estimate; "positive anyway" is wishful. Fix the SRM, re-run.
- **Reporting only the point estimate.** A +1.00 % effect with a 95 % CI of `[+0.20 %, +1.80 %]` is a different launch decision than a +1.00 % effect with a CI of `[−0.60 %, +2.60 %]`. Always report CIs.
- **Ignoring novelty/primacy on day-3 reads.** The number stabilises later; shipping on day 3 is shipping on a transient.
- **Running experiments on correlated units without accounting.** If the same user is in multiple arms because they have two accounts, the independence assumption is violated. De-dup at analysis time or use a design that captures the correlation.

## Summary

- Kohavi, Tang, and Xu's *Trustworthy Online Controlled Experiments* (Cambridge 2020) is the reference for A/B discipline. A level-40 recsys engineer should treat it as required reading, not optional.
- Choose the unit of randomisation deliberately: user / device for recommender-quality experiments; finer units only when independence holds; cluster / switchback for marketplace network effects (chapter 07).
- Compute power and MDE up front. `MDE ≤ 0.5 × expected_effect` is the rule of thumb. Under-powered experiments mis-conclude "no effect" when a real effect exists.
- Monitor Sample Ratio Mismatch at chi-square `p < 0.0005`. Any SRM is a show-stopper — fix the cause, don't ship the contaminated read.
- Novelty and primacy effects are transient; run experiments long enough (≥ 2 weeks for feed / ranker surfaces) and report rolling-window or user-cohort-day metrics.
- Decompose top-line into Heterogeneous Treatment Effects by user activity, platform, country, and experiment-specific segments. Significant sub-group regressions block shipping even when top-line is positive.
- Use principled sequential testing — fixed horizon, always-valid p-values, or alpha-spending — rather than peeking at a fixed-horizon test. Early-stopping for harm is always allowed.

Chapter 06 makes two of the core practices in this chapter faster and cheaper: **CUPED** (Deng et al. WSDM 2013) reduces variance using pre-experiment covariates, letting the team detect smaller effects with the same sample size; **interleaving** (Chapelle et al. TOIS 2012, Radlinski-Craswell, Netflix) reduces variance by pairing control and treatment responses within the same user. Both are standard ways to accelerate the A/B loop.
