# Propensity Estimation — Randomised-Swap Interventions and Online-Logged Approaches

## Motivation

Chapter 05 wrote the PBM factorisation `P(click = 1) = θ_k · r` and said "with `θ_k` known, every click can be re-weighted by `1/θ_k` to undo position bias". The whole correction rests on `θ_k`. This chapter is about how you *actually get the number*.

There are two broadly used families of estimators, and a level-40 engineer should know both:

- **Intervention experiments** — change the policy in a controlled way (randomise some positions) so that the resulting data has a known randomised structure. The textbook example is **RandPair** / **RandTopN**: a traffic slice gets shown a shuffled version of the ranker's output; the click rate at each position is read directly off the data. Simple, honest, expensive (hurts UX on the slice).
- **Online-logged / implicit interventions** — infer `θ_k` from the natural variation that already exists in production logs: the same `(user, item)` pair that happens to appear at different positions on different occasions gives a within-pair estimate of how much position shifts the click rate. Cheap, no UX cost, but noisy and identification-sensitive.

Both families have mature production recipes. This chapter builds each at engineer depth, names the trade-offs, and shows how to validate the estimates before plugging them into IPS-LTR (chapter 07).

## Intervention 1 — RandPair / randomised-swap

### The experiment

The **RandPair** intervention (Joachims et al., CHI 2007; standardised by Fox et al. and later recast as "randomised swap" by Joachims, Swaminathan, Schnabel WSDM 2017):

1. The production policy produces a ranked list of candidates `[a, b, c, d, ...]` for each incoming request.
2. On a small traffic slice (typically 1 – 5 %), for each request, pick two positions `i ≠ j` uniformly at random from the top K positions.
3. **Swap** the items at positions `i` and `j`. Show the modified list to the user.
4. Record the click `C` on each position.

After running this intervention for long enough to accumulate statistically-meaningful data, compute per-position click rates `CTR_k = clicks_at_k / impressions_at_k`. Under the PBM factorisation `P(click) = θ_k · P(relevance)`, and because the swap randomises which item appears at each position, the *expected* relevance at each position is the same. Therefore the ratio of click rates estimates the ratio of propensities:

```
CTR_k / CTR_1 = θ_k · E[r | position = k] / (θ_1 · E[r | position = 1])
             = θ_k / θ_1          (randomisation makes the E[r] terms equal)
             = θ_k                (by convention θ_1 = 1)
```

The intervention breaks the confounding — within the intervention slice, the item at position `k` is not caused by the production ranker's policy, so the click rate at `k` reflects only the exposure effect.

### Variants

- **RandTopN.** Instead of swapping two positions, fully shuffle the top N. Simpler to reason about statistically; higher UX cost because *every* position is randomised.
- **Blind-pair / position-grouped swap.** Swap only within blocks of K positions (e.g., positions 1 – 5 only), to trade off UX damage for propensity-estimate coverage.
- **Weighted swap.** Instead of uniform-random swap, bias the swap toward adjacent positions; identifies `θ_k / θ_{k+1}` adjacencies with less UX cost. See Wang, Golbandi, Bendersky, Metzler, Najork, *Position Bias Estimation for Unbiased Learning to Rank in Personal Search*, WSDM 2018.

The Wang 2018 paper's observation deserves emphasis: a *randomised-swap* intervention is enough to identify the ratios `θ_k / θ_{k+1}` for all `k`, and the full propensity profile follows by chaining. You do not need to fully randomise the top K to estimate all `θ_k`; adjacent-swap suffices.

### UX cost and traffic sizing

The intervention is unbiased but expensive — the shuffled slice has, by construction, worse rankings than the production policy. If production NDCG@10 is 0.5 and the shuffled slice averages NDCG@10 ≈ 0.3, the engagement loss on that slice is substantial. Three traffic-sizing rules:

- **Minimise the slice.** 0.5 – 2 % of traffic is typical; smaller is better.
- **Minimise the randomisation.** Adjacent-swap pays less UX cost than fully-random shuffle. Wang 2018 is the pattern.
- **Run long enough to identify `θ_k` at the tail.** `θ_{10}` is typically 5 – 10× smaller than `θ_1`; estimating it to 10 % relative error needs ~100× more impressions at position 10 than you'd need at position 1. For a typical feed surface, 2 – 6 weeks on a 1 % slice is common.

### Validation inside the intervention slice itself

Before plugging the estimated `θ_k` into training, verify:

- **Click rates on the shuffled slice are a decreasing function of position** (or match the expected monotone pattern for the surface). If not, the shuffle isn't large enough, or the surface's position-bias profile is non-standard.
- **Within-slice CTR summed over positions is approximately conserved** vs. the production slice. If the shuffled slice has 50 % of production's clicks, the shuffle is doing more damage than position-reordering can explain — probably you've broken an upstream feature or the swap is corrupting items.

## Intervention 2 — Online-logged / implicit

### The observation

For a sufficiently mature production ranker on a long-running surface, the same `(user_cohort, query, item)` tuple appears at *different positions* across different requests — because the surrounding candidates vary, the ranker's uncertainty varies, upstream features drift. That variation is itself a (noisy, weak) intervention: positional variance is induced by production randomness rather than deliberately injected.

Two methods make this precise:

- **EM on the PBM** (Wang, Bendersky, Metzler, Najork, *Learning to Rank with Selection Bias in Personal Search*, SIGIR 2016). Treat `(θ_k, r_q)` as latent parameters in the PBM; use clicks as observations; E-step computes `P(relevant | click, position)` using current `(θ, r)`; M-step updates `θ_k` and `r_q`. Iterate. Converges because the PBM has an identifiable structure given enough `(same q, different k)` observations.
- **Regression EM** (Wang et al. SIGIR 2018 / Fang, Agarwal, Bendersky, WSDM 2019). Replace the per-query `r_q` latent variable with a *regression model* (another LTR model) that predicts relevance from features; alternate "estimate `θ_k` holding relevance fixed" and "retrain the relevance model holding `θ_k` fixed". Scales better than plain EM because the latent dimensionality is replaced by a parametric model.

### Why this works

The identification intuition: imagine the same item `i` appears at position 1 in some requests and position 5 in others. If we aggregate clicks across those cases, the click rate at position 1 minus the click rate at position 5 (holding item fixed) estimates `(θ_1 − θ_5) · r_i`. Collect enough `(item, position_a, position_b)` triples with sufficient variation and the system is identifiable.

What makes it work in practice is *production random sources*:

- Natural upstream feature drift: user's recent history varies across sessions, retriever's candidate set varies, so the item's rank varies.
- Any deliberate randomisation already in the stack: exploration from mod-108 (bandit arms, ε-greedy), personalisation diversity constraints, A/B test traffic splits.
- Session ordering variability: the user's refreshing / scrolling changes the surface state.

If none of those sources exist — if the ranker is deterministic and feature inputs don't vary enough to move item positions — the online-logged approach cannot identify `θ`. In practice this is rare for a high-traffic surface; but in low-traffic surfaces or very new rankers, it can fail.

### UX cost: approximately zero

That is the selling point. Online-logged estimation uses data you already have. It is the *default first attempt* at propensity estimation on a surface that doesn't yet want to pay the UX cost of RandPair.

### Variance and identification failure modes

Three to know:

- **Items that appear at only one position** contribute no identification signal. In a sparse-head/long-tail catalogue most items are in this bucket; only popular items anchor the identification.
- **EM gets stuck.** The PBM likelihood has local optima; different initialisations converge to different `θ_k`. Chapter 09's KuaiRec validation is where to catch this.
- **Confounding by item features.** If the production ranker uses a feature that itself correlates with position (e.g., "upstream retriever score" is high ↔ item usually at position 1), the "same item at different positions" instances are not a random sample. Regression EM helps, but can't fully solve, this.

## Validating propensity estimates

Whatever estimator you use, **before trusting it in IPS-LTR**:

- **Sanity-check monotonicity.** `θ_k` should be monotone decreasing in `k`, with the exact decay profile depending on surface type. Non-monotone estimates are almost always a bug.
- **Compare RandPair and EM estimates against each other.** If you have access to a small intervention slice, run EM separately on the full log and compare `θ_k` from each method. Differences of 10 – 20 % are normal; differences of 2× are a sign that one of the two is identified wrong.
- **Hold out an off-policy evaluation pass** (chapter 08). Compute DR / SNIPS estimates of a known-good baseline policy's performance under the estimated `θ_k`; compare to the baseline's actual production performance. Divergence > a few percent means the propensity estimates aren't sharp enough.
- **Compare to published numbers.** For web search, the examination profile is well approximated by `θ_k ≈ k^{−γ}` with a moderate decay exponent — Joachims et al.'s *Unbiased Learning-to-Rank with Biased Feedback* (WSDM 2017) sweeps `γ ∈ {0.5, 1.0, 1.5, 2.0}` as a plausible empirical range, and the exact value depends on the surface and user population. Recsys feeds are flatter than web search; mobile infinite-scroll feeds are flatter still. If your estimated profile is radically outside published ranges, double-check before shipping.

## When you need the trust-bias parameters

If you have evidence of trust bias (chapter 05: `ε⁻_k > 0` at high positions), the three-parameter model `(θ_k, ε⁺_k, ε⁻_k)` needs richer interventions:

- **Partial-swap with position-pair annotation.** Agarwal, Takatsu, Zaitsev, Joachims, *Counterfactual Learning-to-Rank for Additive Metrics and Deep Models*, SIGIR 2019 (and the WWW 2019 trust-bias paper) specify randomisation designs that identify all three parameters.
- **Joint estimation via regression EM with trust-bias layer.** Harder; needs more data; usually not worth it unless PBM+IPS systematically fails on your surface.

For most teams, PBM with good `θ_k` estimation is the 80/20. Trust-bias is a corrective applied when 80/20 doesn't clear the launch gate (chapter 10).

## The handoff to mod-108

A note on where mod-107 and mod-108 (bandits, RL, exploration) interact:

- mod-107 **consumes** whatever randomisation the data-collection policy introduces. It estimates propensities from that randomisation.
- mod-108 **designs** the data-collection policy to introduce randomisation of the right shape: Thompson sampling, ε-greedy, LinUCB. Those policies are not primarily chosen to help propensity estimation, but as a by-product they produce logs with usable propensity structure.

The practical rule: if you can afford it, put a small ε-greedy or Thompson-sampling exploration policy in production (mod-108), and let its randomisation double as propensity-estimation data. Then you don't need to pay the explicit UX cost of RandPair; the exploration pays for it instead.

## Summary

- Propensity estimation makes the position-bias correction possible by producing `θ_k` (and optionally `ε⁺_k, ε⁻_k`).
- **RandPair / randomised-swap** interventions produce unbiased `θ_k` estimates at a measurable UX cost; adjacent-swap variants (Wang 2018) minimise the cost while preserving identifiability.
- **Online-logged / implicit** estimation uses production variation (EM or regression EM over PBM) to identify `θ_k` at ~zero UX cost; it is the default first attempt but needs sufficient positional variability to identify.
- Always validate estimates before shipping: monotonicity, cross-method agreement, held-out off-policy evaluation against a known-good baseline, sanity vs. published-range profiles.
- Trust bias (three-parameter model) needs richer interventions and more data; most teams stay on PBM.
- mod-108's exploration policies produce the randomisation mod-107's online-logged estimators consume — the handoff is explicit.

Chapter 07 plugs the estimated `θ_k` into training itself: IPS-LTR (Joachims, Swaminathan, Schnabel WSDM 2017) and Recommendations-as-Treatments (Schnabel et al. ICML 2016) — the standard unbiased-LTR recipe.
