# exercise-04: Business Metric Contract And North Star Selection

**Estimated effort:** 1 hour

## Objective

Author a business-metric contract for the product surface you chose in exercise 02. The contract names the north stars, short-run proxies, guardrails, trade-off rules, measurement plan, and deprecation discipline, following chapter 05.

## Prerequisites

- Chapter 05 of this module.
- Exercise 02 (your chosen surface and its stage diagram).

## Steps

1. **Name the surface and its business role.** One paragraph on what the surface is for, who uses it, and what the two-sided-platform structure looks like if any (viewers / creators, hosts / guests, merchants / shoppers).
2. **Pick one or two north stars.** Long-horizon metrics the surface is judged on — for example, 90-day retention, repeat-purchase rate, or creator 90-day retention. Justify in one sentence why *this* north star rather than CTR or revenue.
3. **Pick two to four primary short-run proxies.** The metrics that gate an A/B promotion. Each proxy should be:
   - Measurable within a single A/B window.
   - Hypothesised to correlate with the north star.
   - Explicitly tagged with the way it can be gamed or diverge from the north star.
4. **Pick three to six guardrails.** Metrics that must not regress by more than a stated tolerance. Include at least one *supply-side* guardrail (creator / host / merchant exposure, cold-start supply coverage), at least one *fairness* guardrail (exposure / group / individual, chapter 05), and at least one *user-satisfaction* guardrail ("not interested", "report", skip, thumbs down, survey).
5. **Write the trade-off rules.** For each guardrail, state the tolerance (e.g. "ships if satisfaction guardrail does not regress by more than 0.5 pp at p < 0.05") and the escalation (e.g. "if satisfaction guardrail regresses more, the decision goes to product leadership").
6. **Write the measurement plan.** For each metric (north star, proxy, guardrail) specify:
   - Offline estimator if any (training-set evaluation, counterfactual estimator, calibration measure).
   - A/B design (randomisation unit, power, minimum detectable effect, duration).
   - Long-horizon cohort view if the metric cannot be resolved by a single A/B.
7. **Pin a deprecation discipline.** State how often the contract is revisited (quarterly recommended) and under what evidence a short-run proxy would be removed from the contract (a documented decoupling from the north star across at least two prior A/Bs).

## Acceptance criteria

- A single markdown document.
- One or two north stars named with justification.
- Two to four primary proxies with explicit "how it can be gamed" notes.
- Three to six guardrails, including supply-side, fairness, and satisfaction coverage.
- Trade-off rules numeric (tolerances, significance).
- Measurement plan specific per metric.
- Deprecation discipline named.
- Any claim you cannot ground in a source you have read is annotated with `<!-- needs-research: ... -->`.

## Stretch goals

- Cross-check against Gomez-Uribe & Hunt's *The Netflix Recommender System* (TMIS 2015) and note where your contract agrees or diverges.
- Simulate one trade-off conflict (proxy +2 %, satisfaction guardrail −0.4 pp) end-to-end — which stakeholder signs off, what evidence they need, what the rollback looks like if they do not.
- Map the contract onto the fine-ranker multi-task weighting and the reranker's constraints — where in the stack is each metric expressed?
