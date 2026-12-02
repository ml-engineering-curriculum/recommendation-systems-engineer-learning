# The Business-Metric Contract — Short-Run Proxies vs Long-Run North Stars

## Motivation

A ranker is a function with one input (a candidate set) and one output (a slate). To train and evaluate it, you must choose *what to optimise*. That choice is not a technical decision — it is a business decision expressed in technical terms. A level-40 Recommendation Systems Engineer owns the translation, defends it to product and leadership, and translates it into offline, online, and long-horizon metrics the team can act on.

This chapter frames the contract. Depth lives in mod-107 (learning-to-rank + counterfactual eval), mod-108 (bandits + exploration), mod-110 (offline + online evaluation), and mod-112 (fairness + diversity + calibration).

## The seven metric axes you negotiate

Different platforms weight these differently, but almost every consumer recsys contract negotiates the same seven axes:

1. **Click-through rate (CTR) / engagement rate.** The cheapest short-run signal. Easy to measure, easy to A/B, but easy to game — clickbait, misleading thumbnails, and outrage-optimised content all score well.
2. **Dwell / watch time / depth.** A richer short-run signal that captures intensity rather than just the click. Dwell can be gamed too (auto-play, long-form padding) but is closer to intent than CTR.
3. **Retention (daily / weekly / monthly active users; return cohort survival).** The core long-run north star for consumer platforms. Hard to A/B over short windows because the signal is slow and noisy.
4. **Revenue / lifetime value (LTV).** Monetisable outcome. Marketplace-heavy platforms (DoorDash, Instacart, Airbnb) can measure revenue per session; subscription platforms (Netflix, Spotify) must infer it from retention and conversion.
5. **User satisfaction.** Survey instruments (CSAT, NPS), explicit feedback (thumbs up / down, "not interested", "report"), and derived signals (skip rate, un-subscribe, un-follow). Expensive to collect at volume but unusually load-bearing.
6. **Fairness — exposure, group, individual.** Who sees what, who is shown to whom, and whether the distribution is defensible (Singh & Joachims 2018; Diaz et al. 2020; Biega et al. 2018). Can be a regulatory requirement under EU DSA Art. 27 / 38 or similar.
7. **Diversity.** Within-slate variety (MMR, DPP) and cross-session variety (anti-filter-bubble). Correlates with long-run retention even when short-run engagement drops.

Any one of these can be optimised in isolation. All seven in balance is the contract.

## Short-run proxies vs long-run north stars

A central tension in recsys is that the metrics you can **A/B rapidly** (CTR, dwell) are different from the metrics you **actually care about** (retention, LTV, creator-side equity). Short-run proxies are cheap to measure and poorly correlated with long-run outcomes; long-run north stars are expensive to measure and cannot be moved directly by a single A/B.

The practical pattern:

- **Short-run proxies** — CTR, dwell, completion, skip, "not interested" rate — are used as **gates** for the fine ranker and reranker. They move within a single A/B window (days to weeks). You use them to detect regressions, not to declare success.
- **Long-run north stars** — retention cohorts, repeat-purchase rate, DAU / MAU ratios, LTV, creator-side equity (Gini on exposure, share of new creators retained) — are used as **direction** across many experiments. They move over months and are read on cohort dashboards, not from a single test.
- **Trade-off tests** are the discipline that links them — a short-run proxy win paired with a long-run north-star monitor. An A/B that moves CTR +2 % and retention −0.5 % is a *loss*, not a win.

Gomez-Uribe & Hunt's *The Netflix Recommender System* (TMIS 2015) is the canonical primary reference for this framing — the paper explicitly discusses why maximising short-run engagement proxies without the long-run retention anchor misleads the roadmap.

## The hidden metric: creator-side / supply-side equity

On any two-sided platform (creators + viewers, hosts + guests, merchants + shoppers), the business-metric contract has a supply-side half most beginner-level discussions miss:

- **Who gets shown.** Exposure fairness across creator / host / merchant groups (Singh & Joachims 2018). Imbalance here can be a regulatory finding under DSA Art. 38 or a public-trust problem long before it is a legal one.
- **Cold-start supply.** A platform that cannot retain new creators / hosts / merchants loses its supply flywheel. A ranker that only serves established supply optimises for a short-run engagement number while the long-run supply graph contracts.
- **Creator satisfaction.** Separate from viewer satisfaction. Netflix's and Spotify's recommendation research routinely discuss creator-side outcomes; most consumer-platform engineering blogs do the same. Public primary sources are catalogued in `resources.md`.

A level-40 contract explicitly names which supply-side metrics are part of the deal. Leaving them out is how a short-term engagement win destroys a platform's two-year supply graph.

## A template for the contract

A business-metric contract, in a form you can sign with product and leadership, lists:

1. **North stars.** One or two long-horizon metrics the team is judged on (e.g. 90-day retention, repeat-purchase rate, creator 90-day retention). Reviewed quarterly, not per-experiment.
2. **Primary short-run proxies.** The metrics that gate an A/B promotion (e.g. CTR, dwell, slate-level satisfaction survey).
3. **Guardrails.** Metrics that must not regress by more than a stated tolerance (e.g. "not interested" rate, "report" rate, supply-side Gini, fairness exposure, calibration error).
4. **Explicit trade-off rules.** "If proxy X moves +Y % and guardrail Z moves −W %, the ship decision needs product-leadership sign-off."
5. **Measurement plan.** For each metric: offline estimator (if any), A/B design (power, duration, randomisation unit), long-horizon cohort view (for metrics that A/B cannot resolve).
6. **Deprecation discipline.** When a short-run proxy is proven to decouple from a north star, it comes out of the contract. Contracts are revisited on a fixed cadence (typically quarterly).

Exercise 04 asks you to author this contract for a specific product surface.

## Mapping metrics to stages

Different stages of the cascade are trained against different labels, and the business-metric contract tells you which:

| Stage | Trained against (typical) | Guardrail against (typical) |
|---|---|---|
| Candidate generation | Positive engagement (click / play / purchase) with in-batch negatives | Cold-start coverage, supply-side exposure |
| Coarse ranking | Impressed-clicked vs impressed-not-clicked | Latency budget |
| Fine ranking | Multi-task — CTR, dwell, completion, purchase, satisfaction — weighted per the contract | Fairness, calibration, "report" rate |
| Reranking | Slate-level listwise objective + hard constraints | Diversity, exposure fairness, business rules, policy |
| Policy / exploration | Online reward | Exploration-regret budget |

The weights in fine ranking are where the contract lands most directly. Multi-task architectures (MMoE, PLE, ESMM — mod-105) exist precisely so these weights can be learned and audited.

## Where short-run and long-run disagree

A few recurring patterns a level-40 engineer learns to recognise:

- **Clickbait wins CTR, loses satisfaction.** Short-form thumbnails and titles that mislead score well on click but worse on "thumbs down" / skip / "not interested" and often worse on retention.
- **Repeat-recommendation wins CTR, loses diversity and retention.** Showing the user the same item they just engaged with scores well on the immediate click but degrades the user's long-horizon value.
- **Popularity-only candidate generation wins engagement, loses supply.** New creators cannot bootstrap when candidate generation is biased toward head items; the supply graph contracts over months.
- **Hard-selling monetised items wins short-run revenue, loses retention.** Marketplace platforms learn this repeatedly; the contract names the revenue / satisfaction trade-off.

Chen et al.'s *Bias and Debias in Recommender System: A Survey* (TOIS 2022) catalogues the systematic biases behind these patterns. Depth lives in mod-107 (position bias + counterfactual eval) and mod-112 (fairness + calibration + debiasing).

## Summary

- The business-metric contract names what the ranker is optimised for across CTR, dwell, retention, revenue, satisfaction, fairness, diversity — and the supply-side equivalents on two-sided platforms.
- Short-run proxies gate individual A/Bs; long-run north stars set direction across many experiments. Trade-off tests are how they are linked.
- A good contract names north stars, primary proxies, guardrails, trade-off rules, measurement plan, and deprecation discipline — and is revisited quarterly.
- Mapping metrics to stages determines what each stage is trained against and guardrailed against.
- Exercise 04 asks you to author the contract for a specific surface.
