# Network Spillover and Marketplace Experiments

## Motivation

Chapters 05 and 06 implicitly assumed the **Stable Unit Treatment Value Assumption (SUTVA)**: that one user's assignment to treatment doesn't affect any other user's outcome. For most consumer surfaces (feed ranker, search ranker, standalone recommender) this is close enough to true that user-level randomisation gives valid effect estimates.

Marketplace surfaces break SUTVA. On DoorDash, Instacart, Uber, Airbnb, eBay, Depop, StubHub, and similar two-sided-marketplace surfaces, users compete for a shared inventory: a listing booked by a treatment user is unavailable to a control user, a driver dispatched to a treatment order is unavailable for a control order, a seat sold by the treatment pricing engine is gone from the catalogue. The two arms are not independent — they share the supply side.

The experimentation consequence is severe. A user-randomised A/B on a search-ranker change at DoorDash might measure:

- **Treatment effect per user:** +3 % orders (good — treatment ranker surfaces more attractive restaurants).
- **Control-arm cannibalisation:** control users find the attractive restaurants to be marked as busy (because treatment users already booked them), and their orders drop.
- **True global effect if everyone got treatment:** +0.5 % (most of the measured treatment lift was stealing supply from control).

The user-level A/B over-estimated the launch impact by `3 % / 0.5 % = 6×`. Shipping based on the A/B read would disappoint the business dramatically.

The literature calls this **interference**, **spillover**, or **network bias**. The DoorDash, Instacart, and Airbnb engineering teams have each published their experimentation discipline for marketplace surfaces. A level-40 recsys engineer working on any two-sided or networked surface must understand which design to pick and why. This chapter grounds the practice in three designs — **cluster-randomised**, **switchback**, and **graph-cluster** — and names the industrial references.

## Spillover: what it is and why it matters

### Three mechanisms

1. **Supply-side interference.** Treatment and control arms compete for a shared, rival resource: listings, drivers, seats, inventory. One arm's consumption reduces the other arm's available supply.
2. **Information-side interference.** Treatment surfaces items; control sees the same items because other users surface them. User-generated reviews, social-graph propagation, and "trending" lists all propagate treatment-arm signal into control's user experience.
3. **Network-side interference.** When the users themselves form a network (social graph, communication graph, ride-share pool), a treatment user's behaviour affects their neighbours' outcomes.

Recsys surfaces most often face **supply-side interference** (ride-share, food delivery, lodging, reselling) or **information-side interference** (feeds, trending content). Social-network surfaces also face network-side (Facebook News Feed, LinkedIn, Twitter; Bakshy, Eckles, Yan, Rosenn KDD 2012's canonical paper on social-network interference).

### Why it breaks user-level A/B

The potential-outcomes framework assigns each unit `i` two potential outcomes: `Y_i(1)` under treatment and `Y_i(0)` under control. SUTVA says `Y_i` depends only on `i`'s own treatment. The user-A/B estimator `τ̂ = mean(Y | T = 1) − mean(Y | T = 0)` is an unbiased estimator of the average treatment effect under SUTVA.

When SUTVA fails, each user's outcome actually depends on the *mix of treatments the population received*: `Y_i(1, π)` where `π` is the global assignment. The A/B estimates `E[Y_i(1, π)] − E[Y_i(0, π)]` with a specific `π` that has the realised mix (roughly 50/50 in a 50/50 experiment), and this is **not** the quantity the business wants, which is the all-vs-nothing contrast `E[Y_i(1, all-T)] − E[Y_i(0, all-C)]`.

In the DoorDash example above, the 3 % lift is `E[Y_i | i ∈ T, half-of-pop-is-T]`, inflated by the cannibalisation of control. The all-treatment-vs-all-control contrast is +0.5 %. The business wants the latter.

## Cluster-randomised experiments

### The design

Instead of randomising at the user level, partition the population into **clusters** such that interference is strong within clusters and weak between clusters. Randomise at the cluster level — every unit in a cluster gets the same arm.

For marketplace surfaces, the natural clusters are **geographic**: a DoorDash "region" (a city, a sub-city polygon), an Airbnb "market" (New York, Paris), a StubHub "event" (a specific game or concert). Within a cluster, treatment and control users compete for the same restaurants / listings / seats; between clusters, there's no supply competition. Randomising at the cluster level eliminates the within-cluster interference and gives an unbiased ATE on the cluster level.

### DoorDash's switchback and cluster designs

DoorDash's engineering blog (various posts by the data-science team, 2018 – 2022) describes two of the designs they use:

- **City-level clustering** for experiments where the treatment affects dispatch or inventory: assign treatment to half of cities, control to the other half. Trade off: `n` drops from millions of users to ~50 – 200 cities, so power decreases sharply.
- **Switchback** for experiments where temporal rotation is feasible: a city is assigned to treatment for 30-minute windows alternating with control for 30-minute windows, over a multi-week period. Trade off: within-day temporal autocorrelation ("weekend vs. weekday") must be modeled.

### Statistical consequences

Cluster-randomised designs give unbiased point estimates but at the cost of **statistical power**. The effective sample size drops from `|users|` to roughly `|clusters|`; the between-cluster variance replaces the between-user variance in the power denominator.

For a design with `k` clusters per arm and within-cluster variance `σ²_within`, between-cluster variance `σ²_between`:

```
Var(cluster-mean)  =  σ²_within / n_cluster  +  σ²_between
Var(ATE estimate)  =  2 · Var(cluster-mean) / k
```

When `σ²_between >> σ²_within / n_cluster` (which is typical — city-level variance is large compared to within-city variance over a cluster of thousands of users), the dominant term is `σ²_between / k`. Variance is driven by the number of clusters, not the number of users.

Practical implication: a 100-city cluster experiment at DoorDash has less statistical power than a user-A/B at the same 10 M users would have under SUTVA. The team accepts this because the cluster estimate is **unbiased** while the user-A/B estimate is **biased** — a smaller unbiased confidence interval beats a tighter biased one.

### When cluster-randomisation works

- **Clear geographic or temporal clusters exist** with strong within-cluster interference and weak between-cluster.
- **Enough clusters to power the comparison.** Marketplaces with hundreds of cities have enough; a marketplace in 10 markets does not.
- **The treatment is unit-level** (a change to the matching algorithm, the ranker, the pricing engine) rather than user-level (a personalisation change).

### Diagnosis — did clustering help?

Report the **Intra-Cluster Correlation Coefficient (ICC)**:

```
ICC  =  σ²_between / (σ²_between + σ²_within)
```

Values near 0 mean user-level randomisation is almost as good (clustering was unnecessary). Values near 1 mean users within a cluster are highly correlated and clustering was required. For marketplace supply-side effects, ICC of 0.1 – 0.3 is typical — enough to make clustering material but not overwhelming.

## Switchback designs

### The design

A switchback experiment **alternates treatment and control over time within a single cluster**. For example, DoorDash might run a given city under treatment from `08:00 – 08:30`, control from `08:30 – 09:00`, treatment from `09:00 – 09:30`, and so on, for a multi-week period. At the end, aggregate orders during treatment windows and during control windows and compute the difference.

### Why switchback works

Each city's inventory supply is roughly stable at the 30-minute timescale (restaurants are open, drivers are working) but differs between treatment and control windows only by the policy. Within-cluster user heterogeneity is averaged within each window; between-window variation is the effect plus temporal autocorrelation.

The switchback's advantage over cluster-randomisation: a single city is both treatment and control, so **between-city variance is eliminated**. The effective sample size is the number of switchback windows, not the number of cities.

### The autocorrelation problem

Temporal structure in the outcome — rush-hour vs. off-peak, weekday vs. weekend, holidays, weather — correlates with treatment assignment if the switching pattern is not randomised. A deterministic "treatment 08:00 – 08:30, control 08:30 – 09:00" alternation would systematically compare rush-hour (treatment) with slightly later rush-hour (control); the baseline levels differ for reasons unrelated to the treatment.

Mitigations:

- **Randomise the switching pattern.** Use a random permutation of treatment/control windows over the day or week. Autocorrelation then averages out.
- **Block by temporal segment.** Within each hour (or each weekday-hour slot), ensure equal treatment and control windows.
- **Model the time-of-day baseline.** Regress out the hour-of-day fixed effect from both arms before computing the treatment contrast.

### The DoorDash reference

DoorDash's "Experiment Rigor for Switchback Experiments in a Marketplace" and related engineering blog posts (Yixin Zhang et al.) are the detailed industrial reference. They describe:

- Window lengths chosen to balance autocorrelation (long enough that the market "equilibrates") vs. statistical power (short enough that you have many windows).
- Spatial clustering combined with temporal switchback: different cities are switched independently to get more effective independent observations.
- A specific variance estimator that accounts for within-window autocorrelation.

Instacart has published similar work (Wei et al., 2020s). Lyft has analogous designs for driver-dispatch experiments.

### When switchback works

- **The treatment is a policy** that can be toggled at the cluster / time-window granularity. Ranker changes, matching-algorithm changes, pricing-engine changes. User-level personalisation changes don't fit.
- **The market equilibrates faster than the window length.** If the window is 30 minutes and it takes an hour for driver supply to re-balance after a policy change, the first 30 minutes of each window is contaminated by the previous window's effects. Pick windows accordingly.
- **The outcome metric is instantaneous enough.** Order count per window is fine; retention-at-30-days is impossible to attribute to a 30-minute window.

## Graph-cluster designs

### The design

For social-network surfaces where interference flows along a social graph (user A's experience is affected by user A's friends' experiences), geographic clustering is insufficient. The **graph-cluster design** (Ugander, Karrer, Backstrom, Kleinberg KDD 2013; Eckles, Karrer, Ugander, Kleinberg JCI 2017; Facebook's experimentation discipline) partitions the social graph into clusters such that within-cluster interference is high and cross-cluster edges are rare.

The partition is produced by a graph-partitioning algorithm (METIS, balanced-cut, clustered-louvain) run on the social graph. Treatment is randomised at the cluster level, like geographic clustering, but the cluster is a sub-community of users rather than a geographic region.

### When graph-cluster designs are needed

- **Social network surfaces** where the treatment propagates along friend edges (news-feed ranking, friend recommendations, viral content).
- **Communication-graph surfaces** (messaging, email, shared docs) where the treatment affects pair-wise interactions.

Facebook, Twitter/X, LinkedIn, and ByteDance all have published or publicly discussed variants of this. For a pure recsys engineer at a non-social-network marketplace, this is less common; graph-cluster is background knowledge rather than daily tool.

### Variance and estimation

The specific estimator — Horvitz-Thompson-style with cluster-level exposure mapping — and the variance accounting (requires either an assumed exposure model or a conservative worst-case bound) is a methodology-of-methodology topic. The recsys engineer consumes graph-cluster designs by picking the design and running it; the detailed statistical derivation is a model-evaluation-engineer-learning (peer track) depth.

## Deciding on a design

### The decision tree

Ask about the surface:

1. **Is there a shared rival resource** (inventory, supply, slots)? If yes, user-level A/B is biased; consider geographic clustering or switchback.
2. **Is the shared resource geographically / temporally bounded?** If yes, geographic clusters or switchback are feasible.
3. **Is the interference along a social graph** rather than a geographic / supply axis? If yes, consider graph-cluster.
4. **Is the treatment a policy that can be toggled** at the cluster / time granularity? If yes, switchback is on the table; if the treatment is per-user personalisation, switchback doesn't apply.
5. **Can the market equilibrate fast enough** for short switchback windows? If yes, use switchback (more power); otherwise use geographic clustering (less power but simpler).

### Recommendation surfaces and their designs

| Surface | Interference type | Right design | Reference |
|---|---|---|---|
| Food delivery ranker (DoorDash, Instacart) | Supply (restaurants, drivers) | Switchback on city + hour windows | DoorDash eng blog |
| Ride-share dispatch (Uber, Lyft) | Supply (drivers) | Switchback on city + time | Lyft eng blog, Chamandy 2016 |
| Lodging (Airbnb) | Supply (listings) | Geographic clustering (listing-market) | Airbnb eng blog, Holtz et al. KDD 2020 |
| Resale marketplace (eBay, Depop, StubHub) | Supply (listings / tickets) | Geographic / event clustering | eBay / StubHub blogs |
| Social-network feed | Social-graph propagation | Graph-cluster | Facebook, Ugander et al. KDD 2013 |
| Pure consumer feed (no supply constraint, no social propagation) | None / weak | User-level A/B | chapter 05 |
| Search (where ranked items are a shared index but users don't compete) | Weak | User-level A/B | chapter 05 |

### Note on the recsys-ranker-on-marketplace case

Many recsys teams work on rankers that **run inside** a marketplace (food-delivery discovery ranker, Airbnb search). These rankers contribute to supply-side interference even though the ranker itself doesn't consume inventory. The right design is the marketplace's design — switchback or geographic clustering — not a user-A/B on the ranker. The team's experiment platform usually provides the marketplace-aware experimentation framework; the ranker engineer has to opt in to use it.

## Measuring interference even in user-A/B

Even if the final design is a cluster or switchback, two diagnostic practices help:

- **Run a side-by-side user-A/B on a subset.** On the clusters assigned to treatment, further sub-randomise individual users inside the cluster. If the within-cluster A/B is close to the cluster-level ATE, the interference is weak (you could have used user-A/B); if it's much larger, interference is strong (you needed the cluster design). This diagnostic composes with any design and gives a quantitative bound on the bias user-A/B would have.
- **TTE (two-sided treatment effect) analysis.** Run three arms: pure-control, pure-treatment at low saturation, pure-treatment at high saturation. Compare the saturation-level effects; the slope is the interference magnitude. Airbnb's engineering team has published variants of this.

## Industrial references

- **Airbnb** — Holtz, Lobel, Liskovich, Aral *Reducing Interference Bias in Online Marketplace Experiments Using Cluster Randomized Trials* (KDD 2020; arXiv 2004.12162). The reference for listing-market-level clustering on a two-sided marketplace.
- **DoorDash** — Various engineering-blog posts and a WSDM/KDD workshop paper (Qiao et al.) on switchback designs for marketplace experimentation. Specific topic: temporal autocorrelation handling in switchback.
- **Instacart** — Engineering blog posts on marketplace experimentation (Johari and colleagues' work at Stanford has influenced Instacart's internal methodology).
- **Lyft** — Chamandy *Experimentation in a Ridesharing Marketplace* (Lyft engineering, 2016, and subsequent).
- **Uber** — Uber engineering has published on their experiment platform (Morpheus / XP); specific techniques for dispatch experiments.
- **Facebook** — Eckles, Karrer, Ugander *Design and Analysis of Experiments in Networks: Reducing Bias from Interference* (JCI 2017). The reference for graph-cluster designs.
- **LinkedIn** — Xu et al.'s work on network A/B testing (KDD 2015 and onward).
- **Netflix** — Interleaving-based approaches (chapter 06) are also useful for narrower ranker-vs-ranker comparisons where interference across users is weak.

## Pitfalls specific to this chapter

- **Ignoring interference because "it seems small".** The DoorDash example at the top of this chapter shows that a `6×` over-estimate is plausible. Interference should be diagnosed, not dismissed.
- **Switchback with no temporal control.** A naive deterministic switching schedule systematically correlates treatment with time-of-day. Always randomise or block the schedule.
- **Cluster-randomisation with too few clusters.** `k = 10` cities per arm has 10 effective observations; the power is terrible. Need at least `k ≥ 30 – 50` per arm for reasonable detection.
- **Analyzing a cluster experiment with user-level standard errors.** The user-level SE under-estimates the true variance because it ignores the intra-cluster correlation. Use cluster-robust SE or the between-cluster-mean variance formula.
- **Confusing interference with SRM.** Both can appear as "arms don't look comparable". Interference is a treatment-effect-on-control issue; SRM is a filter-asymmetry issue. Diagnose separately.
- **Running a user-level A/B then claiming the result holds at full ramp-up.** User-level A/B measures the effect under 50/50 partial saturation; full ramp-up is a different saturation. Only a 100 % treatment vs. 0 % treatment comparison (which is the cluster design) directly estimates the launch-decision quantity.

## The exercise

Exercise 06 of this module is the hands-on: on a simulated marketplace with explicit supply constraints (e.g., a simplified ride-share or food-delivery sim), run (a) a user-level A/B and (b) a cluster-randomised experiment, and compare the estimated treatment effect against the known ground-truth. The expected result is the user-level A/B shows a biased effect proportional to the supply scarcity, and the cluster design recovers the truth.

## Summary

- Marketplace surfaces with shared supply (ride-share, food delivery, lodging, resale) break SUTVA; user-level A/B is biased.
- The level-40 engineer's three tools: **cluster-randomised** (geographic clustering), **switchback** (temporal rotation within a cluster), **graph-cluster** (social-graph-based clustering).
- Switchback is the DoorDash / Lyft / Instacart default for policy changes in a geographically-clustered marketplace; geographic clustering is the Airbnb default for market-wide experiments; graph-cluster is the Facebook / LinkedIn default for social-network surfaces.
- Clustering trades statistical power for unbiasedness: `k` clusters per arm means effective `n = k`, not the user count. Need `k ≥ 30 – 50` per arm for reasonable detection.
- Switchback requires random (not deterministic) switching patterns to avoid temporal confounding; account for within-window autocorrelation in the variance estimator.
- Diagnose interference even if you're running a user-A/B: side-by-side cluster-vs-user analyses, or saturation-level TTE comparisons.
- Industrial references: Holtz et al. KDD 2020 (Airbnb), DoorDash engineering blog (switchback), Eckles et al. JCI 2017 (graph-cluster), Ugander et al. KDD 2013 (Facebook).

Chapter 08 moves to authoring the **organisation's online-experimentation standard document** that composes everything in chapters 05 – 07 with the mod-107 chapter 10 pre-A/B offline gate: the end-to-end launch gate the level-40 engineer owns for their team.
