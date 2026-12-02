# The LTR Contract and Where Pointwise Breaks

## Motivation

Through mod-105 and mod-106 the ranker produced a score per `(user, candidate)` pair and the loss was almost always **pointwise**: binary cross-entropy on `click | not click`, or weighted multi-task BCE over `(click, play, like, buy)`. That shape is simple, it is cheap, it is the default in every open-source template — and for a surprisingly large fraction of production rankers it is exactly what gets shipped. But pointwise has a ceiling, and this module is about what you reach for once you have hit it.

mod-107 is the module where the level-40 Recommendation Systems Engineer stops training a model that predicts "will this user click this item" and starts training a model that predicts "of these K items, which K' do I put on top". The three loss-family shapes — **pointwise**, **pairwise**, **listwise** — and the production GBDT recipes that implement them (LightGBM `lambdarank`, XGBoost `rank:ndcg`) are the first half of the module. The second half admits that the training data is not drawn i.i.d. from the user's preferences — it is drawn from the system's **past exposure policy**, mediated by **position bias**, truncated by **click models**, and requires **counterfactual** correction (IPS, SNIPS, DR) to evaluate honestly. By the end of chapter 10 the engineer owns a **pre-A/B offline launch gate** that kills bad candidate models before they pay the A/B tax, and in chapter 11 the module names the boundary to `model-evaluation-engineer-learning` on methodology-of-methodology depth.

This chapter names the LTR contract, makes the pointwise-breaks diagnosis precise, and lays out the chapter map.

## The ranking stage, re-stated as a ranking problem

mod-105 chapter 01 wrote the ranker contract as:

```
rank(user, candidate_set) -> List[Scored(item, logit)]
      sorted by logit descending, truncated to top-K
```

What that contract hid is that at training time, mod-105 fit the model on `(user, item, label)` *rows* and treated each row as independent. The optimiser saw a binary-classification problem. The ordering was an inference-time artefact — nothing in the loss function said *A should be ranked above B*. The loss cared only that A's score was close to 1 and B's score was close to 0.

LTR replaces that contract at training time. A query (for recsys: a `(user, request_context)` pair) exposes a **list** of candidates. The label is not a single-row 0/1 — it is a per-list structure: a set of relevance grades, or an observed click vector, or a dwell-time vector. The loss operates on the **list**, not the row. Three shapes dominate:

- **Pointwise** — each row is independent; loss = per-row classification or regression. Pointwise models *can* be used as rankers at inference time by sorting on the score, but their training objective is blind to list structure. This is what mod-105 shipped.
- **Pairwise** — each training unit is a pair `(positive, negative)` drawn from the same query. The loss penalises `score(negative) > score(positive)` in a smooth way. The RankNet family (chapter 02) lives here, and so does LightGBM/XGBoost LTR's internal mechanics.
- **Listwise** — each training unit is a whole list. The loss operates directly on the permutation or on a listwise probability (ListNet, SoftRank, LambdaMART's NDCG-weighted gradient).

The move from pointwise → pairwise → listwise is not an unambiguous win. Each shape has a regime where it is the right choice. Chapter 02 names the regime; this chapter names why we move at all.

## Where pointwise breaks

Four failure modes a level-40 engineer should be able to name without looking them up:

### 1. The calibration-vs-order mismatch

A pointwise BCE model is optimised for *calibrated probabilities*: `P(click | user, item)` close to the empirical click rate. That is excellent for downstream economics (ads auctions, expected-utility calculations, revenue forecasts). It is **not** what a top-K ranker is graded on. NDCG@10 cares about the *relative order* of the top 10 candidates; it does not care that the 50th item's score is 0.03 and not 0.025. A pointwise model that is miscalibrated but preserves order is a perfectly fine ranker; a well-calibrated model that puts item 7 above item 3 is not. The two objectives disagree, and on narrow-margin surfaces (feed ranking, where the top-10 is drawn from thousands of close-to-equal candidates) the disagreement is measurable.

### 2. Class-imbalance eats the gradient

A typical click log has **1 – 5 %** CTR. In pointwise training the loss averages over millions of 0-labelled rows and tens of thousands of 1-labelled rows; the negative gradient dominates. The model learns "say zero" more than it learns "rank positives above negatives". Standard tricks — negative down-sampling, class weighting — reshape the data distribution but don't change the shape of what you're optimising. Pairwise losses, by construction, restrict the gradient to within-query pairs of opposite labels; the imbalance is a per-query property (typically 1 positive per 10 – 100 negatives in a query) and the gradient is a per-pair signal rather than an averaged-across-the-whole-batch signal.

### 3. The query-is-not-the-row scoping error

A pointwise loss averaged over all rows treats queries unequally: a query with 100 candidates contributes 100 × more gradient than a query with 1 candidate. For evaluation, this is wrong — NDCG, MRR, and recall@K are defined **per query** and averaged across queries. The pointwise optimiser is literally optimising a different objective than the ranker is being evaluated on. Pairwise / listwise losses are, by construction, averaged per query first, then across queries; they align with the evaluation shape.

### 4. Position bias is invisible to pointwise

This is the big one, and it motivates the second half of the module. A click on position 1 is *not* the same signal as a click on position 10: position 1 was *seen* by essentially every exposed user; position 10 was seen by maybe 20 % of them. The pointwise BCE loss treats the two clicks as equivalent positive labels and both no-clicks as equivalent negative labels. The model then learns that "whatever the production policy showed in position 1 is good" — which is a feedback loop, not learning. Chapters 05 – 07 build the propensity-weighted correction; this chapter just plants the flag that pointwise cannot even *see* the problem.

**Consequence.** Pointwise is fine when (a) you are early in a surface's lifecycle and don't have enough data for the fancier losses to pay, (b) you need calibrated probabilities for a downstream economic computation (ad auctions, revenue forecasting), or (c) your logged list sizes are tiny (≤ 5 candidates) so pairwise and pointwise collapse to similar gradients anyway. Everywhere else — mature feed-style surfaces, search results, retrieval top-K scoring — pairwise or listwise is the default upgrade.

## What the LTR training loop looks like

The contract at training time is now:

```
train_step(batch_of_queries) -> loss
      batch_of_queries ::= List[Query]
      Query ::= (query_id, List[(item_features, label)])
      label ::= graded relevance ∈ {0, 1, 2, 3, 4}  // Letor / MSLR
              | clicked ∈ {0, 1}                   // production click logs
              | dwell_time ∈ R⁺                    // engagement signals
```

The two production libraries that implement this (LightGBM, XGBoost) take a flat `(X, y)` matrix plus a `group` vector that names the per-query boundaries:

```
X.shape      = (sum_of_candidates_across_queries, n_features)
y.shape      = (sum_of_candidates_across_queries,)
group.shape  = (n_queries,)          // group[i] = size of query i
sum(group)   == X.shape[0]
```

Chapter 03 builds this end-to-end on the public **MSLR-WEB10K / WEB30K** and **Yahoo! Learning to Rank Challenge** datasets. The point here is that the `group` vector is the structural change that makes LTR LTR. If you forget to pass it, LightGBM silently trains pointwise even on `objective="lambdarank"`. That is the single most common first-week-on-the-job LTR bug; name it now and never hit it in production.

## The ranking metrics, named up front

LTR evaluation is on **top-K ranked-list quality**, not accuracy:

- **Precision@K** — fraction of the top K that are relevant. Simple but ignores graded relevance and position within the top K.
- **MAP (Mean Average Precision)** — average precision across queries; standard IR metric.
- **MRR (Mean Reciprocal Rank)** — `1 / rank_of_first_relevant` averaged across queries. Right when the user is looking for one answer (navigational search).
- **NDCG@K (Normalised Discounted Cumulative Gain)** — the canonical graded-relevance ranking metric. `DCG@K = Σᵢ (2^grade_i − 1) / log₂(i + 1)`; NDCG = DCG / IDCG (the ideal DCG, i.e., the ordering sorted by true relevance). NDCG@K is the primary metric LambdaMART was designed around (chapter 02).
- **Expected Reciprocal Rank (ERR)** — Chapelle et al. CIKM 2009; a cascade-model-aware variant of MRR that discounts positions by observed-click probability. Shows up again in chapter 05's click models.

Which metric a team optimises is a product decision. The engineer owns *that it is named up front* — you cannot ship an LTR model without naming the metric it is tuned for and evaluated against, because pairwise and listwise losses specialise toward different metric shapes (LambdaRank is NDCG-aware; ListNet is cross-entropy over permutations; XGBoost `rank:pairwise` is MAP-indifferent).

## The counterfactual turn

Chapters 05 – 10 shift the frame. Everything above assumed the training labels were *unbiased* samples of relevance. For recsys they are not. The labels are generated by a chain of causes:

```
user → production_policy_p0 → shown_list → position → click
                     ↓
                  logged
```

The user's click is conditional on (a) the production policy `p0` choosing the list, (b) the position of the item within the list (position bias), (c) whether the user examined that position at all (cascade), (d) whether the user trusted the shown ranking (trust bias). Treating the click directly as "the user liked this" overstates production-policy items and understates never-exposed items. The module's second half:

- **Chapter 05** names the three canonical click models — **PBM (Position-Based Model)**, **cascade model**, **trust bias** — and shows what each one factorises `P(click | shown_at_position)` into.
- **Chapter 06** estimates propensities empirically. Two techniques: **intervention experiments** (randomise the top-K order on a small traffic slice; the resulting click distribution reveals position bias) and **online-logged interventions** (whatever randomisation the production policy already introduces, e.g. exploration from mod-108, can be re-used as the propensity estimator).
- **Chapter 07** plugs those propensities into training — **IPS-LTR** (Joachims, Swaminathan, Schnabel WSDM 2017) and **Recommendations-as-Treatments** (Schnabel et al. ICML 2016). This is the standard unbiased-LTR recipe.
- **Chapter 08** builds the **off-policy evaluation** estimator family — **IPS**, **SNIPS** (Swaminathan & Joachims NeurIPS 2015), **doubly robust** (Dudík, Langford, Li ICML 2011), **POEM** (Swaminathan & Joachims ICML 2015). These are how you estimate "what would have happened if we had deployed candidate policy π instead of production policy p0", from logs alone.
- **Chapter 09** uses **KuaiRec** (Gao et al. CIKM 2022) as a *fully-observed* benchmark — Kuaishou's rare dataset where a sub-population of users saw essentially every item, so you can grade off-policy estimators against ground-truth counterfactual outcomes.
- **Chapter 10** composes all of the above into the **pre-A/B offline launch gate**: a release checklist that uses DR / SNIPS to kill candidate models before they pay the A/B-test cost.

The organising claim is simple. Every mature recsys team eventually builds the gate in chapter 10. Teams that don't, pay in A/B false-positives: candidate models that look "+2 %" in offline pointwise AUC go negative in A/B, and the team learns the counterfactual lesson the expensive way.

## Boundary — what this module does not re-teach

Two adjacent bodies of work this module composes with but does not own:

- **Causal-inference foundations.** The propensity-score and doubly-robust estimator machinery (Rosenbaum & Rubin 1983; Robins, Rotnitzky, Zhao 1994 and successors) is older than recsys by thirty years. This module uses the results — IPS, SNIPS, DR — without re-deriving the causal-inference framework from scratch. The level-30 peer `model-evaluation-engineer-learning` owns the methodology-of-methodology depth: *what is the right metric for the metric itself*, variance-bound derivations, validity-of-the-validity-check reasoning. Chapter 11 draws this boundary explicitly.
- **Exploration policies.** mod-108 (bandits / RL) owns the question of *how to collect better-propensity data* going forward — Thompson sampling, ε-greedy, LinUCB, contextual bandit rewards. mod-107 uses whatever logs it is given; mod-108 shapes the data-collection policy that generates those logs. Chapter 06 names the handoff.

## Chapter map

| # | Chapter | What it covers |
|---|---|---|
| 01 | *(this)* The LTR Contract and Where Pointwise Breaks | Pointwise failure modes, the LTR contract, the chapter map. |
| 02 | RankNet, LambdaRank, LambdaMART, ListNet | The four canonical pairwise/listwise losses, when each is right. |
| 03 | LightGBM `lambdarank` and XGBoost `rank:ndcg` | The production GBDT LTR workhorse; how to run it on MSLR / Yahoo LTR. |
| 04 | TF-Ranking — Neural LTR and the GBDT-vs-Neural Ablation | Pasumarthi et al. KDD 2019; when neural beats GBDT and when it doesn't. |
| 05 | Position Bias — PBM, Cascade, and Trust-Bias Click Models | Click-model taxonomy and the factorisations each one implies. |
| 06 | Propensity Estimation — Randomised-Swap and Online-Logged Interventions | Two ways to get propensity numbers; variance-vs-UX trade-off. |
| 07 | IPS-LTR and Recommendations-as-Treatments | Propensity-weighted training as the standard unbiased-LTR recipe. |
| 08 | Off-Policy Evaluation — IPS, SNIPS, Doubly Robust, POEM | The counterfactual estimator family; when each is biased, when each is unbiased, variance trade-off. |
| 09 | KuaiRec — A Fully-Observed Benchmark | Why KuaiRec is the OPE sanity-check dataset and how to use it. |
| 10 | The Pre-A/B Offline Launch Gate | Composing DR / SNIPS into a release checklist that kills bad candidates offline. |
| 11 | Boundary to `model-evaluation-engineer-learning` | What the methodology-of-methodology peer owns and what this engineer consumes. |

## Summary

- Pointwise losses treat each `(user, item)` row as an independent classification; they align with calibration, not ranking, and they are blind to query structure, class imbalance, and position bias.
- LTR replaces the row-independent loss with a **list-structured** loss — pairwise (within-query pairs) or listwise (whole-list permutation / cross-entropy). The `group` vector is the structural change that makes the library actually train LTR; forgetting it silently retrains pointwise.
- The ranking metrics (NDCG@K, MRR, MAP, ERR) are per-query and averaged across queries; the loss shape is matched to the metric shape, not to accuracy.
- The second half of the module admits the training data is drawn from a *past exposure policy* mediated by position bias and cascade effects. IPS-LTR corrects training; SNIPS / DR correct evaluation; KuaiRec validates the correction; the chapter-10 offline gate ships it as a release checklist.
- Methodology-of-methodology depth (variance bounds, validity-of-validity) lives at the `model-evaluation-engineer-learning` peer boundary (chapter 11).

Chapter 02 opens with the first family of ranking losses — RankNet, LambdaRank, LambdaMART, ListNet.
