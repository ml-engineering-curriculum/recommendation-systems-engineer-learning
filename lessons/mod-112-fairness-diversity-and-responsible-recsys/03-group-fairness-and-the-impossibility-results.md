# Group Fairness in Recsys and the Impossibility Results

## Motivation

Chapter 02 treated fairness as a *provider-side* property — items get exposure in proportion to some notion of merit. This chapter treats fairness as a *user-side* property — different user populations, grouped by a legally protected attribute (race, sex, age, disability, national origin, religion, veteran status, pregnancy, etc., depending on jurisdiction), should receive comparable *quality of ranking*. Comparable in what sense? That is the entire question, and it has no single answer.

The user-side fairness conversation is where recsys imports a result that classification literature spent most of 2016 – 2018 wrestling with: **you cannot simultaneously satisfy every reasonable definition of group fairness.** Chouldechova 2017 and Kleinberg, Mullainathan, Raghavan 2017 showed this for classification; the recsys-equivalent incompatibilities (across exposure parity, utility parity, calibration-within-group) force the same metric-choice discipline for ranking. Re-stating that result in the ranker's native terms is the point of this chapter.

At `ai-risk-engineer-learning` level 25 the full impossibility machinery is taught in the classifier shape. This chapter does *not* re-derive the proof. It (a) names the recsys-shape reformulation, (b) walks the three canonical choices the engineer picks between, and (c) specifies the measurement artefacts that compose into chapter 09's regulatory workstreams.

## Legal and operational preamble

Three facts constrain every other sentence in this chapter and the engineer should internalise them before any code:

1. **Protected attributes are not uniformly available.** In the United States, Title VII and similar statutes make it unlawful to *use* race and some other attributes as decision inputs in most employment and credit contexts, but it is legally and ethically required to *measure* outcomes along those axes to perform an audit. The distinction between "the model may not see the attribute" and "the audit must measure the attribute" is non-negotiable. Mishandling it (letting an audit attribute leak into training features) is the first-order compliance failure.
2. **Consent and privacy law constrain the audit attribute itself.** GDPR Article 9 treats some protected attributes as *special-category data* with additional consent and legitimate-basis requirements; CCPA treats others as *sensitive personal information* with opt-out plumbing. Even collecting the audit attribute requires a legal basis, which is counsel's job to establish. Engineering carries the plumbing, not the legal basis.
3. **Legally permissible varies by vertical.** Employment-matching under NYC LL 144 *requires* a bias audit on race/ethnicity and sex and permits the Bayesian Improved Surname Geocoding (BISG) imputation when self-reporting is incomplete. Consumer credit under FCRA and ECOA has a different permission regime. Social-feed ranking under the DSA has different again. Chapter 09 names the mapping; this chapter writes the measurement.

The engineer's deliverable is a measurement pipeline that satisfies (1) – (3) simultaneously: it operates on an audit attribute that counsel has authorised, in a system that does not feed that attribute into training, and that produces group-disaggregated ranking-quality numbers that can be published without re-identifying individuals.

## The ranking-shape fairness definitions

Four reasonable definitions dominate the recsys literature. For user group `g ∈ {0, 1}` (binary for exposition; multi-group is a straightforward generalisation) and some notion of ranking quality `Q(user, rank_list)`:

### D1. Statistical parity (demographic parity) of exposure

For each item category c, the probability of seeing an item in category c is independent of the user's group:

```
P(item_shown ∈ c | user_group = 0) == P(item_shown ∈ c | user_group = 1)
```

Equivalently, the marginal distribution of recommended item categories is the same across groups.

### D2. Equal opportunity / equalised odds (recsys version)

For each `(user, item)` pair where the user would, under ground-truth, actually engage positively, the probability the ranker surfaces the item is independent of the user's group:

```
P(item_in_topK | relevant, user_group = 0) == P(item_in_topK | relevant, user_group = 1)
```

This is the true-positive-rate equality condition, lifted to ranking.

### D3. Utility parity

The expected ranking quality (NDCG, MRR, utility-at-K) is equal across groups:

```
E[Q(user, rank_list) | user_group = 0] == E[Q(user, rank_list) | user_group = 1]
```

### D4. Calibration within group

For every predicted score `s`, the empirical engagement rate conditional on the score is the same across groups:

```
P(engagement | score = s, user_group = 0) == P(engagement | score = s, user_group = 1)
```

The model's probabilities mean the same thing for every group.

## The incompatibility

Here is where the Chouldechova / Kleinberg result lands in recsys terms. **D2, D3, and D4 cannot all simultaneously hold whenever the base rate of engagement differs across groups, except in the trivial case where the model is perfect.** In natural language: if group 0 engages at 5% and group 1 engages at 15% (for any user-population or product-scope reason, including differences in surface experience, catalog fit, historical exposure, platform demographics), the model physically cannot be calibrated within each group *and* have equal true-positive rates across groups *and* have equal utility — the arithmetic that relates the three quantities is inconsistent under unequal base rates.

The classification-shape proof is Kleinberg, Mullainathan, Raghavan 2017 and Chouldechova 2017. The recsys-shape reformulation is in Pitoura et al.'s survey on fairness in rankings and in several follow-ups (Ekstrand et al. 2022). You don't need to re-derive it to ship responsibly; you need to internalise that the metric-choice is forced.

A concrete number helps. Imagine:

- Group A: base engagement rate on an item class = 10%.
- Group B: base engagement rate on an item class = 20%.
- Model trained on the combined data is perfectly calibrated *overall* (D4 globally).

For the model to also satisfy D2 (equal TPR across groups), it must *over-recommend* the class to group A relative to the model's internal confidence — which breaks D4 *within group A*. For it to satisfy D4 within each group simultaneously, it must have different per-group score-to-probability mappings — which breaks D1 (equal exposure) because the item is shown at different thresholds.

The level-40 move is naming which of D1 – D4 is the right one for your surface *and* defending it to a review panel that has read the same impossibility result.

## How each regulation picks

The metric-choice is not purely engineering. Different regulators have landed on different definitions:

- **NYC LL 144 (employment-matching recommenders)** asks for *impact ratios* — essentially the EEOC four-fifths rule, a form of D1 (demographic parity on the top-K candidate pool). The audit asks: does the recommender's selection rate for group A over group B fall below 0.8?
- **EEOC Uniform Guidelines (US employment, broader scope)** also lean on the four-fifths rule, demographic-parity-shaped.
- **EU AI Act Annex III high-risk** doesn't fix the metric — Article 15's "accuracy, robustness and cybersecurity" and Article 10's "data governance" leave room for the deployer to select the metric, but Article 72's post-market monitoring makes group-disaggregated performance mandatory in the technical documentation.
- **ECOA / FCRA (US credit)** uses a disparate-impact framing (also roughly D1) plus adverse-action notice plumbing.
- **Industry practice at major tech employers** (Meta, Google, Microsoft fairness teams, drawing on the published fairness tooling) often favours D2 (equal-opportunity-shaped, true-positive-rate equality) because it has fewer perverse incentives in surfaces where product-fit varies naturally.

Chapter 09 maps each obligation to the artefact. For this chapter: the engineer picks the metric that satisfies the regulator's text, documents the choice and its tradeoff against the other three, and ships the measurement.

## A measurement harness

In code shape, the audit computation is:

```python
def group_disaggregated_ndcg(df, k=10, group_col="audit_attribute"):
    """
    df columns: query_id, item_id, predicted_score, relevance, user_group
    """
    results = {}
    for g, df_g in df.groupby(group_col):
        results[g] = {
            "ndcg_at_k": ndcg_at_k(df_g, k=k),
            "mrr":       mrr(df_g),
            "n_queries": df_g["query_id"].nunique(),
            "n_users":   df_g["user_id"].nunique(),
        }
    # add the ratio metrics (four-fifths rule style)
    results["impact_ratio_ndcg"] = min(r["ndcg_at_k"] for r in results.values()) / \
                                   max(r["ndcg_at_k"] for r in results.values())
    return results
```

Three engineering details that matter more than the specific metric:

1. **Audit-attribute flow is firewall-separated from the training pipeline.** The `audit_attribute` column exists in the eval dataset and the audit database; it does *not* exist in the feature store that trains the ranker (mod-103). This is a hard rule enforced by access controls, schema review, and typically a dedicated audit-only service account. Violating it is the first-order compliance failure.
2. **Small-group sample variance is the single most common reporting bug.** If group B has 30 users in the audit sample, the group-B NDCG's confidence interval is ±0.1 — wider than any plausible disparity. Report with bootstrap confidence intervals or fail the audit on insufficient sample; never report a disparity whose confidence interval straddles zero as "unfair".
3. **Missing-attribute imputation (BISG and similar) is a defensible-but-controversial choice.** NYC LL 144 explicitly permits BISG for employment-matching recommenders when self-reporting is incomplete; other regulators are silent or disallow. Document which imputation you used, cite the statistic, and have counsel sign off before shipping.

## The debiasing-vs-reranking choice

Chapter 07 covers debiasing of the ranker *training*; this chapter is about *reranking* to meet a group-fairness constraint. Two interventions:

- **Post-hoc reranker**: take the ranker's top-N output and permute (or truncate and refill) to meet the demographic-parity or TPR-equality constraint. Cheap, auditable, product-team can inspect the swap list, quickly reversible.
- **Fair training**: add a fairness-penalty term to the ranker's loss during training (Beutel et al. 2017, Zafar et al. 2017, Yao & Huang 2017 are canonical). Harder to audit, slower to iterate, but closes the gap at the model level.

The level-40 default is the reranker first. It is the smaller, more reversible intervention. You ship the audit metric, you ship the reranker, you ship the launch-gate check (chapter 10 of mod-107 extended with the group-fairness dimension), and you *then* consider fair training only if the reranker leaves a structural gap.

## Pattern-template for the group-fairness launch-gate entry

Chapter 10 of mod-107 defined the pre-A/B offline launch gate. Add an entry for group fairness:

```
Candidate model is approved for A/B iff:
  for each audit group g:
    bootstrap_CI(ndcg_at_10 | g) lower bound >
        baseline ndcg_at_10 lower bound - acceptance_margin
  and
    impact_ratio(ndcg_at_10) >= 0.8     # four-fifths rule equivalent
  and
    model_card.group_fairness section is populated with the above numbers
```

The specific choice of metric (NDCG, MRR, utility) and the specific acceptance margin are product-level decisions; the engineer owns that the entry exists in the gate and is enforced per candidate.

## Boundary — what this chapter does not cover

- **Causal / counterfactual fairness** (Kusner et al. NeurIPS 2017, Kilbertus et al. NeurIPS 2017, Nabi & Shpitser AAAI 2018) is an alternative paradigm that conditions on structural-causal-model assumptions; it is outside this chapter's observational framing.
- **Deep governance-evidence packaging** — assembling the measurement into a NIST AI RMF `Measure` function or a full EU AI Act Article 11 technical file — is `ai-risk-engineer-learning` at level 25. Chapter 10 of this module draws the handoff.
- **Impossibility-proof derivation** itself is in `ai-risk-engineer-learning`; this chapter uses the result.
- **Legal opinion on the audit attribute** is counsel's. Engineering carries the plumbing; counsel carries the basis-for-processing.

## Summary

- Group fairness is user-side (unlike provider-side exposure fairness from chapter 02): it asks whether protected-attribute-defined user groups receive comparable ranking quality.
- Four canonical definitions (statistical parity, equal opportunity, utility parity, calibration within group) are mutually incompatible when base rates differ across groups — the recsys reformulation of Chouldechova / Kleinberg. The engineer must pick.
- Which definition applies is a regulatory-and-product decision; NYC LL 144 picks demographic-parity (four-fifths rule), EU AI Act Annex III leaves room for deployer choice but requires group-disaggregated performance.
- The engineer's deliverables are (a) a firewall-separated audit pipeline, (b) a group-disaggregated metric report with bootstrap confidence intervals, (c) a launch-gate entry that enforces the chosen definition, (d) a reranker that closes the gap when the ranker alone doesn't meet the target.
- Depth on impossibility-proof derivation and on governance-evidence packaging lives at `ai-risk-engineer-learning` level 25.

Chapter 04 moves from measurement to intervention — the three canonical diversity-reranker families.
