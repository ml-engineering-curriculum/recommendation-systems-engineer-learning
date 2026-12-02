# exercise-01: Feature Hierarchy Authoring for One Surface

**Estimated effort:** 2 hours

## Objective

Author the feature-hierarchy document — the artefact chapter 01 named as "the single most leveraged" of this module — for one concrete consumer surface. The output is a markdown file plus a short companion YAML (or JSON) that downstream exercises 02–05 load as input. The exercise is **design**, not code: it forces you to make the entity-×-freshness classification and the freshness-SLA / degraded-behaviour decisions explicit, because the subsequent exercises will consume the file you produce here.

## Prerequisites

- Chapter 01 of this module (feature hierarchy and freshness SLAs).
- Chapter 02 of this module (event-schema contract) — read for the event taxonomy vocabulary.
- You can skim mod-101 chapter 02 (multi-stage architecture) for the cascade vocabulary if needed.

## Problem statement

Pick **one** surface. It must be a surface you can describe concretely — real or well-researched — not an abstraction. Three usable options, in order of preference:

1. A surface **at your current employer** that you own or have observed closely. (Do not publish private details to a public repo; keep the file in a private location or sanitise.)
2. A surface described in a public engineering post — Netflix home row, Pinterest home feed, LinkedIn feed, Spotify Discover Weekly, YouTube Up Next, DoorDash homepage, Instacart Same-Day replacement ranking. Base the design on the public writing.
3. A hypothetical surface you specify in enough detail to be concrete — e.g., *the "Related recipes" rail on a cooking-video platform with 50 M MAU, 20 M items, and a ~15 ms fine-rank latency budget*.

For that surface, write the feature-hierarchy document.

## Requirements

### Part A — the document

A markdown file `hierarchy.md` with the following sections.

1. **Surface description.** Two paragraphs: what the surface shows, who the users are, the business metric the ranker optimises, approximate cardinality (MAU, catalog size), and the serving-time latency budget.

2. **Feature table.** One table with one row per feature. Columns:
   - `feature_name`
   - `entity` — user / item / context / interaction
   - `freshness_class` — static / slowly-changing / real-time
   - `source` — which event type or dim table it derives from (reference the event taxonomy from chapter 02)
   - `transform` — one-sentence description
   - `freshness_sla` — numeric; include units
   - `online_read_shape` — e.g. "lookup by user_id", "lookup by item_id, batched 100 per request"
   - `owner` — team alias
   - `degraded_fallback` — what the ranker does if the feature is stale or missing (prose or short enum)

   The table should include at least 20 features — enough to cover every one of the four entities and every one of the three freshness classes. Include at least one interaction / sequence feature and at least one content-embedding feature.

3. **Latency-budget analysis.** A short section (~half a page) that, given the surface's latency budget, works through: how many features the fine-rank reads per candidate, how many candidates it scores, what the resulting multi-get shape is, and whether the current feature set fits. Call out the one or two features whose derivation would blow the budget if not pre-materialised.

4. **Deferred features.** A sub-table of features you considered but excluded with a one-line rationale. This is the artefact that prevents the inevitable "why didn't we have X?" question six months later.

### Part B — the YAML companion

A `hierarchy.yaml` with the same information in a shape the next exercises can consume. Minimal skeleton:

```yaml
surface:
  name: ...
  description: ...
  latency_budget_ms: ...
features:
  - name: u_ctr_30d
    entity: user
    freshness_class: slowly_changing
    source: impression + click
    transform: Laplace-smoothed CTR, 30-day window, k=10 p=0.05
    freshness_sla: 24h
    online_read_shape: lookup_by_user_id
    owner: recsys-ranking
    degraded_fallback: fall back to population CTR
  - ...
```

Keep the YAML flat and parseable. Exercises 02–05 will load it.

## Starter guidance

- **Pick a surface where you can defend the entity and cardinality choices.** The whole exercise degrades if the surface is vague.
- **Be explicit about the degraded fallback per feature.** The default answer "fall back to zero" is almost never correct — zero means *prior-anchored* for some features and *missing-signal* for others. Write what the ranker actually does.
- **Do not skip the interaction feature.** Interaction features are the hardest to classify and the ones most likely to be missed; forcing one into the table is the point.
- **Include a content embedding** — chapter 01 explicitly calls out content features as peer-owned. Record the owner as `nlp-engineer` or `computer-vision-engineer` with a version.
- **Use mod-101 chapter 02's multi-stage cascade** as the mental model for which stage reads which features. The feature table implicitly constrains the model architecture; chapter 05's `FeatureService` is the downstream artefact.

## Acceptance criteria

- `hierarchy.md` and `hierarchy.yaml` checked in at the exercise path.
- At least 20 features; coverage of all four entities and all three freshness classes.
- Every feature has a numeric freshness SLA, an owner, and a degraded-behaviour fallback.
- At least one interaction / sequence feature.
- At least one content-embedding feature with an upstream peer owner.
- Latency-budget analysis is concrete — one or two specific features are called out as pre-materialisation requirements, with numbers.
- A "deferred features" sub-table is present and non-trivial (≥ 3 rows with one-line rationales).
- The YAML parses cleanly (verify with `python -c "import yaml; yaml.safe_load(open('hierarchy.yaml'))"`).

## Stretch goals

- Walk the hierarchy against the chapter-02 event-schema contract and flag any feature whose source event is not in the taxonomy you drafted. Propose the event-type additions needed.
- Mock up the chapter-05 Feast `FeatureView` + `FeatureService` definitions that the hierarchy would generate.
- Add a column to the feature table for "chapter-07 parity audit thresholds" — mismatch rate ceiling and max |served − recomputed|.
- If you work on a two-sided marketplace, add a row for the supply-side feature hierarchy (creator / seller / driver / host-side features) and note which rankers consume them.
- Lift one feature out as a draft chapter-08 datasheet.
