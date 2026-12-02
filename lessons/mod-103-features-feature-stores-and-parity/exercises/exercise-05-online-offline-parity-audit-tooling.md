# exercise-05: Online/Offline Parity Audit Tooling

**Estimated effort:** 2 hours

## Objective

Build the closed-loop parity audit from chapter 07 on top of the stack from exercises 01–04. Log the features a mock ranker "serves" per request, recompute the same features from the feature store at historical retrieval time, and compare per-row. Flag the divergences, surface them on a dashboard, and inject three *deliberate* parity bugs to prove the audit catches them.

This is the capstone exercise of the module. It exercises the discipline that makes every chapter preceding it operationally verifiable.

## Prerequisites

- Chapter 07 (online/offline parity and the closed-loop audit).
- Exercises 01–04. The audit reads the exercise-04 Feast repo, the exercise-03 online store, and (optionally) the exercise-02 batch pipeline for recomputation.
- Local Python stack from the prior exercises. A plotting library (`matplotlib`, `plotly`) for the dashboard, or a toy Streamlit / Gradio app.

## Problem statement

Simulate a ranker that scores requests against a stream of label events (impressions + clicks) and, for every request, logs:

- `request_id`, `user_id`, candidate `item_id`s.
- The feature values *read from the online store* at that moment.
- `served_ts_ms`.
- The `feature_service_version`.

Nightly (or on-demand), run an audit job that:

1. Takes a sample of served requests (sampling rate configurable; default 1%).
2. Recomputes each feature for each `(request_id, entity)` via `store.get_historical_features(..., event_timestamp=served_ts)`.
3. Compares per row — `served_value` vs `recomputed_value`.
4. Emits per-feature audit metrics: mismatch rate, p50/p99 |served − recomputed|, total rows audited.
5. Surfaces the metrics in a tabular dashboard.

Then inject three bugs — one at a time, each one a flavour from chapter 07's skew taxonomy — and show that the audit catches each.

## Requirements

### Part A — the served-features log

`serve.py` is a small script that:

1. Connects to Redis (or the online store from exercise 04).
2. Reads `labels.parquet` (a labels frame derived from the exercise-02 events; 1000 rows is plenty).
3. For each row, issues `store.get_online_features(features=ranker_v1, entity_rows=[{...}])`.
4. Writes a `features_served` record to `data/served/YYYY-MM-DD/*.parquet` with:
   - `request_id` (a ULID)
   - `user_id`, `item_id`, `served_ts_ms`, `feature_service_version`
   - A `features` map/column with `(feature_name, served_value)` pairs.

### Part B — the audit job

`audit.py` is the closed-loop audit:

1. Loads the `data/served/` partition for the day being audited.
2. Constructs an entity_df with `(entity ids, event_timestamp=served_ts_ms)`.
3. Calls `store.get_historical_features(entity_df=..., features=ranker_v1).to_df()`.
4. Joins recomputed and served on `(request_id, user_id/item_id, feature_name)`.
5. Computes per feature:
   - `total_rows`
   - `mismatch_rows` (where `|served − recomputed| > epsilon` for continuous; strict inequality for categorical)
   - `mismatch_rate`
   - `p50_abs_diff`, `p99_abs_diff`
6. Writes an `audit_report.parquet` (long form: `feature, metric, value`) and an `audit_report.md` (human-readable table).

### Part C — the dashboard

`dashboard.py` or a Jupyter notebook that:

1. Reads a history of `audit_report.parquet` runs (produce at least three — the baseline plus the three bug injections below).
2. Shows a table of `feature, mismatch_rate, p99_abs_diff, delta_vs_last_run`.
3. Shows a line chart of `mismatch_rate` over time per feature.

A Streamlit app is overkill; a Matplotlib figure saved to PNG and a Markdown table is enough. The point is the *content*, not the UI.

### Part D — the three injected bugs

Each bug is a one-line change to one script that *should* cause the audit to catch it. Run the baseline audit, inject one bug, rerun the serve step for a fresh partition, rerun the audit, and screenshot the delta.

Inject these three in sequence (revert after each):

1. **Smoothing-constant drift.** Change `k` in the Flink / Spark aggregator by 20% without touching the feature definition. The audit should show a non-zero mismatch rate on the affected features, with a p99 absolute difference in the range of the smoothing shift.

2. **TTL drift.** Reduce the `ttl` in the Feast feature view such that the ASOF join at serving time returns the prior-period value but the online store has the newer value. The audit should flag per-row mismatches equal to the inter-partition delta.

3. **Vocabulary drift.** For a categorical feature (e.g., `genre`), change the `Categorify` artefact between serving and training (either rebuild it from a different sample or shift the hash salt). The audit should flag a high mismatch rate on that feature.

Each bug is documented in a `BUGS.md`: what the bug was, what the audit metric moved to, and the diagnostic the engineer would use to root-cause (which chapter-07 skew-source row it corresponds to).

### Part E — deliverables

- `serve.py`, `audit.py`, `dashboard.py` (or notebook).
- `BUGS.md` with the three injected bugs and the observed audit deltas.
- A baseline `audit_report.md` from the clean run and three post-injection reports.
- `README.md` describing the audit threshold policy — at what mismatch rate the audit is "green", "yellow", "red".

## Starter guidance

- **Keep the ranker a mock.** You do not need a trained model; a random scorer over the candidates is fine. The audit does not care what score the model produces; it cares about the feature values read.
- **Use the exact same Feast `FeatureService` from exercise 04 on both sides.** The point of the audit is to validate that *given the feature service*, the served values equal the recomputed values. If the served and recomputed services diverge, you are measuring a different thing.
- **For continuous features, use an `epsilon` of `1e-6`** by default. Floating-point serialisation to and from Parquet / Redis introduces rounding; the audit should not flag rounding as a bug.
- **For categorical hashed features, `epsilon = 0`.** A hash mismatch is always a bug.
- **Document which chapter-07 skew-source row each injected bug corresponds to.** This is the pedagogical payoff — the audit catches each flavour and you name it.

## Acceptance criteria

- `serve.py` populates `data/served/` with at least 1000 request records.
- `audit.py` produces an `audit_report.md` with one row per feature and the five metrics.
- The baseline audit on an uncompromised stack shows mismatch rate < 0.1% on continuous features and == 0 on categorical features. (Non-zero on continuous is acceptable if explainable by Parquet/Redis rounding; document in the README.)
- Each of the three injected bugs causes the audit to move materially — at least one feature's `mismatch_rate` crosses 5% or `p99_abs_diff` crosses a magnitude obvious to a reader.
- `BUGS.md` correctly maps each bug to the chapter-07 skew-source row.
- The dashboard surfaces the baseline and the three bug runs in a single trendline per feature.

## Stretch goals

- Add the distribution-audit tier (KS / chi-square) to the audit job and show which features move on distribution even when per-row rates look fine. Trigger it by shifting the label distribution rather than the feature itself.
- Wire the audit into a scheduler — Airflow / Dagster / Prefect — with a page on sustained mismatch rate > threshold.
- Extend the `features_served` log to include the **model score** as well, so a sister audit can compare offline-model-on-served-features vs online-served-score and expose model-version drift separately from feature drift.
- Add lineage: the audit report resolves each feature to its chapter-08 datasheet URL, so a reader clicking a flagged feature lands on the owning team's on-call rotation.
- Fuzz the audit itself: inject a fourth, subtler bug — a timestamp-interpretation error (`ingest_ts` vs `event_ts` swap) — and show whether your audit catches it. Add the missing coverage if not.
