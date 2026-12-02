# exercise-02: Batch Features with Spark and NVTabular

**Estimated effort:** 2 hours

## Objective

Build the end-to-end batch feature pipeline from chapter 03 on a public dataset, with Spark for aggregates and NVTabular for the training-set-ready encoding. The pipeline must be reproducible, unit-tested, and emit a feature table and encoded Parquet shards that exercise 04 will ingest.

## Prerequisites

- Chapter 03 (batch feature pipelines on Spark + NVTabular).
- Exercise 01 — you will implement a subset of the features your hierarchy declared.
- Local installs of `pyspark>=3.5`, `nvtabular` (NVIDIA Merlin stack; CPU mode is acceptable for this exercise), `pyarrow`, `pyyaml`.
- A public recsys dataset. Two acceptable choices:
  - **MovieLens-25M** (<https://grouplens.org/datasets/movielens/25m/>) — simpler, treats ratings as both interaction and label.
  - **Amazon Reviews 2023** (<https://amazon-reviews-2023.github.io/>; Hou et al., arXiv 2403.03952) — richer features, larger scale.

## Problem statement

Pick a dataset. Derive from it an **event-log table** (impression + click surrogate: present rating ≥ 4 as a click, rating 1–3 as a negative, use timestamp as `event_ts`). From that event log, build:

- A **user daily feature table** with at least five user-side features, including two windowed aggregates with Laplace smoothing.
- An **item daily feature table** with at least five item-side features, including two windowed aggregates and the item age since first-seen.
- A combined **training-set Parquet** (joined by `(user_id, item_id, event_ts)`) encoded with NVTabular — categoricals hashed via `Categorify`, continuous features normalised.
- A persisted NVTabular workflow artefact (the `Categorify` vocabulary) in a versioned path.

## Requirements

### Part A — Spark aggregates

1. **Replayable landing.** Write a small script `landing.py` that transforms the dataset into a Parquet partitioned by `event_date` under `data/events/`. Do this once; the rest of the pipeline reads from this.

2. **Pipeline job.** `batch_features.py` reads `data/events/` and emits:
   - `data/features/user_daily/as_of=YYYY-MM-DD/*.parquet`
   - `data/features/item_daily/as_of=YYYY-MM-DD/*.parquet`

3. **Per-row `as_of` column.** Every emitted row carries `as_of` equal to the last date of its aggregation window, per chapter 06.

4. **Windowed aggregates with explicit smoothing.** Implement at least `u_ctr_7d`, `u_ctr_30d`, `i_ctr_7d`, `i_ctr_30d` with Laplace smoothing. The smoothing constants `k` and `p` are declared as top-level module constants with a comment pointing to chapter 03's rationale.

5. **Partitioning + clustering.** Write the feature tables partitioned by `as_of`. Sort or Z-order by the entity id within partitions.

6. **Replay-safe.** Running the job for an historical `as_of` produces the same output. No `datetime.now()` or `random.*` with unseeded state inside the job.

### Part B — NVTabular encoding

1. **Workflow definition.** `nvt_encode.py` that reads the joined training-set Parquet and applies:
   - `Categorify` on `user_id`, `item_id`, and any categorical dimensions (e.g., genre / category).
   - `LogOp` → `Normalize` on the continuous features.
   - A label column (`clicked`).

2. **Persist the vocabulary.** The `Categorify` output path is `artifacts/categorify/v1/` and is reused by exercise 05 (parity audit).

3. **Sharded output.** Encoded shards written to `data/encoded/v1/` with `out_files_per_proc=8` and `Shuffle.PER_PARTITION`.

### Part C — tests

Three unit-test layers, in `tests/`:

1. **Smoothing correctness.** A fixture with hand-computed `clicks` and `impressions` asserts that `u_ctr_7d` matches the expected smoothed ratio to six decimals.

2. **ASOF column correctness.** A fixture asserts that `as_of` equals the last day of the aggregation window on every row.

3. **NVTabular vocab reuse.** Load `artifacts/categorify/v1/` and verify that an ID unseen at fit time maps to the OOV bucket, and that an ID seen at fit time maps to the same bucket a second time the vocab is loaded. This is the invariant chapter 07 depends on.

### Part D — deliverables

- Scripts: `landing.py`, `batch_features.py`, `nvt_encode.py`.
- Test file with the three tests.
- `requirements.txt` or `pyproject.toml` pinning Spark, NVTabular, and PyArrow versions.
- A `README.md` paragraph: which dataset, what you ran, where the outputs land, what the row counts are.

## Starter guidance

- **NVTabular CPU mode is fine.** You do not need a GPU for this exercise. Add `cpu=True` to the `Workflow` constructor and run with the pandas backend if GPU is unavailable; the artefacts produced are the same.
- **Use Iceberg, Delta, or plain partitioned Parquet** — pick the simplest that supports partition pruning on `as_of`. Plain partitioned Parquet with Spark's native reader is the quickest path; Iceberg is a stretch if you want to exercise the production shape.
- **Keep the smoothing constants as module-level constants** — this becomes the invariant exercise 03's streaming job must match.
- **Do not seed the "clicks" label from a future date.** If the "click" surrogate comes from rating ≥ 4, the `clicked` label on a row with `event_ts = T` must be derived from the rating on that row, not a rating from `T + k`.
- **Partition by `as_of` on write.** This is the shape chapter 06's ASOF-correct historical retrieval expects.

## Acceptance criteria

- `python batch_features.py` runs end-to-end on the chosen dataset and produces the two feature tables.
- `python nvt_encode.py` reads the joined training set and produces encoded Parquet + a persisted `Categorify` artefact.
- All three unit tests pass.
- The `Categorify` artefact is reproducible: deleting `artifacts/categorify/` and re-running produces a byte-equivalent (or hash-equivalent) output given the same input.
- The feature-table schema matches what exercise 04 (Feast) will register as feature views.
- README documents dataset source, version, SHA of the downloaded file, and runtime.

## Stretch goals

- Switch the output to Iceberg or Delta with ACID writes and `OPTIMIZE` / `rewrite_data_files` for file compaction after the daily write.
- Add incremental aggregation: maintain running counters per user / item across daily partitions rather than re-aggregating from scratch each day. Measure the runtime and output-byte delta.
- Add a second item feature that is **derived from a content signal** — e.g., a hashed-ngram of the title — as a stand-in for the `nlp-engineer` peer's embedding. Document the artefact handoff with a one-paragraph contract.
- Benchmark NVTabular on GPU (if available) vs CPU on the same dataset and record the throughput delta.
- Write a Great Expectations (or similar data-quality) suite over the emitted feature table that asserts non-null rates, value ranges, and schema stability.
