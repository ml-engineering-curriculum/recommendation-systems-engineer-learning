# exercise-03: Streaming Features with Kafka and Flink

**Estimated effort:** 3 hours

## Objective

Build the streaming-feature pipeline from chapter 04 — Kafka → Flink → online store + offline log — on a local docker-compose stack, computing two concrete real-time features: a **user last-N clicks sequence** and a **5-minute item CTR**. The pipeline must have correct event-time semantics with watermarks, write to a Redis online store, and dual-write (Pattern A) the computed records back to an Iceberg / Parquet landed topic so chapter 06's point-in-time historical retrieval can find them.

## Prerequisites

- Chapter 02 (event-schema contract) and chapter 04 (streaming features on Kafka + Flink).
- Exercise 02 — the smoothing constants and feature definitions used here must match.
- Docker + docker-compose.
- One of: Flink Java/Scala SDK (preferred, closer to production), Flink Python (PyFlink; slightly more operational), or Flink SQL. The chapter uses Java as the canonical shape; PyFlink is acceptable.
- A replayable synthetic event producer. Either (a) a Python script that reads the exercise-02 landing and re-emits events to Kafka at an accelerated clock, or (b) a toy generator you author.

## Problem statement

Stand up a local Kafka + Flink + Redis + MinIO stack via docker-compose. Produce synthetic events to Kafka from the exercise-02 landing. Author a Flink job that:

1. Reads `recsys.events.click` and `recsys.events.impression` with event-time watermarks and bounded out-of-orderness.
2. For every click event, maintains a per-user keyed state `last_10_clicks` and sinks the updated sequence to Redis keyed by `user_id`.
3. For every event, aggregates a 5-minute sliding (with 1-minute slide) windowed smoothed item CTR keyed by `item_id` and sinks the window-end emission to Redis keyed by `item_id` and to an Iceberg (or partitioned-Parquet-on-MinIO) landed topic.
4. Routes events beyond the allowed-lateness horizon to a side output topic for backfill-only consumption.

The smoothing constants used in the Flink aggregator must match those from exercise 02 — proving numeric parity across pipelines is the point.

## Requirements

### Part A — local stack

`docker-compose.yml` that stands up:

- Kafka (Confluent, Bitnami, or Redpanda — any single-broker setup is fine).
- Flink JobManager + TaskManager.
- Redis.
- MinIO (S3-compatible, for the Iceberg landed topic).
- Optional: Schema Registry if you want Avro/Protobuf. JSON is acceptable for the exercise.

A Makefile target `make up` brings the stack up; `make down` tears it down cleanly.

### Part B — event producer

`producer.py` reads `data/events/` from exercise 02 and produces events to Kafka. Must:

- Honour the per-user ordering (use `user_id` as the Kafka key).
- Set `event_ts_ms` to the original event time (not wall-clock).
- Support an accelerated replay — e.g., a 24-hour window replayed in 60 seconds, by scaling the delta between successive event times.
- Emit a small configurable percentage of events out-of-order (shuffle inside a short window) to exercise the watermark path.

### Part C — Flink job

The job (Java, Scala, Python, or SQL). It must:

1. Declare an event-time `WatermarkStrategy` with `forBoundedOutOfOrderness(Duration.ofSeconds(30))`.
2. Deserialise the event payload matching the schema from exercise 02 (JSON is fine; Avro / Protobuf is a stretch).
3. For the click stream, maintain a `KeyedProcessFunction` with `ValueState<Deque<String>>` holding the last 10 clicked item IDs per user. On each click, update the state and emit `UserSequence`.
4. For CTR, keyBy `item_id`, window `SlidingEventTimeWindows.of(5 min, 1 min)` with `allowedLateness(1 min)`, aggregate with an `AggregateFunction` over `{clicks, impressions}`, and produce smoothed CTR in a `ProcessWindowFunction`. Side-output truly-late events.
5. Checkpointing enabled to MinIO (every 30 s is sufficient for the exercise).
6. RocksDB state backend.
7. Sinks:
   - Redis: last-N sequence keyed on `user_id`, CTR keyed on `item_id`. TTL per the exercise-01 hierarchy's freshness SLA for each feature.
   - Iceberg (or partitioned Parquet on MinIO): the window-closed CTR and the user-sequence updates, with `event_ts_ms` preserved. This is the chapter-04 Pattern-A dual-write.
   - Side-output Kafka topic: `recsys.events.late` for the beyond-lateness-horizon events.

### Part D — tests

1. **Aggregator unit tests.** A fixture with six impressions and two clicks within one window asserts `smoothed_ctr = (2 + k*p) / (6 + k)` to six decimals.
2. **Watermark correctness test.** A fixture with one deliberately-late event beyond the horizon asserts it is routed to the side-output topic and does *not* update the primary CTR.
3. **Parity assertion against exercise 02.** A test fixture with a known event stream is run through both the exercise-02 Spark CTR aggregator and the exercise-03 Flink aggregator. Both outputs on the same closed window must match within a small numeric tolerance.

### Part E — deliverables

- `docker-compose.yml`, `Makefile`.
- `producer.py`.
- Flink job source + build config (Maven / Gradle / pyproject).
- Tests in `tests/`.
- `README.md` with: how to run, what features are produced, where each sink lands, SLOs the job is instrumented for.

## Starter guidance

- **Start from the Flink `Table API / SQL playground` or the DataStream quickstart.** The project templates are maintained upstream and save a day of boilerplate.
- **Checkpoint to MinIO, not local disk.** The point of checkpointing to object storage is operational fidelity; local-disk checkpoints hide fault scenarios that matter in prod.
- **Instrument Flink metrics.** Expose `numRecordsIn`, `numRecordsOut`, `currentOutputWatermark`, `checkpointDuration` to a local Prometheus or at least log them. This is the baseline for the chapter-04 operational SLOs.
- **Do not combine the two features into one operator.** The sequence and the CTR have different keys (`user_id` vs `item_id`) and should be two separate pipeline branches off the same source stream.
- **The smoothing constants are shared code**, not copy-pasted literals. Put them in a module imported by both the exercise-02 Spark job and the exercise-03 Flink job. This is the single most important discipline the exercise rewards.

## Acceptance criteria

- `make up && python producer.py && flink run ...` reproduces the pipeline end-to-end.
- Two features land in Redis under documented key schemas.
- The same two features land in the offline topic (Iceberg or partitioned Parquet) with `event_ts_ms` preserved.
- Side-output topic receives events beyond the 30 s + 60 s lateness horizon and only those.
- All three tests pass; the parity test confirms the Flink and Spark aggregators agree on a shared fixture.
- Checkpointing to MinIO is verified — killing and restarting the TaskManager resumes the job from the last checkpoint.
- README documents the per-feature online-store schema and the parity invariant.

## Stretch goals

- Swap JSON for Protobuf with a Schema Registry; demonstrate a backwards-compatible schema evolution (add a new optional field on the click event) and verify the pipeline continues without a restart.
- Add a session-window feature — session-level event counts and dwell — using `EventTimeSessionWindows.withGap(Time.minutes(30))`. Sink to Redis and Iceberg.
- Instrument the pipeline with `currentEventTimeLag` and page via an alertmanager rule when p99 > 10 s.
- Replace Redis with DynamoDB Local or ScyllaDB and compare write latency.
- Dual-stream the output to both Kafka Streams and Flink and verify they produce the same aggregate (exposes subtle semantic differences).
- Run Flink SQL for the CTR aggregate and the DataStream API for the sequence; compare the development ergonomics for each.
