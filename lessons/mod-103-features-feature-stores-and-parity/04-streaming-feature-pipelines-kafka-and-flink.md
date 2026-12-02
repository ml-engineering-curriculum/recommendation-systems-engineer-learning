# Streaming Feature Pipelines on Kafka and Flink

## Motivation

The *real-time* freshness class from chapter 01 — in-session view counts, last-N clicked items, 5-minute item CTR, abuse flags — is where the ranker earns its liveness. A user who just clicked three cooking videos should see cooking signals at the next request, not at 03:00 UTC tomorrow. The batch pipeline (chapter 03) cannot deliver that. Streaming can.

Two tools dominate this layer:

- **Apache Kafka** — the durable, partitioned, replayable log that carries the event stream from chapter 02 and feeds every downstream processor.
- **Apache Flink** — the event-time stream processor that computes windowed aggregates with correct watermarking and writes the results to the online store.

Kafka Streams, Spark Structured Streaming, Beam-on-Dataflow, and Materialize are legitimate alternatives at different operating points. Flink is the canonical reference here because its event-time model (Akidau et al., *The Dataflow Model*, VLDB 2015; formalised by Carbone et al., *Apache Flink: Stream and Batch Processing in a Single Engine*, IEEE Data Engineering Bulletin 2015) is the standard against which every other stream processor is measured for correctness on late and out-of-order events.

## The streaming pipeline, end-to-end

```
Serving tier emits events
        │
        ▼
Kafka topics  (event-type partitioned, keyed by user_id)
        │
        ▼
Flink job(s):  keyed by user / item / session
   - event-time windowing with watermarks
   - stateful aggregates with RocksDB-backed state
   - sink to online store + sink to offline log (dual-write)
        │
   ┌────┴─────────────┐
   ▼                  ▼
Online store      Offline log (Parquet on Iceberg)
(Redis / Dynamo /  → batch pipeline backfills
Bigtable)          (chapter 03 → chapter 06)
```

Three design decisions dominate this diagram and are the subject of the rest of this chapter:

1. **Event-time vs processing-time semantics.** Which clock a window closes against.
2. **State backend and checkpointing.** Where the per-key aggregation state lives and how it survives restart.
3. **Dual-write to the offline log.** How the stream output becomes training-set-readable so that online and offline see the same values (chapter 06, chapter 07).

## Event-time vs processing-time

Every streaming aggregation is over a *window*, and every window needs a notion of *when it is closed*. Two clocks exist:

- **Event time.** The time the event *happened* in the world, read from `event_ts_ms` in the schema from chapter 02.
- **Processing time.** The time the processor *received* the event.

Processing time is trivially monotonic but gives wrong answers when events arrive late or out of order — common at high throughput, during back-pressure, or after a partition catches up from a rebalance. Event time gives right answers at the cost of needing a **watermark** — the stream processor's running belief about "we have probably seen all events with `event_ts_ms ≤ W` by now."

Flink's event-time API is the canonical shape:

```java
WatermarkStrategy<RecsysEvent> strategy = WatermarkStrategy
    .<RecsysEvent>forBoundedOutOfOrderness(Duration.ofSeconds(30))
    .withTimestampAssigner((e, ts) -> e.getEventTsMs());
```

- **Bounded out-of-orderness.** We accept events up to 30 s late; events later than that are routed to a side output (see "late events" below).
- **Watermark emission.** Flink emits a watermark `W = max_seen_event_time - 30s` periodically; downstream windows with end time `≤ W` are closed.

This is the *same* late-event horizon the event-schema contract (chapter 02) commits to. The contract and the Flink job must agree; divergence between them is a common source of silently-dropped events.

## A concrete Flink job: last-N click sequence

The sequence feature "the user's last 10 clicked items, newest first" is a sequential-recsys staple (mod-106). The streaming version keeps the sequence always-fresh:

```java
DataStream<RecsysEvent> events = env
    .fromSource(KafkaSource.<RecsysEvent>builder()
                    .setBootstrapServers("...")
                    .setTopics("recsys.events.click")
                    .setValueOnlyDeserializer(new ProtoDeserializer<>(RecsysEvent.class))
                    .build(),
                strategy,
                "click-source");

events
    .keyBy(RecsysEvent::getUserId)
    .process(new KeyedProcessFunction<String, RecsysEvent, UserSequence>() {

        private ValueState<Deque<String>> lastN;

        @Override
        public void open(Configuration c) {
            lastN = getRuntimeContext().getState(
                new ValueStateDescriptor<>("last_10_clicks", TypeInformation.of(new TypeHint<>() {})));
        }

        @Override
        public void processElement(RecsysEvent e, Context ctx, Collector<UserSequence> out) {
            Deque<String> seq = lastN.value();
            if (seq == null) seq = new ArrayDeque<>(10);
            seq.addFirst(e.getItemId());
            while (seq.size() > 10) seq.removeLast();
            lastN.update(seq);
            out.collect(new UserSequence(
                e.getUserId(), new ArrayList<>(seq), e.getEventTsMs()));
        }
    })
    .sinkTo(onlineStoreSink)
    .name("last-10-clicks-online");
```

Three observations:

- **Keyed state is per-key.** The `ValueState<Deque<String>>` is scoped per `user_id` — Flink handles the partitioning, serialisation, and checkpointing. The state is stored in **RocksDB** on each task manager and checkpointed to durable storage (S3 / GCS) on a configured interval.
- **No window needed.** This is not an aggregation over a window; it is a stateful projection. The output stream carries *every* updated sequence. Downstream the online store sink takes the latest per key.
- **Output has an event time.** The emitted `UserSequence` carries the event time of the click that triggered it — useful for the dual-write back to the offline log (below).

## Windowed aggregates with correctness

A 5-minute item CTR is the archetypal streaming windowed aggregate. Flink's sliding-window API:

```java
DataStream<ItemCtr> ctr = events
    .keyBy(RecsysEvent::getItemId)
    .window(SlidingEventTimeWindows.of(Time.minutes(5), Time.minutes(1)))
    .allowedLateness(Time.minutes(1))
    .sideOutputLateData(lateTag)
    .aggregate(new ItemCtrAggregator(), new ItemCtrWindowFn());
```

- **Sliding window: 5-minute size, 1-minute slide.** A new window value is emitted every minute, each covering the last 5 minutes of event time. This is the shape most ranker-visible "recent CTR" features take.
- **Allowed lateness.** After the window closes, events arriving late within `allowedLateness` cause the window to re-emit a corrected value. The *downstream* consumer must handle idempotent updates (same window end time → latest value wins). The online-store sink must be configured for last-write-wins per key.
- **Side output for truly-late events.** Events later than `allowedLateness` go to `lateTag` and feed a backfill-only path. The primary online feature never sees them live; the offline log records them so the batch pipeline (chapter 03) catches them during the next nightly re-aggregation.

The *aggregator* and the *window function* separate the running-state update from the emitted record shape. For CTR that is:

```java
public class ItemCtrAggregator
    implements AggregateFunction<RecsysEvent, long[], long[]> {
  public long[] createAccumulator() { return new long[]{0, 0}; }   // {clicks, impressions}
  public long[] add(RecsysEvent e, long[] a) {
    if ("click".equals(e.getEventType()))      a[0]++;
    if ("impression".equals(e.getEventType())) a[1]++;
    return a;
  }
  public long[] merge(long[] a, long[] b) { return new long[]{a[0]+b[0], a[1]+b[1]}; }
  public long[] getResult(long[] a) { return a; }
}

public class ItemCtrWindowFn
    extends ProcessWindowFunction<long[], ItemCtr, String, TimeWindow> {
  public void process(String itemId, Context c, Iterable<long[]> acc, Collector<ItemCtr> out) {
    long[] a = acc.iterator().next();
    double k = 100.0, p = 0.05;
    double smoothed = (a[0] + k * p) / (Math.max(a[1], 0) + k);
    out.collect(new ItemCtr(
        itemId, c.window().getEnd(), smoothed, a[0], a[1]));
  }
}
```

The smoothing constants `k` and `p` are **the same constants the batch pipeline uses** (chapter 03). If they diverge, the same feature differs between streaming and batch and parity fails. These constants are part of the feature definition in Feast (chapter 05), not a free parameter of the Flink job.

## State backend, checkpointing, exactly-once

Three pieces hold the pipeline together under failure:

- **RocksDB state backend.** Per-key state (the deque, the accumulator) lives on local disk in RocksDB. This scales to terabytes of state per task manager and is the default for any non-trivial recsys streaming job. The in-memory `HashMapStateBackend` is faster but capped by heap; use it for low-cardinality aggregates only.
- **Checkpointing.** Flink's distributed snapshot algorithm (Carbone et al., 2015 — the Chandy-Lamport descendant) writes consistent state cuts to S3 / GCS on a configured interval (10 s–1 min typical). On task-manager failure, the job restarts from the last checkpoint.
- **Exactly-once sinks.** End-to-end exactly-once requires a sink that participates in two-phase commit with the checkpoint. Kafka sinks support this natively; most online stores (Redis, Cassandra) are at-least-once, which means duplicates on failover. For last-write-wins feature records keyed by `(entity_id, feature_name)`, at-least-once is tolerable; for *delta* aggregates (increment a counter) it is not.

The exactly-once / at-least-once choice per sink is named in the pipeline design doc. Getting it wrong is the "my counter doubled after a failover" bug that burns hours.

## Online-store sinks

The streaming job's primary output is the online store that the ranker reads at serve time. Three stores dominate:

- **Redis** (open-source + Redis Enterprise). Sub-millisecond p99 for small values; Redis Streams and RedisJSON extend the API. Memory-bound, so feature TTLs matter.
- **Amazon DynamoDB** / **Google Cloud Bigtable** / **Azure Cosmos DB**. Managed KV stores with single-digit-ms p99. Larger value sizes than Redis is sensible with, and persistent by default.
- **Apache Cassandra** / **ScyllaDB**. Open-source wide-column with high write throughput. Used at massive scale (Netflix, Uber).

The feature-platform contract (chapter 09) names which store, which schema shape (`entity_id` as partition key, `feature_name` as sort key, versioned values), and which freshness-SLO measurement is run against it. The Flink sink is a thin adapter.

## Dual-write to the offline log

The parity invariant in chapter 07 — *the feature value served online is the value the training set observes offline at that `event_ts`* — requires the streaming output to also land in the offline lake. Two patterns:

### Pattern A: Flink sinks to Kafka → Iceberg

Flink writes the computed feature records to a dedicated Kafka topic (`features.user_last_10_clicks`), which is landed to Iceberg via Kafka Connect / Flink → Iceberg sink. The batch pipeline (chapter 03) reads this topic's landed partitions when assembling a training set for features that originate in streaming.

This is the cleaner pattern because the offline log *is* the stream's output, not a re-derivation of it. The batch pipeline does not re-aggregate the window; it just reads the stream's recorded output.

### Pattern B: Streaming output logged, batch re-derives

Flink writes to the online store only; the offline pipeline re-derives the same feature from raw events in a nightly batch Spark job. Parity depends on the batch-and-streaming aggregates being *mathematically identical* — the same smoothing, same window, same lateness handling. This is the classical Lambda-architecture pitfall Kreps described in *Questioning the Lambda Architecture* (O'Reilly 2014), and it is notoriously parity-fragile.

Pattern A is strongly preferred for any new recsys feature. Pattern B is accepted only for features where the offline re-derivation is trivial (literal counts that do not depend on lateness).

## Session-window features

Session-based recsys (mod-106) depends on grouping events into user sessions. Flink's session-window API is the native tool:

```java
events
    .keyBy(RecsysEvent::getUserId)
    .window(EventTimeSessionWindows.withGap(Time.minutes(30)))
    .process(new SessionFeatureFn())
```

A session is a maximal run of events separated by less than 30 minutes of inactivity. The 30-minute gap is a surface-specific hyperparameter — e-commerce typically runs shorter (10 minutes) and media longer (60 minutes). The session-feature output — items in the session, dwell per item, intents expressed — is one of the most ranker-impactful features on session-dominated surfaces.

## Testing the streaming pipeline

Four test layers:

1. **Unit tests on aggregators** with Flink's `KeyedOneInputStreamOperatorTestHarness` or `MiniClusterWithClientResource`. Golden input → expected output.
2. **Integration tests on a MiniCluster.** Full pipeline, synthetic events with known timestamps, assert on sink output. Flink's `flink-test-utils` ships the harness.
3. **Watermark correctness.** A dedicated test with out-of-order events asserting that late events hit the side output and the windows close at the expected watermark.
4. **Parity harness.** Compare the streaming job's output against a batch Spark re-derivation on the same event partition. Chapter 07 operationalises this as the parity audit.

## Operational SLOs

The streaming pipeline carries two SLOs the ranker owner tracks:

- **Ingestion-to-serve lag.** p99 of `online_store_write_ts - event_ts` for the feature's path. Typical: < 5 s for in-session features; < 60 s for 5-minute windowed features.
- **Event-time-to-watermark lag.** How far behind "now" the watermark runs. If the lag grows unbounded, the pipeline is back-pressured and windows will close later than SLA.

Grafana dashboards on Flink's exported metrics (`numRecordsIn`, `numRecordsOut`, `currentEventTimeLag`, `checkpointDuration`) are the standard instrumentation.

## Summary

- Streaming features live on Kafka → Flink → online store. The reference architecture carries event-time semantics with watermarks, keyed stateful operators, RocksDB-backed state, and checkpointed exactly-once (where sinks allow).
- Windowed aggregates use `SlidingEventTimeWindows` with an `allowedLateness` matching the event-schema contract's late-event horizon. Truly-late events go to a side output and feed the backfill path.
- The streaming job writes to the online store *and* to a dedicated Kafka topic landed to Iceberg (Pattern A) — so the batch pipeline reads the stream's output instead of re-deriving it. This is the parity-safe pattern.
- Smoothing constants, window sizes, and late-event horizons are **feature definitions**, not stream-job parameters. They live in Feast (chapter 05) and must match the batch pipeline's values.
- Session-window features anchor session-based recsys (mod-106).
- Exercise 03 builds a minimal end-to-end streaming job (Kafka + Flink + Redis + Iceberg sink) on a replayable synthetic event stream.
