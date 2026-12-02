# exercise-06: Embedding Sharding and a Monolith-Style Collisionless Table

**Estimated effort:** 3 hours

## Objective

Operate the embedding-table infrastructure at two extremes:

1. **TorchRec sharding** (chapter 09): take the DLRM from exercise 01 and run it under *multiple* sharding plans, measure throughput, and reason about why the planner picked what it picked.
2. **A minimum-viable collisionless embedding table** (chapter 10): implement a Monolith-style dynamic-vocabulary table in PyTorch, swap it in for one of the sparse features in DLRM, and measure the AUC + memory trade-off versus the standard hashed table.

The point of the exercise is to **own the storage layer** — not just use it as a black box.

## Prerequisites

- Chapters 09 (TorchRec sharding + FBGEMM) and 10 (collisionless + HugeCTR HPS) of this module.
- Exercise 01 of this module (trained DLRM on Criteo with TorchRec).
- Python 3.10+, PyTorch 2.x, TorchRec, FBGEMM-GPU.
- At least 2 GPUs for the sharding exercise; 4 GPUs preferred.

## Problem statement

Part A: run DLRM under four TorchRec sharding plans, measure throughput and communication cost, and argue which one is optimal for the hardware you have. Part B: implement a collisionless table and swap it in for one sparse feature; measure the long-tail AUC and memory cost.

## Requirements

### Part A — TorchRec sharding plan sweep

1. Start from the DLRM + Criteo pipeline from exercise 01.
2. For the `26`-feature Criteo embedding set, run training under **four** explicit sharding plans:
   - **Plan A — all data-parallel.** Replicate every table on every rank. This fails for the largest tables (OOM) on most hardware; document the failure if so.
   - **Plan B — all table-wise.** Each table assigned to one rank. The planner's typical default for small clusters.
   - **Plan C — all row-wise.** Every table sharded by rows across all ranks.
   - **Plan D — mixed, planner-chosen.** Let `EmbeddingShardingPlanner` pick.
3. For each plan (that fits in memory), measure:
   - **Steps/sec** (samples/sec per rank).
   - **Per-step profiler breakdown**: embedding-bag forward, all-to-all, dense forward/backward, as fractions of step time.
   - **HBM usage** per rank.
   - **Cross-rank communication bytes** per step (from `torch.distributed` profiler or NCCL stats).
4. For plans that OOM, document which table was the first to fail and why.
5. Produce a comparison table and a short reasoning (1 paragraph) for which plan the planner picked and why.

### Part B — minimum-viable collisionless embedding

1. Pick **one sparse feature** from Criteo — ideally one with many rare ids (the highest-cardinality feature is a good target).
2. Collect `id -> count` statistics on the training set: how many unique ids, how many are rare (< 5 occurrences), how many are in the long tail (< 10).
3. Implement a Monolith-style collisionless embedding module in PyTorch (see chapter 10's sketch for the shape). Required:
   - Dynamic row allocation: grow the backing tensor on demand.
   - `min_occurrences` filter: an id must be seen `≥ k` times before it gets a row (fallback to a shared "OOV" embedding before that).
   - TTL-based eviction: ids not accessed in the last `N` steps are evicted (track per-row last-access step).
   - Thread-unsafe is acceptable; a unit test on single-threaded training is enough.
4. Replace the chosen feature's embedding bag with your collisionless module. Keep the other 25 features on the standard TorchRec hashed table.
5. Train under the same recipe as exercise 01.

### Part C — collisionless evaluation

1. Report AUC and log-loss on the test set.
2. Compare to the standard hashed-table DLRM (exercise 01).
3. **Long-tail breakdown.** Split test impressions by the chosen sparse feature's id rarity:
   - Hot ids (observed > 1000 times in training).
   - Warm ids (observed 10 – 1000 times).
   - Cold ids (observed < 10 times — the regime where hashing causes the most collision damage).
4. Report per-slice AUC. The collisionless table should win most on cold and warm slices; hot slices should be unchanged.
5. **Memory audit.** Report:
   - Peak table memory for the collisionless variant over training.
   - Final table size (rows × embedding dim × 4 bytes).
   - Final `# unique ids` in the table.
   - Fraction of total observed ids that were admitted (`min_occurrences` filter rate).
   - Fraction of admitted ids that were evicted over training (TTL eviction rate).

### Part D — analysis (one page)

Argue:

1. **Which sharding plan wins and why.** Explain the planner's choice (plan D) in terms of the table-size distribution and the communication costs.
2. **Where does the all-row-wise plan hurt?** Expect: more all-to-all bandwidth, potentially a lower steps/sec on small clusters. Document.
3. **Did the collisionless table improve long-tail AUC?** By how much? Was the improvement worth the operational cost (unbounded memory growth, TTL tuning)?
4. **What would you ship?** For the surface you implemented, would you adopt a Monolith-style collisionless table for the highest-cardinality feature, or stay with hashing? Argue with your numbers.

### Part E — deliverables

1. `plan_sweep.py` — runs the four sharding-plan configurations and dumps results.
2. `collisionless_embedding.py` — the minimum-viable Monolith-style table.
3. `train_collisionless.py` — DLRM with the hybrid (collisionless on one feature, hashed on the rest).
4. `results.md` — the sharding comparison table, the long-tail AUC breakdown, the memory audit, and the analysis.
5. Profiler traces for at least one sharding plan (`torch.profiler` output; export to the Chrome tracing format).
6. A `README.md`.

## Starter guidance

- **Sharding plans in TorchRec.** The `EmbeddingShardingPlanner` exposes a `plan` output you can introspect; forcing a specific plan requires the explicit `ShardingType` per table in the `TopologyAwareSharder`. See TorchRec's docs for the exact API.
- **Measure, don't assume.** Even on 2 GPUs, the data-parallel plan can occasionally be fastest if all tables are small. Don't skip the measurement; your intuition is wrong until the profiler tells you otherwise.
- **The collisionless table doesn't need to be production-grade.** Serial execution, no lock-free reads, no WAL, no eviction snapshot — all fine for this exercise. The point is the shape, not the robustness.
- **Pick the right feature to go collisionless on.** The feature should have (a) many rare ids (so the collision problem exists), and (b) enough training data that a dynamic table can meaningfully grow during training.
- **Audit memory growth.** Without eviction, a collisionless table grows unboundedly. Start with aggressive TTL (e.g., evict rows not accessed in the last 100 k steps) and tune.

## Acceptance criteria

- At least **three** of the four sharding plans run to completion (data-parallel may OOM; document if so).
- Steps/sec, HBM usage, and all-to-all bytes are reported per plan.
- The collisionless table is implemented with the three mechanisms: dynamic allocation, `min_occurrences` filter, TTL eviction.
- Long-tail AUC breakdown is reported in three slices (hot / warm / cold).
- Memory audit is complete: peak size, final size, admission rate, eviction rate.
- The analysis explicitly answers all four Part D questions with evidence from the measurements.
- Reproducibility: pinned seeds, deterministic sharding-plan assignments.

## Stretch goals

- Run the plan sweep on **2 nodes** (requires IB-interconnected GPU clusters). The TWRW plan should appear in the planner's output; measure the inter-node bandwidth cost.
- Replace the collisionless table's underlying data structure with a **Cuckoo hash** (Monolith's actual choice), not a Python dict. Report the lookup-latency impact.
- Add a **WAL** to the collisionless table and verify fault-tolerance: kill the training mid-run, restore from the WAL + last snapshot, and confirm no AUC regression.
- **INT8 quantise** the collisionless table at serving time using FBGEMM; measure the AUC impact on cold items specifically.
- Compare your collisionless table's growth rate to the Zipf / power-law expectation: plot `log(unique_ids)` vs `log(observations)` and check the slope.
