# Benchmarking Against MLPerf DLRM

## Motivation

A level-40 Recommendation Systems Engineer is often asked a vendor-neutral question: *given our ranker, what performance should we expect on hardware X?* The honest-but-unhelpful answer is "it depends on your model and your data." The useful answer references the industry's cross-vendor benchmark — **MLPerf** — and specifically the **DLRM** workload inside it. MLPerf is the only neutral, audited performance point that spans NVIDIA, AMD, Intel, Google, Habana / Intel Gaudi, Graphcore, and others; the DLRM benchmark is the one entry inside it that speaks to the recsys stack directly.

This chapter is not a MLPerf tutorial — the MLCommons organisation publishes those. It is about *how a recsys engineer uses MLPerf DLRM* to:

- Anchor hardware procurement decisions.
- Validate that a new serving stack is in the right ballpark.
- Narrow where to look when internal performance disagrees with vendor claims.
- Translate benchmark numbers to the chapter-01 latency budget and the chapter-05 continuous-training cadence.

## What MLPerf DLRM measures

MLPerf is governed by MLCommons. It publishes two separate suites: **MLPerf Training** and **MLPerf Inference**. Each suite has multiple workloads (image classification, object detection, speech, LLM, recommendation). The recommendation workload is **DLRM** (Deep Learning Recommendation Model) — the Meta architecture from Naumov et al. 2019, reference implementation in MLPerf's repo.

### MLPerf Training DLRM

- **Workload.** Train the reference DLRM model on the **Criteo 1 TB** click-logs dataset to a specified AUC target.
- **Metric.** Time-to-train (TTT): wall-clock to reach the AUC target. Lower is better.
- **Variants.** From v2.x onward MLPerf has used the **DLRMv2** reference based on the DCN-v2 and MLPerf-Inference-aligned workload with modifications; check the MLPerf round's release notes for the exact variant.
- **Sparse table size.** The Criteo 1 TB dataset's categorical features produce a sparse table of tens of billions of parameters; the benchmark exercises the embedding-table sharding + all-to-all communication pattern from chapter 02.

### MLPerf Inference DLRM

- **Workload.** Run inference on the DLRM reference model against a sampled query stream.
- **Metrics.** Four scenarios are standard in MLPerf Inference:
  - **Single-stream.** Minimise single-query latency.
  - **Multi-stream.** Many parallel streams, latency per stream.
  - **Server.** Random-arrival Poisson-like traffic, measure throughput at a latency SLO.
  - **Offline.** Maximise throughput at any latency.
- **SLO.** The *server* scenario pins a 99th-percentile latency SLO — for DLRM this is a sub-30 ms target depending on the round.

### Open vs closed divisions

MLPerf separates **Closed Division** (strict adherence to the reference model and hyperparameters; purely a hardware / system contest) from **Open Division** (model changes allowed; a mix of model-and-system contest). Comparisons across vendors are only meaningful within Closed. Open results are often published but should be read with the asterisk.

## Why DLRM is a useful recsys comparator

- **Shape-realistic.** DLRM has the embedding-heavy sparse side, the dense MLP, the feature-interaction layer, and the output head — the shape a production ranker takes. A benchmark on ResNet-50 says nothing about embedding-table bandwidth or all-to-all cost.
- **Data-realistic.** Criteo 1 TB is a large, public click-log dataset that stresses the sparse-table and streaming-data paths.
- **Multi-vendor.** Submissions come from the full hardware spectrum; comparisons are published, audited, and traceable.
- **Versioned.** Each MLPerf round pins the workload; comparing across rounds requires reading release notes but is possible.

## Why DLRM alone is not enough

- **Your model is not DLRMv2.** Your embedding tables, your interaction architecture, your sequence encoder, your multi-task heads — all differ. MLPerf is a *floor*: a system that is bad at DLRMv2 is almost certainly bad at your ranker; a system that is good at DLRMv2 may or may not be good at your ranker.
- **Your data is not Criteo.** Criteo has a specific sparsity structure; your catalog's power-law and cross-feature patterns differ.
- **MLPerf inference does not include ANN retrieval.** The cascade of chapter 01 is reduced to the ranker alone.
- **MLPerf does not model feature-fetch, HPS caching, or ensemble ranking.** The whole-system cost is more than the ranker's forward pass.

These are not flaws of MLPerf; they are its deliberate scope. The engineer's job is to combine MLPerf's cross-vendor floor with internal micro-benchmarks that cover the gaps.

## How to use MLPerf in a procurement decision

Three disciplined uses:

### Use 1 — eliminate vendors who miss the floor

If a vendor claims competitive recsys performance and has not submitted a MLPerf DLRM result, demand internal measurement before procurement. If they have submitted and ranked at the back of the field, further measurement is required to understand whether your workload is different enough to change the ranking.

### Use 2 — translate benchmark headroom to your budget

MLPerf publishes throughput (samples/s) and server-scenario latency at an SLO. Translate to your chapter-01 budget:

- Your ranker's forward is roughly K × DLRM's forward (K determined by model size ratio; measure on CPU for calibration).
- Your budget's ranker line is L ms.
- Your required throughput is Q QPS on the surface.

From MLPerf's number for the candidate hardware + the K and L adjustments, estimate replicas needed to hit Q within L. The arithmetic is approximate; the sanity check is calibration against a prototype of your ranker on a single instance of the candidate hardware.

### Use 3 — audit a vendor's "we optimised your workload" claim

A vendor who shows a 2× speedup on your private model — but whose MLPerf DLRM submission is at the field median — is probably showing a kernel-fusion win that is specific to your architecture (good — real) or a correctness-breaking optimisation (not good — audit). MLPerf's audited compliance checks are the model for what internal auditing looks like.

## How to use MLPerf in a training-cadence decision

Chapter 05's continuous-training cadence is ultimately bounded by TTT. If MLPerf DLRM takes T hours on a 64-GPU pod on the reference dataset, and your dataset is D× as large, and your model is K× as costly per step:

- Full retrain TTT ≈ T × D × K (very rough — assume linear scaling, which is often optimistic for large sparse models due to all-to-all bandwidth limits).
- Warm-start retrain is typically 5–20× faster (chapter 02); recalibrate with internal numbers.
- A ranker whose full retrain is 24 h cannot support a 6-h retrain cadence; the choice is warm-start (chapter 02) or a smaller training window.

MLPerf's scaling-efficiency plots across submission sizes (node counts) are useful here — they show the all-to-all communication limit, which bounds how much parallelism buys you.

## MLPerf Inference server scenario — the latency / throughput frontier

The server scenario is the most directly applicable to recsys serving. It specifies:

- A 99 %-ile latency SLO (DLRM: historically < 30 ms server-scenario).
- Random Poisson arrival (approximates realistic traffic shape).
- Throughput measured at the SLO.

This is your chapter-01 budget in benchmark form. A hardware submission that achieves X QPS at SLO is a candidate for your surface if X scales to your Q with a reasonable replica count. The scaling is replica-linear only if your QPS is a "fan out across replicas" shape; ANN retrieval's fan-out is not covered here, so this estimate is for the ranker line alone.

## Interpreting cross-vendor DLRM results

A few disciplines when reading the result table:

- **Read the system description.** The same hardware is often submitted with different interconnect topologies, different software stacks, and different precisions. Two "H100-based" submissions with different results are not inconsistent — they are measuring different systems.
- **Read the precision.** FP32 vs FP16 vs BF16 vs FP8 vs INT8 are all legal under MLPerf's accuracy-preservation rule but produce very different throughput. Your production stack's precision choice is the one that matters.
- **Read the batch size.** Server scenario batch sizes are varied by submitter; a submission at batch 256 and one at batch 64 are both legal but have different latency profiles.
- **Read the AUC-at-end** for training submissions. All submissions clear the AUC bar (that is the rule) but some clear it with less margin — worth understanding if your production target AUC is tighter.
- **Read the audit trail.** MLPerf publishes compliance logs; unusual results are worth checking against them.

## Running MLPerf internally

You can run MLPerf DLRM locally on your own hardware and compare against submitted numbers. The MLPerf repo's reference implementations are open-source; the Criteo dataset access is gated but legal.

Three gotchas worth naming:

- **Reference models are optimised for the benchmark, not production.** An MLPerf-tuned DLRM has a batch size, precision, and hyperparameter choice tuned for TTT; your production training uses different values. Treat the MLPerf TTT as a hardware diagnostic, not a model recommendation.
- **The Criteo 1 TB dataset is a baseline, not a stand-in.** Internal data tells you more; MLPerf is cross-vendor.
- **MLPerf has a strict rulebook.** If you want results you can cite publicly, they must follow the rules (log format, reproducibility, hyperparameter-grid constraints). Internal "MLPerf-style" numbers are useful for your own calibration but should not be shared externally as MLPerf results.

## Boundary to `ai-infra-performance-learning`

The `ai-infra-performance-learning` peer track owns the fused-op / kernel-level performance depth. The MLPerf submissions that lead the field are often the ones that integrated the deepest kernel-level work — fused FBGEMM embedding kernels, TransformerEngine FP8 primitives, cross-rank all-to-all overlap with compute. Chapter 08 names this boundary; the point here is that *MLPerf results are the visible product of deep kernel work owned by the peer track*. A recsys engineer uses MLPerf to validate decisions; the `ai-infra-performance-learning` engineer uses MLPerf to validate their kernels.

## What to NOT do

- **Do not confuse MLPerf open and closed results.** They measure different things; cross-vendor comparisons live in Closed.
- **Do not generalise from MLPerf DLRM to recsys-as-a-whole.** It covers the ranker's forward (inference) and the full-model train (training); it does not cover ANN retrieval, feature fetch, or the serving topology of the chapter-01 cascade.
- **Do not cite a submission without reading its system description.** A "number" without a system is marketing.
- **Do not skip internal measurement when vendor claims disagree with MLPerf.** Vendor-tuned demos on vendor-chosen data are not a floor; MLPerf is.
- **Do not publish "MLPerf-style" internal numbers externally.** Follow the rulebook or label them as internal.

## Summary

- **MLPerf DLRM** is the cross-vendor, audited comparator for recsys ranker training and inference performance.
- Use it to **eliminate vendors who miss the floor**, **translate benchmark headroom to your latency budget**, and **audit "we optimised your workload" claims**.
- **MLPerf covers the ranker, not the cascade.** The chapter-01 budget requires internal micro-benchmarks for feature-fetch, ANN retrieval, and serving topology; MLPerf anchors the ranker's hardware choice.
- **Closed Division** is the only cross-vendor comparison; Open Division changes the model.
- **Running MLPerf internally** is a hardware diagnostic; cite externally only if following the rules.
- The deep kernel work that drives leading MLPerf results lives in the `ai-infra-performance-learning` peer track — chapter 08 names the boundary.

Chapter 08 closes the module by naming the peer boundaries explicitly — to `ai-infra-performance-learning`, `ai-infra-mlops-learning`, and `ai-infra-ml-platform-learning` — and the handoff contracts a level-40 recsys engineer authors to each.
