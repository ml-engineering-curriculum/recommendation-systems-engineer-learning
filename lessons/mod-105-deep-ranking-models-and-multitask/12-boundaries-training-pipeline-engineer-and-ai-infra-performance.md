# Boundaries — `training-pipeline-engineer` and `ai-infra-performance`

## Motivation

Chapters 09 and 10 built the TorchRec + FBGEMM + HPS / Monolith stack. A level-40 ranker owner can articulate the stack, pick the sharding strategy, and operate the pipeline — but **does not own the implementation** of two layers underneath:

- **The distributed-training platform** that runs the training job, handles failures, scales workers, and schedules across clusters. Owned by the **`training-pipeline-engineer-learning` (peer, level 25)** track.
- **The deep CUDA kernels, fused embedding ops, memory layouts, and numerics** that make the stack fast. Owned by the **`ai-infra-performance-learning` (peer, level 30)** track.

mod-101 chapter 04 named the eight peer contracts the recsys engineer carries. This chapter specialises two of them to this module's concerns. The level-40 engineer should be able to:

1. Describe clearly what the two peers own, what this role owns, and where the interface is.
2. Write the one-page peer contract that goes into the mod-104-style stack standard (chapter 09 of mod-104 is the template).
3. Diagnose and escalate when the interface breaks.
4. Know the reciprocal commitments this role makes *to* the peers.

This chapter walks each boundary in turn and closes with a joint escalation ladder.

## The boundary pattern, recapped

Every peer contract mod-101 chapter 04 names follows the same four-part shape:

1. **What this role owns.** The level-40 deliverables that sit on top of the peer's work.
2. **What the peer owns.** The deliverables the peer ships *to* this role.
3. **Interface surface.** The specific APIs, metrics, SLOs, and artifacts where the two parties meet.
4. **Reciprocal commitments.** What this role owes the peer in return.

The ownership split is not negotiable surface-by-surface: the peer tracks are defined to own their layers organisation-wide. What is surface-by-surface is the *contract* — which exact feature-flag, which metric SLO, which on-call escalation path.

## Boundary 1 — `training-pipeline-engineer` (peer, level 25)

The level-25 training-pipeline peer owns the **distributed-training platform**. For a recsys ranker, this means: the training job's orchestration, fault tolerance, scaling, data-loading, and checkpointing infrastructure.

### What this role owns (the recsys ranker owner)

- **Model definition**: the ranker architecture (chapters 02 – 08), the loss functions, the per-task weights, the sampling strategy (positives + negatives).
- **Feature pipeline**: the training-set-assembly, feature-versioning, and online-offline-parity artefacts (mod-103's output).
- **Training recipe**: hyperparameters (LR schedule, batch size, embedding dim, sharding plan), the choice of optimiser per parameter group (chapter 09).
- **Experiment hygiene**: one-off experiment scripts, ablations, metric dashboards (AUC, log-loss, per-task diagnostics), training-manifest.
- **Model promotion gate**: the metric criteria a trained model must meet to be considered a candidate for promotion to serving.

### What the peer owns (`training-pipeline-engineer`)

- **Training-job orchestration**: launching, restarting, scaling, and scheduling training jobs on the cluster. Kubernetes operators, SLURM configurations, YARN / Ray Train / Kubeflow Training. Tools like `torchelastic` (now `torchrun`) and `torchx` live here.
- **Fault tolerance**: elastic training (checkpoint-and-resume on node failure), rank-count elasticity, hot-swap of failed workers, automatic retry on infrastructure errors.
- **Data loading at scale**: distributed data loaders (Arrow / Parquet / TFRecord readers), streaming data from blob storage, sharded shuffling, IO prefetching. Libraries like `torchdata`, `tf.data.Dataset`, `webdataset`.
- **Checkpointing and restore**: cluster-size-independent checkpoint formats (reshardable), incremental checkpoints, snapshot-to-S3 orchestration.
- **Resource accounting**: per-team cluster quotas, GPU-hour budgets, cost monitoring, the training-cluster SLO.
- **Experiment-tracking platform**: the platform-level MLflow / Weights & Biases / internal UI that experiments register to.
- **Training observability**: the per-step metrics dashboard, per-rank utilisation, gradient-norm monitoring, embedding-table balance monitoring.

### Interface surface

The interface between a ranker owner and the training-pipeline peer is:

- **Job specification.** A declarative YAML / Python / protobuf spec that pins: container image, data input, resource request (number of GPUs, memory per rank, timeout), command line, environment variables, failure policy. The peer ships the schema and the executor that interprets it.
- **Data-loader contract.** The ranker owner writes a `Dataset` / `DataLoader` that reads the feature-store output; the peer-maintained pipeline ensures the reader scales to the cluster size and handles reads from distributed storage.
- **Checkpoint paths.** The peer owns the checkpoint storage system; the ranker owner writes to whatever path the job spec provides.
- **Metric export.** The ranker writes metrics to `stdout` / `tensorboard` / a per-rank log; the peer's platform aggregates them to the dashboard.
- **Resource budget**. The ranker owner specifies required GPUs and estimated runtime; the peer's scheduler allocates.

### SLOs and operational contract

The peer commits (typical numbers; surface-specific):

- **Job scheduling latency.** A standard-priority training job starts within X minutes of submission.
- **Worker failure tolerance.** Loss of ≤ 2 ranks in a 16-rank job triggers automatic restart within Y minutes without engineer involvement.
- **Data-loading throughput.** The data loader keeps a fraction `α` of GPUs utilised; the peer measures and reports this.
- **Checkpoint durability.** Checkpoints persisted to blob storage are durable to standard storage guarantees (11 9's for S3, etc.).
- **Training-platform uptime.** The platform itself has Z 9's uptime over the quarter.

The ranker owner commits:

- **Job spec correctness.** Resource requests are accurate — not wildly over-requested (which wastes the shared cluster) and not under-requested (which causes OOMs).
- **Checkpoint write discipline.** Write periodically, not every step; include a model-manifest file alongside; don't rely on the platform's auto-save for recovery.
- **Container hygiene.** Pin image versions; don't `pip install` at runtime; don't require internet during training.
- **Metric reporting.** Report the agreed-upon standard metrics (AUC, log-loss, per-task) at a cadence the platform can ingest.

### Where the interface typically breaks

- **The ranker exceeds its resource budget.** A new feature doubles the embedding memory; the sharded model OOMs on the standard cluster. The ranker owner debugs the sharding; the peer may need to allocate a bigger cluster but is not responsible for the model.
- **Data-loader slow.** The feature-store output format is suboptimal; the loader can't keep up with the GPU. The ranker owner optimises the pipeline (parallelism, prefetch, decoding); the peer may offer a profiling tool but is not responsible for the data format.
- **Checkpoint corruption.** A node fails during a checkpoint write; on restart, the checkpoint is incomplete. The peer owns the checkpoint storage and the recovery logic; the ranker owner should see this as "restart from previous checkpoint" automatically.
- **Elastic training edge cases.** A rank count change during training shifts the sharding plan and the embedding-table layout. The peer's elastic machinery should handle this; if not, this is a joint-debug item.

## Boundary 2 — `ai-infra-performance` (peer, level 30)

The level-30 ai-infra-performance peer owns **deep kernel optimisation** and **systems-level numerics**. For a recsys ranker, this means: the fused embedding-bag kernels, the all-to-all collective implementations, memory layouts, mixed-precision strategies, and compiler-level optimisations (TorchDynamo, TorchInductor, Triton).

### What this role owns (the recsys ranker owner)

- **Model architecture choice** that is compatible with the platform (uses standard layers, doesn't add exotic custom operations that the kernel team can't accelerate).
- **Operator-level use of library primitives**. Call `EmbeddingBag`, `F.cross_entropy`, FBGEMM's TBE — not hand-rolled Python equivalents.
- **Profile-first mindset**. When training is slow, profile the training loop (`torch.profiler`, `nsys`) and identify the hot kernel before escalating.
- **Mixed-precision policy for the ranker**. Decide which parameter groups run in FP16/BF16/FP32 (chapter 09's optimizer-and-precision taxonomy); verify that the stack supports the chosen combination.

### What the peer owns (`ai-infra-performance`)

- **Fused CUDA kernels** for embedding bag, pooling, interaction layers, cross-net layers. FBGEMM-GPU is the open-source surface; internal versions may exist.
- **Collective communication primitives** — NCCL integration, custom all-to-all optimisations, overlap between compute and communication.
- **Memory layout optimisation** — tiling, padding, alignment for peak bandwidth on specific hardware (A100 / H100 / B200 / TPU / Gaudi / MI-series).
- **Mixed-precision and quantisation** — FP16/BF16/FP8 support for MLPs, INT8/INT4 quantisation for serving-time tables, numerical-stability analysis.
- **Compiler integration** — TorchDynamo capture, TorchInductor compile, Triton kernel authoring, graph-level optimisations.
- **Hardware-specific tuning** — per-GPU-architecture specialisations, Tensor-Core / Matrix-Core utilisation measurements, HBM-bandwidth-utilisation reports.
- **Platform-level profiling tools** — the shared tooling the ranker owner uses to find hot kernels.

### Interface surface

- **Kernel API.** The peer ships a kernel library (`fbgemm_gpu`, internal Triton kernels, optimised `torch.ops`) with documented signatures, supported dtypes, and benchmarks.
- **Operator benchmarks.** The peer publishes per-op throughput numbers (peak HBM utilisation, FLOPs, sample/sec) on each supported hardware class.
- **Mixed-precision guidance.** The peer publishes a "which op supports which dtype and what's the accuracy impact" matrix.
- **Hardware-upgrade advisories.** When new hardware is available, the peer publishes a port guide for the ranker's stack.
- **Profiling tools.** `torch.profiler` traces, NVIDIA Nsight Systems / Nsight Compute reports. The peer trains the ranker owner to read these.

### SLOs and operational contract

The peer commits (typical, surface-specific):

- **Kernel throughput target.** Standard ops (embedding-bag forward, cross-layer forward, dense MLP) hit X % of theoretical peak on supported hardware.
- **New-hardware port timeline.** When a new generation lands (e.g., Blackwell), the peer ports the standard stack within Y months.
- **Mixed-precision accuracy.** The published mixed-precision recipe maintains model accuracy within ε of FP32.
- **Kernel-upgrade stability.** Kernel releases are versioned and backwards-compatible by API; new versions don't silently change numerics.

The ranker owner commits:

- **Use the library.** Don't write custom Python op code for the hot path — call the library. If a library op is slow, report it.
- **Report performance regressions.** When training throughput drops, file a bug with a profile, not a vague complaint.
- **Participate in bug reproductions.** When the peer asks for a minimal repro of a kernel issue, produce one.
- **Pin versions.** Use a documented version of the library; don't surprise the peer with trunk-head versions.

### Where the interface typically breaks

- **The ranker writes a custom op in pure Python.** The ranker is slow because its hot kernel is a Python loop. The ranker owner is responsible for moving to a library op; the peer may offer to write a new fused kernel if the op is important enough.
- **New hardware, un-ported stack.** The ranker team wants to use H200s / B200s / TPUs that the peer hasn't ported the stack to. The ranker team cannot force the port; they can prioritise it via the peer's roadmap process.
- **Mixed-precision regressions.** A new precision mode hurts model accuracy. The peer owns the numerics investigation; the ranker owner provides the reproducing training recipe.
- **Un-optimised exotic layer.** The ranker's architecture has an unusual layer (e.g. a custom attention variant) that the peer hasn't optimised. This is a joint-work item: either the ranker drops the layer, or the peer writes a fused kernel.

## The reciprocal commitments, concisely

Two tables summarising the quid pro quo per boundary.

### Training-pipeline-engineer (level 25)

| This role commits to… | …in exchange for… |
|---|---|
| Accurate resource requests | Reliable scheduling + elastic restart |
| Checkpoint-write discipline | Durable checkpoint storage |
| Container-image pins | Reproducible training environments |
| Data loader that follows the platform's `Dataset` protocol | Scaled-out data loading with prefetch and shuffle |
| Standard metric reporting | Aggregated per-job dashboards |
| On-call responsiveness for ranker-specific failures | On-call responsiveness for platform-specific failures |

### Ai-infra-performance (level 30)

| This role commits to… | …in exchange for… |
|---|---|
| Use of the library's ops | Peak-utilisation kernels for standard ops |
| Profile-first debugging | Profiling tool support and training |
| Pinned library versions | Stable numerics and documented perf |
| Minimal-repro bug reports | Fast kernel bug fixes |
| Roadmap participation | New-hardware ports, new op implementations |
| Precision/dtype discipline | Mixed-precision recipes maintained |

## Joint escalation ladder

When a training-time issue is ambiguous between "ranker bug" and "platform bug", the escalation ladder:

1. **Reproduce.** The ranker owner reproduces the issue on a small-scale job (1 – 2 GPUs) if possible. This isolates the issue to the ranker code.
2. **Profile.** Generate a profiler trace. Find the hot kernel, the gradient magnitude, the memory high-watermark.
3. **Classify.** Does the hot kernel belong to the FBGEMM library? Is the issue in the all-to-all phase (communication)? Is it in the data loader (upstream of GPU work)? This classifies which peer owns the fix.
4. **File.** File a bug with the responsible peer. Include: the training recipe, the profile, the environment. Minimal repro if possible.
5. **Co-debug.** Iterate on the repro with the peer. The ranker owner stays available; the peer's investigation drives.
6. **Workaround.** If the fix is slow, agree a workaround (model-side) that unblocks the ranker-owner's timeline.
7. **Retrospective.** After the fix, document the root cause and update the contract if the interface broke. Did the peer's SLO fail? Did the ranker owner's commitment fail? Is there a new commitment both sides should make?

## What this chapter has not covered

The other six mod-101 chapter-04 peer contracts — `ai-data-engineer` (mod-103 chapter 02), `ai-infra-ml-platform` (mod-103 chapter 09), `nlp-engineer` and `rag-engineer` and `search-engineer` (mod-104 chapter 10), and `product-and-growth` (mod-101 chapter 05 business-metric contract) — are specialised in their respective modules. This chapter specialises only the two most relevant to this module's content.

## Summary

- The level-40 ranker owner owns **model + loss + feature inputs + training recipe**; the level-25 **training-pipeline-engineer** peer owns the **platform** the training runs on; the level-30 **ai-infra-performance** peer owns the **kernels + numerics**.
- The interface with training-pipeline-engineer is a **job specification** that pins resources, data inputs, container image, and metric export; the peer commits to scheduling, fault tolerance, data-loading scale-out, and checkpoint durability.
- The interface with ai-infra-performance is a **kernel library** (FBGEMM-GPU for recsys) with per-op benchmarks and mixed-precision guidance; the peer commits to peak-utilisation kernels and new-hardware ports; the ranker owner commits to using library ops and profile-first debugging.
- **Reciprocal commitments** are the specific obligations each side carries into the interface. Writing them down on both sides is the practice that keeps the boundary from decaying.
- The **joint escalation ladder** — reproduce, profile, classify, file, co-debug, workaround, retrospective — is the workflow for ambiguous issues that could belong to either side.

This chapter closes the module. Chapter 01 framed what the ranker is for; chapters 02 – 08 built the model-family vocabulary; chapters 09 – 10 built the infra; chapter 11 extracted industry patterns; this chapter named the peer boundaries. The level-40 ranker owner, after completing this module, can author a ranker, pick the sharding + storage strategy, cite the paper that justifies the architecture choice, read a tech-blog post and extract its pattern, and speak the peer contracts that protect the layers underneath.
